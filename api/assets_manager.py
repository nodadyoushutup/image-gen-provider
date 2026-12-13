"""Asset Manager API: list status + background HF downloads into COMFYUI_MODELS_DIR."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field

from .assets_catalog import (
    ASSETS,
    PAGE_IDS,
    PAGES,
    AssetSpec,
    asset_by_id,
    asset_status_dict,
    assets_for_page,
    ensure_baked_nudenet,
    file_status,
    models_dir,
    page_meta,
    resolve_repo,
)

log = logging.getLogger("assets_manager")

router = APIRouter(tags=["assets"])

_STATIC_DIR = Path(__file__).resolve().parent / "static" / "assets"

# asset_id -> job state (mirrored to disk so page refresh keeps progress)
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_download_sem = threading.Semaphore(2)
_active_threads: dict[str, threading.Thread] = {}
_persist_lock = threading.Lock()
_last_persist_at = 0.0


def _hf_token() -> str | None:
    """Return a usable HF token, or None if unset / still a RunPod secret placeholder."""
    raw = (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not raw:
        return None
    # Unexpanded `{{ RUNPOD_SECRET_* }}` is non-empty but not a real token.
    if raw.startswith("{{") or "RUNPOD_SECRET" in raw:
        return None
    return raw


class DownloadRequest(BaseModel):
    asset_ids: list[str] = Field(default_factory=list)


def _jobs_path() -> Path:
    return models_dir() / ".asset_manager" / "jobs.json"


def _load_jobs() -> None:
    path = _jobs_path()
    if not path.is_file():
        return
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(raw, dict):
        return
    with _jobs_lock:
        for asset_id, job in raw.items():
            if not isinstance(job, dict):
                continue
            status = str(job.get("status") or "")
            # In-flight jobs from a prior process cannot continue; keep the
            # last known % so the UI still shows where it stopped.
            if status in {"downloading", "queued"}:
                job = {
                    **job,
                    "status": "error",
                    "error": "download interrupted — click download to retry",
                }
            _jobs[str(asset_id)] = job


def _persist_jobs(*, force: bool = False) -> None:
    global _last_persist_at
    now = time.time()
    with _persist_lock:
        if not force and (now - _last_persist_at) < 0.25:
            return
        _last_persist_at = now
        with _jobs_lock:
            snapshot = {k: dict(v) for k, v in _jobs.items()}
    path = _jobs_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(snapshot, indent=2, sort_keys=True))
        tmp.replace(path)
    except OSError:
        log.exception("failed to persist asset download jobs")


def _job_snapshot(asset_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(asset_id)
        return dict(job) if job else None


def _set_job(asset_id: str, *, persist: bool = True, **fields: Any) -> None:
    with _jobs_lock:
        cur = _jobs.get(asset_id, {"asset_id": asset_id})
        cur.update(fields)
        cur["updated_at"] = time.time()
        _jobs[asset_id] = cur
    if persist:
        _persist_jobs()


def asset_status(asset: AssetSpec) -> dict[str, Any]:
    return asset_status_dict(asset, job=_job_snapshot(asset.id))


def _report_progress(
    asset_id: str,
    *,
    done: int,
    total: int | None,
    status: str = "downloading",
) -> None:
    if total and total > 0:
        pct = min(99, int((100 * done) / total))
    else:
        pct = 0
    _set_job(
        asset_id,
        status=status,
        progress=pct,
        bytes_done=int(done),
        bytes_total=int(total) if total else None,
        error=None,
    )


def _stream_hf_download(asset: AssetSpec, *, token: str | None) -> None:
    """Download HF file with live byte progress into the models tree."""
    import httpx
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    repo = resolve_repo(asset)
    remote = asset.remote_filename
    if not repo or not remote:
        raise RuntimeError("no download source configured")

    dest = asset.dest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")

    url = hf_hub_url(repo_id=repo, filename=remote)
    headers = build_hf_headers(token=token)
    meta = get_hf_file_metadata(url=url, headers=headers)
    total = int(getattr(meta, "size", 0) or 0) or None

    existing = 0
    if partial.is_file():
        existing = partial.stat().st_size
        if total and existing > total:
            partial.unlink(missing_ok=True)
            existing = 0
        elif total and existing == total:
            partial.replace(dest)
            _set_job(
                asset.id,
                status="done",
                progress=100,
                bytes_done=total,
                bytes_total=total,
                error=None,
            )
            _persist_jobs(force=True)
            return

    req_headers = dict(headers)
    mode = "wb"
    done = 0
    if existing > 0 and total and existing < total:
        req_headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        done = existing

    _report_progress(asset.id, done=done, total=total)

    timeout = httpx.Timeout(connect=60.0, read=600.0, write=60.0, pool=60.0)
    last_report = 0.0
    with httpx.stream(
        "GET",
        url,
        headers=req_headers,
        follow_redirects=True,
        timeout=timeout,
    ) as response:
        if response.status_code in {401, 403}:
            raise RuntimeError(
                f"HF auth failed ({response.status_code}) — check HUGGING_FACE_HUB_TOKEN"
            )
        if response.status_code == 416:
            # Partial already complete / invalid range — restart clean.
            partial.unlink(missing_ok=True)
            raise RuntimeError("incomplete download range rejected; retry")
        if response.status_code not in {200, 206}:
            raise RuntimeError(
                f"HF download failed HTTP {response.status_code}: {response.reason_phrase}"
            )

        # Prefer server Content-Length when metadata size was missing.
        if total is None:
            cl = response.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = done + int(cl)
                _report_progress(asset.id, done=done, total=total)

        with partial.open(mode) as out:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                out.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last_report >= 0.2 or (total and done >= total):
                    last_report = now
                    _report_progress(asset.id, done=done, total=total)

    if total and done < total:
        raise RuntimeError(f"incomplete download: got {done} of {total} bytes")
    if done <= 0:
        raise RuntimeError("download produced empty file")

    partial.replace(dest)
    _set_job(
        asset.id,
        status="done",
        progress=100,
        bytes_done=done,
        bytes_total=done if total is None else total,
        error=None,
    )
    _persist_jobs(force=True)


def _download_one(asset: AssetSpec) -> None:
    dest = asset.dest()
    try:
        if dest.is_file() and dest.stat().st_size > 0:
            size = dest.stat().st_size
            _set_job(
                asset.id,
                status="done",
                error=None,
                progress=100,
                bytes_done=size,
                bytes_total=size,
            )
            _persist_jobs(force=True)
            return

        repo = resolve_repo(asset)
        remote = asset.remote_filename
        if not repo or not remote:
            _set_job(
                asset.id,
                status="error",
                error="no download source configured",
                progress=None,
            )
            _persist_jobs(force=True)
            return

        token = _hf_token()
        _set_job(
            asset.id,
            status="downloading",
            error=None,
            progress=0,
            bytes_done=0,
            bytes_total=None,
        )
        _persist_jobs(force=True)

        with _download_sem:
            _stream_hf_download(asset, token=token)

        log.info("asset downloaded: %s -> %s", asset.id, dest)
    except Exception as exc:
        log.exception("asset download failed: %s", asset.id)
        _set_job(
            asset.id,
            status="error",
            error=str(exc)[:500],
        )
        _persist_jobs(force=True)
    finally:
        with _jobs_lock:
            _active_threads.pop(asset.id, None)


def start_downloads(asset_ids: list[str]) -> list[str]:
    started: list[str] = []
    for raw in asset_ids:
        asset_id = str(raw or "").strip()
        asset = asset_by_id(asset_id)
        if asset is None:
            raise HTTPException(status_code=404, detail=f"unknown asset: {asset_id}")
        if asset.baked:
            ensure_baked_nudenet()
            continue
        present, _ = file_status(asset.dest())
        if present == "present":
            continue
        with _jobs_lock:
            thread = _active_threads.get(asset_id)
        if thread is not None and thread.is_alive():
            started.append(asset_id)
            continue
        _set_job(
            asset_id,
            status="queued",
            error=None,
            progress=0,
            bytes_done=0,
            bytes_total=None,
        )
        _persist_jobs(force=True)
        thread = threading.Thread(
            target=_download_one,
            args=(asset,),
            name=f"asset-dl-{asset_id}",
            daemon=True,
        )
        with _jobs_lock:
            _active_threads[asset_id] = thread
        thread.start()
        started.append(asset_id)
    return started


_load_jobs()


def _list_payload(*, page: str | None = None) -> dict[str, Any]:
    ensure_baked_nudenet()
    specs = assets_for_page(page) if page else ASSETS
    return {
        "models_dir": str(models_dir()),
        "pages": [dict(p) for p in PAGES],
        "page": page,
        "flux_precision": os.environ.get("FLUX_PRECISION", "int8"),
        "flux_variant": os.environ.get("FLUX_VARIANT", "base"),
        "flux_clip_precision": os.environ.get(
            "FLUX_CLIP_PRECISION", os.environ.get("FLUX_PRECISION", "int8")
        ),
        "hf_token_set": _hf_token() is not None,
        "assets": [asset_status(a) for a in specs],
    }


@router.get("/v1/assets")
async def list_assets(
    page: str | None = Query(default=None, description="dit|te|vae|onnx|pup"),
) -> dict[str, Any]:
    if page is not None and page not in PAGE_IDS:
        raise HTTPException(status_code=404, detail=f"unknown page: {page}")
    return _list_payload(page=page)


@router.post("/v1/assets/download")
async def download_assets(req: DownloadRequest) -> dict[str, Any]:
    if not req.asset_ids:
        raise HTTPException(status_code=400, detail="asset_ids required")
    started = await asyncio.to_thread(start_downloads, req.asset_ids)
    page = None
    for asset_id in req.asset_ids:
        first = asset_by_id(asset_id)
        if first is not None:
            page = first.page
            break
    return {
        "started": started,
        **_list_payload(page=page),
    }


def _assets_index() -> FileResponse:
    index = _STATIC_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="asset manager UI missing")
    return FileResponse(index, media_type="text/html")


@router.get("/assets")
@router.get("/assets/")
async def assets_ui_root() -> RedirectResponse:
    return RedirectResponse(url="/assets/dit", status_code=307)


@router.get("/assets/{page}")
async def assets_ui_page(page: str) -> FileResponse:
    if page == "static":
        raise HTTPException(status_code=404, detail="not found")
    if page_meta(page) is None:
        raise HTTPException(status_code=404, detail=f"unknown page: {page}")
    return _assets_index()
