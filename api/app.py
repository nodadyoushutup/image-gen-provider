"""Ephemeral REST generate: POST prompt → image/png (no disk save)."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import random
import uuid
from pathlib import Path
from typing import Any

import httpx
import websockets
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

COMFY_HOST = os.environ.get("COMFYUI_INTERNAL_HOST", "127.0.0.1")
COMFY_PORT = int(os.environ.get("COMFYUI_PORT", "8188"))
COMFY_HTTP = f"http://{COMFY_HOST}:{COMFY_PORT}"
COMFY_WS = f"ws://{COMFY_HOST}:{COMFY_PORT}/ws"

WORKFLOW_PATH = Path(
    os.environ.get(
        "FLUX_API_WORKFLOW",
        "/opt/ComfyUI/user/default/workflows/api/flux3-klein-base-t2i.api.json",
    )
)
GENERATE_TIMEOUT_S = float(os.environ.get("FLUX_GENERATE_TIMEOUT_S", "600"))
# Basename overrides from entrypoint (FLUX_PRECISION). Empty = keep workflow JSON.
FLUX_UNET_NAME = os.environ.get("FLUX_UNET_NAME", "").strip()
FLUX_CLIP_NAME = os.environ.get("FLUX_CLIP_NAME", "").strip()

app = FastAPI(title="image-gen-ecosystem", version="0.1.0")
_lock = asyncio.Lock()
_workflow_template: dict[str, Any] | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    width: int = Field(1024, ge=64, le=2048)
    height: int = Field(1024, ge=64, le=2048)
    seed: int | None = Field(None, ge=0, le=2**63 - 1)
    steps: int = Field(50, ge=1, le=100)
    cfg: float = Field(3.5, ge=0.0, le=30.0)


def _align16(n: int) -> int:
    return max(64, (n // 16) * 16)


def _load_workflow() -> dict[str, Any]:
    global _workflow_template
    if _workflow_template is None:
        if not WORKFLOW_PATH.is_file():
            raise RuntimeError(f"API workflow missing: {WORKFLOW_PATH}")
        _workflow_template = json.loads(WORKFLOW_PATH.read_text())
    return copy.deepcopy(_workflow_template)


def _build_prompt(req: GenerateRequest) -> dict[str, Any]:
    graph = _load_workflow()
    width = _align16(req.width)
    height = _align16(req.height)
    seed = req.seed if req.seed is not None else random.randint(0, 2**63 - 1)

    if FLUX_UNET_NAME:
        graph["1"]["inputs"]["unet_name"] = FLUX_UNET_NAME
    if FLUX_CLIP_NAME:
        graph["2"]["inputs"]["clip_name"] = FLUX_CLIP_NAME

    graph["4"]["inputs"]["text"] = req.prompt
    graph["6"]["inputs"]["width"] = width
    graph["6"]["inputs"]["height"] = height
    graph["7"]["inputs"]["width"] = width
    graph["7"]["inputs"]["height"] = height
    graph["8"]["inputs"]["seed"] = seed
    graph["8"]["inputs"]["steps"] = req.steps
    graph["8"]["inputs"]["cfg"] = req.cfg
    return graph


async def _wait_comfy(timeout_s: float = 120.0) -> None:
    deadline = asyncio.get_event_loop().time() + timeout_s
    async with httpx.AsyncClient(timeout=5.0) as client:
        while True:
            try:
                r = await client.get(f"{COMFY_HTTP}/system_stats")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            if asyncio.get_event_loop().time() >= deadline:
                raise RuntimeError("ComfyUI did not become ready")
            await asyncio.sleep(0.5)


async def _generate_png(req: GenerateRequest) -> bytes:
    client_id = str(uuid.uuid4())
    prompt = _build_prompt(req)
    png: bytes | None = None

    async with websockets.connect(
        f"{COMFY_WS}?clientId={client_id}",
        max_size=64 * 1024 * 1024,
        open_timeout=30,
    ) as ws:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                f"{COMFY_HTTP}/prompt",
                json={"prompt": prompt, "client_id": client_id},
            )
            if r.status_code >= 400:
                detail = r.text
                try:
                    detail = r.json()
                except Exception:
                    pass
                raise HTTPException(status_code=400, detail=detail)
            prompt_id = r.json()["prompt_id"]

        deadline = asyncio.get_event_loop().time() + GENERATE_TIMEOUT_S
        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                raise HTTPException(status_code=504, detail="generate timed out")
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)

            if isinstance(raw, bytes):
                # ComfyUI encode_bytes: big-endian event type, then payload.
                # PREVIEW_IMAGE=1: >I image_type (1=JPEG,2=PNG) + image bytes
                # PREVIEW_IMAGE_WITH_METADATA=4: >I meta_len + JSON + image bytes
                if len(raw) < 8:
                    continue
                event_type = int.from_bytes(raw[0:4], "big")
                body = raw[4:]
                if event_type == 1 and len(body) >= 4:
                    image_type = int.from_bytes(body[0:4], "big")
                    payload = body[4:]
                    if payload and (
                        image_type in (1, 2)
                        or payload[:8] == b"\x89PNG\r\n\x1a\n"
                        or payload[:2] == b"\xff\xd8"
                    ):
                        png = payload
                elif event_type == 4 and len(body) >= 4:
                    meta_len = int.from_bytes(body[0:4], "big")
                    if len(body) >= 4 + meta_len:
                        payload = body[4 + meta_len :]
                        if payload:
                            png = payload
                continue

            msg = json.loads(raw)
            mtype = msg.get("type")
            data = msg.get("data") or {}
            if mtype == "execution_error" and data.get("prompt_id") == prompt_id:
                raise HTTPException(
                    status_code=500,
                    detail=data.get("exception_message") or data,
                )
            if mtype == "executing" and data.get("prompt_id") == prompt_id:
                # node=None means the prompt finished.
                if data.get("node") is None:
                    break

    if not png:
        raise HTTPException(status_code=500, detail="no image received from ComfyUI")
    return png


@app.on_event("startup")
async def _startup() -> None:
    await _wait_comfy()
    _load_workflow()


@app.get("/health")
async def health() -> dict[str, str]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{COMFY_HTTP}/system_stats")
            comfy = "ok" if r.status_code == 200 else "down"
    except Exception:
        comfy = "down"
    return {"status": "ok" if comfy == "ok" else "degraded", "comfyui": comfy}


@app.post("/v1/images/generations")
async def generate(req: GenerateRequest) -> Response:
    if _lock.locked():
        raise HTTPException(status_code=429, detail="generation already in progress")
    async with _lock:
        png = await _generate_png(req)
    return Response(content=png, media_type="image/png")
