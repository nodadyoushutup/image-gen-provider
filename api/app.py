"""Ephemeral REST generate: POST prompt → image/png (no disk save)."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import websockets
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .assets_catalog import ensure_baked_nudenet
from .assets_manager import router as assets_router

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
REF_WORKFLOW_PATH = Path(
    os.environ.get(
        "FLUX_API_REF_WORKFLOW",
        "/opt/ComfyUI/user/default/workflows/api/flux3-klein-base-ref.api.json",
    )
)
PUP_SYSTEM_PROMPT_PATH = Path(
    os.environ.get("FLUX_PUP_SYSTEM_PROMPT", "/opt/api/pup_system_prompt.txt")
)
GENERATE_TIMEOUT_S = float(os.environ.get("FLUX_GENERATE_TIMEOUT_S", "600"))
MAX_REF_IMAGES = 10

# Basename overrides from entrypoint. Empty = keep workflow JSON values.
FLUX_UNET_NAME = os.environ.get("FLUX_UNET_NAME", "").strip()
FLUX_CLIP_NAME = os.environ.get("FLUX_CLIP_NAME", "").strip()
FLUX_PUP_NAME = os.environ.get("FLUX_PUP_NAME", "").strip()
FLUX_PUP_ENABLED = os.environ.get("FLUX_PUP_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
# In-container AtomicChat PUP (llama-server on loopback). Not a sibling container.
EXTERNAL_PUP_ENABLED = os.environ.get("EXTERNAL_PUP_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
EXTERNAL_PUP_URL = os.environ.get("EXTERNAL_PUP_URL", "http://127.0.0.1:8080").rstrip("/")
EXTERNAL_PUP_TIMEOUT_S = float(os.environ.get("EXTERNAL_PUP_TIMEOUT_S", "300"))
# Sequential GPU handoff everywhere (local + RunPod): free Comfy → start PUP
# → caption → stop PUP → diffuse. Do not keep both resident.
EXTERNAL_PUP_SEQUENTIAL = os.environ.get(
    "EXTERNAL_PUP_SEQUENTIAL", "true"
).strip().lower() in {"1", "true", "yes", "on"}
PUP_BIN = os.environ.get("PUP_BIN", "/opt/pup/llama-server").strip() or "/opt/pup/llama-server"
PUP_MODEL = os.environ.get(
    "PUP_MODEL",
    "/opt/ComfyUI/models/pup/FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf",
).strip()
PUP_NGL = os.environ.get("PUP_NGL", "99").strip() or "99"
PUP_HOST = os.environ.get("PUP_HOST", "127.0.0.1").strip() or "127.0.0.1"
PUP_PORT = int(os.environ.get("PUP_PORT", "8080"))
PUP_CUDA_VISIBLE_DEVICES = os.environ.get("PUP_CUDA_VISIBLE_DEVICES", "0").strip() or "0"
PUP_CTX = os.environ.get("PUP_CTX", "8192").strip() or "8192"
# Dual-GPU local split (Quadro 5000 = gpu:0, 2060 = gpu:1). RunPod single-GPU:
# set both to gpu:0 (or default). The DiT always uses Comfy's default device.
FLUX_CLIP_DEVICE = os.environ.get("FLUX_CLIP_DEVICE", "gpu:1").strip() or "gpu:1"
FLUX_VAE_DEVICE = os.environ.get("FLUX_VAE_DEVICE", "gpu:1").strip() or "gpu:1"
# Party Time (Flux.3 female nudity / breasts). Loaded only when request asks.
PARTY_TIME_LORA = os.environ.get(
    "FLUX_PARTY_TIME_LORA", "party_time_v2.1_flux3.safetensors"
).strip()
PARTY_TIME_STRENGTH_DEFAULT = float(os.environ.get("FLUX_PARTY_TIME_STRENGTH", "0.8"))
PARTY_TIME_NODE_ID = "16"
SELECT_CLIP_NODE_ID = "30"
SELECT_VAE_NODE_ID = "31"

app = FastAPI(title="image-gen-provider", version="0.1.0")
app.include_router(assets_router)
_ASSETS_STATIC = Path(__file__).resolve().parent / "static" / "assets"
if _ASSETS_STATIC.is_dir():
    app.mount(
        "/assets/static",
        StaticFiles(directory=str(_ASSETS_STATIC)),
        name="assets_static",
    )
_lock = asyncio.Lock()
# idle | pup | flux3 | nudenet | flux2 — visible via /health for Studio status pill
_job_stage: str = "idle"
_job_started_at: float | None = None  # unix seconds, whole generation
_stage_started_at: float | None = None  # unix seconds, current stage
_workflow_template: dict[str, Any] | None = None
_ref_workflow_template: dict[str, Any] | None = None
_pup_system_prompt: str | None = None
_pup_proc: asyncio.subprocess.Process | None = None
# Async jobs for RunPod HTTP proxy (Cloudflare ~100s cap on held connections).
_JOB_TTL_S = float(os.environ.get("FLUX_JOB_TTL_S", "900"))
_jobs: dict[str, dict[str, Any]] = {}


def _set_job_stage(stage: str) -> None:
    global _job_stage, _job_started_at, _stage_started_at
    now = time.time()
    next_stage = str(stage or "idle").strip().lower() or "idle"
    if next_stage == "idle":
        _job_stage = "idle"
        _job_started_at = None
        _stage_started_at = None
        return
    if _job_stage == "idle" or _job_started_at is None:
        _job_started_at = now
    if next_stage != _job_stage:
        _stage_started_at = now
    _job_stage = next_stage

_DATA_URL_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif);base64,(.+)$",
    re.IGNORECASE | re.DOTALL,
)


class ImageInput(BaseModel):
    """One reference image as raw base64 or a data:image/…;base64,… URL."""

    b64: str = Field(..., min_length=1)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    width: int = Field(1024, ge=64, le=2048)
    height: int = Field(1024, ge=64, le=2048)
    seed: int | None = Field(None, ge=0, le=2**63 - 1)
    steps: int = Field(50, ge=1, le=100)
    cfg: float = Field(3.5, ge=0.0, le=30.0)
    # None = follow EXTERNAL_PUP_ENABLED env. True/False = per-request A/B override.
    external_pup: bool | None = None
    # When true, insert Party Time LoRA on the DiT for this run only.
    party_time: bool = False
    party_time_strength: float = Field(
        PARTY_TIME_STRENGTH_DEFAULT, ge=0.0, le=2.0
    )
    images: list[ImageInput] = Field(default_factory=list, max_length=MAX_REF_IMAGES)

    @field_validator("images")
    @classmethod
    def _cap_images(cls, value: list[ImageInput]) -> list[ImageInput]:
        if len(value) > MAX_REF_IMAGES:
            raise ValueError(f"At most {MAX_REF_IMAGES} reference images")
        return value


def _align16(n: int) -> int:
    return max(64, (n // 16) * 16)


def _load_pup_system_prompt() -> str:
    global _pup_system_prompt
    if _pup_system_prompt is None:
        if not PUP_SYSTEM_PROMPT_PATH.is_file():
            raise RuntimeError(f"pup system prompt missing: {PUP_SYSTEM_PROMPT_PATH}")
        _pup_system_prompt = PUP_SYSTEM_PROMPT_PATH.read_text().strip()
    return _pup_system_prompt


def _use_builtin_pup() -> bool:
    """Built-in Comfy TextGenerate PUP. Off when the external service owns upsampling."""
    return FLUX_PUP_ENABLED and not EXTERNAL_PUP_ENABLED


async def _external_pup_upsample(prompt: str) -> str:
    """Expand prompt via llama-server on the compose network (AtomicChat GGUF)."""
    body = {
        "messages": [
            {"role": "system", "content": _load_pup_system_prompt()},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 3584,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 0.95,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = f"{EXTERNAL_PUP_URL}/v1/chat/completions"
    try:
        async with httpx.AsyncClient(timeout=EXTERNAL_PUP_TIMEOUT_S) as client:
            r = await client.post(url, json=body)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"external PUP unreachable at {EXTERNAL_PUP_URL}: {exc}",
        ) from exc
    if r.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"external PUP HTTP {r.status_code}: {r.text[:500]}",
        )
    try:
        payload = r.json()
        caption = str(payload["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"external PUP bad response: {exc}",
        ) from exc
    if not caption:
        raise HTTPException(status_code=502, detail="external PUP returned empty caption")
    return caption


def _load_json_workflow(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"API workflow missing: {path}")
    return json.loads(path.read_text())


def _load_workflow() -> dict[str, Any]:
    global _workflow_template
    if _workflow_template is None:
        _workflow_template = _load_json_workflow(WORKFLOW_PATH)
    return copy.deepcopy(_workflow_template)


def _load_ref_workflow() -> dict[str, Any]:
    global _ref_workflow_template
    if _ref_workflow_template is None:
        _ref_workflow_template = _load_json_workflow(REF_WORKFLOW_PATH)
    return copy.deepcopy(_ref_workflow_template)


def _decode_image_b64(raw: str) -> tuple[bytes, str]:
    text = raw.strip()
    match = _DATA_URL_RE.match(text)
    if match:
        ext = match.group(1).lower()
        if ext == "jpeg":
            ext = "jpg"
        payload = match.group(2)
    else:
        ext = "png"
        payload = text
        if "," in payload and payload.lower().startswith("data:"):
            payload = payload.split(",", 1)[1]
    try:
        data = base64.b64decode(payload, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid image b64: {exc}") from exc
    if not data:
        raise HTTPException(status_code=400, detail="empty image payload")
    return data, ext


def _apply_common_graph(
    graph: dict[str, Any],
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
) -> None:
    if FLUX_UNET_NAME:
        graph["1"]["inputs"]["unet_name"] = FLUX_UNET_NAME
    if FLUX_CLIP_NAME:
        graph["2"]["inputs"]["clip_name"] = FLUX_CLIP_NAME

    use_builtin_pup = _use_builtin_pup()
    graph["11"]["inputs"]["value"] = prompt
    graph["12"]["inputs"]["value"] = _load_pup_system_prompt()
    graph["15"]["inputs"]["switch"] = use_builtin_pup
    if FLUX_PUP_NAME:
        graph["13"]["inputs"]["clip_name"] = FLUX_PUP_NAME
    graph["14"]["inputs"]["sampling_mode.seed"] = seed

    if not use_builtin_pup:
        for key in ("12", "13", "14", "15"):
            graph.pop(key, None)
        graph["4"]["inputs"]["text"] = prompt

    graph["6"]["inputs"]["width"] = width
    graph["6"]["inputs"]["height"] = height
    graph["7"]["inputs"]["width"] = width
    graph["7"]["inputs"]["height"] = height
    graph["8"]["inputs"]["seed"] = seed
    graph["8"]["inputs"]["steps"] = steps
    graph["8"]["inputs"]["cfg"] = cfg


def _apply_party_time_lora(
    graph: dict[str, Any], *, enabled: bool, strength: float
) -> None:
    """Insert Party Time between UNET and ModelSamplingFlux, or leave DiT bare.

    Off path omits the LoRA node so Comfy never loads the weights (no VRAM cost).
    """
    graph.pop(PARTY_TIME_NODE_ID, None)
    sampling = graph.get("7")
    if not isinstance(sampling, dict):
        return
    inputs = sampling.setdefault("inputs", {})
    if not enabled or not PARTY_TIME_LORA:
        inputs["model"] = ["1", 0]
        return
    strength = max(0.0, min(2.0, float(strength)))
    graph[PARTY_TIME_NODE_ID] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {
            "model": ["1", 0],
            "lora_name": PARTY_TIME_LORA,
            "strength_model": strength,
        },
    }
    inputs["model"] = [PARTY_TIME_NODE_ID, 0]


def _apply_device_placement(graph: dict[str, Any]) -> None:
    """Pin TE+VAE to secondary GPU, DiT (+ LoRA) to primary.

    Comfy still loads nodes on demand; this only sets which card holds each
    model while it is resident. Sequential PUP continues to free Comfy first.
    """
    # TE → secondary (2060)
    graph[SELECT_CLIP_NODE_ID] = {
        "class_type": "SelectCLIPDevice",
        "inputs": {"clip": ["2", 0], "device": FLUX_CLIP_DEVICE},
    }
    for nid in ("4", "5"):
        node = graph.get(nid)
        if isinstance(node, dict):
            node.setdefault("inputs", {})["clip"] = [SELECT_CLIP_NODE_ID, 0]

    # VAE → secondary (2060); only the full-precision flux2-vae exists
    graph[SELECT_VAE_NODE_ID] = {
        "class_type": "SelectVAEDevice",
        "inputs": {"vae": ["3", 0], "device": FLUX_VAE_DEVICE},
    }
    for nid in ("9", "20"):
        node = graph.get(nid)
        if isinstance(node, dict) and "vae" in node.get("inputs", {}):
            node["inputs"]["vae"] = [SELECT_VAE_NODE_ID, 0]

    # DiT stays on Comfy's default device (gpu:0): SelectModelDevice recasts bf16
    # weights to fp16 compute on Turing, which overflows Flux and wrecks renders.


def _build_prompt(
    req: GenerateRequest, uploaded_names: list[str]
) -> tuple[dict[str, Any], int]:
    width = _align16(req.width)
    height = _align16(req.height)
    seed = req.seed if req.seed is not None else random.randint(0, 2**63 - 1)

    if uploaded_names:
        graph = _load_ref_workflow()
        # Drop template LoadImage / ref wiring; rebuild for N images.
        for key in list(graph.keys()):
            if key.isdigit() and int(key) >= 100:
                graph.pop(key, None)
        graph.pop("20", None)

        image_links: list[list[Any]] = []
        for index, name in enumerate(uploaded_names):
            node_id = str(100 + index)
            graph[node_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": name},
            }
            image_links.append([node_id, 0])
        graph["20"] = {
            "class_type": "ReferenceMultiLatent",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["3", 0],
                "resolution": "resize",
                "resolution.megapixels": 1.0,
                "images": image_links,
            },
        }
        graph["8"]["inputs"]["positive"] = ["20", 0]
        graph["8"]["inputs"]["negative"] = ["20", 1]
        graph["8"]["inputs"]["latent_image"] = ["6", 0]
    else:
        graph = _load_workflow()

    _apply_common_graph(
        graph,
        prompt=req.prompt,
        width=width,
        height=height,
        seed=seed,
        steps=req.steps,
        cfg=req.cfg,
    )
    _apply_party_time_lora(
        graph,
        enabled=bool(req.party_time),
        strength=float(req.party_time_strength),
    )
    _apply_device_placement(graph)
    return graph, seed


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


async def _upload_images(images: list[ImageInput]) -> list[str]:
    if not images:
        return []
    names: list[str] = []
    async with httpx.AsyncClient(timeout=60.0) as client:
        for index, item in enumerate(images):
            data, ext = _decode_image_b64(item.b64)
            filename = f"studio-ref-{uuid.uuid4().hex[:12]}-{index}.{ext}"
            r = await client.post(
                f"{COMFY_HTTP}/upload/image",
                files={"image": (filename, data, f"image/{ext}")},
                data={"overwrite": "true"},
            )
            if r.status_code >= 400:
                raise HTTPException(
                    status_code=400,
                    detail=f"Comfy upload failed: {r.text}",
                )
            payload = r.json()
            names.append(str(payload.get("name") or filename))
    return names


def _want_external_pup(req: GenerateRequest) -> bool:
    if req.external_pup is not None:
        return bool(req.external_pup)
    return EXTERNAL_PUP_ENABLED


async def _free_comfy_models() -> None:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            await client.post(
                f"{COMFY_HTTP}/free",
                json={"unload_models": True, "free_memory": True},
            )
    except httpx.HTTPError:
        pass


async def _pup_health_ok() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"{EXTERNAL_PUP_URL}/health")
            return r.status_code == 200
    except httpx.HTTPError:
        return False


async def _pup_kill_orphans() -> None:
    """Best-effort: stop a leftover llama-server from a prior crash."""
    global _pup_proc
    if _pup_proc is not None and _pup_proc.returncode is None:
        return
    try:
        proc = await asyncio.create_subprocess_exec(
            "pkill",
            "-f",
            PUP_BIN,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
    except (FileNotFoundError, OSError):
        pass


async def _pup_process_start() -> None:
    """Start in-container llama-server (same image as Comfy/API)."""
    global _pup_proc
    if await _pup_health_ok():
        return
    if _pup_proc is not None and _pup_proc.returncode is None:
        return

    await _pup_kill_orphans()
    await asyncio.sleep(0.5)

    if not Path(PUP_BIN).is_file():
        raise HTTPException(
            status_code=502,
            detail=f"PUP binary missing: {PUP_BIN} (rebuild image to bake /opt/pup)",
        )
    if not Path(PUP_MODEL).is_file():
        raise HTTPException(
            status_code=502,
            detail=f"PUP model missing: {PUP_MODEL}",
        )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = PUP_CUDA_VISIBLE_DEVICES
    # libggml-cuda needs CUDA 12 + /opt/pup (pytorch base ships cu13 for torch).
    lib_dirs = [
        "/opt/pup",
        "/opt/cuda-pup/lib64",
        "/opt/nudenet-venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib",
        "/opt/nudenet-venv/lib/python3.12/site-packages/nvidia/cublas/lib",
        "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib",
    ]
    existing = [p for p in lib_dirs if Path(p).is_dir()]
    prev = env.get("LD_LIBRARY_PATH", "")
    joined = ":".join(existing + ([prev] if prev else []))
    env["LD_LIBRARY_PATH"] = joined

    try:
        _pup_proc = await asyncio.create_subprocess_exec(
            PUP_BIN,
            "-m",
            PUP_MODEL,
            "--host",
            PUP_HOST,
            "--port",
            str(PUP_PORT),
            "-ngl",
            PUP_NGL,
            "-c",
            PUP_CTX,
            "--jinja",
            cwd="/opt/pup",
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"failed to start PUP process: {exc}",
        ) from exc


async def _pup_process_stop() -> None:
    global _pup_proc
    proc = _pup_proc
    _pup_proc = None
    if proc is None:
        await _pup_kill_orphans()
        return
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=15.0)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()


async def _wait_external_pup(timeout_s: float = 180.0) -> None:
    deadline = asyncio.get_event_loop().time() + timeout_s
    while True:
        if await _pup_health_ok():
            return
        if _pup_proc is not None and _pup_proc.returncode is not None:
            err = ""
            if _pup_proc.stderr is not None:
                try:
                    err = (await _pup_proc.stderr.read())[:500].decode(
                        "utf-8", errors="replace"
                    )
                except Exception:
                    err = ""
            raise HTTPException(
                status_code=502,
                detail=f"PUP process exited before ready (code {_pup_proc.returncode}): {err}",
            )
        if asyncio.get_event_loop().time() >= deadline:
            raise HTTPException(
                status_code=502,
                detail=f"external PUP not ready at {EXTERNAL_PUP_URL}",
            )
        await asyncio.sleep(1.0)


async def _with_external_pup_caption(prompt: str) -> str:
    """Run AtomicChat PUP, optionally swapping GPU residency with Comfy."""
    if EXTERNAL_PUP_SEQUENTIAL:
        await _free_comfy_models()
        await asyncio.sleep(1.0)
        await _pup_process_start()
        await _wait_external_pup()
    try:
        return await _external_pup_upsample(prompt)
    finally:
        if EXTERNAL_PUP_SEQUENTIAL:
            await _pup_process_stop()
            await asyncio.sleep(1.0)


async def _generate_png(req: GenerateRequest) -> tuple[bytes, int]:
    client_id = str(uuid.uuid4())
    uploaded = await _upload_images(req.images)
    prompt_text = req.prompt
    if _want_external_pup(req):
        _set_job_stage("pup")
        prompt_text = await _with_external_pup_caption(prompt_text)
        # Feed the caption as the user prompt with built-in PUP forced off.
        req = req.model_copy(update={"prompt": prompt_text})
    _set_job_stage("flux3")
    prompt, seed = _build_prompt(req, uploaded)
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
    return png, seed


@app.on_event("startup")
async def _startup() -> None:
    ensure_baked_nudenet()
    await _wait_comfy()
    _load_workflow()
    if REF_WORKFLOW_PATH.is_file():
        _load_ref_workflow()
    if _use_builtin_pup() or EXTERNAL_PUP_ENABLED:
        _load_pup_system_prompt()


@app.get("/health")
async def health() -> dict[str, str]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{COMFY_HTTP}/system_stats")
            comfy = "ok" if r.status_code == 200 else "down"
    except Exception:
        comfy = "down"
    external_pup = "off"
    if EXTERNAL_PUP_ENABLED:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{EXTERNAL_PUP_URL}/health")
                external_pup = "ok" if r.status_code == 200 else "down"
        except Exception:
            external_pup = "down"
    busy = _lock.locked()
    stage = _job_stage if busy else "idle"
    payload = {
        "status": "ok" if comfy == "ok" else "degraded",
        "comfyui": comfy,
        "busy": "true" if busy else "false",
        "stage": stage,
        "pup": "on" if _use_builtin_pup() else "off",
        "external_pup": external_pup,
        "external_pup_url": EXTERNAL_PUP_URL if EXTERNAL_PUP_ENABLED else "",
        # Studio uses this to opt into ?async=true (RunPod proxy ~100s cap).
        "async_jobs": "true",
    }
    if busy and _job_started_at is not None:
        payload["job_started_at"] = f"{_job_started_at:.3f}"
    if busy and _stage_started_at is not None:
        payload["stage_started_at"] = f"{_stage_started_at:.3f}"
    return payload


def _prune_jobs() -> None:
    now = time.time()
    expired = [
        job_id
        for job_id, job in _jobs.items()
        if now - float(job.get("created_at") or now) > _JOB_TTL_S
    ]
    for job_id in expired:
        _jobs.pop(job_id, None)


async def _execute_generate(req: GenerateRequest) -> tuple[bytes, int]:
    """Run one generation under the global lock (sync or async job worker)."""
    async with _lock:
        try:
            _set_job_stage("flux3")
            png, seed = await _generate_png(req)
            if req.party_time:
                from .breast_refine import refine_breasts

                png = await refine_breasts(
                    png,
                    free_comfy=_free_comfy_models,
                    on_stage=_set_job_stage,
                )
            return png, seed
        finally:
            _set_job_stage("idle")


async def _run_generate_job(job_id: str, req: GenerateRequest) -> None:
    job = _jobs.get(job_id)
    if job is None:
        return
    job["status"] = "running"
    try:
        png, seed = await _execute_generate(req)
        job["png"] = png
        job["seed"] = seed
        job["status"] = "completed"
    except HTTPException as exc:
        job["status"] = "failed"
        job["error"] = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail)
    except Exception as exc:  # noqa: BLE001 — surface to poller
        job["status"] = "failed"
        job["error"] = str(exc)
    finally:
        job["finished_at"] = time.time()


@app.post("/v1/images/generations")
async def generate(
    req: GenerateRequest,
    async_mode: bool = Query(
        False,
        alias="async",
        description="Return 202 + job_id immediately; poll GET /v1/images/jobs/{id}",
    ),
) -> Response:
    if _lock.locked():
        raise HTTPException(status_code=429, detail="generation already in progress")
    if async_mode:
        # RunPod proxy.runpod.net (Cloudflare) closes held HTTP calls at ~100s.
        # Async submit + short polls keep each hop under that cap.
        _prune_jobs()
        job_id = str(uuid.uuid4())
        _jobs[job_id] = {
            "status": "queued",
            "created_at": time.time(),
            "png": None,
            "seed": None,
            "error": None,
        }
        asyncio.create_task(_run_generate_job(job_id, req))
        return JSONResponse(
            {"job_id": job_id, "status": "queued"},
            status_code=202,
        )
    png, seed = await _execute_generate(req)
    return Response(
        content=png,
        media_type="image/png",
        headers={"X-Image-Seed": str(seed)},
    )


@app.get("/v1/images/jobs/{job_id}")
async def get_generate_job(job_id: str) -> Response:
    _prune_jobs()
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    status = str(job.get("status") or "unknown")
    if status == "completed":
        png = job.get("png")
        if not isinstance(png, (bytes, bytearray)) or not png:
            raise HTTPException(status_code=500, detail="job completed with no image")
        seed = job.get("seed")
        headers = {}
        if seed is not None:
            headers["X-Image-Seed"] = str(seed)
        return Response(content=bytes(png), media_type="image/png", headers=headers)
    if status == "failed":
        raise HTTPException(
            status_code=500,
            detail=job.get("error") or "generation failed",
        )
    payload = {
        "job_id": job_id,
        "status": status,
        "stage": _job_stage if _lock.locked() else "idle",
    }
    if _lock.locked() and _job_started_at is not None:
        payload["job_started_at"] = f"{_job_started_at:.3f}"
    if _lock.locked() and _stage_started_at is not None:
        payload["stage_started_at"] = f"{_stage_started_at:.3f}"
    return JSONResponse(payload)
