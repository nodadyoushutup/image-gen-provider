"""Party Time breast refine: NudeNet 640m → Flux.2 Klein + NippleDiffusion inpaint.

Soft-fails to the input PNG when weights/detections are missing or Comfy errors.
NudeNet runs on CUDA only (gpu:1 / 2060 by default) — no CPU fallback.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import uuid
from pathlib import Path
from typing import Any

import httpx
import websockets
from PIL import Image, ImageDraw, ImageFilter

log = logging.getLogger("breast_refine")

BREAST_REFINE_ENABLED = os.environ.get(
    "BREAST_REFINE_ENABLED", "true"
).strip().lower() in {"1", "true", "yes", "on"}

NUDENET_MODEL_PATH = Path(
    os.environ.get(
        "NUDENET_MODEL_PATH",
        "/opt/ComfyUI/models/nudenet/640m.onnx",
    )
)
# CUDA device index for ONNX Runtime (2060 = 1 when Quadro is 0).
NUDENET_CUDA_DEVICE = int(os.environ.get("NUDENET_CUDA_DEVICE", "1"))
NUDENET_MIN_SCORE = float(os.environ.get("NUDENET_MIN_SCORE", "0.35"))
NUDENET_PAD_FRAC = float(os.environ.get("NUDENET_PAD_FRAC", "0.15"))
NUDENET_FEATHER_PX = int(os.environ.get("NUDENET_FEATHER_PX", "24"))

FLUX2_INPAINT_WORKFLOW = Path(
    os.environ.get(
        "FLUX2_BREAST_INPAINT_WORKFLOW",
        "/opt/ComfyUI/user/default/workflows/api/flux2-klein-breast-inpaint.api.json",
    )
)
FLUX2_UNET_NAME = os.environ.get(
    "FLUX2_UNET_NAME", "flux-2-klein-9b-fp8.safetensors"
).strip()
FLUX2_CLIP_NAME = os.environ.get(
    "FLUX2_CLIP_NAME", "qwen_3_8b_fp8mixed.safetensors"
).strip()
FLUX2_VAE_NAME = os.environ.get("FLUX2_VAE_NAME", "flux2-vae.safetensors").strip()
FLUX2_NIPPLE_LORA = os.environ.get(
    "FLUX2_NIPPLE_LORA", "nipplediffusion-f2-klein-9b_v2.safetensors"
).strip()
FLUX2_NIPPLE_STRENGTH = float(os.environ.get("FLUX2_NIPPLE_STRENGTH", "0.85"))
BREAST_INPAINT_STRENGTH = float(os.environ.get("BREAST_INPAINT_STRENGTH", "0.55"))
BREAST_INPAINT_STEPS = int(os.environ.get("BREAST_INPAINT_STEPS", "4"))
BREAST_INPAINT_CFG = float(os.environ.get("BREAST_INPAINT_CFG", "1.0"))
FLUX_CLIP_DEVICE = os.environ.get("FLUX_CLIP_DEVICE", "gpu:1").strip() or "gpu:1"
FLUX_VAE_DEVICE = os.environ.get("FLUX_VAE_DEVICE", "gpu:1").strip() or "gpu:1"

BREAST_INPAINT_PROMPT = os.environ.get(
    "BREAST_INPAINT_PROMPT",
    (
        "Photorealistic close detail of natural adult female breasts: clearly defined "
        "nipples and areolae with soft pinkish-tan pigment, subtle areola texture and "
        "gentle projection, visible skin pores and microtexture. Preserve exact pose, "
        "lighting, identity, breast shape and size from the source; refine fidelity only."
    ),
).strip()

COMFY_HOST = os.environ.get("COMFYUI_INTERNAL_HOST", "127.0.0.1")
COMFY_PORT = int(os.environ.get("COMFYUI_PORT", "8188"))
COMFY_HTTP = f"http://{COMFY_HOST}:{COMFY_PORT}"
COMFY_WS = f"ws://{COMFY_HOST}:{COMFY_PORT}/ws"
GENERATE_TIMEOUT_S = float(os.environ.get("FLUX_GENERATE_TIMEOUT_S", "600"))

_MODELS_DIR = Path(os.environ.get("COMFYUI_MODELS_DIR", "/opt/ComfyUI/models"))
NUDENET_PYTHON = Path(
    os.environ.get("NUDENET_PYTHON", "/opt/nudenet-venv/bin/python")
)
NUDENET_WORKER = Path(
    os.environ.get(
        "NUDENET_WORKER",
        "/opt/api/nudenet_detect_worker.py",
    )
)


def _weights_ready() -> tuple[bool, str]:
    if not NUDENET_MODEL_PATH.is_file():
        return False, f"NudeNet missing: {NUDENET_MODEL_PATH}"
    if not NUDENET_PYTHON.is_file():
        return False, f"NudeNet venv python missing: {NUDENET_PYTHON}"
    if not NUDENET_WORKER.is_file():
        return False, f"NudeNet worker missing: {NUDENET_WORKER}"
    unet = _MODELS_DIR / "diffusion_models" / FLUX2_UNET_NAME
    if not unet.is_file():
        return False, f"Flux.2 UNET missing: {unet}"
    clip = _MODELS_DIR / "text_encoders" / FLUX2_CLIP_NAME
    if not clip.is_file():
        return False, f"Flux.2 CLIP missing: {clip}"
    vae = _MODELS_DIR / "vae" / FLUX2_VAE_NAME
    if not vae.is_file():
        return False, f"VAE missing: {vae}"
    lora = _MODELS_DIR / "loras" / FLUX2_NIPPLE_LORA
    if not lora.is_file():
        return False, f"NippleDiffusion LoRA missing: {lora}"
    if not FLUX2_INPAINT_WORKFLOW.is_file():
        return False, f"inpaint workflow missing: {FLUX2_INPAINT_WORKFLOW}"
    return True, "ok"


# llama-server's CUDA tree is prepended on the container for PUP. NudeNet's
# cu12 wheels must win, or cusolver binds the older PUP libcublas.
_PUP_LIB_DIRS = {"/opt/pup", "/opt/cuda-pup/lib64"}


def _nudenet_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    # Do not resolve(): the venv python is a symlink, and resolve() leaves the venv.
    site = NUDENET_PYTHON.parent.parent / "lib"
    lib_dirs = [
        str(path)
        for path in sorted(site.glob("python*/site-packages/nvidia/*/lib"))
        if path.is_dir()
    ]
    prev = [
        part
        for part in env.get("LD_LIBRARY_PATH", "").split(":")
        if part and part not in _PUP_LIB_DIRS and part not in lib_dirs
    ]
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + prev)
    return env


def detect_breast_boxes(png_bytes: bytes) -> list[dict[str, Any]]:
    """Return breast boxes via isolated CUDA NudeNet subprocess (no torch/cu13 mix)."""
    import json
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        tmp.write(png_bytes)
        tmp.flush()
        proc = subprocess.run(
            [
                str(NUDENET_PYTHON),
                str(NUDENET_WORKER),
                "--image",
                tmp.name,
                "--model",
                str(NUDENET_MODEL_PATH),
                "--device",
                str(NUDENET_CUDA_DEVICE),
                "--min-score",
                str(NUDENET_MIN_SCORE),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            env=_nudenet_subprocess_env(),
        )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        if len(err) > 800:
            err = err[-800:]
        raise RuntimeError(f"NudeNet worker failed rc={proc.returncode}: {err}")
    try:
        boxes = json.loads(proc.stdout.strip() or "[]")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"NudeNet worker bad JSON: {proc.stdout[:300]}") from exc
    if not isinstance(boxes, list):
        raise RuntimeError(f"NudeNet worker unexpected payload: {type(boxes)}")
    log.info("NudeNet breast boxes=%s", boxes)
    return boxes


def boxes_to_mask_png(
    width: int,
    height: int,
    boxes: list[dict[str, Any]],
    *,
    pad_frac: float = NUDENET_PAD_FRAC,
    feather_px: int = NUDENET_FEATHER_PX,
) -> bytes:
    """White=inpaint region on black; padded + feathered."""
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for b in boxes:
        x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
        pad_x = int(w * pad_frac)
        pad_y = int(h * pad_frac)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(width, x + w + pad_x)
        y1 = min(height, y + h + pad_y)
        draw.ellipse([x0, y0, x1, y1], fill=255)
    if feather_px > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_px))
    buf = io.BytesIO()
    # RGB white/black so LoadImageMask channel=red works
    Image.merge("RGB", (mask, mask, mask)).save(buf, format="PNG")
    return buf.getvalue()


async def _upload_bytes(filename: str, data: bytes, content_type: str) -> str:
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.post(
            f"{COMFY_HTTP}/upload/image",
            files={"image": (filename, data, content_type)},
            data={"overwrite": "true"},
        )
        if r.status_code >= 400:
            raise RuntimeError(f"Comfy upload failed: {r.text[:300]}")
        payload = r.json()
        return str(payload.get("name") or filename)


def _build_inpaint_graph(
    *,
    image_name: str,
    mask_name: str,
    seed: int,
) -> dict[str, Any]:
    import json

    graph = json.loads(FLUX2_INPAINT_WORKFLOW.read_text())
    graph["1"]["inputs"]["unet_name"] = FLUX2_UNET_NAME
    graph["2"]["inputs"]["clip_name"] = FLUX2_CLIP_NAME
    graph["3"]["inputs"]["vae_name"] = FLUX2_VAE_NAME
    graph["16"]["inputs"]["lora_name"] = FLUX2_NIPPLE_LORA
    graph["16"]["inputs"]["strength_model"] = FLUX2_NIPPLE_STRENGTH
    graph["100"]["inputs"]["image"] = image_name
    graph["101"]["inputs"]["image"] = mask_name
    graph["4"]["inputs"]["text"] = BREAST_INPAINT_PROMPT
    graph["8"]["inputs"]["seed"] = seed
    graph["8"]["inputs"]["steps"] = BREAST_INPAINT_STEPS
    graph["8"]["inputs"]["cfg"] = BREAST_INPAINT_CFG
    graph["8"]["inputs"]["denoise"] = BREAST_INPAINT_STRENGTH
    # Device pins
    if "30" in graph:
        graph["30"]["inputs"]["device"] = FLUX_CLIP_DEVICE
    if "31" in graph:
        graph["31"]["inputs"]["device"] = FLUX_VAE_DEVICE
    return graph


async def _run_comfy_prompt(graph: dict[str, Any]) -> bytes:
    client_id = str(uuid.uuid4())
    png: bytes | None = None
    async with websockets.connect(
        f"{COMFY_WS}?clientId={client_id}",
        max_size=64 * 1024 * 1024,
        open_timeout=30,
    ) as ws:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                f"{COMFY_HTTP}/prompt",
                json={"prompt": graph, "client_id": client_id},
            )
            if r.status_code >= 400:
                raise RuntimeError(f"Flux.2 inpaint prompt rejected: {r.text[:500]}")
            prompt_id = r.json()["prompt_id"]
            log.info("Flux.2 breast inpaint prompt_id=%s", prompt_id)

        deadline = asyncio.get_event_loop().time() + GENERATE_TIMEOUT_S
        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                raise RuntimeError("Flux.2 breast inpaint timed out")
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            if isinstance(raw, bytes):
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
            msg = __import__("json").loads(raw)
            mtype = msg.get("type")
            data = msg.get("data") or {}
            if mtype == "execution_error" and data.get("prompt_id") == prompt_id:
                raise RuntimeError(
                    str(data.get("exception_message") or data)[:500]
                )
            if mtype == "executing" and data.get("prompt_id") == prompt_id:
                if data.get("node") is None:
                    break
    if not png:
        raise RuntimeError("Flux.2 breast inpaint returned no image")
    return png


async def refine_breasts(
    png_bytes: bytes,
    *,
    free_comfy,
    on_stage=None,
) -> bytes:
    """Detect breasts and inpaint; return refined or original PNG."""
    if not BREAST_REFINE_ENABLED:
        return png_bytes

    ok, reason = _weights_ready()
    if not ok:
        log.warning("breast refine skipped: %s", reason)
        return png_bytes

    def _stage(name: str) -> None:
        if callable(on_stage):
            on_stage(name)

    try:
        await free_comfy()
        await asyncio.sleep(0.5)

        _stage("nudenet")
        boxes = await asyncio.to_thread(detect_breast_boxes, png_bytes)
        if not boxes:
            log.warning("breast refine: no NudeNet breast boxes; keeping original")
            return png_bytes

        with Image.open(io.BytesIO(png_bytes)) as im:
            im = im.convert("RGB")
            width, height = im.size

        mask_png = boxes_to_mask_png(width, height, boxes)
        tag = uuid.uuid4().hex[:10]
        image_name = await _upload_bytes(
            f"breast-src-{tag}.png", png_bytes, "image/png"
        )
        mask_name = await _upload_bytes(
            f"breast-mask-{tag}.png", mask_png, "image/png"
        )

        await free_comfy()
        await asyncio.sleep(0.5)

        import random

        _stage("flux2")
        seed = random.randint(0, 2**31 - 1)
        graph = _build_inpaint_graph(
            image_name=image_name, mask_name=mask_name, seed=seed
        )
        refined = await _run_comfy_prompt(graph)
        log.info("breast refine complete bytes=%s", len(refined))
        return refined
    except Exception as exc:  # noqa: BLE001
        log.warning("breast refine soft-fail: %s", exc)
        return png_bytes
