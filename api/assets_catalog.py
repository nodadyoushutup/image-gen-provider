"""Catalog of downloadable (and baked) model assets under COMFYUI_MODELS_DIR."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def models_dir() -> Path:
    return Path(os.environ.get("COMFYUI_MODELS_DIR", "/opt/ComfyUI/models"))


def flux_hf_repo() -> str:
    return os.environ.get(
        "FLUX_HF_REPO", "black-forest-labs/flux-3-image-klein-comfy"
    ).strip()


def baked_nudenet_src() -> Path:
    return Path(
        os.environ.get("NUDENET_BAKED_PATH", "/opt/nn-onnx/640m.onnx")
    )


def _onnx_payload_ok(path: Path, *, min_bytes: int = 1_000_000) -> bool:
    """True when path looks like a real ONNX blob (not a tiny stub / HTML error page)."""
    if not path.is_file() or path.stat().st_size <= min_bytes:
        return False
    try:
        head = path.read_bytes()[:64].lstrip()
    except OSError:
        return False
    return not head.startswith(b"<")


def ensure_baked_nudenet(root: Path | None = None) -> bool:
    """Copy/hardlink baked NudeNet into models/nudenet if needed. Returns present."""
    dest = (root or models_dir()) / "nudenet" / "640m.onnx"
    if _onnx_payload_ok(dest):
        return True
    src = baked_nudenet_src()
    if not _onnx_payload_ok(src):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)
    return _onnx_payload_ok(dest)


def file_status(path: Path) -> tuple[str, int | None]:
    if path.is_file():
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        if size is not None and size > 0:
            return "present", size
    return "missing", None


# Top-nav pages in Asset Manager (one asset family per page).
PAGES: tuple[dict[str, str], ...] = (
    {
        "id": "dit",
        "label": "DiT",
        "title": "DiT",
        "help": "Diffusion transformers and LoRAs that attach to them.",
    },
    {
        "id": "te",
        "label": "TE",
        "title": "Text encoders",
        "help": "CLIP / text-encoder weights used by Flux.3 and Flux.2.",
    },
    {
        "id": "vae",
        "label": "VAE",
        "title": "VAE",
        "help": "Shared autoencoder weights for Flux.2 / Flux.3.",
    },
    {
        "id": "onnx",
        "label": "Onnx",
        "title": "ONNX",
        "help": "ONNX detectors baked into the image or dropped under models/.",
    },
    {
        "id": "pup",
        "label": "PUP",
        "title": "PUP",
        "help": "Prompt upsamplers — external AtomicChat GGUF and built-in Comfy safetensors.",
    },
)
PAGE_IDS: tuple[str, ...] = tuple(p["id"] for p in PAGES)


@dataclass(frozen=True)
class AssetSpec:
    id: str
    label: str
    page: str
    group: str
    rel_path: str
    repo_id: str | None
    remote_filename: str | None
    precision: str | None = None
    baked: bool = False
    note: str = ""

    def dest(self, root: Path | None = None) -> Path:
        return (root or models_dir()) / self.rel_path


# Pipeline pieces the generate API / Comfy graphs may need.
# FLUX_PRECISION selects which DiT/CLIP the *runtime* uses; the manager can
# download both int8 and bf16 so operators can switch without re-fetching.
ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        id="flux3-dit-base-int8",
        label="Flux.3 Klein base DiT (int8)",
        page="dit",
        group="Flux.3 Klein",
        rel_path="diffusion_models/flux3-image-klein-base-int8-convrot.safetensors",
        repo_id=None,  # resolved via flux_hf_repo()
        remote_filename="diffusion_models/flux3-image-klein-base-int8-convrot.safetensors",
        precision="int8",
        note="Active when FLUX_PRECISION=int8 and FLUX_VARIANT=base",
    ),
    AssetSpec(
        id="flux3-dit-base-bf16",
        label="Flux.3 Klein base DiT (bf16)",
        page="dit",
        group="Flux.3 Klein",
        rel_path="diffusion_models/flux3-image-klein-base-bf16.safetensors",
        repo_id=None,
        remote_filename="diffusion_models/flux3-image-klein-base-bf16.safetensors",
        precision="bf16",
        note="Active when FLUX_PRECISION=bf16 and FLUX_VARIANT=base",
    ),
    AssetSpec(
        id="flux2-dit-fp8",
        label="Flux.2 Klein 9B DiT (fp8)",
        page="dit",
        group="Flux.2 Klein",
        rel_path="diffusion_models/flux-2-klein-9b-fp8.safetensors",
        repo_id="black-forest-labs/FLUX.2-klein-9b-fp8",
        remote_filename="flux-2-klein-9b-fp8.safetensors",
    ),
    AssetSpec(
        id="party-time-lora",
        label="Party Time v2.1 LoRA (Flux.3)",
        page="dit",
        group="LoRAs",
        rel_path="loras/party_time_v2.1_flux3.safetensors",
        repo_id="cyg07/party_time_v2.1_flux3",
        remote_filename="party_time_v2.1_flux3.safetensors",
    ),
    AssetSpec(
        id="flux2-nipple-lora",
        label="NippleDiffusion v2 LoRA (Flux.2 Klein 9B)",
        page="dit",
        group="LoRAs",
        rel_path="loras/nipplediffusion-f2-klein-9b_v2.safetensors",
        repo_id="Sentinel7/flux2",
        remote_filename="2331032/2646182/nipplediffusion-f2-klein-9b_v2.safetensors",
    ),
    AssetSpec(
        id="flux3-clip-int8",
        label="Qwen3-VL 4B text encoder (int8)",
        page="te",
        group="Flux.3 Klein",
        rel_path="text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        repo_id=None,
        remote_filename="text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        precision="int8",
    ),
    AssetSpec(
        id="flux3-clip-bf16",
        label="Qwen3-VL 4B text encoder (bf16)",
        page="te",
        group="Flux.3 Klein",
        rel_path="text_encoders/qwen3vl_4b_bf16.safetensors",
        repo_id=None,
        remote_filename="text_encoders/qwen3vl_4b_bf16.safetensors",
        precision="bf16",
    ),
    AssetSpec(
        id="flux2-clip-fp8",
        label="Flux.2 Qwen3 8B text encoder (fp8mixed)",
        page="te",
        group="Flux.2 Klein",
        rel_path="text_encoders/qwen_3_8b_fp8mixed.safetensors",
        repo_id="Comfy-Org/Flux-2-Klein-9B",
        remote_filename="split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
    ),
    AssetSpec(
        id="flux3-vae",
        label="Flux.2 / Flux.3 shared VAE",
        page="vae",
        group="Shared",
        rel_path="vae/flux2-vae.safetensors",
        repo_id=None,
        remote_filename="vae/flux2-vae.safetensors",
    ),
    AssetSpec(
        id="nudenet-640m",
        label="NudeNet 640m (ONNX)",
        page="onnx",
        group="Detectors",
        rel_path="nudenet/640m.onnx",
        repo_id=None,
        remote_filename=None,
        baked=True,
        note="Baked into the image from nn-onnx / NudeNet v3.4-weights — not downloaded at runtime.",
    ),
    AssetSpec(
        id="external-pup-gguf",
        label="AtomicChat PUP GGUF (Q8_0)",
        page="pup",
        group="External",
        rel_path="pup/FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf",
        repo_id="AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF",
        remote_filename="FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf",
        note="Default external prompt upsampler (EXTERNAL_PUP_ENABLED).",
    ),
    AssetSpec(
        id="flux3-pup-int8",
        label="Built-in Comfy PUP safetensors (int8)",
        page="pup",
        group="Built-in Comfy",
        rel_path="text_encoders/qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors",
        repo_id=None,
        remote_filename=(
            "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors"
        ),
        precision="int8",
        note="Only needed when FLUX_PUP_ENABLED=true (built-in). External AtomicChat is default.",
    ),
    AssetSpec(
        id="flux3-pup-bf16",
        label="Built-in Comfy PUP safetensors (bf16)",
        page="pup",
        group="Built-in Comfy",
        rel_path="text_encoders/qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors",
        repo_id=None,
        remote_filename=(
            "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors"
        ),
        precision="bf16",
        note="Only needed when FLUX_PUP_ENABLED=true (built-in).",
    ),
)


def asset_by_id(asset_id: str) -> AssetSpec | None:
    for asset in ASSETS:
        if asset.id == asset_id:
            return asset
    return None


def page_meta(page_id: str) -> dict[str, str] | None:
    for page in PAGES:
        if page["id"] == page_id:
            return dict(page)
    return None


def assets_for_page(page_id: str) -> tuple[AssetSpec, ...]:
    return tuple(a for a in ASSETS if a.page == page_id)


def resolve_repo(asset: AssetSpec) -> str | None:
    if asset.baked:
        return None
    if asset.repo_id:
        return asset.repo_id
    return flux_hf_repo()


def asset_status_dict(
    asset: AssetSpec,
    *,
    job: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if asset.baked:
        ensure_baked_nudenet()
    dest = asset.dest()
    present, size = file_status(dest)
    status = present
    error = None
    progress = None
    bytes_done = None
    bytes_total = None
    if job:
        js = str(job.get("status") or "")
        if js == "downloading":
            status = "downloading"
            progress = job.get("progress")
            bytes_done = job.get("bytes_done")
            bytes_total = job.get("bytes_total")
        elif js == "error" and present == "missing":
            status = "error"
            error = job.get("error")
            progress = job.get("progress")
            bytes_done = job.get("bytes_done")
            bytes_total = job.get("bytes_total")
        elif js == "queued" and present == "missing":
            status = "queued"
            progress = 0
    active = asset.id in active_pipeline_ids()
    return {
        "id": asset.id,
        "label": asset.label,
        "page": asset.page,
        "group": asset.group,
        "rel_path": asset.rel_path,
        "precision": asset.precision,
        "baked": asset.baked,
        "note": asset.note,
        "status": status,
        "bytes": size,
        "bytes_done": bytes_done,
        "bytes_total": bytes_total,
        "active_for_pipeline": active,
        "error": error,
        "progress": progress,
        "repo_id": resolve_repo(asset),
        "downloadable": not asset.baked and bool(resolve_repo(asset)),
    }


def active_pipeline_ids() -> set[str]:
    """Which catalog ids the current FLUX_* env would load for generate."""
    precision = os.environ.get("FLUX_PRECISION", "int8").strip().lower() or "int8"
    clip_prec = (
        os.environ.get("FLUX_CLIP_PRECISION", precision).strip().lower() or precision
    )
    if clip_prec == "nvfp4":
        clip_prec = "int8"
    pup_prec = (
        os.environ.get("FLUX_PUP_PRECISION", precision).strip().lower() or precision
    )
    if pup_prec == "nvfp4":
        pup_prec = "int8"

    active = {"flux3-vae", "nudenet-640m"}
    if precision == "bf16":
        active.add("flux3-dit-base-bf16")
    else:
        # int8 default; nvfp4 DiT file is not in the download catalog yet.
        active.add("flux3-dit-base-int8")

    if clip_prec == "bf16":
        active.add("flux3-clip-bf16")
    else:
        active.add("flux3-clip-int8")

    external = os.environ.get("EXTERNAL_PUP_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    builtin = os.environ.get("FLUX_PUP_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if external:
        active.add("external-pup-gguf")
    if builtin:
        if pup_prec == "bf16":
            active.add("flux3-pup-bf16")
        else:
            active.add("flux3-pup-int8")

    if os.environ.get("BREAST_REFINE_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        active.update(
            {
                "party-time-lora",
                "flux2-dit-fp8",
                "flux2-clip-fp8",
                "flux2-nipple-lora",
            }
        )
    return active
