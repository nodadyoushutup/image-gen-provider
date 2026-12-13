#!/usr/bin/env bash
set -euo pipefail

COMFYUI_DIR="${COMFYUI_DIR:-/opt/ComfyUI}"
LISTEN="${COMFYUI_LISTEN:-0.0.0.0}"
PORT="${COMFYUI_PORT:-8188}"
# Native ComfyUI models root via --models-directory (default: <install>/models).
MODELS_DIR="${COMFYUI_MODELS_DIR:-${COMFYUI_DIR}/models}"
export COMFYUI_MODELS_DIR="${MODELS_DIR}"
# ComfyUI requires the models root to exist before --models-directory (empty OK).
mkdir -p "${MODELS_DIR}"
HF_REPO="${FLUX_HF_REPO:-black-forest-labs/flux-3-image-klein-comfy}"

# DiT precision/variant defaults; CLIP and PUP have their own precision knobs.
# Explicit FLUX_*_NAME / FLUX_*_MODEL overrides win over the maps below.
FLUX_PRECISION="$(echo "${FLUX_PRECISION:-int8}" | tr '[:upper:]' '[:lower:]')"
FLUX_VARIANT="$(echo "${FLUX_VARIANT:-base}" | tr '[:upper:]' '[:lower:]')"
FLUX_CLIP_PRECISION="$(echo "${FLUX_CLIP_PRECISION:-${FLUX_PRECISION}}" | tr '[:upper:]' '[:lower:]')"
FLUX_PUP_PRECISION="$(echo "${FLUX_PUP_PRECISION:-${FLUX_PRECISION}}" | tr '[:upper:]' '[:lower:]')"
FLUX_PUP_ENABLED="$(echo "${FLUX_PUP_ENABLED:-true}" | tr '[:upper:]' '[:lower:]')"

case "${FLUX_PRECISION}" in
  int8|bf16|nvfp4) ;;
  *)
    echo "[entrypoint] ERROR: FLUX_PRECISION must be int8, bf16, or nvfp4 (got: ${FLUX_PRECISION})" >&2
    exit 1
    ;;
esac
case "${FLUX_CLIP_PRECISION}" in
  int8|bf16|nvfp4) ;;
  *)
    echo "[entrypoint] ERROR: FLUX_CLIP_PRECISION must be int8, bf16, or nvfp4 (got: ${FLUX_CLIP_PRECISION})" >&2
    exit 1
    ;;
esac
case "${FLUX_PUP_PRECISION}" in
  int8|bf16|w4a8|nvfp4) ;;
  *)
    echo "[entrypoint] ERROR: FLUX_PUP_PRECISION must be int8, bf16, w4a8, or nvfp4 (got: ${FLUX_PUP_PRECISION})" >&2
    exit 1
    ;;
esac
case "${FLUX_VARIANT}" in
  base|distilled) ;;
  *)
    echo "[entrypoint] ERROR: FLUX_VARIANT must be base or distilled (got: ${FLUX_VARIANT})" >&2
    exit 1
    ;;
esac
case "${FLUX_PUP_ENABLED}" in
  true|false|1|0|yes|no|on|off) ;;
  *)
    echo "[entrypoint] ERROR: FLUX_PUP_ENABLED must be true/false (got: ${FLUX_PUP_ENABLED})" >&2
    exit 1
    ;;
esac
case "${FLUX_PUP_ENABLED}" in
  true|1|yes|on) FLUX_PUP_ENABLED=true ;;
  *) FLUX_PUP_ENABLED=false ;;
esac

resolve_klein_paths() {
  local dit_stem default_unet default_clip default_pup clip_prec pup_prec
  if [[ "${FLUX_VARIANT}" == "base" ]]; then
    dit_stem="flux3-image-klein-base"
  else
    dit_stem="flux3-image-klein"
  fi

  case "${FLUX_PRECISION}" in
    int8) default_unet="${dit_stem}-int8-convrot.safetensors" ;;
    bf16) default_unet="${dit_stem}-bf16.safetensors" ;;
    nvfp4) default_unet="${dit_stem}-nvfp4.safetensors" ;;
  esac

  # TE has no nvfp4 build in the Comfy pack — fall back to int8.
  clip_prec="${FLUX_CLIP_PRECISION}"
  [[ "${clip_prec}" == "nvfp4" ]] && clip_prec=int8
  case "${clip_prec}" in
    int8) default_clip="qwen3vl_4b_int8_convrot.safetensors" ;;
    bf16) default_clip="qwen3vl_4b_bf16.safetensors" ;;
  esac

  pup_prec="${FLUX_PUP_PRECISION}"
  [[ "${pup_prec}" == "nvfp4" ]] && pup_prec=int8
  case "${pup_prec}" in
    int8) default_pup="qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors" ;;
    bf16) default_pup="qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors" ;;
    w4a8) default_pup="qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors" ;;
  esac

  # Basename overrides (empty = use precision map).
  FLUX_UNET_NAME="${FLUX_UNET_NAME:-${default_unet}}"
  FLUX_CLIP_NAME="${FLUX_CLIP_NAME:-${default_clip}}"
  FLUX_PUP_NAME="${FLUX_PUP_NAME:-${default_pup}}"

  # Relative path overrides; if set, basename becomes the authoritative name.
  FLUX_MAIN_MODEL="${FLUX_MAIN_MODEL:-diffusion_models/${FLUX_UNET_NAME}}"
  FLUX_CLIP_MODEL="${FLUX_CLIP_MODEL:-text_encoders/${FLUX_CLIP_NAME}}"
  FLUX_PUP_MODEL="${FLUX_PUP_MODEL:-text_encoders/${FLUX_PUP_NAME}}"
  FLUX_VAE_MODEL="${FLUX_VAE_MODEL:-vae/flux2-vae.safetensors}"
  FLUX_UNET_NAME="$(basename "${FLUX_MAIN_MODEL}")"
  FLUX_CLIP_NAME="$(basename "${FLUX_CLIP_MODEL}")"
  FLUX_PUP_NAME="$(basename "${FLUX_PUP_MODEL}")"

  export FLUX_UNET_NAME FLUX_CLIP_NAME FLUX_PUP_NAME FLUX_PUP_ENABLED
  export FLUX_MAIN_MODEL FLUX_CLIP_MODEL FLUX_PUP_MODEL FLUX_VAE_MODEL
  export FLUX_PRECISION FLUX_VARIANT FLUX_CLIP_PRECISION FLUX_PUP_PRECISION
}

resolve_klein_paths
MAIN_REL="${FLUX_MAIN_MODEL}"
MAIN_PATH="${MODELS_DIR}/${MAIN_REL}"

echo "[entrypoint] FLUX_PRECISION=${FLUX_PRECISION} FLUX_VARIANT=${FLUX_VARIANT}"
echo "[entrypoint] FLUX_CLIP_PRECISION=${FLUX_CLIP_PRECISION} FLUX_PUP_PRECISION=${FLUX_PUP_PRECISION} FLUX_PUP_ENABLED=${FLUX_PUP_ENABLED}"
echo "[entrypoint] main=${MAIN_REL}"
echo "[entrypoint] clip=${FLUX_CLIP_MODEL} pup=${FLUX_PUP_MODEL}"

start_sshd() {
  # RunPod (and similar) already install operator pubkeys into the container.
  # If PUBLIC_KEY / SSH_PUBLIC_KEY is set, append it; otherwise just listen.
  local pubkey="${PUBLIC_KEY:-${SSH_PUBLIC_KEY:-}}"
  if [[ -n "${pubkey}" ]]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    if ! grep -qxF "${pubkey}" /root/.ssh/authorized_keys 2>/dev/null; then
      printf '%s\n' "${pubkey}" >> /root/.ssh/authorized_keys
    fi
    chmod 600 /root/.ssh/authorized_keys
  fi

  mkdir -p /var/run/sshd
  # Host keys are generated at image build; regenerate if a volume wiped them.
  if [[ ! -f /etc/ssh/ssh_host_ed25519_key ]]; then
    ssh-keygen -A
  fi

  /usr/sbin/sshd
  echo "[entrypoint] sshd listening on :22"
}

# Weights are operator-managed via the Asset Manager UI (/assets). Boot never
# auto-downloads from Hugging Face — only warns if the active pipeline files
# are missing so Comfy/API can still start for wiring checks.
warn_missing_pipeline_weights() {
  python - <<'PY'
import os
from pathlib import Path

models_dir = Path(os.environ.get("COMFYUI_MODELS_DIR", "/opt/ComfyUI/models"))
files = [
    os.environ.get("FLUX_MAIN_MODEL", ""),
    os.environ.get("FLUX_CLIP_MODEL", ""),
    os.environ.get("FLUX_VAE_MODEL", ""),
]
if os.environ.get("FLUX_PUP_ENABLED", "true").strip().lower() in {
    "1", "true", "yes", "on",
}:
    files.append(os.environ.get("FLUX_PUP_MODEL", ""))

missing = []
for rel in files:
    rel = (rel or "").strip()
    if not rel:
        continue
    dest = models_dir / rel
    if not dest.is_file():
        missing.append(rel)

if missing:
    print(
        "[entrypoint] WARNING: pipeline weights missing (download via Asset Manager /assets):",
        flush=True,
    )
    for rel in missing:
        print(f"[entrypoint]   - {rel}", flush=True)
else:
    print(f"[entrypoint] Main model present: {models_dir / os.environ['FLUX_MAIN_MODEL']}", flush=True)
PY
}

# NudeNet is baked into the image at /opt/nn-onnx/640m.onnx (repo nn-onnx/).
# If the bake is a stub/HTML (CI download failure), re-fetch once at boot.
ensure_baked_nudenet() {
  python - <<'PY'
import os
import shutil
from pathlib import Path

MIN = 1_000_000
URL = (
    "https://github.com/nodadyoushutup/image-gen-provider/"
    "releases/download/nudenet-640m/640m.onnx"
)
src = Path(os.environ.get("NUDENET_BAKED_PATH", "/opt/nn-onnx/640m.onnx"))
dest = Path(
    os.environ.get(
        "NUDENET_MODEL_PATH",
        "/opt/ComfyUI/models/nudenet/640m.onnx",
    )
)


def _onnx_ok(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= MIN:
        return False
    head = path.read_bytes()[:64].lstrip()
    return not head.startswith(b"<")


if _onnx_ok(dest):
    print(f"[entrypoint] NudeNet present: {dest}", flush=True)
else:
    if not _onnx_ok(src):
        print(
            f"[entrypoint] baked NudeNet invalid at {src} "
            f"({src.stat().st_size if src.exists() else 0} bytes); "
            f"downloading {URL}",
            flush=True,
        )
        src.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            src.unlink()
        try:
            import subprocess

            subprocess.check_call(
                ["curl", "-fsSL", "--retry", "3", "-o", str(src), URL]
            )
        except Exception as exc:
            print(f"[entrypoint] WARNING: NudeNet download failed: {exc}", flush=True)
    if _onnx_ok(src):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        try:
            os.link(src, dest)
        except OSError:
            shutil.copy2(src, dest)
        print(f"[entrypoint] NudeNet linked from baked image: {dest}", flush=True)
    else:
        print(
            f"[entrypoint] WARNING: baked NudeNet missing/invalid at {src} "
            f"(rebuild image with a real nn-onnx/640m.onnx)",
            flush=True,
        )
PY
}

API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8090}"

# Rewrite UI + API workflow weight filenames to match FLUX_PRECISION / FLUX_VARIANT.
# ComfyUI loads names from JSON; it does not read our env vars.
apply_workflow_precision() {
  python - <<'PY'
import os
from pathlib import Path

unet = os.environ["FLUX_UNET_NAME"]
clip = os.environ["FLUX_CLIP_NAME"]
pup = os.environ["FLUX_PUP_NAME"]

unet_aliases = [
    "flux3-image-klein-base-int8-convrot.safetensors",
    "flux3-image-klein-base-bf16.safetensors",
    "flux3-image-klein-base-nvfp4.safetensors",
    "flux3-image-klein-int8-convrot.safetensors",
    "flux3-image-klein-bf16.safetensors",
    "flux3-image-klein-nvfp4.safetensors",
]
clip_aliases = [
    "qwen3vl_4b_int8_convrot.safetensors",
    "qwen3vl_4b_bf16.safetensors",
]
pup_aliases = [
    "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
    "qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors",
    "qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors",
]

replacements: list[tuple[str, str]] = []
for a in unet_aliases:
    if a != unet:
        replacements.append((a, unet))
for a in clip_aliases:
    if a != clip:
        replacements.append((a, clip))
for a in pup_aliases:
    if a != pup:
        replacements.append((a, pup))

root = Path(os.environ.get("COMFYUI_DIR", "/opt/ComfyUI")) / "user" / "default" / "workflows"
paths = [
    root / "flux3-klein-base-t2i.json",
    root / "api" / "flux3-klein-base-t2i.api.json",
    root / "api" / "flux3-klein-base-ref.api.json",
]
for path in paths:
    if not path.is_file():
        print(f"[entrypoint] skip missing workflow: {path}", flush=True)
        continue
    text = path.read_text()
    new = text
    for old, dest in replacements:
        new = new.replace(old, dest)
    if new != text:
        path.write_text(new)
        print(f"[entrypoint] precision-patched workflow: {path}", flush=True)
    else:
        print(f"[entrypoint] workflow already matched precision: {path}", flush=True)
PY
}

start_sshd
ensure_baked_nudenet
warn_missing_pipeline_weights
apply_workflow_precision

# In-container AtomicChat PUP binary + CUDA12 libs (baked at image build).
# Generate API starts/stops llama-server for sequential GPU handoff.
PUP_LD="/opt/pup:/opt/cuda-pup/lib64"
export LD_LIBRARY_PATH="${PUP_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -x /opt/pup/llama-server ]]; then
  echo "[entrypoint] PUP binary ready: /opt/pup/llama-server (API starts/stops on demand)"
else
  echo "[entrypoint] WARNING: /opt/pup/llama-server missing — external PUP will fail until rebuild" >&2
fi

cd "${COMFYUI_DIR}"

python main.py \
  --listen "${LISTEN}" \
  --port "${PORT}" \
  --models-directory "${MODELS_DIR}" \
  --disable-auto-launch &
COMFY_PID=$!

cleanup() {
  # Best-effort: stop an in-flight PUP process with Comfy/API.
  pkill -f '/opt/pup/llama-server' 2>/dev/null || true
  kill "${COMFY_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait until ComfyUI answers before binding the generate API.
for _ in $(seq 1 120); do
  if python - <<PY
import urllib.request
urllib.request.urlopen(f"http://127.0.0.1:${PORT}/system_stats", timeout=1)
PY
  then
    break
  fi
  if ! kill -0 "${COMFY_PID}" 2>/dev/null; then
    echo "[entrypoint] ERROR: ComfyUI exited before becoming ready" >&2
    exit 1
  fi
  sleep 1
done

export COMFYUI_INTERNAL_HOST=127.0.0.1
export COMFYUI_PORT="${PORT}"
export FLUX_API_WORKFLOW="${FLUX_API_WORKFLOW:-${COMFYUI_DIR}/user/default/workflows/api/flux3-klein-base-t2i.api.json}"
export PYTHONPATH="/opt${PYTHONPATH:+:$PYTHONPATH}"

python -m uvicorn api.app:app \
  --host "${API_HOST}" \
  --port "${API_PORT}" &
API_PID=$!

wait -n "${COMFY_PID}" "${API_PID}"
status=$?
kill "${COMFY_PID}" "${API_PID}" 2>/dev/null || true
exit "${status}"
