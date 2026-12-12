#!/usr/bin/env bash
set -euo pipefail

COMFYUI_DIR="${COMFYUI_DIR:-/opt/ComfyUI}"
LISTEN="${COMFYUI_LISTEN:-0.0.0.0}"
PORT="${COMFYUI_PORT:-8188}"
# Native ComfyUI models root via --models-directory (default: <install>/models).
MODELS_DIR="${COMFYUI_MODELS_DIR:-${COMFYUI_DIR}/models}"
export COMFYUI_MODELS_DIR="${MODELS_DIR}"
HF_REPO="${FLUX_HF_REPO:-black-forest-labs/flux-3-image-klein-comfy}"
# Distilled int8 is the everyday Klein file; Base is better for NSFW/LoRA work.
# Default to Base int8 (fits ~8GB-class cards / this host's 6GB with offload).
MAIN_REL="${FLUX_MAIN_MODEL:-diffusion_models/flux3-image-klein-base-int8-convrot.safetensors}"
MAIN_PATH="${MODELS_DIR}/${MAIN_REL}"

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

ensure_main_model() {
  if [[ -f "${MAIN_PATH}" ]]; then
    echo "[entrypoint] Main model present: ${MAIN_PATH}"
    return 0
  fi

  echo "[entrypoint] Main model missing: ${MAIN_PATH}"

  if [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    echo "[entrypoint] ERROR: set HUGGING_FACE_HUB_TOKEN to download gated weights." >&2
    exit 1
  fi

  # Pull main DiT plus the companions ComfyUI needs to actually load Klein.
  # Skip any file that already exists.
  python - <<'PY'
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

repo = os.environ.get("FLUX_HF_REPO", "black-forest-labs/flux-3-image-klein-comfy")
models_dir = Path(os.environ.get("COMFYUI_MODELS_DIR", "/opt/ComfyUI/models"))
main_rel = os.environ.get(
    "FLUX_MAIN_MODEL",
    "diffusion_models/flux3-image-klein-base-int8-convrot.safetensors",
)

# Companion files for a runnable ComfyUI Klein stack (official download example).
files = [
    main_rel,
    "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
    "vae/flux2-vae.safetensors",
    "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors",
]
# De-dupe while preserving order
seen = set()
ordered = []
for f in files:
    if f not in seen:
        seen.add(f)
        ordered.append(f)

models_dir.mkdir(parents=True, exist_ok=True)

for rel in ordered:
    dest = models_dir / rel
    if dest.is_file():
        print(f"[entrypoint] skip (exists): {dest}", flush=True)
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[entrypoint] downloading {repo}/{rel} -> {dest}", flush=True)
    try:
        path = hf_hub_download(
            repo_id=repo,
            filename=rel,
            local_dir=str(models_dir),
            token=os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        )
        print(f"[entrypoint] saved: {path}", flush=True)
    except Exception as e:
        print(f"[entrypoint] ERROR downloading {rel}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

main = models_dir / main_rel
if not main.is_file():
    print(f"[entrypoint] ERROR: main model still missing after download: {main}", file=sys.stderr)
    sys.exit(1)
print(f"[entrypoint] Main model ready: {main}", flush=True)
PY
}

API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8090}"

start_sshd
ensure_main_model

cd "${COMFYUI_DIR}"

python main.py \
  --listen "${LISTEN}" \
  --port "${PORT}" \
  --models-directory "${MODELS_DIR}" \
  --disable-auto-launch &
COMFY_PID=$!

cleanup() {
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
