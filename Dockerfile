# Thin ComfyUI layer on the official CUDA PyTorch runtime image.
# Rebuild this often; the heavy torch/CUDA stack comes from Docker Hub.
# AtomicChat PUP (llama-server) is baked into this same image — one container.

ARG PYTORCH_IMAGE=pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime
ARG PUP_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda
FROM ${PUP_IMAGE} AS pup-bin

FROM ${PYTORCH_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COMFYUI_DIR=/opt/ComfyUI

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      curl \
      ca-certificates \
      openssh-server \
      python3-venv \
    && mkdir -p /var/run/sshd \
    && ssh-keygen -A \
    && sed -i \
         -e 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' \
         -e 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' \
         -e 's/^#\?PubkeyAuthentication.*/PubkeyAuthentication yes/' \
         /etc/ssh/sshd_config \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFYUI_DIR}"

WORKDIR ${COMFYUI_DIR}

# Base image marks system Python as externally-managed (PEP 668).
# Keep torch from the image; add ComfyUI deps into that same env.
# huggingface_hub is used by entrypoint for gated model download.
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt \
 && pip install --no-cache-dir --break-system-packages "huggingface_hub[cli]>=0.26.0"

COPY api/requirements.txt /opt/api-requirements.txt
COPY api/requirements-nudenet.txt /opt/api-requirements-nudenet.txt
RUN pip install --no-cache-dir --break-system-packages -r /opt/api-requirements.txt
# NudeNet stays in an isolated venv: ORT+cu12 must not share the Comfy/torch (cu13) env.
RUN python3 -m venv /opt/nudenet-venv \
 && /opt/nudenet-venv/bin/pip install --no-cache-dir -U pip \
 && /opt/nudenet-venv/bin/pip install --no-cache-dir "onnxruntime-gpu==1.22.0" \
 && /opt/nudenet-venv/bin/pip install --no-cache-dir -r /opt/api-requirements-nudenet.txt \
 && /opt/nudenet-venv/bin/pip uninstall -y onnxruntime || true \
 && /opt/nudenet-venv/bin/pip install --no-cache-dir --force-reinstall "onnxruntime-gpu==1.22.0"

# Baked into the image for RunPod/deploys; compose bind-mounts over this for local edits.
RUN mkdir -p "${COMFYUI_DIR}/user/default/workflows" \
             "${COMFYUI_DIR}/custom_nodes"
COPY workflows/ "${COMFYUI_DIR}/user/default/workflows/"
COPY comfy_custom_nodes/external_pup/ "${COMFYUI_DIR}/custom_nodes/external_pup/"
COPY api/ /opt/api/

# NudeNet 640m — prefer local nn-onnx bake; fall back to official release for CI.
# nn-onnx/*.onnx is gitignored; clean CI builds always hit the download path.
# Fail the build if the result is undersized or HTML (GitHub auth/error pages).
RUN mkdir -p /opt/nn-onnx
COPY nn-onnx/ /opt/nn-onnx/
RUN python - <<'PY'
from pathlib import Path
import subprocess

dest = Path("/opt/nn-onnx/640m.onnx")
MIN = 1_000_000
# Upstream notAI-tech release now redirects anonymous clients to login HTML.
# Hosted copy on this repo's public release (see tag nudenet-640m).
URL = (
    "https://github.com/nodadyoushutup/image-gen-provider/"
    "releases/download/nudenet-640m/640m.onnx"
)


def _onnx_ok(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= MIN:
        return False
    head = path.read_bytes()[:64].lstrip()
    return not head.startswith(b"<")


if _onnx_ok(dest):
    print(f"[build] NudeNet already baked: {dest} ({dest.stat().st_size} bytes)")
else:
    if dest.exists():
        print(
            f"[build] discarding invalid NudeNet stub "
            f"({dest.stat().st_size} bytes); downloading {URL}"
        )
        dest.unlink()
    else:
        print(f"[build] downloading NudeNet 640m from {URL}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # curl follows GitHub release → Azure blob redirects; urllib often saves HTML.
    subprocess.check_call(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "-o",
            str(dest),
            URL,
        ]
    )
    if not _onnx_ok(dest):
        size = dest.stat().st_size if dest.exists() else 0
        raise SystemExit(
            f"[build] ERROR: NudeNet bake failed — got {size} bytes at {dest} "
            f"(need >{MIN} binary ONNX, not HTML). Check network / release URL."
        )
    print(f"[build] saved {dest} ({dest.stat().st_size} bytes)")
PY

# In-container AtomicChat PUP (llama.cpp server + shared libs). Sequential
# handoff starts/stops this binary — no sibling compose service.
COPY --from=pup-bin /app/ /opt/pup/
# CUDA 12 runtime libs required by libggml-cuda (pytorch image is cu13).
COPY --from=pup-bin /usr/local/cuda/lib64 /opt/cuda-pup/lib64
COPY --from=pup-bin /lib/x86_64-linux-gnu/libnccl.so.2 /opt/cuda-pup/lib64/

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 22 8090 8188

ENTRYPOINT ["/entrypoint.sh"]
