# Thin ComfyUI layer on the official CUDA PyTorch runtime image.
# Rebuild this often; the heavy torch/CUDA stack comes from Docker Hub.

ARG PYTORCH_IMAGE=pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime
FROM ${PYTORCH_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COMFYUI_DIR=/opt/ComfyUI

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      ca-certificates \
      openssh-server \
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
RUN pip install --no-cache-dir --break-system-packages -r /opt/api-requirements.txt

# Baked into the image for RunPod/deploys; compose bind-mounts over this for local edits.
RUN mkdir -p "${COMFYUI_DIR}/user/default/workflows"
COPY workflows/ "${COMFYUI_DIR}/user/default/workflows/"
COPY api/ /opt/api/

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 22 8090 8188

ENTRYPOINT ["/entrypoint.sh"]
