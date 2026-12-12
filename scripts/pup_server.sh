#!/usr/bin/env bash
# Legacy host helper. Prefer in-container /opt/pup/llama-server (see Dockerfile):
#   generate API starts/stops it at http://127.0.0.1:8080 for sequential handoff.
# This script is only for ad-hoc host-side debugging.
# This script is only for ad-hoc host testing on :8091.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${ROOT}/models/pup"
MODEL="${MODEL_DIR}/FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf"
NAME="${PUP_CONTAINER_NAME:-klein-pup-uncensored}"
HOST_PORT="${PUP_HOST_PORT:-8091}"
IMAGE="${PUP_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"

cmd="${1:-up}"

case "${cmd}" in
  up|start)
    if [[ ! -f "${MODEL}" ]]; then
      echo "missing ${MODEL}" >&2
      echo "hf download AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf --local-dir ${MODEL_DIR}" >&2
      exit 1
    fi
    # Free Comfy weights on GPU0 if Comfy is up (ignore failures).
    curl -sf -m 5 -X POST http://127.0.0.1:8188/free \
      -H 'Content-Type: application/json' \
      -d '{"unload_models":true,"free_memory":true}' >/dev/null 2>&1 || true
    sudo docker rm -f "${NAME}" >/dev/null 2>&1 || true
    sudo docker run -d --name "${NAME}" \
      --gpus '"device=0"' \
      -p "${HOST_PORT}:8080" \
      -v "${MODEL_DIR}:/models:ro" \
      "${IMAGE}" \
      -m /models/FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf \
      --host 0.0.0.0 --port 8080 \
      -ngl 99 -c 8192 --jinja
    echo "waiting for http://127.0.0.1:${HOST_PORT}/health ..."
    for _ in $(seq 1 90); do
      if curl -sf -m 2 "http://127.0.0.1:${HOST_PORT}/health" >/dev/null; then
        echo "pup ready on :${HOST_PORT} (~9GB on GPU0). Stop before Comfy generate:"
        echo "  $0 down"
        exit 0
      fi
      sleep 2
    done
    echo "pup failed to become ready" >&2
    sudo docker logs "${NAME}" >&2 || true
    exit 1
    ;;
  down|stop)
    sudo docker rm -f "${NAME}" >/dev/null 2>&1 || true
    echo "pup stopped"
    ;;
  status)
    sudo docker ps -a --filter "name=${NAME}" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
    curl -sf -m 2 "http://127.0.0.1:${HOST_PORT}/health" && echo || echo "health: down"
    ;;
  *)
    echo "usage: $0 {up|down|status}" >&2
    exit 2
    ;;
esac
