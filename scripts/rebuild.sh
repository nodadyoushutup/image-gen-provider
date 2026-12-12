#!/usr/bin/env bash
# Rebuild the ComfyUI app image, restart compose, and drop superseded local images.
# Keeps the official pytorch/pytorch base (pull once, reuse forever).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

IMAGE="${COMPOSE_IMAGE:-image-gen-ecosystem:local}"

echo "[rebuild] recording previous ${IMAGE} id (if any)"
mapfile -t OLD_IDS < <(docker images -q "${IMAGE}" | sort -u || true)

echo "[rebuild] docker compose build"
docker compose build

echo "[rebuild] docker compose up -d"
docker compose up -d

echo "[rebuild] removing superseded ${IMAGE} digests"
NEW_ID="$(docker images -q "${IMAGE}" | head -1 || true)"
for id in "${OLD_IDS[@]:-}"; do
  [[ -z "${id}" ]] && continue
  if [[ -n "${NEW_ID}" && "${id}" == "${NEW_ID}" ]]; then
    continue
  fi
  echo "[rebuild] rmi ${id}"
  docker rmi -f "${id}" 2>/dev/null || true
done

echo "[rebuild] pruning dangling images (old layers left after retag)"
docker image prune -f

echo "[rebuild] pruning unused build cache (keeps active cache)"
docker builder prune -f

echo "[rebuild] done"
docker images "${IMAGE}" --format 'app: {{.ID}} {{.Size}} {{.CreatedSince}}'
docker images 'pytorch/pytorch' --format 'base: {{.Repository}}:{{.Tag}} {{.Size}}' | head -5
docker compose ps
