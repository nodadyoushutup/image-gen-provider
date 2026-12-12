#!/usr/bin/env bash
# Studio-style client: POST a prompt to the generate API, save PNG under data/.
# ComfyUI / the API stay as on RunPod — this script is the external caller.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_URL="${API_URL:-http://127.0.0.1:${API_HOST_PORT:-8090}}"
OUT_DIR="${ROOT}/data"

usage() {
  echo "usage: $0 \"prompt text\"" >&2
  exit 1
}

[[ $# -eq 1 ]] || usage
PROMPT="$1"
[[ -n "${PROMPT}" ]] || usage

mkdir -p "${OUT_DIR}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT_DIR}/${STAMP}.png"

echo "[prompt] POST ${API_URL}/v1/images/generations"
HTTP_CODE="$(
  curl -sS -o "${OUT}" -w "%{http_code}" \
    -X POST "${API_URL}/v1/images/generations" \
    -H "Content-Type: application/json" \
    -d "$(jq -n --arg p "${PROMPT}" '{prompt: $p}')"
)"

if [[ "${HTTP_CODE}" != "200" ]]; then
  echo "[prompt] failed HTTP ${HTTP_CODE}" >&2
  if [[ -f "${OUT}" ]]; then
    echo "[prompt] body:" >&2
    cat "${OUT}" >&2 || true
    rm -f "${OUT}"
  fi
  exit 1
fi

# Reject non-PNG error bodies that still returned 200 (shouldn't happen).
if ! file "${OUT}" | grep -qi 'PNG image'; then
  echo "[prompt] response was not a PNG:" >&2
  head -c 512 "${OUT}" >&2 || true
  echo >&2
  rm -f "${OUT}"
  exit 1
fi

echo "[prompt] saved ${OUT}"
