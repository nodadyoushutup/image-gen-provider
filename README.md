# image-gen-ecosystem

Docker image around **ComfyUI** + a thin REST generate API for **FLUX 3 Image Klein** on [RunPod](https://www.runpod.io/).

Published image (after CI): `ghcr.io/nodadyoushutup/image-gen-ecosystem`.

**Designed for a high-end RunPod GPU** with **BF16** Klein (max quality). Local compose is for bring-up only — not the performance target.

## Status

ComfyUI serves the UI on **8188**. The generate API listens on **8090**: send a prompt, get an image back (PNG). Outputs are ephemeral (websocket capture — not written to disk).

Base image: official **`pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime`**.

**`FLUX_PRECISION`** (default **`int8`**) selects which Klein files entrypoint downloads and the API loads. Use **`bf16`** later on fat RunPod GPUs; local Quadro stays on int8. Optional **`FLUX_VARIANT=base|distilled`** (default `base`).

## Local smoke test

```bash
./scripts/rebuild.sh
```

UI: `http://<this-host>:8188`

Generate (llama-server style):

```bash
curl -sS -X POST "http://<this-host>:8090/v1/images/generations" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a red fox in fresh snow at sunrise"}' \
  -o out.png
```

```bash
docker compose down
```

Needs NVIDIA Container Toolkit (`gpus: all`).

Host `./models` mounts to `COMFYUI_MODELS_DIR` (default `/opt/ComfyUI/models`). On boot, missing Klein weights download via `HUGGING_FACE_HUB_TOKEN`.

## Repo layout

| Path | Role |
|------|------|
| `Dockerfile` | Thin layer: ComfyUI + API deps on official PyTorch CUDA image |
| `entrypoint.sh` | Models ensure → ComfyUI + uvicorn generate API |
| `api/` | FastAPI `POST /v1/images/generations` → `image/png` |
| `compose.yaml` | Local up/down; mounts models, workflows, api |
| `scripts/rebuild.sh` | Build + up + prune old app image/cache |
| `models/` | Host model store |
| `workflows/` | UI graphs + `workflows/api/*.api.json` for REST |
| `AGENTS.md` | Notes for coding agents |

## Next

Uncensored TE/pup, LoRAs, RunPod template polish.
