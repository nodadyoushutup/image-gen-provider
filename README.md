# image-gen-provider

Docker image around **ComfyUI** + a thin REST generate API for **FLUX 3 Image Klein** on [RunPod](https://www.runpod.io/).

Published image (after CI): `ghcr.io/nodadyoushutup/image-gen-provider`.

**Designed for RunPod Community RTX 4090** with **INT8** Klein + sequential AtomicChat PUP. Local compose is for bring-up only — not the performance target.


## Status

ComfyUI serves the UI on **8188**. The generate API listens on **8090**: send a prompt, get an image back (PNG). Outputs are ephemeral (websocket capture — not written to disk).

Base image: official **`pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime`**.

**`FLUX_PRECISION`** (default **`int8`**) selects which Klein files the API/workflows load. Production and local both use **int8** on the 4090 / Quadro path; use **`bf16`** only on 48 GB+ pods. Optional **`FLUX_VARIANT=base|distilled`** (default `base`). Weights are **not** auto-downloaded on boot — use the **Asset Manager** at `http://<host>:8090/assets` to fetch int8 and/or bf16 (and the rest of the pipeline) into `COMFYUI_MODELS_DIR`.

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

Host `./models` mounts to `COMFYUI_MODELS_DIR` (default `/opt/ComfyUI/models`). Download missing weights from Asset Manager (`/assets`) using `HUGGING_FACE_HUB_TOKEN` for gated BFL repos.

## Repo layout

| Path | Role |
|------|------|
| `Dockerfile` | Thin layer: ComfyUI + API deps on official PyTorch CUDA image |
| `entrypoint.sh` | Resolve precision → warn if missing → ComfyUI + uvicorn (generate + Asset Manager) |
| `api/` | FastAPI generate + Asset Manager (`/assets`, `/v1/assets`) |
| `nn-onnx/` | Baked NudeNet `640m.onnx` source for the image |
| `compose.yaml` | Local up/down; mounts models, workflows, api |
| `scripts/rebuild.sh` | Build + up + prune old app image/cache |
| `models/` | Host model store |
| `workflows/` | UI graphs + `workflows/api/*.api.json` for REST |
| `AGENTS.md` | Notes for coding agents |

## Next

Uncensored TE/pup, LoRAs, RunPod template polish.
