# AGENTS

Guidance for AI agents working in this repository.

## Project

RunPod-deployable Docker image + API for Flux 3 Image Klein (uncensored). Repo/folder: `image-gen-provider`. GHCR: `ghcr.io/nodadyoushutup/image-gen-provider`.

## Design target

- **Primary host:** RunPod **Community RTX 4090** (24 GB) — not a low-VRAM laptop. Local compose is for wiring/UI only.
- **Primary weights:** **INT8** Klein base + INT8 CLIP on the 4090 (`production.env`). **BF16** is optional later on 48 GB+.
- **Quality path:** external AtomicChat PUP on with **sequential** GPU handoff (required on 24 GB). Party Time also sequential.
- **VRAM aim:** 24 GB with sequential PUP/Party Time; 48 GB+ only if you want resident PUP or bf16 without thrash.
- **Persistence:** network volume for `COMFYUI_MODELS_DIR`; image from GHCR.


## Standing rules

- Do not commit secrets, tokens, or model weight files.
- Prefer smallest complete changes; scaffold first, then fill in.
- Ask before `git commit` / `git push` unless the operator already requested it.

## Runtime shape (current)

- `Dockerfile` `FROM pytorch/pytorch:*-cuda*-cudnn9-runtime` (official Hub image — do not rebuild torch yourself).
- Image clones [ComfyUI](https://github.com/comfyanonymous/ComfyUI) at build time on top of that base.
- `entrypoint.sh` starts `sshd`, resolves weight basenames from separate knobs (`FLUX_PRECISION` / `FLUX_VARIANT` for DiT, `FLUX_CLIP_PRECISION`, `FLUX_PUP_PRECISION`, plus optional `FLUX_*_NAME` / `FLUX_*_MODEL` overrides), **does not** auto-download HF weights (warns if active pipeline files are missing), ensures baked NudeNet under `COMFYUI_MODELS_DIR`, patches UI + API workflow JSONs to match, starts ComfyUI on `:8188`, and the generate API + Asset Manager on `:8090`. One Compose service / one container.
- **Asset Manager** UI at `http://<host>:8090/assets` (`GET /v1/assets`, `POST /v1/assets/download`). Studio-inspired chrome (logo/favicon/themes/full-width), branded **Asset Manager** only. Live download progress bar + % (persisted under `models/.asset_manager/jobs.json` so page refresh keeps status). Lists present/missing/downloading for Klein int8+bf16, CLIP, VAE, external PUP GGUF, Party Time / Flux.2 refine weights. `FLUX_PRECISION` only selects what the pipeline loads; downloads are independent. NudeNet `640m.onnx` is baked from `nn-onnx/` (image build) and always treated as present.
- REST generate: `POST /v1/images/generations` with `{"prompt":"..."}` → `image/png`. Optional `?async=true` → `202 {"job_id"}` then poll `GET /v1/images/jobs/{id}` (JSON while running, `image/png` when done) — required for RunPod `proxy.runpod.net` (Cloudflare ~100s held-connection cap). Optional `images:[{b64}]` uses Klein `ReferenceMultiLatent` (`workflows/api/flux3-klein-base-ref.api.json`). Uses `SaveImageWebsocket` (no output disk write). T2I workflow: `workflows/api/flux3-klein-base-t2i.api.json`.
- **External PUP (default, in-container):** AtomicChat uncensored GGUF via baked `/opt/pup/llama-server` (copied from `ghcr.io/ggml-org/llama.cpp:server-cuda` at image build). Generate API calls `EXTERNAL_PUP_URL` (`http://127.0.0.1:8080`). Built-in Comfy safetensors PUP stays off. **Sequential GPU handoff** (`EXTERNAL_PUP_SEQUENTIAL=true`): unload Comfy → start llama-server (`PUP_NGL=99`, `PUP_CUDA_VISIBLE_DEVICES=0`) → caption → stop process → diffuse. No sibling `pup` container / no docker.sock. Studio toggle `comfy_external_pup` A/B skips PUP when off.
- **Local dual-GPU split:** DiT (+ LoRAs) + sequential PUP on Comfy's default device `gpu:0` (Quadro 5000); TE + VAE on `gpu:1` (2060) via `SelectCLIPDevice` / `SelectVAEDevice`. Env: `FLUX_CLIP_DEVICE`, `FLUX_VAE_DEVICE`. Never wrap the DiT in `SelectModelDevice`: on Turing it recasts bf16 weights to fp16 compute and Flux renders turn to noisy oil-paint. On single-GPU RunPod set both to `gpu:0`.
- **Party Time breast refine (generate API only):** when `party_time=true`, after Flux.3 PNG: unload Comfy → NudeNet **640m** in isolated `/opt/nudenet-venv` (CUDA only, `NUDENET_CUDA_DEVICE` default `1` / 2060; **no CPU fallback**; keeps ORT+cu12 out of Comfy/torch cu13) → if breast boxes, Flux.2 Klein 9B + NippleDiffusion masked inpaint on `gpu:0` (`workflows/api/flux2-klein-breast-inpaint.api.json`) → return refined PNG. Soft-fail to the original PNG if weights/boxes/Comfy fail (`BREAST_REFINE_ENABLED`). Studio keeps the existing Party Time toggle only. **UI mock:** `workflows/flux2-klein-breast-inpaint.json` (Comfy sidebar).
- SSH: `openssh-server` + `sshd` at boot (key-only; password auth off). RunPod supplies pubkeys; optional `PUBLIC_KEY`/`SSH_PUBLIC_KEY` is appended if set. Compose maps `${SSH_HOST_PORT:-2222}:22`.
- **Env profiles (tracked, no secrets):** `dev.env` (local dual-GPU compose) and `production.env` (RunPod single-GPU; source of truth for the RunPod template env). Both set every knob explicitly — code defaults disagree between `entrypoint.sh`, `api/`, and compose. Never add empty `FLUX_*_NAME` / `FLUX_*_MODEL` lines; leave them unset so the entrypoint derives names. Compose loads `${IGP_ENV_FILE:-dev.env}` then gitignored `.env` (only `HUGGING_FACE_HUB_TOKEN` + local overrides) and has no `environment:` block (it would override the files). Production uses the RunPod network volume at `/workspace/models` and the HF token via RunPod secret `{{ RUNPOD_SECRET_hf_token }}`.
- `workflows/` and `api/` are COPY'd into the image; compose bind-mounts them for local edit → restart.
- Local rebuild: `./scripts/rebuild.sh` (build + up + remove old `image-gen-provider:local` + prune dangling/build cache; keep `pytorch/pytorch` base).
- CI: `.github/workflows/ghcr.yml` builds and pushes to GHCR on `main` and `*.*.*` tags (`latest`, commit SHA, and semver like `1.0.0` / `1.0` from git tag `1.0.0`).

## Operator weight paths (gitignored)

| Asset | Path under `models/` |
|-------|----------------------|
| NudeNet 640m | Baked at image build from `nn-onnx/640m.onnx` (or official v3.4-weights URL). Runtime path `models/nudenet/640m.onnx` (hardlink/copy from `/opt/nn-onnx/640m.onnx`). |
| Flux.2 Klein 9B distilled FP8 DiT | `diffusion_models/flux-2-klein-9b-fp8.safetensors` (`FLUX2_UNET_NAME`; HF `black-forest-labs/FLUX.2-klein-9b-fp8`) |
| Flux.2 text encoder | `text_encoders/qwen_3_8b_fp8mixed.safetensors` (`FLUX2_CLIP_NAME`; Comfy-Org pack) |
| Shared VAE | `vae/flux2-vae.safetensors` (already used by Flux.3) |
| NippleDiffusion v2 | `loras/nipplediffusion-f2-klein-9b_v2.safetensors` (`FLUX2_NIPPLE_LORA`) |

## Out of scope (for now)

Multi-job queue, auth.
