# AGENTS

Guidance for AI agents working in this repository.

## Project

RunPod-deployable Docker image + API for Flux 3 Image Klein (uncensored). Repo/folder: `image-gen-ecosystem`. GHCR: `ghcr.io/nodadyoushutup/image-gen-ecosystem`.

## Standing rules

- Do not commit secrets, tokens, or model weight files.
- Prefer smallest complete changes; scaffold first, then fill in.
- Ask before `git commit` / `git push` unless the operator already requested it.

## Runtime shape (current)

- `Dockerfile` `FROM pytorch/pytorch:*-cuda*-cudnn9-runtime` (official Hub image — do not rebuild torch yourself).
- Image clones [ComfyUI](https://github.com/comfyanonymous/ComfyUI) at build time on top of that base.
- `entrypoint.sh` starts `sshd`, ensures the main Klein weight under `COMFYUI_MODELS_DIR` (default `/opt/ComfyUI/models`; HF download if missing), starts ComfyUI on `:8188`, and the generate API on `:8090`.
- REST generate: `POST /v1/images/generations` with `{"prompt":"..."}` → `image/png`. Uses `SaveImageWebsocket` (no output disk write). Workflow: `workflows/api/flux3-klein-base-t2i.api.json`.
- SSH: `openssh-server` + `sshd` at boot (key-only; password auth off). RunPod supplies pubkeys; optional `PUBLIC_KEY`/`SSH_PUBLIC_KEY` is appended if set. Compose maps `${SSH_HOST_PORT:-2222}:22`.
- `HUGGING_FACE_HUB_TOKEN` and `COMFYUI_MODELS_DIR` live in gitignored `.env` (compose `env_file`). Never commit secrets. For RunPod persistence, mount a network volume and point `COMFYUI_MODELS_HOST` + `COMFYUI_MODELS_DIR` at it.
- `workflows/` and `api/` are COPY'd into the image; compose bind-mounts them for local edit → restart.
- Local rebuild: `./scripts/rebuild.sh` (build + up + remove old `image-gen-ecosystem:local` + prune dangling/build cache; keep `pytorch/pytorch` base).
- CI: `.github/workflows/ghcr.yml` builds and pushes to GHCR on `main`.

## Out of scope (for now)

Uncensored TE/pup, LoRAs, multi-job queue, auth.
