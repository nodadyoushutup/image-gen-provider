# RunPod template (not deployed)

`template.json` is the tracked source of truth for the RunPod **Template** this
project deploys from. Nothing in this folder talks to RunPod — it is a plan,
kept in sync with `../production.env` so the two never drift.

**Port 8090 is TCP, not HTTP proxy.** Generate + Party Time routinely exceeds
Cloudflare’s ~100s held-connection limit on `*.proxy.runpod.net` (Studio gets
502; the pod keeps finishing with nowhere to send the PNG). Point Studio at
`http://<public-ip>:<mapped-8090>` from the pod’s TCP port map. Keep `8188/http`
for the Comfy UI proxy if you want it. After the async job API ships in a new
image (`?async=true` + `GET /v1/images/jobs/{id}`), HTTP proxy is safe again.

## Target hardware

**Community RTX 4090 (24 GB)** running **INT8** Flux.3 Klein with
**sequential** AtomicChat PUP and optional Party Time (never resident with
Comfy at the same time).

## What's in `template.json`

- **`template`** — maps directly to a RunPod Template create call: image,
  ports, container disk, volume mount path, and the full `env` list (every
  key from `production.env`, including the literal `{{ RUNPOD_SECRET_hf_token }}`
  placeholder RunPod resolves from a Secret at pod start).
- **`deploy_defaults`** — not part of the Template resource. These are the
  choices to make **when deploying a Pod from the template**: GPU type,
  cloud type, and the Network Volume. Ranked GPU picks, with why:
  1. **RTX 4090 (`NVIDIA GeForce RTX 4090`, Community)** — primary; best
     INT8 cost/speed (~$0.34/hr).
  2. **RTX 5090** — faster / 32 GB when 4090 stock is gone or latency wins.
  3. **RTX A6000 (48 GB)** — VRAM headroom / future bf16; usually slower INT8.

## Network volume — required, not yet created

`COMFYUI_MODELS_DIR=/workspace/models` in `production.env` assumes a RunPod
**Network Volume** is mounted at `/workspace`. That volume:

- Does **not** exist yet. Nothing has been created or deployed.
- Must be created once, in the **same datacenter/region** as whatever GPU
  type you deploy (network volumes are region-locked). Prefer a region with
  Community 4090 stock.
- Size: **150GB recommended, 100GB floor** (INT8 Flux.3 DiT+CLIP ≈ 11GB,
  Flux.2 refine + VAE + LoRAs + PUP GGUF + NudeNet ≈ 20GB more, plus room for
  optional bf16 downloads and your own LoRAs later).
- Needs `models/` populated (via the Asset Manager at `:8090/assets` after
  first boot, or a direct copy) before generation works — the entrypoint
  does not auto-download weights. Minimum active set for this profile:
  Flux.3 base INT8 DiT + INT8 CLIP + VAE + external PUP GGUF (+ Party Time
  stack if refine is on).
- Reused across pods/templates once created: stop or delete the pod, the
  volume and its weights persist; attach it to the next pod by id.

## Applying this (when ready)

1. Create the `hf_token` RunPod Secret (Settings → Secrets) if it doesn't
   exist.
2. Create the Network Volume (size/region above) if it doesn't exist.
3. Create the Template from `template.json`'s `template` object — via the
   RunPod console (paste the env list), the RunPod MCP, or `runpodctl` /
   the GraphQL API.
4. Deploying a Pod from the template is a separate, explicit step — pick the
   GPU type from `deploy_defaults.gpuTypeIds_ranked` (start with Community
   4090) and attach the Network Volume from step 2. Do this only when
   actually asked to deploy.
