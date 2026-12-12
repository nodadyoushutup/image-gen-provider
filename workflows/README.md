# Workflows

ComfyUI UI-format (or API-format) JSON graphs.

- **Local:** compose mounts this dir at `/opt/ComfyUI/user/default/workflows`. Edit here, restart the container to refresh.
- **Deploy image:** `Dockerfile` COPYs this dir into the same path so RunPod pods ship with the graphs baked in.
