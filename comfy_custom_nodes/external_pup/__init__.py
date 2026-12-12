"""ComfyUI node: expand prompts via the compose `pup` llama-server (AtomicChat)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

EXTERNAL_PUP_URL = os.environ.get("EXTERNAL_PUP_URL", "http://pup:8080").rstrip("/")
SYSTEM_PROMPT_PATH = Path(
    os.environ.get("FLUX_PUP_SYSTEM_PROMPT", "/opt/api/pup_system_prompt.txt")
)
TIMEOUT_S = float(os.environ.get("EXTERNAL_PUP_TIMEOUT_S", "300"))

_system_prompt: str | None = None


def _system_prompt_text() -> str:
    global _system_prompt
    if _system_prompt is None:
        if not SYSTEM_PROMPT_PATH.is_file():
            raise RuntimeError(f"PUP system prompt missing: {SYSTEM_PROMPT_PATH}")
        _system_prompt = SYSTEM_PROMPT_PATH.read_text().strip()
    return _system_prompt


class ExternalPupUpsample:
    """Match Studio/API: short prompt → AtomicChat PUP → caption for Klein."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {"multiline": True, "default": ""},
                ),
                "enable": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "upsample"
    CATEGORY = "image-gen-ecosystem"
    DESCRIPTION = (
        "Calls EXTERNAL_PUP_URL (default http://pup:8080) — same AtomicChat "
        "service the generate API uses. Not the stock BFL safetensors upsampler."
    )

    def upsample(self, prompt: str, enable: bool = True):
        text = (prompt or "").strip()
        if not enable:
            return (text,)
        if not text:
            return ("",)

        body = {
            "messages": [
                {"role": "system", "content": _system_prompt_text()},
                {"role": "user", "content": text},
            ],
            "max_tokens": 3584,
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 0.95,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = f"{EXTERNAL_PUP_URL}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"external PUP HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"external PUP unreachable at {EXTERNAL_PUP_URL}: {exc}"
            ) from exc

        try:
            caption = str(payload["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"external PUP bad response: {exc}") from exc
        if not caption:
            raise RuntimeError("external PUP returned empty caption")
        return (caption,)


NODE_CLASS_MAPPINGS = {"ExternalPupUpsample": ExternalPupUpsample}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ExternalPupUpsample": "External PUP (AtomicChat)",
}
