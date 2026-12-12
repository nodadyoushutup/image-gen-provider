#!/usr/bin/env python3
"""Call the external uncensored Klein PUP (llama-server) and print the caption.

Default: AtomicChat Q8_0 via http://127.0.0.1:8091
VRAM: this process is API-only. The llama-server holds ~9GB on GPU0 —
stop it before Comfy generate on the same card (sequential handoff).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SYSTEM = ROOT / "api" / "pup_system_prompt.txt"
DEFAULT_URL = "http://127.0.0.1:8091/v1/chat/completions"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?", help="Short prompt (or stdin)")
    p.add_argument("--system", type=pathlib.Path, default=DEFAULT_SYSTEM)
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "models" / "pup" / "last_caption.txt",
    )
    args = p.parse_args()

    prompt = (args.prompt or sys.stdin.read()).strip()
    if not prompt:
        print("empty prompt", file=sys.stderr)
        return 2

    system = args.system.read_text().strip()
    body = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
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
    req = urllib.request.Request(
        args.url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.load(resp)
    except urllib.error.URLError as exc:
        print(f"pup request failed: {exc}", file=sys.stderr)
        return 1

    caption = data["choices"][0]["message"]["content"].strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(caption + "\n")
    print(caption)
    print(f"\n# wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
