"""Unit: pad/feather breast boxes → mask PNG (no NudeNet/Comfy)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from breast_refine import boxes_to_mask_png  # noqa: E402


def test_boxes_to_mask_pad_feather() -> None:
    boxes = [{"x": 100, "y": 80, "w": 60, "h": 50, "score": 0.9, "label": "FEMALE_BREAST_EXPOSED"}]
    raw = boxes_to_mask_png(256, 256, boxes, pad_frac=0.15, feather_px=8)
    im = Image.open(io.BytesIO(raw)).convert("L")
    assert im.size == (256, 256)
    # Center of padded ellipse should be bright; far corner dark.
    assert im.getpixel((130, 105)) > 200
    assert im.getpixel((0, 0)) < 20
    # Feather creates intermediate values near edge of region.
    vals = {im.getpixel((x, 105)) for x in range(60, 100)}
    assert any(20 < v < 240 for v in vals)


if __name__ == "__main__":
    test_boxes_to_mask_pad_feather()
    print("ok")
