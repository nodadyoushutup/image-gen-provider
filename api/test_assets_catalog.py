"""Unit: asset catalog status against a temp models tree (no HF)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.assets_catalog import (  # noqa: E402
    ASSETS,
    asset_by_id,
    asset_status_dict,
    ensure_baked_nudenet,
    models_dir,
)


def test_catalog_has_int8_and_bf16_dit() -> None:
    dit_int8 = asset_by_id("flux3-dit-base-int8")
    dit_bf16 = asset_by_id("flux3-dit-base-bf16")
    assert dit_int8 is not None and dit_bf16 is not None
    assert dit_int8.precision == "int8"
    assert dit_bf16.precision == "bf16"
    assert dit_int8.page == "dit"
    assert dit_bf16.page == "dit"
    assert "int8" in dit_int8.rel_path
    assert "bf16" in dit_bf16.rel_path
    assert len(ASSETS) >= 10


def test_pages_cover_all_assets() -> None:
    from api.assets_catalog import PAGE_IDS, assets_for_page

    assert PAGE_IDS == ("dit", "te", "vae", "onnx", "pup")
    seen = set()
    for page_id in PAGE_IDS:
        for asset in assets_for_page(page_id):
            assert asset.page == page_id
            seen.add(asset.id)
    assert seen == {a.id for a in ASSETS}


def test_asset_status_missing_then_present() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["COMFYUI_MODELS_DIR"] = str(root)
        os.environ["FLUX_PRECISION"] = "int8"
        asset = asset_by_id("flux3-vae")
        assert asset is not None
        st = asset_status_dict(asset)
        assert st["status"] == "missing"
        dest = root / asset.rel_path
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"vae")
        st2 = asset_status_dict(asset)
        assert st2["status"] == "present"
        assert st2["bytes"] == 3


def test_baked_nudenet_from_src() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        baked = root / "baked.onnx"
        baked.write_bytes(b"x" * 1_000_001)
        models = root / "models"
        os.environ["COMFYUI_MODELS_DIR"] = str(models)
        os.environ["NUDENET_BAKED_PATH"] = str(baked)
        assert ensure_baked_nudenet() is True
        dest = models / "nudenet" / "640m.onnx"
        assert dest.is_file()
        nudenet = asset_by_id("nudenet-640m")
        assert nudenet is not None
        st = asset_status_dict(nudenet)
        assert st["status"] == "present"
        assert st["baked"] is True
        assert st["downloadable"] is False


def test_models_dir_env() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m"
        os.environ["COMFYUI_MODELS_DIR"] = str(path)
        assert models_dir() == path


if __name__ == "__main__":
    test_catalog_has_int8_and_bf16_dit()
    test_pages_cover_all_assets()
    test_asset_status_missing_then_present()
    test_baked_nudenet_from_src()
    test_models_dir_env()
    print("ok")
