"""Isolated NudeNet 640m worker (CUDA only). Invoked as a subprocess.

Keeps onnxruntime-gpu + CUDA 12 libs out of the Comfy/torch (CUDA 13) process.
Prints one JSON list of breast boxes to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _preload_cu12() -> None:
    import ctypes

    import nvidia

    base = Path(list(nvidia.__path__)[0])
    extras: list[str] = []
    for sub in (
        "cublas/lib",
        "cudnn/lib",
        "cuda_runtime/lib",
        "cuda_nvrtc/lib",
        "cufft/lib",
        "curand/lib",
        "cusolver/lib",
        "cusparse/lib",
        "nvjitlink/lib",
    ):
        p = base / sub
        if p.is_dir():
            extras.append(str(p))
    if not extras:
        raise RuntimeError("nvidia cu12 lib dirs missing in nudenet venv")
    os.environ["LD_LIBRARY_PATH"] = ":".join(
        extras + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else [])
    )
    # cublas before cusolver: /opt/cuda-pup's libcublas.so.12 is older and
    # lacks cublasSetEnvironmentMode, which libcusolver.so.11 requires.
    for name in (
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudart.so.12",
        "libnvJitLink.so.12",
        "libnvrtc.so.12",
        "libcurand.so.10",
        "libcufft.so.11",
        "libcusparse.so.12",
        "libcusolver.so.11",
        "libcudnn.so.9",
    ):
        for root in extras:
            candidate = Path(root) / name
            if candidate.is_file():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError as exc:
                    raise OSError(f"failed to preload {candidate}: {exc}") from exc
                break


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--min-score", type=float, default=0.35)
    args = parser.parse_args()

    _preload_cu12()
    import onnxruntime
    from nudenet import NudeDetector

    providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        print(
            json.dumps({"error": f"CUDAExecutionProvider missing: {providers}"}),
            file=sys.stderr,
        )
        return 2

    det = NudeDetector(model_path=args.model, inference_resolution=640)
    so = onnxruntime.SessionOptions()
    det.onnx_session = onnxruntime.InferenceSession(
        args.model,
        sess_options=so,
        providers=[("CUDAExecutionProvider", {"device_id": args.device})],
    )
    active = det.onnx_session.get_providers()
    if not active or active[0] != "CUDAExecutionProvider":
        print(
            json.dumps({"error": f"CUDA EP not bound: {active}"}),
            file=sys.stderr,
        )
        return 3
    det.input_name = det.onnx_session.get_inputs()[0].name

    raw = det.detect(args.image)
    primary_labels = {"FEMALE_BREAST_EXPOSED"}
    fallback_labels = {"FEMALE_BREAST_COVERED"}
    chosen = [
        d
        for d in raw
        if d.get("class") in primary_labels and float(d.get("score") or 0) >= args.min_score
    ]
    if not chosen:
        chosen = [
            d
            for d in raw
            if d.get("class") in fallback_labels
            and float(d.get("score") or 0) >= args.min_score
        ]

    boxes = []
    for d in chosen:
        box = d.get("box") or [0, 0, 0, 0]
        x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        if w < 4 or h < 4:
            continue
        boxes.append(
            {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "score": float(d.get("score") or 0),
                "label": str(d.get("class")),
            }
        )
    print(json.dumps(boxes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
