"""Export M2 YOLO weights to ONNX FP32 and optional static INT8 QDQ (Stage 2 edge).

Extracted from notebooks/05_m2_edge_onnx_kaggle.ipynb so edge exports can be reproduced
from the command line without a notebook. Calibration frames are sampled strictly from
a training pool (e.g. FIgLib 2016-2021), never from validation or test splits.

Usage:
    python -m src.detection.export_onnx --weights artifacts/m2_smoke_best.pt --out weights/
    python -m src.detection.export_onnx --weights artifacts/m2_smoke_best.pt --out weights/ \
        --quantize-int8 --calib-pool data/raw/figlib_2016_2021 --calib-frames 200
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.detection.detector import letterbox_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def letterbox_path(path: Path, imgsz: int = 640) -> np.ndarray:
    """Load an image file and letterbox it to (1, 3, imgsz, imgsz) float32 RGB."""
    from PIL import Image

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    tensor, _, _ = letterbox_image(rgb, imgsz=imgsz)
    return tensor


def select_calibration_frames(
    pool_root: Path,
    max_frames: int = 200,
    max_per_sequence: int = 2,
    seed: int = 0,
) -> list[Path]:
    """Deterministically sample up to `max_frames` calibration images from a training pool."""
    by_seq: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(Path(pool_root).rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS and path.stat().st_size > 0:
            by_seq[path.parent.name].append(path)
    if not by_seq:
        raise ValueError(f"No readable calibration images found under {pool_root}")

    rng = random.Random(seed)
    candidates: list[Path] = []
    for seq in sorted(by_seq):
        items = list(by_seq[seq])
        rng.shuffle(items)
        candidates.extend(items[:max_per_sequence])
    rng.shuffle(candidates)
    return candidates[:max_frames]


def export_fp32_onnx(
    weights: Path,
    out_dir: Path,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
) -> Path:
    """Export a PyTorch YOLO checkpoint to a fixed-shape FP32 ONNX graph."""
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy weights into out_dir so read-only input mounts (e.g. Kaggle) stay untouched.
    staged = out_dir / "_export_tmp.pt"
    shutil.copy2(weights, staged)
    try:
        exported = Path(
            YOLO(str(staged)).export(
                format="onnx",
                imgsz=imgsz,
                dynamic=False,
                simplify=simplify,
                opset=opset,
            )
        )
        target = out_dir / "m2_fp32.onnx"
        if exported.resolve() != target.resolve():
            shutil.move(str(exported), str(target))
        return target
    finally:
        staged.unlink(missing_ok=True)


def quantize_static_int8(
    fp32_onnx: Path,
    out_onnx: Path,
    calib_paths: list[Path],
    imgsz: int = 640,
    exclude_substring: str = "/model.22/",
) -> tuple[Path, int]:
    """Run static QDQ INT8 quantization with detection-head nodes kept in float32."""
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if not calib_paths:
        raise ValueError("Calibration path list must not be empty")

    out_onnx = Path(out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    pre = out_onnx.parent / f"{fp32_onnx.stem}_pre.onnx"
    quant_pre_process(str(fp32_onnx), str(pre), skip_symbolic_shape=True)
    try:
        model = onnx.load(str(pre))
        input_name = model.graph.input[0].name
        excluded = [n.name for n in model.graph.node if exclude_substring in n.name]

        class _Reader(CalibrationDataReader):
            def __init__(self) -> None:
                self._iter = iter([{input_name: letterbox_path(p, imgsz=imgsz)} for p in calib_paths])

            def get_next(self) -> dict[str, np.ndarray] | None:
                return next(self._iter, None)

        quantize_static(
            str(pre),
            str(out_onnx),
            _Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=excluded,
        )
        return out_onnx, len(excluded)
    finally:
        pre.unlink(missing_ok=True)


def main() -> None:
    """CLI entry point for FP32 ONNX export and optional static INT8 quantization."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True, help="PyTorch YOLO .pt checkpoint")
    parser.add_argument("--out", type=Path, default=Path("weights"), help="Output directory")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-simplify", action="store_true")
    parser.add_argument("--quantize-int8", action="store_true", help="Also build static INT8 QDQ ONNX")
    parser.add_argument("--calib-pool", type=Path, help="Training-only image folder for INT8 calibration")
    parser.add_argument("--calib-frames", type=int, default=200)
    parser.add_argument("--max-per-sequence", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.weights.is_file():
        parser.error(f"Weights do not exist: {args.weights}")
    if args.quantize_int8 and not args.calib_pool:
        parser.error("--calib-pool is required when --quantize-int8 is set")

    fp32 = export_fp32_onnx(args.weights, args.out, imgsz=args.imgsz, opset=args.opset, simplify=not args.no_simplify)
    summary: dict[str, object] = {
        "weights": str(args.weights.resolve()),
        "imgsz": args.imgsz,
        "opset": args.opset,
        "fp32_onnx": str(fp32.resolve()),
        "fp32_size_mb": round(fp32.stat().st_size / 1e6, 2),
    }

    if args.quantize_int8 and args.calib_pool is not None:
        calib = select_calibration_frames(
            args.calib_pool,
            max_frames=args.calib_frames,
            max_per_sequence=args.max_per_sequence,
            seed=args.seed,
        )
        int8, n_excluded = quantize_static_int8(fp32, args.out / "m2_int8.onnx", calib, imgsz=args.imgsz)
        summary.update(
            {
                "int8_onnx": str(int8.resolve()),
                "int8_size_mb": round(int8.stat().st_size / 1e6, 2),
                "calibration_frames": len(calib),
                "head_kept_float_nodes": n_excluded,
            }
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
