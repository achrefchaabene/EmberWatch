"""Evaluate the M2 detector on the TEST split (CDC M2 acceptance) -> artifacts/m2_metrics.json.

One global number hides what matters for EmberWatch, so the test split is scored
on several subsets (lists of image paths, no copies):

| Subset              | Question it answers                                              |
|---------------------|------------------------------------------------------------------|
| all                 | Aggregate score for this mixed-source test set                  |
| dfire               | Generic smoke photos (news, phones, close-ups)                   |
| hpwren              | TARGET domain: tower cameras like the ones EmberWatch will watch |
| dfire_dhash_disjoint | No exact dHash match in train or model-selection validation     |

Why the last one: D-Fire's official split puts frames of the same fixed cameras in
train and test (the data audit found hundreds of look-alike groups across splits).
An exact dHash filter is only a duplicate-screening diagnostic. It does not prove
that scenes, fire events or cameras are independent: different hashes can still
depict the same camera, while unrelated images can collide. Report grouped
camera/event splits separately. Exclude validation matches too because validation
selects the checkpoint. Do not tune the model using these test subset scores.

Usage:
    python -m src.detection.evaluate --weights path/to/best.pt \
        --data /kaggle/working/m2_smoke/data.yaml --device 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import yaml

MVP_MAP50 = 0.55  # CDC §11 MVP target
STRETCH_MAP50 = 0.65  # CDC §11 stretch target
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------ subsets
def dataset_root(data_yaml: Path) -> Path:
    """Resolve a processed dataset root relative to its YAML, never the caller's CWD."""
    data_yaml = Path(os.path.abspath(data_yaml))
    base = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(base.get("path") or ".")
    return Path(os.path.abspath(root if root.is_absolute() else data_yaml.parent / root))


def split_images(data_yaml: Path, split: str) -> list[Path]:
    """All images of one split of a dataset built by prepare_dataset."""
    base = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(base[split])
    if not root.is_absolute():
        root = dataset_root(data_yaml) / root
    if not root.is_dir():
        raise ValueError(f"Expected a processed image directory for {split}: {root}")
    return sorted(Path(os.path.abspath(p)) for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def unseen_scene_images(test: list[Path], train: list[Path]) -> list[Path]:
    """Exact dHash disjointness diagnostic; NOT proof of unseen scenes or cameras.

    Fail on unreadable images rather than silently shrinking the evaluation set.
    The reference list should contain both training and selection-validation images.
    """
    from src.detection.prepare_dataset import image_dhash

    seen = set()
    for p in train:
        try:
            seen.add(image_dhash(p))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot hash reference image: {p}") from exc
    unseen = []
    for p in test:
        try:
            if image_dhash(p) not in seen:
                unseen.append(p)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot hash test image: {p}") from exc
    return unseen


def write_subset(data_yaml: Path, name: str, images: list[Path], out_dir: Path) -> Path:
    """Write <name>.txt (one image path per line) and a data yaml whose test split is that list.

    Ultralytics accepts a .txt list of images as a split and finds each label by
    replacing /images/ with /labels/ in the path, so no image is copied.
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    root = dataset_root(data_yaml)
    # abspath, NOT resolve(): processed images are symlinks to the raw datasets. resolve()
    # follows the link, and Ultralytics would then read the RAW labels next to the raw image
    # (D-Fire smoke AND fire boxes, uncleaned) instead of the processed smoke-only labels.
    paths = [os.path.abspath(p) for p in images]
    outside = [p for p in paths if not Path(p).is_relative_to(root)]
    if outside:
        raise ValueError(f"{len(outside)} test images are outside {root}, e.g. {outside[0]}: "
                         "their labels would not be the processed ones")
    listing = out_dir / f"{name}.txt"
    listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
    base = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    # The generated YAML lives elsewhere: relative paths must retain their original root.
    sub = {"path": str(dataset_root(data_yaml)), "train": base["train"], "val": base["val"],
           "test": str(listing.resolve()), "names": base["names"]}
    sub_yaml = out_dir / f"data_{name}.yaml"
    sub_yaml.write_text(yaml.safe_dump(sub, sort_keys=False), encoding="utf-8")
    return sub_yaml


def build_subsets(data_yaml: Path, out_dir: Path, unseen: bool = True) -> dict[str, tuple[Path, int]]:
    """Return {subset name: (data yaml, number of images)} for every non-empty subset."""
    test = split_images(data_yaml, "test")
    if not test:
        raise ValueError("The test split contains no images; evaluation cannot be completed")
    subsets = {
        "all": test,
        "dfire": [p for p in test if p.name.startswith("dfire__")],
        "hpwren": [p for p in test if p.name.startswith("hpwren__")],
    }
    if unseen and subsets["dfire"]:
        references = split_images(data_yaml, "train") + split_images(data_yaml, "val")
        subsets["dfire_dhash_disjoint"] = unseen_scene_images(subsets["dfire"], references)
    return {name: (write_subset(data_yaml, name, imgs, out_dir), len(imgs)) for name, imgs in subsets.items() if imgs}


# ------------------------------------------------------------------ metrics
def evaluate_map(weights: Path, data: Path, imgsz: int, device: str) -> dict:
    """Run Ultralytics validation on the TEST split (never on val, to avoid optimism)."""
    from ultralytics import YOLO

    metrics = YOLO(str(weights)).val(data=str(data), split="test", imgsz=imgsz, device=device,
                                     plots=False, verbose=False)
    return {
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }


def benchmark(weights: Path, images: list[Path], device: str, use_tiling: bool) -> dict:
    """Mean latency per frame (ms) with the real inference path used by the API."""
    from PIL import Image

    from src.detection.detector import SmokeDetector

    detector = SmokeDetector(weights, use_tiling=use_tiling, device=device)
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in images]
    detector.predict(frames[0])  # warm-up (first call loads kernels)
    times = []
    for frame in frames:
        t0 = time.perf_counter()
        detector.predict(frame)
        times.append((time.perf_counter() - t0) * 1000)
    return {"tiling": use_tiling, "frames": len(frames), "ms_per_frame": round(float(np.mean(times)), 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--bench-images", type=int, default=20, help="test images used for latency; 0 skips timing")
    parser.add_argument("--no-unseen", action="store_true", help="skip the dHash-disjoint diagnostic (faster)")
    parser.add_argument("--out", type=Path, default=Path("artifacts/m2_metrics.json"))
    args = parser.parse_args()
    if args.bench_images < 0:
        parser.error("--bench-images must be non-negative")
    if not args.weights.is_file():
        parser.error(f"Weights do not exist: {args.weights}")

    subsets = build_subsets(args.data, args.out.parent / "m2_test_subsets", unseen=not args.no_unseen)
    result = {"weights": str(args.weights.resolve()),
              "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              "dataset": str(args.data.resolve()),
              "split": "test", "metric_inference": "ultralytics_full_frame_without_sahi",
              "dhash_diagnostic": {"enabled": not args.no_unseen, "references": ["train", "val"],
                                   "proves_camera_or_event_holdout": False}, "test": {}}
    for name, (sub_yaml, n_images) in subsets.items():
        scores = evaluate_map(args.weights, sub_yaml, args.imgsz, args.device)
        result["test"][name] = {"images": n_images, **scores}
        print(f"{name:20s} images={n_images:5d}  mAP50={scores['map50']:.3f}  mAP50-95={scores['map50_95']:.3f}  "
              f"P={scores['precision']:.3f}  R={scores['recall']:.3f}")
    headline = result["test"]["all"]["map50"]
    result["meets_mvp"] = headline >= MVP_MAP50
    result["meets_stretch"] = headline >= STRETCH_MAP50
    if "hpwren" in result["test"]:
        result["target_domain_meets_mvp"] = result["test"]["hpwren"]["map50"] >= MVP_MAP50

    # Preserve expensive test metrics even if the optional SAHI timing stage fails.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result["throughput_status"] = "pending" if args.bench_images else "skipped"
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    images = split_images(args.data, "test")[: args.bench_images]
    if images:
        result["throughput"] = [benchmark(args.weights, images, args.device, t) for t in (False, True)]
        result["hardware"] = {"device": args.device, "machine": platform.processor() or platform.machine()}
        result["throughput_status"] = "completed"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
