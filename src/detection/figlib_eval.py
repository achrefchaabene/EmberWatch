"""M2 on FIgLib: frame-level precision / recall (CDC M2 criterion) and false alarms before ignition.

FIgLib has almost no boxes, but every frame name carries its time offset from the first
visible smoke: `<unix_time>_<offset_s>.jpg`, e.g. `1725827454_-02341.jpg`.
offset < 0 -> before ignition -> no smoke ; offset >= 0 -> smoke visible.
A frame counts as "detected" when the detector puts at least one box on it.

The detector runs ONCE with a low confidence floor and the best box score of every frame
is saved (`figlib_frames.csv`). Any operating threshold is then evaluated from that file,
without running the GPU again (CDC P2: the threshold is chosen from explicit curves).

Reported per threshold:
- frame precision / recall / F1, false-positive rate on pre-ignition frames;
- sequences: share detected after ignition, median time-to-detection (minutes),
  share with at least one false alarm before ignition.

Test set: FIgLib 2024-2026 only. The HPWREN boxes used for training were published in
2020, so these fires cannot appear in the training data.

Usage (Kaggle GPU):
    python -m src.detection.figlib_eval --weights best.pt --frames /kaggle/input/.../figlib_2024_2026 \
        --device cuda:0 --out artifacts/m2_figlib
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

OFFSET = re.compile(r"_([+-]\d+)\.jpe?g$", re.I)
DEFAULT_THRESHOLDS = (0.10, 0.20, 0.25, 0.30, 0.38, 0.45, 0.50, 0.60, 0.70)


def frame_offset(name: str) -> int | None:
    """Seconds from the first visible smoke, read from a FIgLib file name (None if absent)."""
    m = OFFSET.search(name)
    return int(m.group(1)) if m else None


def list_frames(root: Path) -> list[dict]:
    """One record per labelled frame: sequence (folder name), path, offset, smoke label."""
    frames = []
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        offset = frame_offset(path.name)
        if offset is None:
            continue  # long-duration naming without offset: no label, cannot be scored
        frames.append({"sequence": path.parent.name, "path": path, "offset": offset, "smoke": offset >= 0})
    if not frames:
        raise ValueError(f"No labelled FIgLib frame (<time>_<offset>.jpg) under {root}")
    return frames


def score_frames(frames: list[dict], predict, log_every: int = 500) -> list[dict]:
    """Best box confidence of every frame (0.0 when the detector finds nothing).

    `predict(path) -> list[Detection]` keeps this function independent of YOLO / SAHI (testable).
    """
    rows, start = [], time.time()
    for i, f in enumerate(frames, 1):
        detections = predict(f["path"])
        rows.append({"sequence": f["sequence"], "file": f["path"].name, "offset": f["offset"],
                     "smoke": f["smoke"], "max_conf": max((d.confidence for d in detections), default=0.0),
                     "n_boxes": len(detections)})
        if log_every and i % log_every == 0:
            print(f"{i}/{len(frames)} frames | {(time.time() - start) / i * 1000:.0f} ms per frame", flush=True)
    return rows


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def summarize(rows: list[dict], threshold: float) -> dict:
    """Frame-level and sequence-level metrics at one confidence threshold."""
    hit = [r["max_conf"] >= threshold for r in rows]
    tp = sum(h and r["smoke"] for h, r in zip(hit, rows))
    fp = sum(h and not r["smoke"] for h, r in zip(hit, rows))
    pos = sum(r["smoke"] for r in rows)
    neg = len(rows) - pos
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, pos)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0

    by_seq: dict[str, list[tuple[dict, bool]]] = {}
    for r, h in zip(rows, hit):
        by_seq.setdefault(r["sequence"], []).append((r, h))
    ttd, detected, false_alarm = [], 0, 0
    for items in by_seq.values():
        after = sorted((r["offset"] for r, h in items if h and r["smoke"]))
        if after:
            detected += 1
            ttd.append(after[0] / 60)  # first detection at or after ignition, in minutes
        if any(h and not r["smoke"] for r, h in items):
            false_alarm += 1
    n_seq = len(by_seq)
    return {"threshold": threshold, "frames": len(rows), "smoke_frames": pos, "no_smoke_frames": neg,
            "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": _ratio(fp, neg),
            "sequences": n_seq, "sequences_detected": _ratio(detected, n_seq),
            "median_ttd_min": round(statistics.median(ttd), 2) if ttd else None,
            "sequences_with_false_alarm": _ratio(false_alarm, n_seq)}


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict]:
    """Reload a saved frame table (to try other thresholds without the GPU)."""
    with path.open(encoding="utf-8") as f:
        return [{**r, "offset": int(r["offset"]), "smoke": r["smoke"] == "True",
                 "max_conf": float(r["max_conf"]), "n_boxes": int(r["n_boxes"])} for r in csv.DictReader(f)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True, help="folder of FIgLib sequence folders")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf-floor", type=float, default=0.05, help="lowest score kept by the detector")
    parser.add_argument("--no-tiling", action="store_true", help="full frame only (no SAHI), for comparison")
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--limit", type=int, default=0, help="score only the first N frames (smoke test)")
    parser.add_argument("--out", type=Path, default=Path("artifacts/m2_figlib"))
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Weights do not exist: {args.weights}")
    if min(args.thresholds) < args.conf_floor:
        parser.error("Every threshold must be >= --conf-floor (lower scores are not recorded)")

    import numpy as np
    from PIL import Image

    from src.detection.detector import SmokeDetector

    frames = list_frames(args.frames)
    if args.limit:
        frames = frames[: args.limit]
    detector = SmokeDetector(args.weights, conf=args.conf_floor, use_tiling=not args.no_tiling, device=args.device)
    rows = score_frames(frames, lambda p: detector.predict(np.asarray(Image.open(p).convert("RGB"))))

    mode = "full_frame" if args.no_tiling else "sahi"
    write_rows(rows, args.out / f"figlib_frames_{mode}.csv")
    result = {"weights": str(args.weights.resolve()), "frames_root": str(args.frames), "inference": mode,
              "conf_floor": args.conf_floor, "test_set": "FIgLib 2024-2026 (fires after the 2020 HPWREN box release)",
              "label_rule": "offset < 0 no smoke, offset >= 0 smoke; frame detected if any box >= threshold",
              "by_threshold": [summarize(rows, t) for t in sorted(args.thresholds)]}
    (args.out / f"m2_figlib_{mode}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
