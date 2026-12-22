"""M2 on FIgLib: frame-level precision / recall (CDC M2 criterion) and false alarms before ignition.

FIgLib has almost no boxes, but every frame name carries its time offset from the first
visible smoke: `<unix_time>_<offset_s>.jpg`, e.g. `1725827454_-02341.jpg`.
offset < 0 -> before ignition -> no smoke ; offset >= 0 -> smoke visible.
A frame counts as "detected" when the detector puts at least one box on it.

The detector runs ONCE with a low confidence floor and the best box score of every frame
is saved (`figlib_frames.csv`). Any operating threshold is then evaluated from that file,
without running the GPU again (CDC P2: the threshold is chosen from explicit curves).

Reported per threshold:
- frame confusion counts (tp, fp, fn, tn), precision / recall / F1, false-positive rate
  on pre-ignition frames;
- sequences: share detected after ignition, median time-to-detection (minutes),
  share with at least one false alarm before ignition.

Files written to --out (<mode> = full_frame, sahi, or e.g. sahi_t1024_o20_noglobal):
- figlib_frames_<mode>.csv     best score of every frame (any threshold, no GPU);
- figlib_boxes_<mode>.jsonl    every box of every frame, in frame pixels (where the
                               false alarms are: camera masks, static-box filter, hard negatives);
- figlib_sequences_<mode>.csv  one line per sequence at --report-threshold;
- m2_figlib_<mode>.json        metrics per threshold + false alarms per camera.

FIgLib split (decided 2026-12-15): 2016-2021 hard-negative pool, 2022-2023 validation
(every setting is chosen there), 2024-2026 test, measured once. The HPWREN boxes used for
training were published in 2020, so validation and test fires cannot be in the training data.

Usage (Kaggle GPU):
    python -m src.detection.figlib_eval --weights best.pt --frames /kaggle/input/.../figlib_2022_2023 \
        --set-name "validation 2022-2023" --device cuda:0 --out artifacts/m2_figlib_val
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
# HPWREN camera = <site>[-<direction>]-mobo-<c|m>, always lower case (fire names such as
# "FIRE" are upper case, which keeps them out of the match in "20240130.091751-FIRE-wilson-e-mobo-c").
CAMERA = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)?-mobo-[a-z])$")
DEFAULT_THRESHOLDS = (0.10, 0.20, 0.25, 0.30, 0.38, 0.45, 0.50, 0.60, 0.70)


def frame_offset(name: str) -> int | None:
    """Seconds from the first visible smoke, read from a FIgLib file name (None if absent)."""
    m = OFFSET.search(name)
    return int(m.group(1)) if m else None


def camera_of(sequence: str) -> str:
    """Camera of a FIgLib sequence folder, e.g. "20240625_OtayFire_om-s-mobo-c" -> "om-s-mobo-c"."""
    sequence = re.sub(r"\.\d+$", "", sequence)  # some archives end with ".HHMMSS"
    m = CAMERA.search(sequence)
    if m:
        return m.group(1)
    return sequence.rsplit("_", 1)[-1] if "_" in sequence else "unknown"


def sequences_from_manifest(manifest_csv: Path, split: str) -> set[str]:
    """Read sequence names for one split (`train`, `val`, or `test`) from an M1 split manifest CSV.

    Compatible with Role B's `temporal_split_sequences.csv` (`sequence_id`, `split`).
    """
    with Path(manifest_csv).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        seq_col = "sequence_id" if "sequence_id" in cols else ("sequence" if "sequence" in cols else None)
        if seq_col is None or "split" not in cols:
            raise ValueError(
                f"Manifest {manifest_csv} must contain 'split' and 'sequence_id' (or 'sequence') columns"
            )
        selected = {
            row[seq_col].strip()
            for row in reader
            if row.get("split", "").strip().lower() == split.lower() and row.get(seq_col, "").strip()
        }
    if not selected:
        raise ValueError(f"No sequences found for split '{split}' in {manifest_csv}")
    return selected


def list_frames(root: Path, sequences: set[str] | None = None) -> list[dict]:
    """One record per labelled frame: sequence (folder name), path, offset, smoke label.

    `sequences`: keep only these folders (e.g. the validation list agreed with role B).
    """
    frames = []
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        if sequences is not None and path.parent.name not in sequences:
            continue
        offset = frame_offset(path.name)
        if offset is None:
            continue  # long-duration naming without offset: no label, cannot be scored
        frames.append({"sequence": path.parent.name, "path": path, "offset": offset, "smoke": offset >= 0})
    if not frames:
        raise ValueError(f"No labelled FIgLib frame (<time>_<offset>.jpg) under {root}")
    if sequences is not None:
        missing = sequences - {f["sequence"] for f in frames}
        if missing:
            raise ValueError(f"{len(missing)} listed sequence(s) not found under {root}, e.g. {sorted(missing)[:3]}")
    return frames


def score_frames(frames: list[dict], predict, log_every: int = 500) -> tuple[list[dict], list[dict]]:
    """Best box confidence of every frame (0.0 when the detector finds nothing), and its boxes.

    `predict(path) -> list[Detection]` keeps this function independent of YOLO / SAHI (testable).
    Returns (rows for the CSV, one record per frame with all its boxes for the JSONL).
    """
    rows, boxes, start = [], [], time.time()
    for i, f in enumerate(frames, 1):
        detections = predict(f["path"])
        rows.append({"sequence": f["sequence"], "file": f["path"].name, "offset": f["offset"],
                     "smoke": f["smoke"], "max_conf": max((d.confidence for d in detections), default=0.0),
                     "n_boxes": len(detections)})
        # [x1, y1, x2, y2, score]: whole pixels and 3 decimals are enough, and keep the file small
        boxes.append({"sequence": f["sequence"], "file": f["path"].name, "offset": f["offset"], "smoke": f["smoke"],
                      "boxes": [[*(round(float(v)) for v in d.box), round(float(d.confidence), 3)]
                                for d in detections]})
        if log_every and i % log_every == 0:
            print(f"{i}/{len(frames)} frames | {(time.time() - start) / i * 1000:.0f} ms per frame", flush=True)
    return rows, boxes


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def summarize(rows: list[dict], threshold: float) -> dict:
    """Frame-level and sequence-level metrics at one confidence threshold."""
    hit = [r["max_conf"] >= threshold for r in rows]
    tp = sum(h and r["smoke"] for h, r in zip(hit, rows))
    fp = sum(h and not r["smoke"] for h, r in zip(hit, rows))
    pos = sum(r["smoke"] for r in rows)
    neg = len(rows) - pos
    fn, tn = pos - tp, neg - fp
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
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": _ratio(fp, neg),
            "sequences": n_seq, "sequences_detected": _ratio(detected, n_seq),
            "median_ttd_min": round(statistics.median(ttd), 2) if ttd else None,
            "sequences_with_false_alarm": _ratio(false_alarm, n_seq)}


def per_sequence(rows: list[dict], threshold: float) -> list[dict]:
    """One line per sequence: how often it raises a false alarm, and when it first sees the smoke."""
    by_seq: dict[str, list[dict]] = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)
    out = []
    for seq, items in sorted(by_seq.items()):
        before = [r for r in items if not r["smoke"]]
        after = sorted(r["offset"] for r in items if r["smoke"] and r["max_conf"] >= threshold)
        flagged = sum(r["max_conf"] >= threshold for r in before)
        out.append({"sequence": seq, "camera": camera_of(seq), "threshold": threshold,
                    "frames_before": len(before), "flagged_before": flagged,
                    "flagged_before_share": _ratio(flagged, len(before)),
                    "frames_after": sum(r["smoke"] for r in items),
                    "detected": bool(after), "ttd_min": round(after[0] / 60, 2) if after else None})
    return out


def per_camera(sequences: list[dict]) -> list[dict]:
    """False alarms aggregated by camera (worst first): where a mask or hard negatives are needed."""
    cams: dict[str, dict] = {}
    for s in sequences:
        c = cams.setdefault(s["camera"], {"camera": s["camera"], "sequences": 0, "frames_before": 0,
                                          "flagged_before": 0, "sequences_with_false_alarm": 0})
        c["sequences"] += 1
        c["frames_before"] += s["frames_before"]
        c["flagged_before"] += s["flagged_before"]
        c["sequences_with_false_alarm"] += s["flagged_before"] > 0
    for c in cams.values():
        c["false_positive_rate"] = _ratio(c["flagged_before"], c["frames_before"])
    return sorted(cams.values(), key=lambda c: (-(c["false_positive_rate"] or 0), c["camera"]))


def mode_name(no_tiling: bool, tile_size: int = 640, overlap: float = 0.2, global_pass: bool = True) -> str:
    """Name of an inference setting, used in every output file name ("sahi" = the v1 default)."""
    if no_tiling:
        return "full_frame"
    if (tile_size, round(overlap, 2), global_pass) == (640, 0.2, True):
        return "sahi"
    return f"sahi_t{tile_size}_o{round(overlap * 100)}" + ("" if global_pass else "_noglobal")


def write_boxes(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def read_boxes(path: Path) -> list[dict]:
    """Reload the saved boxes (offline rules: static-box filter, camera masks, hard-negative mining)."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
    parser.add_argument("--tile-size", type=int, default=640, help="SAHI tile side in pixels")
    parser.add_argument("--overlap", type=float, default=0.2, help="SAHI tile overlap ratio")
    parser.add_argument("--no-global", action="store_true", help="SAHI tiles only, without the full-frame pass")
    parser.add_argument("--sequences", type=Path, help="text file, one sequence folder name per line")
    parser.add_argument("--manifest", type=Path, help="M1 split manifest CSV (e.g. temporal_split_sequences.csv)")
    parser.add_argument("--manifest-split", default="test", choices=("train", "val", "test"),
                        help="split column value to select when --manifest is given")
    parser.add_argument("--set-name", default="test 2024-2026", help="which FIgLib split is scored (for the report)")
    parser.add_argument("--report-threshold", type=float, default=0.38, help="threshold of the per-sequence table")
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--limit", type=int, default=0, help="score only the first N frames (smoke test)")
    parser.add_argument("--out", type=Path, default=Path("artifacts/m2_figlib"))
    args = parser.parse_args()
    if args.sequences and args.manifest:
        parser.error("Use either --sequences or --manifest, not both")
    if not args.weights.is_file():
        parser.error(f"Weights do not exist: {args.weights}")
    if min(args.thresholds + [args.report_threshold]) < args.conf_floor:
        parser.error("Every threshold must be >= --conf-floor (lower scores are not recorded)")
    if not 0 <= args.overlap < 1:
        parser.error("--overlap must be in [0, 1)")

    import numpy as np
    from PIL import Image, UnidentifiedImageError

    from src.detection.detector import SmokeDetector

    wanted = None
    if args.manifest:
        wanted = sequences_from_manifest(args.manifest, args.manifest_split)
    elif args.sequences:
        wanted = {line.strip() for line in args.sequences.read_text(encoding="utf-8").splitlines() if line.strip()}
    frames = list_frames(args.frames, wanted)
    if args.limit:
        frames = frames[: args.limit]
    detector = SmokeDetector(args.weights, conf=args.conf_floor, slice_size=args.tile_size, overlap=args.overlap,
                             use_tiling=not args.no_tiling, global_pass=not args.no_global, device=args.device)
    def _readable(p):
        try:
            with Image.open(p) as im:
                im.verify()
            return True
        except (UnidentifiedImageError, OSError):
            return False

    bad = {f["path"] for f in frames if not _readable(f["path"])}
    if bad:
        print(f"Skipping {len(bad)} unreadable frame(s):", *sorted(map(str, bad)), sep="\n  ", flush=True)
        frames = [f for f in frames if f["path"] not in bad]

    rows, boxes = score_frames(frames, lambda p: detector.predict(np.asarray(Image.open(p).convert("RGB"))))

    mode = mode_name(args.no_tiling, args.tile_size, args.overlap, not args.no_global)
    write_rows(rows, args.out / f"figlib_frames_{mode}.csv")
    write_boxes(boxes, args.out / f"figlib_boxes_{mode}.jsonl")
    sequences = per_sequence(rows, args.report_threshold)
    write_rows(sequences, args.out / f"figlib_sequences_{mode}.csv")
    result = {"weights": str(args.weights.resolve()), "frames_root": str(args.frames), "inference": mode,
              "tile_size": None if args.no_tiling else args.tile_size,
              "overlap": None if args.no_tiling else args.overlap,
              "global_pass": None if args.no_tiling else not args.no_global,
              "conf_floor": args.conf_floor, "figlib_set": args.set_name,
              "label_rule": "offset < 0 no smoke, offset >= 0 smoke; frame detected if any box >= threshold",
              "by_threshold": [summarize(rows, t) for t in sorted(args.thresholds)],
              "report_threshold": args.report_threshold,
              "false_alarms_by_camera": per_camera(sequences)}
    (args.out / f"m2_figlib_{mode}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
