import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.figlib.sequence_loader import (
    read_train_manifest,
    load_rgb_frame,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare and verify the M1 camera pilot for M3"
    )

    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--camera-manifest", type=Path, required=True)
    parser.add_argument("--m3-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    require(
        not args.output.exists(),
        "Output already exists"
    )

    source_hashes = {
        str(path): sha256(path)
        for path in (
            args.manifest,
            args.camera_manifest,
            args.m3_source
        )
    }

    with args.camera_manifest.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        assignments = {
            r["sequence_id"]: r
            for r in csv.DictReader(f)
        }

    with args.manifest.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    require(bool(rows), "Empty manifest")

    metadata = {
        (r["sequence_id"], r["filename"]): r
        for r in rows
    }

    require(
        len(metadata) == len(rows),
        "Duplicate image identities"
    )

    for row in rows:
        sid = row["sequence_id"]

        require(
            row["split"].lower() == "train",
            "Non-TRAIN source forbidden"
        )

        require(
            row["camera_pilot_split"] in {
                "CAMERA_FIT",
                "CAMERA_DEV",
                "CAMERA_HOLDOUT"
            },
            "Invalid pilot split"
        )

        require(
            assignments[sid]["camera_pilot_split"]
            == row["camera_pilot_split"],
            "Frozen split mismatch"
        )

        require(
            assignments[sid]["station_group"]
            == row["station_group"],
            "Station mismatch"
        )

    spec = importlib.util.spec_from_file_location(
        "emberwatch_m3_preparation",
        args.m3_source
    )

    m3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m3)

    require(
        (m3.H, m3.W, m3.TILE, m3.N_TILES)
        == (1024, 1536, 256, 24),
        "Unexpected M3 geometry"
    )

    frames = list(
        read_train_manifest(
            args.manifest,
            args.images_root
        )
    )

    require(
        len(frames) == len(rows),
        "Frame count mismatch"
    )

    ordered = [
        metadata[(r.sequence_id, r.filename)]
        for r in frames
    ]

    sequence_ids = [
        r["sequence_id"]
        for r in ordered
    ]

    windows = m3.causal_windows(sequence_ids, 5)

    count = len(frames)

    require(
        tuple(windows.shape) == (count, 5),
        "Invalid window shape"
    )

    samples = []
    tile_count = 0
    padded = 0
    start = 0

    for i, frame in enumerate(frames):

        row = ordered[i]
        sid = row["sequence_id"]

        image_path = args.images_root / row["image_path"]

        require(
            sha256(image_path) == row["image_sha256"],
            "Image hash mismatch"
        )

        rgb = load_rgb_frame(
            frame,
            target_size=(1536, 1024)
        )

        tensor = torch.from_numpy(
            rgb.copy()
        ).unsqueeze(0)

        tiles = m3.frame_to_tiles(tensor)

        require(
            tuple(tiles.shape) == (24, 3, 256, 256),
            "Invalid tile shape"
        )

        for j in range(24):
            gy, gx = divmod(j, 6)
            y, x = gy * 256, gx * 256

            require(
                torch.equal(
                    tiles[j],
                    tensor[0, :, y:y+256, x:x+256]
                ),
                "Incorrect tile content"
            )

        tile_count += 24

        if i == 0 or sid != sequence_ids[i-1]:
            start = i

        indices = windows[i].tolist()

        require(
            indices == [
                max(start, i-4+j)
                for j in range(5)
            ],
            "Invalid causal window"
        )

        current_time = datetime.fromisoformat(
            row["timestamp_utc"]
        )

        for idx in indices:

            require(
                0 <= idx <= i,
                "Future frame access"
            )

            require(
                sequence_ids[idx] == sid,
                "Cross-sequence window"
            )

            require(
                ordered[idx]["camera_pilot_split"]
                == row["camera_pilot_split"],
                "Cross-split window"
            )

            require(
                datetime.fromisoformat(
                    ordered[idx]["timestamp_utc"]
                ) <= current_time,
                "Future timestamp"
            )

        padding = len(set(indices)) < 5
        padded += int(padding)

        samples.append({
            "sequence_id": sid,
            "filename": row["filename"],
            "camera_pilot_split": row["camera_pilot_split"],
            "timestamp_utc": row["timestamp_utc"],
            "image_sha256": row["image_sha256"],
            "smoke_present": row["smoke_present"] or None,
            "tile_count": 24,
            "window_indices": indices,
            "window_filenames": [
                ordered[idx]["filename"]
                for idx in indices
            ],
            "padded": padding,
        })

        require(
            sha256(image_path) == row["image_sha256"],
            "Original image modified"
        )

        print(f"[PASS] {i+1}/{count} | {sid}", flush=True)

    for path, digest in source_hashes.items():
        require(
            sha256(Path(path)) == digest,
            "Source file modified"
        )

    report = {
        "status": "PASS",
        "frames": count,
        "sequences": len(set(sequence_ids)),
        "tiles": tile_count,
        "windows": len(samples),
        "padded_windows": padded,
        "full_windows": count-padded,
        "split_distribution": dict(Counter(
            r["camera_pilot_split"] for r in ordered
        )),
        "source_hashes": source_hashes,
        "model_training": False,
        "new_inference": False,
        "test_predictions_accessed": False,
        "samples": samples,
    }

    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== FINAL SUMMARY ===")
    print(json.dumps({
        k: v for k, v in report.items()
        if k != "samples"
    }, indent=2))
    print(f"Output: {args.output}")
    print("M1 REPRODUCIBLE PREPARATION: PASS")


if __name__ == "__main__":
    main()
