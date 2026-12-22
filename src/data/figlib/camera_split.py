"""Provisional station-held-out split within historical TRAIN."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path


HOLDOUT_GROUPS = frozenset({"69bravo", "sjh", "smer", "tp"})
DEV_GROUPS = frozenset({"cp", "hp", "rm", "syp"})

OUTPUT_FIELDS = {
    "station_group",
    "camera_split_exclusion_reason",
    "camera_pilot_split",
}


def station_group(camera_base):
    """Conservative provisional grouping, not verified physical identity."""
    if not isinstance(camera_base, str) or not camera_base.strip():
        raise ValueError("Missing camera_base")

    prefix = camera_base.strip().casefold().split("-")[0]

    if not prefix:
        raise ValueError("Invalid camera_base")

    return "lo_mlo" if prefix in {"lo", "mlo"} else prefix


def build_camera_split(
    rows,
    holdout_groups=HOLDOUT_GROUPS,
    dev_groups=DEV_GROUPS,
):
    """Preserve original TRAIN and exclude overlapping event days."""
    data = [dict(row) for row in rows]

    if not data:
        raise ValueError("Empty dataset")

    holdout_groups = set(holdout_groups)
    dev_groups = set(dev_groups)

    if not holdout_groups or not dev_groups:
        raise ValueError("Empty reserved station groups")

    if holdout_groups & dev_groups:
        raise ValueError("Station group conflict")

    seen = set()

    for row in data:
        if row.get("split") != "train":
            raise ValueError("Only historical TRAIN is allowed")

        if OUTPUT_FIELDS & row.keys():
            raise ValueError("Camera split fields already exist")

        sid = row.get("sequence_id", "")

        if not isinstance(sid, str) or not sid.strip() or sid in seen:
            raise ValueError("Missing or duplicate sequence_id")

        seen.add(sid)

        day = row.get("event_day", "")

        if not isinstance(day, str) or len(day) != 8 or not day.isdigit():
            raise ValueError("Invalid event_day")

        datetime.strptime(day, "%Y%m%d")

        row["station_group"] = station_group(row.get("camera_base"))

    available = {r["station_group"] for r in data}

    if not (holdout_groups | dev_groups) <= available:
        raise ValueError("Unknown reserved station group")

    holdout_days = {
        r["event_day"] for r in data
        if r["station_group"] in holdout_groups
    }

    dev_days = {
        r["event_day"] for r in data
        if r["station_group"] in dev_groups
        and r["event_day"] not in holdout_days
    }

    for row in data:
        group = row["station_group"]
        day = row["event_day"]
        reason = ""

        if group in holdout_groups:
            split = "CAMERA_HOLDOUT"
        elif day in holdout_days:
            split = "EXCLUDED"
            reason = "HOLDOUT_EVENT_DAY_OVERLAP"
        elif group in dev_groups:
            split = "CAMERA_DEV"
        elif day in dev_days:
            split = "EXCLUDED"
            reason = "DEV_EVENT_DAY_OVERLAP"
        else:
            split = "CAMERA_FIT"

        row["camera_split_exclusion_reason"] = reason
        row["camera_pilot_split"] = split

    partitions = {
        name: [
            r for r in data
            if r["camera_pilot_split"] == name
        ]
        for name in (
            "CAMERA_FIT",
            "CAMERA_DEV",
            "CAMERA_HOLDOUT",
        )
    }

    if not all(partitions.values()):
        raise ValueError("Empty retained partition")

    for a, b in combinations(partitions, 2):
        for field in ("station_group", "event_day", "sequence_id"):
            left = {r[field] for r in partitions[a]}
            right = {r[field] for r in partitions[b]}

            if left & right:
                raise ValueError(f"Cross-partition overlap: {field}")

    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expect-source-sha256")

    args = parser.parse_args()

    source_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()

    if args.expect_source_sha256:
        if source_hash != args.expect_source_sha256.lower():
            raise ValueError("Source SHA256 mismatch")

    if args.output.exists():
        raise FileExistsError(args.output)

    with args.input.open(encoding="utf-8-sig", newline="") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r["split"] == "train"
        ]

    result = build_camera_split(rows)

    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)

    print(dict(Counter(r["camera_pilot_split"] for r in result)))
    print("SHA256:", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
