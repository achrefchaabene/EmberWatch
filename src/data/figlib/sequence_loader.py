"""Validated TRAIN frame loading for temporal preprocessing."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import csv

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FrameRecord:
    sequence_id: str
    filename: str
    timestamp: datetime
    relative_seconds: int
    width: int
    height: int
    path: Path
    smoke_label: int | None


def parse_smoke_label(value):
    """Missing annotation remains unknown."""
    if value is None or not str(value).strip():
        return None

    value = str(value).strip().lower()

    if value in {"true", "1"}:
        return 1

    if value in {"false", "0"}:
        return 0

    raise ValueError("Invalid smoke label")


def build_records(rows, image_root):
    """Build immutable, chronologically ordered TRAIN records."""
    root = Path(image_root).resolve(strict=True)

    if not root.is_dir():
        raise ValueError("Image root must be a directory")

    records = []
    identities = set()

    for row in rows:
        if row.get("split") != "train":
            raise ValueError("Only historical TRAIN is allowed")

        sid = row["sequence_id"]
        filename = row["filename"]

        for value in (sid, filename):
            if (
                not value
                or value in {".", ".."}
                or any(c in value for c in "/\\:")
            ):
                raise ValueError("Invalid image identity")

        key = (sid, filename)

        if key in identities:
            raise ValueError("Duplicate frame identity")

        identities.add(key)

        expected = f"{sid}/{filename}"

        if row["image_path"] != expected:
            raise ValueError("Image path and identity mismatch")

        path = (root / expected).resolve(strict=True)

        if not path.is_relative_to(root):
            raise ValueError("Image path outside root")

        if not path.is_file():
            raise ValueError("Image is not a file")

        timestamp = datetime.fromisoformat(row["timestamp_utc"])

        if (
            timestamp.tzinfo is None
            or timestamp.utcoffset() != timedelta(0)
        ):
            raise ValueError("UTC timestamp required")

        timestamp = timestamp.astimezone(timezone.utc)

        width = int(row["width"])
        height = int(row["height"])

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions")

        records.append(
            FrameRecord(
                sequence_id=sid,
                filename=filename,
                timestamp=timestamp,
                relative_seconds=int(row["relative_seconds"]),
                width=width,
                height=height,
                path=path,
                smoke_label=parse_smoke_label(row.get("smoke_present")),
            )
        )

    if not records:
        raise ValueError("No TRAIN frames available")

    records.sort(key=lambda r: (r.sequence_id, r.timestamp))

    previous = None

    for record in records:
        if previous and previous.sequence_id == record.sequence_id:
            dt = (record.timestamp - previous.timestamp).total_seconds()
            ds = record.relative_seconds - previous.relative_seconds

            if dt <= 0 or dt != ds:
                raise ValueError("Invalid temporal alignment")

        previous = record

    return records


def read_train_manifest(manifest_path, image_root):
    """Select historical TRAIN metadata only."""
    with Path(manifest_path).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = [
            r for r in csv.DictReader(f)
            if r["split"] == "train"
        ]

    return build_records(rows, image_root)


def load_rgb_frame(record, target_size=None):
    """Return RGB uint8 CHW pixels; optional explicit bilinear resize."""
    with Image.open(record.path) as image:
        if image.size != (record.width, record.height):
            raise ValueError("Manifest dimensions mismatch")

        rgb = image.convert("RGB")

        if target_size is not None:
            rgb = rgb.resize(
                target_size,
                resample=Image.Resampling.BILINEAR,
            )

        return np.asarray(
            rgb, dtype=np.uint8
        ).transpose(2, 0, 1).copy()
