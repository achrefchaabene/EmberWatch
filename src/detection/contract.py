"""Data contract for detections and alerts (Cahier des charges §8 / §8.1).

Conventions (frozen in contract v1):
- time: UTC ISO-8601 for camera frames
- boxes: [x1, y1, x2, y2] in ORIGINAL frame pixels
- ids: camera_id, sequence_id, alert_id (UUID)
- every record carries schema_version and the model version
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = "1.0"
DEFAULT_TEMPORAL_MODEL = "persistence_2of3_hysteresis_10m"

# Fixed tile grid aligned with src/temporal/m3.py (6x4 = 24 tiles of 256 px on 1536x1024).
M3_GRID_W = 1536
M3_GRID_H = 1024
M3_TILE_SIZE = 256

# Alert lifecycle: an alert is NEVER acted on automatically (Responsible-AI principle P1).
AlertStatus = Literal["PENDING_CONFIRMATION", "CONFIRMED", "DISMISSED"]


class Detection(BaseModel):
    """One smoke box found in one frame."""

    box: list[float] = Field(..., description="[x1, y1, x2, y2] in original frame pixels")
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: str = "smoke"

    @field_validator("box")
    @classmethod
    def _check_box(cls, box: list[float]) -> list[float]:
        # A box must have 4 coordinates with x2 > x1 and y2 > y1.
        if len(box) != 4:
            raise ValueError("box must be [x1, y1, x2, y2]")
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box must satisfy x2 > x1 and y2 > y1")
        return [round(float(v), 1) for v in box]


class GeoLocation(BaseModel):
    """Filled by M5 (Achref). Kept optional so M2 can emit alerts before M5 exists."""

    lat: float
    lon: float
    uncertainty_m: float
    method: str = "DEM_RAY"


class Alert(BaseModel):
    """Alert record as specified in CDC §8.1 (M2 + M3 + optional M5)."""

    schema_version: str = SCHEMA_VERSION
    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    camera_id: str
    sequence_id: str | None = None
    t_first_detection: str  # UTC ISO-8601, e.g. 2024-07-18T16:24:10Z
    confidence: float = Field(..., ge=0.0, le=1.0)
    box: list[float]
    tiles: list[int] = Field(default_factory=list)
    evidence_frames: list[str] = Field(default_factory=list)
    bearing_deg: float | None = None  # M5
    elevation_deg: float | None = None  # M5
    location: GeoLocation | None = None  # M5
    status: AlertStatus = "PENDING_CONFIRMATION"
    models: dict[str, str] = Field(default_factory=dict)
    degraded_mode: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)

    @field_validator("t_first_detection")
    @classmethod
    def _check_utc_iso8601(cls, value: str) -> str:
        """Require a valid UTC ISO-8601 timestamp (trailing Z or +00:00)."""
        if not value or "T" not in value:
            raise ValueError("t_first_detection must be a UTC ISO-8601 timestamp (e.g. 2024-07-18T16:24:10Z)")
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 timestamp: {value}") from exc
        if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
            raise ValueError("t_first_detection must be in UTC (Z or +00:00 offset)")
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def utc_now_iso() -> str:
    """Current UTC time in the contract format (seconds precision, trailing Z)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def box_to_tiles(
    box: list[float],
    image_w: int,
    image_h: int,
    tile_size: int = M3_TILE_SIZE,
    grid_w: int = M3_GRID_W,
    grid_h: int = M3_GRID_H,
) -> list[int]:
    """Return the ids of the fixed M3 grid tiles a box overlaps.

    Original-frame pixel coordinates [x1, y1, x2, y2] are mapped onto the 1536x1024
    reference canvas partitioned into a 6x4 row-major grid of 256 px tiles (ids 0..23),
    matching src/temporal/m3.py (CDC M3 tile linkage requirement).
    """
    if image_w <= 0 or image_h <= 0:
        raise ValueError(f"image_w and image_h must be positive, got ({image_w}, {image_h})")
    if tile_size <= 0 or grid_w <= 0 or grid_h <= 0:
        raise ValueError("tile_size, grid_w and grid_h must be positive")

    cols = max(1, -(-grid_w // tile_size))  # ceil division: 6 for 1536 / 256
    x1, y1, x2, y2 = box
    sx = grid_w / image_w
    sy = grid_h / image_h

    gx1 = max(0.0, min(float(grid_w - 1), x1 * sx))
    gy1 = max(0.0, min(float(grid_h - 1), y1 * sy))
    # Subtract a tiny epsilon on the upper edge so a box ending exactly on a tile border
    # (e.g. x2=256) does not spill into the adjacent tile.
    gx2 = max(gx1, min(float(grid_w - 1), x2 * sx - 1e-6))
    gy2 = max(gy1, min(float(grid_h - 1), y2 * sy - 1e-6))

    c1, c2 = int(gx1 // tile_size), int(gx2 // tile_size)
    r1, r2 = int(gy1 // tile_size), int(gy2 // tile_size)
    return [r * cols + c for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]


def build_alert(
    detections: list[Detection],
    camera_id: str,
    image_w: int,
    image_h: int,
    model_version: str,
    temporal_model_version: str = DEFAULT_TEMPORAL_MODEL,
    frame_name: str | None = None,
    timestamp: str | None = None,
    sequence_id: str | None = None,
    degraded_mode: bool = False,
    degraded_reasons: list[str] | None = None,
) -> Alert | None:
    """Turn the detections of one frame into an alert (strongest box), or None."""
    if not detections:
        return None
    best = max(detections, key=lambda d: d.confidence)
    reasons = list(degraded_reasons or [])
    return Alert(
        camera_id=camera_id,
        sequence_id=sequence_id,
        t_first_detection=timestamp or utc_now_iso(),
        confidence=round(best.confidence, 4),
        box=best.box,
        tiles=box_to_tiles(best.box, image_w, image_h),
        evidence_frames=[frame_name] if frame_name else [],
        models={"M2": model_version, "M3": temporal_model_version},
        degraded_mode=degraded_mode or bool(reasons),
        degraded_reasons=reasons,
    )
