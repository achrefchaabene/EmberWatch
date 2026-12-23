"""Unit tests for the M2/M3 data contract (CDC §8.1)."""

import pytest
from pydantic import ValidationError

from src.detection.contract import DEFAULT_TEMPORAL_MODEL, Detection, box_to_tiles, build_alert


def test_box_must_be_ordered():
    # x2 <= x1 is not a valid box
    with pytest.raises(ValidationError):
        Detection(box=[100, 10, 50, 40], confidence=0.9)


def test_tiles_align_with_m3_1536x1024_256px_grid():
    # Direct M3 reference canvas (1536x1024 -> 6x4 tiles of 256 px): row 1, col 0 -> tile 6
    assert box_to_tiles([0, 256, 256, 512], image_w=1536, image_h=1024) == [6]
    # Scaled frame (1000x600 -> 1536x1024): box [300, 10, 500, 100] maps to cols 1-2 on row 0
    assert box_to_tiles([300, 10, 500, 100], image_w=1000, image_h=600) == [1, 2]
    # Box crossing row 0 -> row 1 boundary (y=150 maps to 256 on 1024) spans tiles [1, 2, 7, 8]
    assert box_to_tiles([300, 140, 500, 170], image_w=1000, image_h=600) == [1, 2, 7, 8]
    # Full tower panorama (3072x2048) bottom-right corner maps to tile 23
    assert box_to_tiles([2600, 1600, 3072, 2048], image_w=3072, image_h=2048) == [23]


def test_no_detection_no_alert():
    assert build_alert([], "CAM-03", 1000, 600, "yolo-smoke@test") is None


def test_alert_uses_strongest_box_and_contract_fields():
    dets = [Detection(box=[0, 0, 10, 10], confidence=0.4), Detection(box=[300, 10, 500, 100], confidence=0.92)]
    alert = build_alert(
        dets,
        "CAM-03",
        1000,
        600,
        "yolo-smoke@test",
        frame_name="t0.jpg",
        timestamp="2024-07-18T16:24:10+00:00",
        degraded_reasons=["night_or_dark_frame"],
    )
    data = alert.model_dump()
    assert data["schema_version"] == "1.0"
    assert data["status"] == "PENDING_CONFIRMATION"  # never auto-confirmed (P1)
    assert data["t_first_detection"] == "2024-07-18T16:24:10Z"
    assert data["box"] == [300.0, 10.0, 500.0, 100.0]
    assert data["confidence"] == 0.92
    assert data["tiles"] == [1, 2]
    assert data["models"] == {"M2": "yolo-smoke@test", "M3": DEFAULT_TEMPORAL_MODEL}
    assert data["evidence_frames"] == ["t0.jpg"]
    assert data["location"] is None  # filled later by M5
    assert data["degraded_mode"] is True
    assert data["degraded_reasons"] == ["night_or_dark_frame"]


@pytest.mark.parametrize(
    "bad_ts",
    ["2024-07-18 16:24:10", "2024-07-18T16:24:10", "2024-07-18T16:24:10+02:00", "not-a-date"],
)
def test_alert_rejects_non_utc_iso8601_timestamp(bad_ts):
    dets = [Detection(box=[10, 10, 50, 50], confidence=0.8)]
    with pytest.raises(ValidationError):
        build_alert(dets, "CAM-03", 1000, 600, "yolo-smoke@test", timestamp=bad_ts)
