"""API tests for /api/v1/detect with a fake detector (no weights, no GPU needed)."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import detection_routes
from src.api.detection_routes import get_detector
from src.api.main import app
from src.detection.contract import Detection


class FakeDetector:
    """Returns one fixed smoke box, or nothing."""

    model_version = "yolo-smoke@fake"

    def __init__(self, found: bool) -> None:
        self.found = found

    def predict(self, frame):
        return [Detection(box=[300, 10, 500, 100], confidence=0.9)] if self.found else []


def _png(w=1000, h=600, color=(120, 140, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_with_exif_orientation(w=600, h=1000, orientation=6, color=(120, 140, 160)) -> bytes:
    buf = io.BytesIO()
    im = Image.new("RGB", (w, h), color)
    exif = im.getexif()
    exif[274] = orientation  # 6 = 90 deg CW -> transposed becomes 1000x600 landscape
    im.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _client(found: bool) -> TestClient:
    app.dependency_overrides[get_detector] = lambda: FakeDetector(found)
    return TestClient(app)


@pytest.fixture(autouse=True)
def _fresh_rule():
    # The alert rule keeps per-camera memory between requests: start each test clean.
    detection_routes._rule.reset()
    detection_routes._last_frames.clear()
    yield


def test_detect_creates_pending_alert_on_second_frame():
    client = _client(found=True)

    def post(name):
        return client.post(
            "/api/v1/detect", files={"image": (name, _png(), "image/png")}, data={"camera_id": "CAM-03"}
        )

    first = post("t0.png").json()
    assert first["alert"] is None and first["rule"]["hit"] and not first["rule"]["active"]
    assert first["degraded_mode"] is False and first["degraded_reasons"] == []
    r = post("t1.png")
    assert r.status_code == 200
    body = r.json()
    assert body["image_size"] == [1000, 600]
    assert body["rule"]["new_alert"] and body["rule"]["rule"]["k"] == 2
    assert body["alert"]["status"] == "PENDING_CONFIRMATION"
    assert body["alert"]["camera_id"] == "CAM-03"
    assert body["alert"]["tiles"] == [1, 2]
    assert body["alert"]["evidence_frames"] == ["t0.png", "t1.png"]
    assert body["alert"]["models"] == {
        "M2": "yolo-smoke@fake",
        "M3": "persistence_2of3_hysteresis_10m",
    }
    assert body["alert"]["degraded_mode"] is False
    assert client.get("/api/v1/alerts").json()[0]["alert_id"] == body["alert"]["alert_id"]
    # Same plume on the next frame: no second alert (one alert per episode).
    assert post("t2.png").json()["alert"] is None


def test_detect_dark_frame_sets_degraded_mode_without_crashing():
    client = _client(found=True)
    dark = _png(color=(15, 15, 20))
    r1 = client.post("/api/v1/detect", files={"image": ("n0.png", dark, "image/png")}, data={"camera_id": "CAM-NIGHT"})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["degraded_mode"] is True and "night_or_dark_frame" in b1["degraded_reasons"]
    r2 = client.post("/api/v1/detect", files={"image": ("n1.png", dark, "image/png")}, data={"camera_id": "CAM-NIGHT"})
    b2 = r2.json()
    assert b2["alert"]["degraded_mode"] is True
    assert "night_or_dark_frame" in b2["alert"]["degraded_reasons"]


def test_detect_exif_rotated_and_portrait_aspect_flags_degraded_mode():
    client = _client(found=False)
    # EXIF orientation=6 rotates 600x1000 -> 1000x600 landscape and flags exif_rotated
    r = client.post(
        "/api/v1/detect",
        files={"image": ("rot.jpg", _jpeg_with_exif_orientation(600, 1000, orientation=6), "image/jpeg")},
        data={"camera_id": "CAM-ROT"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["image_size"] == [1000, 600]
    assert body["degraded_mode"] is True and "exif_rotated" in body["degraded_reasons"]
    assert "unexpected_aspect" not in body["degraded_reasons"]

    # Portrait image without EXIF rotation flags unexpected_aspect
    r_port = client.post(
        "/api/v1/detect",
        files={"image": ("port.png", _png(w=400, h=800), "image/png")},
        data={"camera_id": "CAM-PORT"},
    )
    assert r_port.status_code == 200
    assert "unexpected_aspect" in r_port.json()["degraded_reasons"]


def test_detect_propagates_frame_gap_and_prevents_stale_alert():
    client = _client(found=True)
    r1 = client.post(
        "/api/v1/detect",
        files={"image": ("f0.png", _png(), "image/png")},
        data={"camera_id": "CAM-GAP", "timestamp": "2024-07-01T10:00:00Z"},
    )
    assert r1.status_code == 200 and r1.json()["alert"] is None
    r2 = client.post(
        "/api/v1/detect",
        files={"image": ("f1.png", _png(), "image/png")},
        data={"camera_id": "CAM-GAP", "timestamp": "2024-07-01T12:00:00Z"},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["alert"] is None
    assert b2["degraded_mode"] is True and "frame_gap" in b2["degraded_reasons"]


def test_detect_without_smoke_returns_no_alert():
    r = _client(found=False).post("/api/v1/detect", files={"image": ("t.png", _png(), "image/png")})
    assert r.status_code == 200 and r.json()["alert"] is None


def test_detect_rejects_non_image():
    r = _client(found=True).post("/api/v1/detect", files={"image": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_detect_rejects_non_image_after_ultralytics_import():
    # Regression: Ultralytics patches PIL.Image.open; a bad file must still give 400, not 500.
    pytest.importorskip("ultralytics")
    import ultralytics  # noqa: F401  (import applies the patch)

    r = _client(found=True).post("/api/v1/detect", files={"image": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_forecast_routes_still_work():
    # M6 (Achref) endpoints must be unaffected by the M2 router.
    assert _client(found=True).get("/health").json() == {"status": "ok"}
