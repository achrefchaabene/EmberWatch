"""Regression tests ensuring invalid timestamps do not mutate AlertRule state."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import detection_routes as routes
from src.api.main import app
from src.api.review_store import ReviewStore, get_review_store
from src.detection.contract import Detection


@pytest.mark.parametrize(
    "bad_timestamp",
    ["not-a-date", "2024-07-01T10:00:00", "2024-07-01T10:00:00+01:00"],
)
def test_invalid_timestamp_cannot_mutate_alert_rule(tmp_path, bad_timestamp):
    class Detector:
        model_version = "review-fixture"

        def predict(self, frame):
            return [Detection(box=[10, 10, 50, 50], confidence=0.9)]

    buf = io.BytesIO()
    Image.new("RGB", (100, 60), (140, 140, 140)).save(buf, format="PNG")
    previous = dict(app.dependency_overrides)
    app.dependency_overrides[routes.get_detector] = lambda: Detector()
    app.dependency_overrides[get_review_store] = lambda: ReviewStore(tmp_path / "review.sqlite3")
    routes._rule.reset()
    routes._last_frames.clear()
    try:
        client = TestClient(app, raise_server_exceptions=False)

        def send(stamp: str):
            return client.post(
                "/api/v1/detect",
                files={"image": ("frame.png", buf.getvalue(), "image/png")},
                data={"camera_id": "UTC-GUARD", "timestamp": stamp},
            )

        assert send(bad_timestamp).status_code == 422
        assert "UTC-GUARD" not in routes._rule.cameras
        assert send("2024-07-01T10:01:00Z").json()["alert"] is None
        good = send("2024-07-01T10:02:00Z")
        assert good.status_code == 200
        assert good.json()["alert"]["status"] == "PENDING_CONFIRMATION"
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)
        routes._rule.reset()
        routes._last_frames.clear()
