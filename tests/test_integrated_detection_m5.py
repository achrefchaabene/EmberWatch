"""Transport acceptance test: fake detector, real API routes, no field claim."""
from pathlib import Path
from fastapi.testclient import TestClient
from src.api.main import app
from src.api import detection_routes
from src.api.detection_routes import get_detector
from src.detection.contract import Detection


def test_detection_alert_enters_m5_without_a_fabricated_ground_position():
    class Detector:
        model_version = 'transport-test-only'

        def predict(self, frame):
            return [Detection(box=[1466., 924.3, 1589.7, 1012.2], confidence=.39)]

    original_overrides = dict(app.dependency_overrides)
    detection_routes._rule.reset()
    detection_routes._last_frames.clear()
    app.dependency_overrides[get_detector] = lambda: Detector()
    try:
        client = TestClient(app)
        image = (Path(__file__).resolve().parents[1] /
                 'artifacts/m5_mouhib_fairview_20261216/1662418149_+00360.jpg').read_bytes()
        for second in [0, 60]:
            response = client.post('/api/v1/detect',
                files={'image': (f'frame_{second}.jpg', image, 'image/jpeg')},
                data={'camera_id': 'bh-n-mobo-c',
                      'timestamp': f'2022-09-05T22:{48 + second // 60}:09Z'})
            assert response.status_code == 200
        detected = response.json()
        alert = detected['alert']
        assert alert['status'] == 'PENDING_CONFIRMATION'
        # M2's base v1 alert has no camera pixel metadata; the adapter must add it.
        width, height = detected['image_size']
        handoff = dict(alert, image_width=width, image_height=height,
                       coordinate_frame='original_image_pixels',
                       smoke_base_px=[1527.8, 1011.3])
        located = client.post('/api/v1/m5/geolocate', json=handoff)
        assert located.status_code == 200
        result = located.json()
        assert result['source_detection'] == handoff
        assert result['status'] == 'bearing_only'
        assert result['location'] is None
        assert result['field_validated'] is False
        assert result['detection_status'] == 'PENDING_CONFIRMATION'
        assert client.get('/api/v1/forecast/tunisia/latest').json()['forecast_type'] == 'historical_replay'
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
        detection_routes._rule.reset()
        detection_routes._last_frames.clear()
