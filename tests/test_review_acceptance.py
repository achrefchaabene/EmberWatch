import json
import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.review_store import ReviewStore, get_review_store


@pytest.fixture
def review_client(tmp_path):
    store=ReviewStore(tmp_path/'review.sqlite3')
    app.dependency_overrides[get_review_store]=lambda: store
    try:
        yield TestClient(app),store
    finally:
        app.dependency_overrides.pop(get_review_store,None)


def test_import_decide_reopen_and_persist(review_client):
    client,store=review_client
    original=client.post('/api/v1/review/examples/fairview').json()
    key=original['alert_id'];url=f'/api/v1/review/alerts/{key}'
    assert original['origin']=='received_historical_example'
    assert original['review_status']=='PENDING_CONFIRMATION'
    assert client.get(original['image_url']).headers['content-type']=='image/jpeg'
    request=dict(status='CONFIRMED',reviewer='Recette équipe',reason='Fumée visible, localisation non certifiée',expected_revision=0)
    updated=client.post(url+'/decisions',json=request)
    assert updated.status_code==200
    assert updated.json()['review_status']=='CONFIRMED'
    assert updated.json()['source_detection']==original['source_detection']
    assert len(updated.json()['decisions'])==1
    # A stale browser must not overwrite someone else's decision.
    assert client.post(url+'/decisions',json=dict(request,status='DISMISSED')).status_code==409
    # Re-import does not erase the review.
    assert client.post('/api/v1/review/examples/fairview').json()['revision']==1
    fresh=ReviewStore(store.path).get(key)
    assert fresh['review_status']=='CONFIRMED' and len(fresh['decisions'])==1
    r=client.post(url+'/decisions',json=dict(request,status='PENDING_CONFIRMATION',reason='Relecture demandée',expected_revision=1))
    assert r.status_code==200 and r.json()['revision']==2
    r=client.post(url+'/decisions',json=dict(request,status='DISMISSED',reason='Scénario de test, pas une décision opérationnelle',expected_revision=2))
    assert r.status_code==200 and len(r.json()['decisions'])==3


def test_reject_missing_or_forged_decision_fields(review_client):
    c,_=review_client
    r=c.post('/api/v1/review/examples/fairview').json()
    url=f"/api/v1/review/alerts/{r['alert_id']}/decisions"
    valid=dict(status='CONFIRMED',reviewer='Achref',reason='Test humain',expected_revision=0)
    for delta in [dict(reviewer=' '),dict(reason='  '),dict(reason=' ab '),dict(status='AUTO_CONFIRMED'),dict(expected_revision=True)]:
        assert c.post(url,json=dict(valid,**delta)).status_code==422
    assert c.post('/api/v1/review/alerts/unknown/decisions',json=valid).status_code==404
    assert c.get('/api/v1/review/alerts/unknown/image').status_code==404
    headers={'Origin':'https://unrelated.example','Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type'}
    assert c.options(url,headers=headers).status_code==400


def test_fairview_m5_and_forecast_remain_separate(review_client):
    c,_=review_client
    r=c.post('/api/v1/review/examples/fairview').json()
    m5=c.post('/api/v1/m5/geolocate',json=r['source_detection'])
    assert m5.status_code==200 and m5.json()['location'] is None
    assert m5.json()['field_validated'] is False
    assert c.get('/api/v1/forecast/tunisia/latest').json()['forecast_type']=='historical_replay'
    assert c.get('/forecast').status_code==200
    page=c.get('/').text
    assert 'Décision humaine' in page and 'cas séparé' in page
    assert '≤2° non validés' in page


def test_three_received_evidence_frames_are_exact_and_review_is_unchanged(review_client):
    c,store=review_client
    before=c.post('/api/v1/review/examples/fairview').json()
    result=c.get('/api/v1/review/examples/fairview/evidence')
    assert result.status_code==200
    manifest=result.json()
    frames=manifest['frames']
    assert [f['filename'] for f in frames]==before['source_detection']['evidence_frames']
    assert [f['threshold_hit'] for f in frames]==[False,True,True]
    assert [f['new_alert_replayed_from_scores'] for f in frames]==[False,False,True]
    assert [f['image_timestamp_utc'] for f in frames]==[
        '2022-09-05T22:47:08Z','2022-09-05T22:48:08Z','2022-09-05T22:49:09Z']
    assert manifest['score_replay']['rows']==80
    assert manifest['score_replay']['mismatches_with_received_rolling_trigger_column']==[]
    assert manifest['actual_detector_inference_performed'] is False
    for frame in frames:
        image=c.get(frame['image_url'])
        assert image.status_code==200 and image.headers['content-type']=='image/jpeg'
        assert hashlib.sha256(image.content).hexdigest()==frame['sha256']
        assert (frame['width'],frame['height'])==(3072,2048)
    assert frames[0]['sha256']=='5b89b39bacd80d433f74f72b3d44d8a8c844fc74136d0d8c154f6d4e815872bd'
    assert frames[1]['sha256']=='6b2c9326cdbaca8c07f2061605471cdbebc618e8a46759be0e452e6eedf2c05e'
    assert c.get('/api/v1/review/examples/fairview/evidence/3/image').status_code==404
    assert store.get(before['alert_id'])==before
    assert 'Trois images de preuve Fairview' in c.get('/').text


def test_uploaded_detection_is_archived_with_original_frame(review_client):
    from src.api import detection_routes
    from src.detection.contract import Detection
    class Detector:
        model_version='fake-acceptance-test'
        def predict(self,frame):
            return [Detection(box=[1466,924.3,1589.7,1012.2],confidence=.39)]
    c,store=review_client
    app.dependency_overrides[detection_routes.get_detector]=lambda: Detector()
    detection_routes._rule.reset();detection_routes._last_frames.clear()
    image=(Path(__file__).resolve().parents[1]/'artifacts/m5_mouhib_fairview_20261216/1662418149_+00360.jpg').read_bytes()
    try:
        for stamp in ['2022-09-05T22:48:09Z','2022-09-05T22:49:09Z']:
            result=c.post('/api/v1/detect',files={'image':('frame.jpg',image,'image/jpeg')},data={'camera_id':'bh-n-mobo-c','timestamp':stamp})
            assert result.status_code==200
        saved=store.get(result.json()['alert']['alert_id'])
        assert saved['origin']=='detector_upload'
        assert saved['review_status']=='PENDING_CONFIRMATION'
        assert saved['context']['image_size']==[3072,2048]
        assert saved['source_detection']==result.json()['alert']
        assert store.image(saved['alert_id'])[1]=='image/png'
    finally:
        app.dependency_overrides.pop(detection_routes.get_detector,None)
        detection_routes._rule.reset();detection_routes._last_frames.clear()
