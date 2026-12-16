"""Audit received M2 evidence and run a restricted real-example M5 adapter.

Uses supplied scores, not detector reinference; never creates field truth.
"""
import csv,hashlib,json,sys
from collections import deque
from datetime import datetime,timezone
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.geospatial.alert_location import geolocate_alert
from src.geospatial.detection_handoff import normalize_m2_alert as normalize

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m5_mouhib_fairview_20261216'

def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    alert=json.loads((OUT/'m2_alert_bh-n-mobo-c_fairview.json').read_text())
    raw=OUT/alert['frame_file']
    with Image.open(raw) as image:assert list(image.size)==[alert['image_width'],alert['image_height']]==[3072,2048]
    rows=list(csv.DictReader((OUT/'fairview_bh-n_scores.csv').open()))
    assert len(rows)==80
    window=deque(maxlen=3);mismatches=[];ignition_times=set()
    for row in rows:
        score=float(row['score']);assert 0<=score<=1
        epoch=int(row['file'].split('_')[0]);offset=int(row['offset_s']);ignition_times.add(epoch-offset)
        window.append(score>=.38);expected=sum(window)>=2
        if expected!=(row['alert']=='True'):mismatches.append(row['file'])
    assert len(ignition_times)==1 and not mismatches
    first=next(r for r in rows if r['alert']=='True')
    assert first['file']==alert['frame_file'] and int(first['offset_s'])==360
    stamp=datetime.fromtimestamp(int(first['file'].split('_')[0]),timezone.utc).isoformat().replace('+00:00','Z')
    assert stamp==alert['t_first_detection']
    assert abs(float(first['score'])-alert['confidence'])<.0001
    assert json.loads(first['box'])==alert['box']
    pre=[r for r in rows if int(r['offset_s'])<0];assert not any(r['alert']=='True' for r in pre)
    payload=normalize(alert)
    profile=json.loads((ROOT/'artifacts/hpwren/boucher_hill_north_profile.json').read_text())
    meta=dict(camera_id=alert['camera_id'],width=3072,height=2048)
    def terrain_forbidden(*args):raise AssertionError('No terrain access allowed for this restricted example')
    result=geolocate_alert(payload,profile,meta,terrain_forbidden)
    assert result['status']=='bearing_only' and result['location'] is None and result['uncertainty']['geometry'] is None
    assert result['detection_status']=='PENDING_CONFIRMATION' and not result['field_validated']
    dump(OUT/'m5_normalized_request.json',payload);dump(OUT/'m5_bearing_only_response.json',result)
    from fastapi.testclient import TestClient
    from src.api.main import app
    response=TestClient(app).post('/api/v1/m5/geolocate',json=payload)
    assert response.status_code==200,response.text
    actual=response.json();assert actual['status']=='bearing_only' and actual['location'] is None
    dump(OUT/'m5_api_response.json',actual)
    # This is an additive proposal for Role B, not a mutation of the v1 record.
    envelope=dict(source_alert=alert,m5=result,source_alert_unchanged=True,
                  contract_status='proposal_pending_role_b_review',synthetic_detection=False)
    dump(OUT/'integration_envelope_PROPOSAL.json',envelope)
    metrics=json.loads((OUT/'m2_metrics_branch_snapshot.json').read_text())
    expected_hash='219ff762abbb764df85ccb33439055a0b7c1a58e6dea2af33ef267e669e99ec3'
    assert metrics['weights_sha256']==expected_hash and expected_hash in alert['models']['M2']
    assert metrics['test']['dfire_dhash_disjoint']['images']==3262
    report=dict(date='2026-12-16',source='Mouhib supplied ZIP and GitHub branch snapshots',
        original_image_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),scores=80,
        pre_ignition_frames=len(pre),pre_ignition_alerts=0,rule_mismatches=mismatches,
        rule='score >= 0.38 in at least 2 of last 3 rows; no spatial-consistency audit',
        first_alert_timestamp=stamp,delay_seconds=360,metrics_weight_hash=expected_hash,
        dfire_dhash_disjoint=metrics['test']['dfire_dhash_disjoint'],
        api_testclient_status=response.status_code,m5_status=actual['status'],
        hypothetical_bearing_degrees=actual['azimuth_degrees'],hypothetical_elevation_degrees=actual['elevation_degrees'],
        human_status_preserved=actual['detection_status'],accepted_field_reference=False,
        notes=['Scores audited as supplied, weights/detector were not re-executed',
          'Fixed-grid tile references 62/63 are compatible with no tiled inference; no inverse transform needed',
          'Two evidence frame names are supplied but their JPEG files are absent from this ZIP',
          'Bottom-box heuristic is unreviewed; plume emergence over ridge is not ground ignition',
          '2026 calibration cannot be claimed valid for 2022 without independent pose evidence',
          'Direction is hypothetical, not a measured accurate azimuth',
          'No M3 aggregate F1/mean time-to-detection/false-alarms-per-camera-day claim from one validation sequence',
          'No full Role B dashboard integration or M5 acceptance claimed'])
    dump(OUT/'review.json',report)
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
