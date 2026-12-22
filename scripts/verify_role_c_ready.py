"""One local acceptance command using installed artifacts; no training/downloads."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from src.api.main import app

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/role_c_ready_20261216'

def main():
    OUT.mkdir(exist_ok=True);client=TestClient(app);checks=[]
    urls=['/','/health','/m5-alert','/m5-hpwren','/m5-simulation',
          '/api/v1/forecast/tunisia/latest','/api/v1/forecast/tunisia/alerts',
          '/api/v1/forecast/tunisia/manifest','/api/v1/forecast/tunisia/raster',
          '/api/v1/tunisia/boundary','/api/v1/m5/examples/fairview','/api/v1/m5/examples/fairview/image']
    for url in urls:
        r=client.get(url);assert r.status_code==200,(url,r.text[:100])
        checks.append(dict(method='GET',url=url,status=200))
    fixture=json.loads((ROOT/'artifacts/role_c_completion/synthetic_detection.json').read_text())
    response=client.post('/api/v1/m5/geolocate',json=fixture);assert response.status_code==200
    assert response.json()['status']=='conditional_ground_location' and not response.json()['field_validated']
    checks.append(dict(case='synthetic geometry fixture',status=200,result='conditional_ground_location'))
    real=client.get('/api/v1/m5/examples/fairview').json()['detection']
    response=client.post('/api/v1/m5/geolocate',json=real);assert response.status_code==200,response.text
    result=response.json();assert result['status']=='bearing_only' and result['location'] is None and result['uncertainty']['geometry'] is None
    assert result['source_detection']==real and result['detection_status']=='PENDING_CONFIRMATION'
    checks.append(dict(case='received Role A v1 alert',status=200,result='bearing_only',original_preserved=True))
    (OUT/'real_m5_api_response.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for key,value in [('camera_id','unknown'),('coordinate_frame','tile_pixels'),('status','AUTO_CONFIRMED')]:
        bad=dict(real,**{key:value});r=client.post('/api/v1/m5/geolocate',json=bad);assert r.status_code==400,r.text
        checks.append(dict(case='reject invalid '+key,status=400))
    forecast=client.get('/api/v1/forecast/tunisia/latest').json()
    assert forecast['source_date']=='2025-08-15' and forecast['forecast_for']=='2025-08-16'
    point=ROOT/'artifacts/wfts_final/fold_0/seed_42/convlstm_d5_bce/best.pt'
    expected='cd1baab0bd62674f5abc8415067e78f5ed07d84e1abd07ecbf8a7c4e16db3d00'
    assert hashlib.sha256(point.read_bytes()).hexdigest()==expected
    report=dict(date='2026-12-16',checks_passed=len(checks),checks=checks,
       forecast_source_date=forecast['source_date'],forecast_target_date=forecast['forecast_for'],
       unchanged_wfts_checkpoint_sha256=expected,
       source_m2_file_sha256=hashlib.sha256((ROOT/'artifacts/m5_mouhib_fairview_20261216/m2_alert_bh-n-mobo-c_fairview.json').read_bytes()).hexdigest(),
       scope='TestClient software acceptance; actual browser load/analyse also observed separately',
       field_validated=False,independent_angular_references=0,independent_ground_references=0,
       model_training_performed=False)
    (OUT/'api_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
