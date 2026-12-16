"""Exercise the local demo contract without training or downloading datasets."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from src.api.main import app

ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'artifacts/demo_20261215';out.mkdir(exist_ok=True)
    client=TestClient(app);checks=[]
    for url in ['/', '/health','/m5-alert','/m5-hpwren','/m5-simulation',
                '/api/v1/forecast/tunisia/latest','/api/v1/forecast/tunisia/alerts',
                '/api/v1/forecast/tunisia/manifest','/api/v1/tunisia/boundary']:
        response=client.get(url);assert response.status_code==200,(url,response.text[:200])
        checks.append({'method':'GET','url':url,'status_code':response.status_code})
    forecast=client.get('/api/v1/forecast/tunisia/latest').json()
    payload=json.loads((ROOT/'artifacts/role_c_completion/synthetic_detection.json').read_text())
    response=client.post('/api/v1/m5/geolocate',json=payload);assert response.status_code==200,response.text
    location=response.json();assert location['field_validated'] is False
    assert location['uncertainty']['confidence_level'] is None
    checks.append({'method':'POST','url':'/api/v1/m5/geolocate','case':'synthetic software fixture',
                   'status_code':200,'result_status':location['status']})
    for key,value in [('camera_id','unsupported-camera'),('smoke_base_pixel',None)]:
        invalid={**payload,key:value};response=client.post('/api/v1/m5/geolocate',json=invalid)
        assert response.status_code==400,response.text
        checks.append({'method':'POST','url':'/api/v1/m5/geolocate','case':'reject '+key,'status_code':400})
    result={'date':'2026-12-15','checks_passed':len(checks),'checks':checks,
        'forecast_source_date':forecast.get('source_date'),'forecast_target_date':forecast.get('forecast_for'),
        'forecast_model':forecast.get('model_artifact'),'model_training_performed':False,
        'field_validated':False,'check_scope':'FastAPI TestClient software checks, not live HTTP or field evaluation',
        'detection_fixture_sha256':hashlib.sha256((ROOT/'artifacts/role_c_completion/synthetic_detection.json').read_bytes()).hexdigest()}
    (out/'api_checks.json').write_text(json.dumps(result,indent=2))
    (out/'synthetic_m5_response.json').write_text(json.dumps(location,indent=2))
    print(json.dumps(result))

if __name__=='__main__':main()
