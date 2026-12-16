"""Export calibrated CNN/ConvLSTM historical replay using saved scaling."""
import os
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import sys,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,xarray as xr,tensorflow as tf
from src.data.tunisia_protocol import ROOT,CUBE,FEATURES,arrays,scale,sequences,load_network
from scripts.export_tunisia_geoforecast import cell_polygon

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--date',default='2025-08-15');p.add_argument('--model',choices=['cnn','convlstm'],default='cnn');p.add_argument('--output-dir',type=Path,default=ROOT/'artifacts');a=p.parse_args()
 out=a.output_dir;out.mkdir(parents=True,exist_ok=True);run=ROOT/'artifacts/protocol_v2';c=xr.open_dataset(CUBE);dates=c.valid_time.values.astype('datetime64[D]');matches=np.flatnonzero(dates==np.datetime64(a.date))
 if len(matches)!=1: raise ValueError('Date missing from cube')
 i=int(matches[0]);meta=json.loads((run/'protocol.json').read_text(encoding='utf-8'));length=meta['sequence_length'] if a.model=='convlstm' else 1
 if hashlib.sha256(CUBE.read_bytes()).hexdigest()!=meta['cube_sha256']:raise ValueError('Cube differs from the training data; export refused')
 if i<length-1: raise ValueError('Insufficient historical context')
 scaler=np.load(run/'scaler.npz')
 if list(scaler['features'])!=list(FEATURES): raise ValueError('Feature order mismatch')
 x=scale(arrays(c.isel(valid_time=slice(i-length+1,i+1))),scaler['mean'],scaler['std'])
 inputs=x[None] if a.model=='convlstm' else x
 model=load_network(run/a.model)
 raw=model.predict(inputs,verbose=0)[0,...,0];cal=json.loads((run/f'{a.model}_calibration.json').read_text(encoding='utf-8'));raw=np.clip(raw,1e-6,1-1e-6)
 z=cal['coef']*np.log(raw/(1-raw))+cal['intercept'];prob=1/(1+np.exp(-np.clip(z,-80,80)));eligible=c.is_tunisia_cell.values.astype(bool);alerts=(prob>=cal['threshold'])&eligible
 common=dict(model=f'tunisia_{a.model}_protocol_v2',model_artifact=f'protocol_v2/{a.model}.weights.npz',source_date=a.date,forecast_for=str(dates[i]+np.timedelta64(1,'D')),forecast_type='historical_replay',crs='EPSG:4326',grid_resolution_degrees=.25,threshold=cal['threshold'],calibration='Platt fitted on 2023 H1; threshold on H2',caveat='Retrospective 25-km detection forecast; not a burned perimeter or live alert.',feature_order=list(FEATURES),label_policy=meta['label_audit']['label_policy'],cube_sha256=meta['cube_sha256'])
 features=[]
 for r,col in zip(*np.where(alerts)):
  lat=float(c.latitude.values[r]);lon=float(c.longitude.values[col]);features.append(dict(type='Feature',geometry=dict(type='Polygon',coordinates=cell_polygon(lat,lon)),properties=dict(probability=float(prob[r,col]),latitude=lat,longitude=lon)))
 geo=dict(type='FeatureCollection',metadata=common,features=features)
 payload=dict(schema_version='2.0',**common,grid=dict(height=prob.shape[0],width=prob.shape[1],latitude=c.latitude.values.tolist(),longitude=c.longitude.values.tolist()),probability_grid=prob.tolist(),alert_mask=alerts.astype(int).tolist(),eligible_mask=eligible.astype(int).tolist(),summary=dict(grid_cells=int(prob.size),eligible_land_cells=int(eligible.sum()),predicted_alert_cells=int(alerts.sum()),max_probability=float(prob[eligible].max()),mean_probability=float(prob[eligible].mean())))
 (out/'tunisia_forecast_latest.json').write_text(json.dumps(payload,indent=2));(out/'tunisia_forecast_alerts.geojson').write_text(json.dumps(geo,indent=2));print(json.dumps(common))
if __name__=='__main__': main()
