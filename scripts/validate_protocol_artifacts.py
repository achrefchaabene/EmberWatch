"""Validate inference round-trip and write SHA256 provenance manifest."""
import os
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,xarray as xr
from src.data.tunisia_protocol import ROOT,CUBE,arrays,indices,scale,sequences,load_network
out=ROOT/'artifacts/protocol_v2';c=xr.open_dataset(CUBE);protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'));forecast=json.loads((ROOT/'artifacts/tunisia_forecast_latest.json').read_text(encoding='utf-8'));name=json.loads((out/'selected_model.json').read_text(encoding='utf-8'))['model'];sc=np.load(out/'scaler.npz');x=scale(arrays(c),sc['mean'],sc['std']);ix=indices(c,'test',protocol['sequence_length']);day=np.datetime64(forecast['source_date']);i=int(np.flatnonzero(c.valid_time.values.astype('datetime64[D]')==day)[0]);test_row=int(np.flatnonzero(ix==i)[0]);length=protocol['sequence_length'] if name=='convlstm' else 1;inputs=x[i-length+1:i+1];inputs=inputs[None] if name=='convlstm' else inputs
model=load_network(out/name);p=model.predict(inputs,verbose=0)[0,...,0];mask=c.is_tunisia_cell.values.astype(bool);saved=np.load(out/f'{name}_test_scores.npz');expected=saved['raw'].reshape(len(ix),int(mask.sum()))[test_row];np.testing.assert_allclose(p[mask],expected,rtol=1e-4,atol=1e-6)
cal=json.loads((out/f'{name}_calibration.json').read_text(encoding='utf-8'));raw=np.clip(p,1e-6,1-1e-6);z=cal['coef']*np.log(raw/(1-raw))+cal['intercept'];prob=1/(1+np.exp(-np.clip(z,-80,80)));np.testing.assert_allclose(prob,np.asarray(forecast['probability_grid']),rtol=1e-4,atol=1e-6);np.testing.assert_array_equal((prob>=cal['threshold'])&mask,np.asarray(forecast['alert_mask']).astype(bool));assert forecast['model_artifact']==f'protocol_v2/{name}.weights.npz'
files=[CUBE,*[p for p in out.iterdir() if p.suffix in ['.json','.npz'] and p.name!='manifest.json']];hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files};(out/'manifest.json').write_text(json.dumps(dict(round_trip='passed',source_date=forecast['source_date'],selected_model=name,sha256=hashes),indent=2),encoding='utf-8');print('Round-trip inference, calibration, eligible alerts and provenance: passed')
