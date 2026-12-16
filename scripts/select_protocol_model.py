"""Reproduce model selection from 2023 H2, independently of test metrics."""
import os
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,xarray as xr
from src.data.tunisia_protocol import ROOT,CUBE,arrays,scale,indices,sequences,load_network
from scripts.run_tunisia_protocol import metrics
out=ROOT/'artifacts/protocol_v2';c=xr.open_dataset(CUBE);sc=np.load(out/'scaler.npz');x=scale(arrays(c),sc['mean'],sc['std']);ix=indices(c,'selection',3);mask=c.is_tunisia_cell.values.astype(bool);y=c.next_fire_mask.values[ix][:,mask].ravel();report=json.loads((out/'evaluation.json').read_text(encoding='utf-8'));protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
for name in ['cnn','convlstm']:
 model=load_network(out/name);features=x[ix] if name=='cnn' else sequences(x,ix,protocol['sequence_length']);p=model.predict(features,batch_size=8,verbose=0)[...,0][:,mask].ravel();cal=json.loads((out/f'{name}_calibration.json').read_text(encoding='utf-8'));p=np.clip(p,1e-6,1-1e-6);p=1/(1+np.exp(-np.clip(cal['coef']*np.log(p/(1-p))+cal['intercept'],-80,80)));report[name]['selection_calibrated']=metrics(y,p,cal['threshold'])
chosen=max(['cnn','convlstm'],key=lambda n:report[n]['selection_calibrated']['ap']);choice=dict(model=chosen,rule='Highest 2023 H2 AP among CNN and ConvLSTM; test not used for selection')
(out/'evaluation.json').write_text(json.dumps(report,indent=2));(out/'selected_model.json').write_text(json.dumps(choice,indent=2));print(json.dumps(choice))
