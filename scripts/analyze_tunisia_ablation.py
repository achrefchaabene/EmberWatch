"""Permutation sensitivity on 2023 H2, with calibration/scaling held fixed."""
import os
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,xarray as xr,tensorflow as tf
from sklearn.metrics import average_precision_score
from src.data.tunisia_protocol import ROOT,CUBE,arrays,indices,scale,load_network
out=ROOT/'artifacts/protocol_v2';c=xr.open_dataset(CUBE);scaler=np.load(out/'scaler.npz');ix=indices(c,'selection',3);x=scale(arrays(c.isel(valid_time=ix)),scaler['mean'],scaler['std']);mask=c.is_tunisia_cell.values.astype(bool);y=c.next_fire_mask.values[ix][:,mask].ravel();model=load_network(out/'cnn')
def ap(values):return float(average_precision_score(y,model.predict(values,batch_size=8,verbose=0)[...,0][:,mask].ravel()))
base=ap(x);groups={'previous_fire':[0],'weather':list(range(1,10)),'terrain':[10,11],'landcover':list(range(12,20))};rng=np.random.default_rng(42);report={'split':'2023 H2 selection; not test','baseline_ap':base,'method':'Joint row/cell permutation within eligible Tunisia cells for each feature group, 3 repetitions; correlated-feature caveat','groups':{}}
for name,channels in groups.items():
 drops=[]
 for repeat in range(3):
  changed=x.copy();flat=changed.reshape(-1,changed.shape[-1]);eligible=np.broadcast_to(mask,x.shape[:-1]).ravel();values=flat[eligible].copy();order=rng.permutation(len(values));values[:,channels]=values[order][:,channels];flat[eligible]=values;drops.append(base-ap(changed))
 report['groups'][name]={'ap_drop_mean':float(np.mean(drops)),'ap_drop_std':float(np.std(drops)),'repeats':drops}
(out/'ablation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
