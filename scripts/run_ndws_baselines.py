"""Full-shard NDWS evaluation for persistence and sampled pixel logistic regression.

Official train/eval/test shards stay separate. Eval record parity is a documented
calibration/selection subdivision (event IDs are not provided by these TFRecords).
Not a temporal experiment; NDWS records are not linked into invented sequences.
"""
import argparse
import hashlib
import json
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from configs.paths import DATA_DIR
from src.data.tfrecord_loader import INPUT_FEATURES,parse_example,record_files
from src.benchmarks.metrics import Histogram

# Google Research NDWS constants: clip_min, clip_max, train_mean, train_std.
STATS={'elevation':(0,3141,657,649),'pdsi':(-6.1,7.9,0,2.7),
 'NDVI':(-9821,9996,5158,2467),'pr':(0,44.5,1.7,4.5),'sph':(0,1,.0072,.0043),
 'th':(0,360,190.3,72.6),'tmmn':(253.2,298.9,281.1,9),'tmmx':(253.2,315.1,295.2,9.8),
 'vs':(0,10,3.9,1.4),'erc':(0,106,37,21),'population':(0,2534,26,155),'PrevFireMask':(-1,1,0,1)}


def examples(split,path):
    dataset=tf.data.TFRecordDataset([str(f) for f in record_files(split,path)],num_parallel_reads=1)
    for record in dataset:
        x,y=parse_example(record);raw=x.numpy();y=y.numpy().reshape(-1)
        xx=raw.reshape(-1,len(INPUT_FEATURES)).copy()
        for j,name in enumerate(INPUT_FEATURES):
            lo,hi,mean,std=STATS[name]
            xx[:,j]=(np.clip(xx[:,j],lo,hi)-mean)/std
        xx=np.nan_to_num(xx,nan=0,posinf=0,neginf=0)
        valid=(y>=0)&np.isfinite(y)
        yield xx[valid],y[valid].astype('uint8'),np.clip(raw[...,0].reshape(-1)[valid],0,1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--pixels-per-record',type=int,default=64);a=p.parse_args()
    if a.pixels_per_record<1:raise ValueError('pixels-per-record must be positive')
    root=Path(__file__).resolve().parents[1];out=root/'artifacts/ndws_baselines';out.mkdir(exist_ok=True)
    rng=np.random.default_rng(42);xs=[];ys=[];counts={}
    inventory=[]
    for split in ['train','eval','test']:
        for file in record_files(split,a.data_dir):
            h=hashlib.sha256()
            with file.open('rb') as f:
                while chunk:=f.read(8*1024**2):h.update(chunk)
            inventory.append(dict(split=split,name=file.name,bytes=file.stat().st_size,sha256=h.hexdigest()))
    for i,(x,y,_) in enumerate(examples('train',a.data_dir)):
        ids=rng.choice(len(y),min(a.pixels_per_record,len(y)),replace=False)
        xs.append(x[ids]);ys.append(y[ids])
        if (i+1)%2000==0:print(f'Train records scanned: {i+1}',flush=True)
    counts['train']=i+1
    x,y=np.concatenate(xs),np.concatenate(ys)
    fit_pixels=len(y)
    print(f'Fit logistic regression: {len(y)} sampled training pixels',flush=True)
    model=LogisticRegression(class_weight='balanced',max_iter=500,random_state=42).fit(x,y)
    np.savez(out/'logistic.npz',coef=model.coef_,intercept=model.intercept_,features=INPUT_FEATURES)
    hist={kind:[Histogram(),Histogram()] for kind in ['persistence','logistic']}
    for i,(x,y,prev) in enumerate(examples('eval',a.data_dir)):
        if not len(y):continue  # Some records have no known target pixels.
        hist['persistence'][i%2].update(y,prev)
        hist['logistic'][i%2].update(y,model.predict_proba(x)[:,1])
    counts['eval']=i+1
    calibration={}
    for kind,(cal,selection) in hist.items():
        coef,intercept=cal.platt() if kind=='logistic' else (1.,0.)
        calibrated=selection.calibrated(coef,intercept) if kind=='logistic' else selection
        calibration[kind]=dict(coef=coef,intercept=intercept,threshold=calibrated.threshold(),
                                selection=calibrated.metrics(calibrated.threshold()))
    test={kind:Histogram() for kind in hist}
    for i,(x,y,prev) in enumerate(examples('test',a.data_dir)):
        if not len(y):continue
        test['persistence'].update(y,prev);test['logistic'].update(y,model.predict_proba(x)[:,1])
    counts['test']=i+1
    results={}
    for kind,h in test.items():
        c=calibration[kind];calibrated=h.calibrated(c['coef'],c['intercept']) if kind=='logistic' else h
        results[kind]=dict(raw=h.metrics(),calibrated=calibrated.metrics(c['threshold']),calibration=c)
    report=dict(status='completed_baselines_only',dataset='NDWS',seed=42,records=counts,
        train_fit_pixels=fit_pixels,pixels_per_training_record=a.pixels_per_record,
        features=INPUT_FEATURES,preprocessing='Published train constants, clip/standardize; NaN inputs to standardized zero; target -1 masked',
        split_policy='Published train/eval/test; calibration on even eval records, selection/threshold on odd eval records',
        limitations=['LR training uses a uniform sample per training record, not every pixel.',
                    'Event independence inside eval subdivision cannot be verified: event IDs absent.',
                    'Previously inspected test set; not a fresh blind holdout.',
                    'No new full-data U-Net or temporal result is asserted by this baseline-only run.'],
        inventory=inventory,results=results)
    (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(records=counts,results={k:v['calibrated'] for k,v in results.items()})),flush=True)


if __name__=='__main__':main()
