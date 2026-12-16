"""Train disjoint-split baselines, CNN and ConvLSTM; calibrate and audit locally.

2023 H1 fits Platt calibration; H2 selects thresholds. Test is descriptive
because older experiments have already inspected 2024-2025.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
    os.environ.setdefault(key, '1')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import sys, json, argparse, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import xarray as xr
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, f1_score, precision_score, recall_score, brier_score_loss
from src.data.tunisia_protocol import ROOT, CUBE, FEATURES, PERIODS, arrays, indices, fit_scaler, scale, sequences, save_network
from src.models.unet import WeightedBinaryCrossentropy
from src.models.tunisia_weather_cnn import build_tunisia_weather_cnn

OUT = ROOT / 'artifacts/protocol_v2'

def threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f = 2*precision*recall/(precision+recall+1e-12)
    return float(thresholds[min(int(np.argmax(f)), len(thresholds)-1)])

def bins(y, p):
    result=[]
    for i in range(10):
        m = (p >= i/10) & ((p < (i+1)/10) if i < 9 else (p <= 1))
        if m.any():
            result.append({'count':int(m.sum()),'predicted':float(p[m].mean()),'observed':float(y[m].mean())})
    return result

def metrics(y,p,t):
    b=bins(y,p)
    return dict(n=int(len(y)), positives=int(y.sum()), ap=float(average_precision_score(y,p)) if y.any() else None,
        f1=float(f1_score(y,p>=t,zero_division=0)), precision=float(precision_score(y,p>=t,zero_division=0)),
        recall=float(recall_score(y,p>=t,zero_division=0)), brier=float(brier_score_loss(y,p)),
        ece=float(sum(v['count']*abs(v['predicted']-v['observed']) for v in b)/len(y)))

def logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)

def save_json(name, value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=25)
    parser.add_argument('--sequence-length',type=int,default=3)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    audit=json.loads((CUBE.parent/'firms_label_audit.json').read_text(encoding='utf-8'))
    if audit['label_policy'] != 'type 0 presumed vegetation fire only':
        raise ValueError('Protocol v2 requires vegetation-only labels; rebuild labels and cube')
    c=xr.open_dataset(CUBE).load()
    if int(c.firms_detection_count.sum()) != audit['accepted'] or 'type-0' not in c.attrs.get('fire_source',''):
        raise ValueError('Cube and vegetation label audit disagree; rebuild the cube')
    raw=arrays(c); mean,std=fit_scaler(raw,c); x=scale(raw,mean,std)
    mask=c.is_tunisia_cell.values.astype(bool); y=c.next_fire_mask.values.astype('float32')[...,None]
    ids={n:indices(c,n,args.sequence_length) for n in PERIODS}
    assert np.array_equal(c.next_fire_mask.values[:-1],c.prev_fire_mask.values[1:])
    assert np.isfinite(x).all()
    label_sets=[set((c.valid_time.values[ix].astype('datetime64[D]')+np.timedelta64(1,'D')).astype(str)) for ix in ids.values()]
    assert all(not a.intersection(b) for i,a in enumerate(label_sets) for b in label_sets[i+1:])
    save_json('protocol.json',dict(label_audit=audit,cube_sha256=hashlib.sha256(CUBE.read_bytes()).hexdigest(),periods=PERIODS,features=FEATURES,mask='is_tunisia_cell == 1',sequence_length=args.sequence_length,
        seed=42,test_status='Previously inspected test; comparative development evidence, not a new blind test.',
        splits={n:dict(samples=len(ix),source_start=str(c.valid_time.values[ix[0]])[:10],source_end=str(c.valid_time.values[ix[-1]])[:10],target_end=str(c.valid_time.values[ix[-1]]+np.timedelta64(1,'D'))[:10]) for n,ix in ids.items()},
        limitations=['FIRMS detections are not burned perimeters; non-detection is not confirmed absence.',
        'FIRMS type 0 is inferred, not ground truth; verify processing provenance against NASA Type-field notices.',
        'WorldCover 2021 is static, including for 2019-2020; retrospective covariate.',
        'ERA5 is retrospective; full-day inputs require end-of-day availability.',
        'Coarse 0.25-degree grid; country mask is not a forest-fire classification.']))
    np.savez(OUT/'scaler.npz',mean=mean,std=std,features=np.array(FEATURES))
    truth={n:y[ix,...,0][:,mask].reshape(-1).astype('int8') for n,ix in ids.items()}
    predictions={'persistence':{n:raw[ix,...,0][:,mask].reshape(-1) for n,ix in ids.items()}}
    lr=LogisticRegression(max_iter=250,class_weight='balanced',random_state=42)
    lr.fit(x[ids['train']][:,mask].reshape(-1,len(FEATURES)),truth['train'])
    np.savez(OUT/'logistic.weights.npz',coef=lr.coef_,intercept=lr.intercept_)
    predictions['logistic']={n:lr.predict_proba(x[ix][:,mask].reshape(-1,len(FEATURES)))[:,1] for n,ix in ids.items()}
    histories={}
    for name in ('cnn','convlstm'):
        tf.keras.utils.set_random_seed(42)
        if name=='cnn':
            model=build_tunisia_weather_cnn(x.shape[1:]); inputs={n:x[ix] for n,ix in ids.items()}
        else:
            inp=tf.keras.Input((args.sequence_length,*x.shape[1:]))
            h=tf.keras.layers.ConvLSTM2D(16,3,padding='same')(inp)
            h=tf.keras.layers.Conv2D(16,3,padding='same',activation='relu')(h)
            model=tf.keras.Model(inp,tf.keras.layers.Conv2D(1,1,activation='sigmoid')(h),name='tunisia_convlstm')
            inputs={n:sequences(x,ix,args.sequence_length) for n,ix in ids.items()}
        weights={n:np.broadcast_to(mask[None,...,None],y[ix].shape).astype('float32') for n,ix in ids.items()}
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss=WeightedBinaryCrossentropy(30))
        history=model.fit(inputs['train'],y[ids['train']],sample_weight=weights['train'],
            validation_data=(inputs['calibration'],y[ids['calibration']],weights['calibration']),epochs=args.epochs,batch_size=8,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)],verbose=2)
        histories[name]={k:[float(v) for v in values] for k,values in history.history.items()}
        import faulthandler
        faulthandler.dump_traceback_later(45,repeat=True)
        print(f'Saving {name}',flush=True)
        save_network(model, OUT/name)
        faulthandler.cancel_dump_traceback_later()
        print(f'Predicting {name}',flush=True)
        predictions[name]={n:model.predict(values,batch_size=8,verbose=0)[...,0][:,mask].reshape(-1) for n,values in inputs.items()}
        del inputs
    reports={}; fig,ax=plt.subplots(figsize=(7,6));ax.plot([0,1],[0,1],'--',color='gray')
    for name, p in predictions.items():
        if name=='persistence':
            reports[name]={'threshold':.5,'test_raw':metrics(truth['test'],p['test'],.5)}
            continue
        calibrator=LogisticRegression(C=1e6,max_iter=300)
        calibrator.fit(logit(p['calibration']),truth['calibration'])
        calibrated={n:calibrator.predict_proba(logit(scores))[:,1] for n,scores in p.items()}
        t=threshold(truth['selection'],calibrated['selection']); raw_t=threshold(truth['selection'],p['selection'])
        config=dict(coef=float(calibrator.coef_[0,0]),intercept=float(calibrator.intercept_[0]),threshold=t,raw_threshold=raw_t)
        save_json(f'{name}_calibration.json',config)
        b=bins(truth['test'],calibrated['test']);ax.plot([v['predicted'] for v in b],[v['observed'] for v in b],'o-',label=name)
        reports[name]={**config,'selection_calibrated':metrics(truth['selection'],calibrated['selection'],t),'test_raw':metrics(truth['test'],p['test'],raw_t),'test_calibrated':metrics(truth['test'],calibrated['test'],t),'reliability_bins':b}
        np.savez_compressed(OUT/f'{name}_test_scores.npz',raw=p['test'],calibrated=calibrated['test'],truth=truth['test'])
        dates=c.valid_time.values[ids['test']]; shape=(len(dates),int(mask.sum()))
        wind=c.wind_speed_mean_mps.values[ids['test']][:,mask]
        train_wind=c.wind_speed_mean_mps.values[ids['train']][:,mask]
        q=np.quantile(train_wind,[1/3,2/3]); month=(dates.astype('datetime64[M]').astype(int)%12)+1
        lat=np.broadcast_to(c.latitude.values[:,None],mask.shape)[mask]
        groups={f'wind_{k}':m for k,m in [('low',wind<=q[0]),('medium',(wind>q[0])&(wind<=q[1])),('high',wind>q[1])]}
        groups.update({season:np.broadcast_to(np.isin(month,months)[:,None],shape) for season,months in [('winter',[12,1,2]),('spring',[3,4,5]),('summer',[6,7,8]),('autumn',[9,10,11])]})
        groups.update({region:np.broadcast_to(m[None,:],shape) for region,m in [('north',lat>=36),('centre',(lat>=34)&(lat<36)),('south',lat<34)]})
        sizes=c.prev_fire_mask.values[ids['test']][:,mask].sum(1)
        groups.update({f'current_fire_cells_{label}':np.broadcast_to(m[:,None],shape) for label,m in [('zero',sizes==0),('1_to_3',(sizes>=1)&(sizes<=3)),('4_plus',sizes>=4)]})
        reports[name]['segments']={k:metrics(truth['test'][m.ravel()],calibrated['test'][m.ravel()],t) for k,m in groups.items() if m.any()}
    ax.set(xlabel='Predicted probability',ylabel='Observed detection frequency',title='Tunisia test reliability (2024–2025)',xlim=(0,1),ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(OUT/'reliability.png',dpi=150);plt.close(fig)
    save_json('training_history.json',histories);save_json('evaluation.json',reports)
    chosen=max(('cnn','convlstm'),key=lambda name:reports[name]['selection_calibrated']['ap'])
    save_json('selected_model.json',dict(model=chosen,rule='Highest 2023 H2 selection AP among CNN and ConvLSTM; test not used for selection'))
    print(json.dumps({n:r.get('test_calibrated',r['test_raw']) for n,r in reports.items()},indent=2),flush=True)

if __name__=='__main__':
    main()
