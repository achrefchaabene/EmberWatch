"""Run controlled WFTS baseline, temporal-days and loss studies on Kaggle GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from src.benchmarks.wfts import Archive,Sequences,FOLDS
from src.benchmarks.models import ForecastNet,loss_value
from src.benchmarks.metrics import Histogram


def write(path,value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True,warn_only=True)


def save_checkpoint(path,value):
    temporary=path.with_suffix('.partial')
    torch.save(value,temporary)
    temporary.replace(path)


def random_state():
    state=np.random.get_state()
    return dict(python=random.getstate(),numpy=(state[0],state[1].tolist(),*state[2:]),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_random(state):
    random.setstate(state['python'])
    n=state['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype='uint32'),*n[2:]))
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['cuda']:
        if len(state['cuda'])!=torch.cuda.device_count():
            raise ValueError('GPU count changed; exact RNG resume requires the same accelerator setup')
        torch.cuda.set_rng_state_all(state['cuda'])


@torch.no_grad()
def predict_scene(model,x,tile,halo,device):
    """Full-scene tiled inference; no omitted border or test-only crop subset."""
    h,w = x.shape[-2:]
    out = np.zeros((h,w),dtype='float32')
    model.eval()
    for top in range(0,h,tile):
        for left in range(0,w,tile):
            bottom,right = min(top+tile,h),min(left+tile,w)
            y0,x0 = max(0,top-halo),max(0,left-halo)
            y1,x1 = min(h,bottom+halo),min(w,right+halo)
            p = model(x[None,...,y0:y1,x0:x1].to(device)).sigmoid()[0,0].cpu().numpy()
            out[top:bottom,left:right] = p[top-y0:bottom-y0,left-x0:right-x0]
    return out


def evaluate(data,kind,cfg,device,model=None):
    result = Histogram(cfg['evaluation_bins'])
    for x,y,valid in data:
        if kind == 'persistence':
            # Last three channels are angle cosines; binary fire is fourth from end.
            p = x[-1,-4].numpy()
        elif kind == 'logistic':
            features = x[-1].numpy().transpose(1,2,0).reshape(-1,x.shape[1])
            p = model.predict_proba(features)[:,1].reshape(y.shape[-2:])
        else:
            p = predict_scene(model,x,cfg['inference_tile'],cfg['inference_halo'],device)
        result.update(y,p,valid)
    return result


def fit_network(train,selection,cfg,device,temporal,loss,out):
    net = ForecastNet(width=cfg['filters'],temporal=temporal).to(device)
    optimizer = torch.optim.Adam(net.parameters(),lr=cfg['learning_rate'])
    loader = DataLoader(train,batch_size=cfg['batch_size'],shuffle=True,num_workers=0)
    best,bad,history,start,best_state = -1.,0,[],0,None
    checkpoint=out/'last.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        net.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        best,bad,history,start=saved['best'],saved['bad'],saved['history'],saved['epoch']
        best_state=saved['best_model']
        restore_random(saved['rng'])
        print(f'RESUME {out.name}: {start} completed epochs; next epoch {start+1}',flush=True)
    epochs=range(start,cfg['max_epochs']) if bad<cfg['patience'] else []
    for epoch in epochs:
        net.train();total=0
        for x,y,valid in loader:
            optimizer.zero_grad(set_to_none=True)
            value = loss_value(net(x.to(device)),y.to(device),valid.to(device),loss)
            if not torch.isfinite(value):
                raise ValueError('Non-finite training loss')
            value.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);optimizer.step()
            total += float(value.detach())*len(x)
        score = evaluate(selection,'network',cfg,device,net).metrics()['ap']
        if score is None:
            raise ValueError('No positive labels in selection split')
        row = dict(epoch=epoch+1,loss=total/len(train),selection_ap=score)
        history.append(row);print(json.dumps(row),flush=True)
        if score>best:
            best,bad=score,0
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            save_checkpoint(out/'best.pt',best_state)
        else:
            bad+=1
        write(out/'history.json',history)
        save_checkpoint(checkpoint,dict(epoch=epoch+1,model=net.state_dict(),optimizer=optimizer.state_dict(),
                        best_model=best_state,best=best,bad=bad,history=history,rng=random_state()))
        if bad>=cfg['patience']:
            break
    if best_state is None:raise ValueError('No completed epoch or checkpoint available')
    net.load_state_dict(best_state)
    save_checkpoint(out/'best.pt',best_state)
    return net


def run(archive,cfg,stats,output,fold_id,seed,device,max_new_experiments=None):
    years=FOLDS[fold_id];output=output/f'fold_{fold_id}'/f'seed_{seed}';output.mkdir(parents=True,exist_ok=True)
    stats = stats[','.join(map(str,years[:2]))]
    maximum=max(cfg['input_days'])
    def dataset(years,days=5,training=False,part=None):
        return Sequences(archive,years,stats,days,maximum,cfg['crop_size'],training,part)
    # Never use the held-out test year to select losses, days, threshold or calibration.
    train=dataset(years[:2]);cal=dataset([years[2]],part=0);selection=dataset([years[2]],part=1)
    test=dataset([years[3]])
    split_ids={name:ds.sample_ids() for name,ds in [('train',train),('calibration',cal),('selection',selection),('test',test)]}
    write(output/'splits.json',dict(years=years,ids=split_ids,common_context_days=maximum))
    source_paths=[Path(__file__),*[Path(__file__).resolve().parents[1]/'src/benchmarks'/name
                                  for name in ['wfts.py','models.py','metrics.py']]]
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    signature=dict(config=cfg,source=source_hashes,statistics=stats,archive_bytes=archive.path.stat().st_size)
    config_hash=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    metadata=output/'config.json'
    if metadata.exists() and json.loads(metadata.read_text())['sha256']!=config_hash:
        raise ValueError('Configuration differs from previous output; choose a new output folder')
    write(metadata,dict(sha256=config_hash,config=cfg,source_sha256=source_hashes,statistics=stats,
                        torch=torch.__version__,numpy=np.__version__,device=str(device)))
    experiments=[('persistence',1,None),('logistic',1,None),('unet',1,cfg['reference_loss'])]
    experiments += [('convlstm',d,cfg['reference_loss']) for d in cfg['input_days']]
    experiments += [('convlstm',cfg['reference_days'],loss) for loss in cfg['losses'] if loss!=cfg['reference_loss']]
    results=[];new_experiments=0
    for kind,days,loss in experiments:
        seed_all(seed)
        name=f'{kind}_d{days}_{loss or "none"}';folder=output/name;folder.mkdir(exist_ok=True)
        done=folder/'validation.json'
        print(f'EXPERIMENT {name}',flush=True)
        if done.exists():
            result=json.loads(done.read_text());results.append(result);continue
        if max_new_experiments is not None and new_experiments>=max_new_experiments:
            write(output/'progress.json',dict(status='stage_completed',validation_complete=len(results),
                  validation_total=len(experiments),next_experiment=name,
                  warning='Save outputs outside this session before it ends.'))
            print(f'STAGE COMPLETE: {len(results)}/{len(experiments)}. Save outputs; next: {name}',flush=True)
            return
        start=time.time()
        tr=dataset(years[:2],days,True);ca=dataset([years[2]],days,part=0);sel=dataset([years[2]],days,part=1)
        model=None
        if kind=='logistic':
            xs,ys=[],[];rng=np.random.default_rng(seed)
            for x,y,v in dataset(years[:2],days):
                xx=x[-1].numpy().transpose(1,2,0).reshape(-1,43);yy=y.numpy().ravel()
                # Same deterministic uniform pixel count per scene; explicit capped baseline fit.
                ids=rng.choice(len(yy),min(512,len(yy)),replace=False)
                xs.append(xx[ids]);ys.append(yy[ids])
            xx,yy=np.concatenate(xs),np.concatenate(ys)
            if len(yy)>cfg['lr_train_pixels']:
                ids=rng.choice(len(yy),cfg['lr_train_pixels'],replace=False);xx,yy=xx[ids],yy[ids]
            model=LogisticRegression(class_weight='balanced',max_iter=500,random_state=seed).fit(xx,yy)
            np.savez(folder/'logistic.npz',coef=model.coef_,intercept=model.intercept_,fit_pixels=len(yy))
        elif kind!='persistence':
            model=fit_network(tr,sel,cfg,device,kind=='convlstm',loss,folder)
        raw_cal=evaluate(ca,kind,cfg,device,model)
        raw_sel=evaluate(sel,kind,cfg,device,model)
        # Preserve the operational persistence baseline; calibration is for learned models.
        coef,intercept=raw_cal.platt() if kind!='persistence' else (1.,0.)
        calibrated=raw_sel.calibrated(coef,intercept) if kind!='persistence' else raw_sel
        threshold=calibrated.threshold()
        result=dict(name=name,kind=kind,days=days,loss=loss,seconds=time.time()-start,
                    calibration=dict(coef=coef,intercept=intercept,threshold=threshold),
                    raw_selection=raw_sel.metrics(raw_sel.threshold()),selection=calibrated.metrics(threshold))
        write(done,result);results.append(result);new_experiments+=1
    write(output/'validation_study.json',results)
    # Days study at BCE and losses study at reference_days are separate, controlled factors.
    temporal=max((r for r in results if r['kind']=='convlstm'),key=lambda r:r['selection']['ap'])
    chosen=[r for r in results if r['kind']!='convlstm']+[temporal]
    final=[]
    for r in chosen:
        folder=output/r['name'];model=None
        if r['kind']=='logistic':
            z=np.load(folder/'logistic.npz');model=LogisticRegression()
            model.coef_,model.intercept_,model.classes_=z['coef'],z['intercept'],np.array([0,1])
        elif r['kind']!='persistence':
            model=ForecastNet(width=cfg['filters'],temporal=r['kind']=='convlstm').to(device)
            model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True))
        heldout=dataset([years[3]],r['days'])
        raw=evaluate(heldout,r['kind'],cfg,device,model)
        c=r['calibration'];calibrated=raw if r['kind']=='persistence' else raw.calibrated(c['coef'],c['intercept'])
        final.append(dict(name=r['name'],selected_on='validation-year event partition 1 only',
                          raw=raw.metrics(),calibrated=calibrated.metrics(c['threshold'])))
        write(output/'test_results.json',final)
    learned=next(r for r in final if r['name']==temporal['name'])['calibrated']
    baselines=[r['calibrated'] for r in final if r['name'].startswith(('persistence','logistic'))]
    write(output/'status.json',dict(status='completed',fold_id=fold_id,seed=seed,
        acceptance_beats_persistence_and_lr=all(learned[k]>b[k] for b in baselines for k in ('ap','f1')),
        note='One configured fold/seed; no paper-equivalent 12-fold claim. Quantized pooled pixel AP.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path);p.add_argument('--config',type=Path,default=Path('configs/wfts_kaggle.json'))
    p.add_argument('--stats',type=Path,default=Path('configs/wfts_train_statistics.json'))
    p.add_argument('--output',type=Path,default=Path('artifacts/wfts_benchmark'))
    p.add_argument('--max-new-experiments',type=int,default=None,
                   help='Limit new validation experiments per run; completed experiments are reused')
    p.add_argument('--allow-cpu',action='store_true');a=p.parse_args()
    if not torch.cuda.is_available() and not a.allow_cpu:
        raise RuntimeError('Enable Kaggle GPU accelerator before the full run')
    cfg=json.loads(a.config.read_text());stats=json.loads(a.stats.read_text())
    if a.max_new_experiments is not None and a.max_new_experiments<1:raise ValueError('Stage limit must be >=1')
    if not a.archive.is_file(): raise FileNotFoundError(a.archive)
    archive=Archive(a.archive);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for fold in cfg['fold_ids']:
        for seed in cfg['seeds']:
            run(archive,cfg,stats,a.output,fold,seed,device,a.max_new_experiments)


if __name__=='__main__':main()
