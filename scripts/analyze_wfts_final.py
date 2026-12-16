"""Validation-only explanation of the frozen WFTS checkpoint, without training.

Requires the original WFTS ZIP and the saved final result directory. Spatial
permutations preserve channel groups and time alignment; they measure model
dependence under a distribution shift, not causal feature effects.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.benchmarks.wfts import Archive,Sequences
from src.benchmarks.models import ForecastNet
from src.benchmarks.metrics import Histogram
from scripts.run_wfts_benchmark import predict_scene

GROUPS={'spectral':[0,1,2], 'vegetation_landcover':[3,4,*range(16,33)],
        'terrain':[12,13,14,41],
        'weather_drought':[5,6,7,8,9,10,11,15,33,34,35,36,37,40,42],
        'active_fire':[38,39]}


def permute_group(x,channels,seed):
    """One spatial permutation shared across time and semantically coupled channels."""
    result=x.clone();h,w=x.shape[-2:]
    order=torch.from_numpy(np.random.default_rng(seed).permutation(h*w)).to(x.device)
    result[:,channels]=x[:,channels].reshape(x.shape[0],len(channels),-1)[:,:,order].reshape(x.shape[0],len(channels),h,w)
    return result


def summary(rows,bins,threshold):
    hist=Histogram(bins)
    for y,p in rows:hist.update(y,p)
    return hist.metrics(threshold)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True,help='fold_0/seed_42 containing config and splits')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-scenes',type=int,default=24,help='0 runs the full selection split')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.max_scenes<0 or args.repeats<1:parser.error('Nonnegative scene limit and positive repeats required')
    saved=json.loads((args.results/'config.json').read_text());cfg=saved['config'];stats=saved['statistics']
    if cfg['fold_ids']!=[0] or cfg['seeds']!=[42]:raise ValueError('This analysis is bound to fold 0 seed 42')
    if args.archive.stat().st_size!=cfg['archive_size']:raise ValueError('Original WFTS archive size mismatch')
    digest=hashlib.md5()
    with args.archive.open('rb') as source:
        while block:=source.read(16*1024**2):digest.update(block)
    if digest.hexdigest()!=cfg['archive_md5']:raise ValueError('Original WFTS archive checksum mismatch')
    archive=Archive(args.archive)
    data=Sequences(archive,[2020],stats,days=5,max_days=5,training=False,event_partition=1)
    ids=data.sample_ids();expected=json.loads((args.results/'splits.json').read_text())['ids']['selection']
    if ids!=expected:raise ValueError('Archive selection IDs differ from the frozen protocol')
    # No best-of-subset selection: seeded uniform sampling fixed before predictions.
    chosen=np.arange(len(data)) if args.max_scenes==0 else np.sort(np.random.default_rng(42).choice(len(data),min(args.max_scenes,len(data)),replace=False))
    validation=json.loads((args.results/'convlstm_d5_bce/validation.json').read_text());cal=validation['calibration']
    weights=args.results/'convlstm_d5_bce/best.pt'
    model=ForecastNet(width=cfg['filters'],temporal=True).to(args.device)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));model.eval()
    def predict(x):
        with torch.no_grad():p=predict_scene(model,x,cfg['inference_tile'],cfg['inference_halo'],args.device)
        p=np.clip(p,1e-7,1-1e-7);z=cal['coef']*np.log(p/(1-p))+cal['intercept']
        return 1/(1+np.exp(-np.clip(z,-80,80)))
    baseline=Histogram(cfg['evaluation_bins']);permuted={g:[Histogram(cfg['evaluation_bins']) for _ in range(args.repeats)] for g in GROUPS}
    wind={n:Histogram(cfg['evaluation_bins']) for n in ['under_2_mps','2_to_5_mps','over_5_mps']}
    sizes={n:Histogram(cfg['evaluation_bins']) for n in ['zero','1_to_10','11_to_100','over_100']}
    events={};records=[];args.output.mkdir(parents=True,exist_ok=True)
    for step,index in enumerate(chosen):
        x,y,valid=data[int(index)];p=predict(x);truth=y[0].numpy();baseline.update(truth,p)
        positives=int(truth.sum());size='zero' if positives==0 else '1_to_10' if positives<=10 else '11_to_100' if positives<=100 else 'over_100'
        sizes[size].update(truth,p)
        speed=x[-1,6].numpy()*stats['stds'][6]+stats['means'][6]
        for name,mask in [('under_2_mps',speed<2),('2_to_5_mps',(speed>=2)&(speed<=5)),('over_5_mps',speed>5)]:wind[name].update(truth,p,mask)
        event='/'.join(ids[index].split('/')[:2]);events.setdefault(event,Histogram(cfg['evaluation_bins'])).update(truth,p)
        decisions=p>=cal['threshold'];records.append(dict(sample_id=ids[index],positive_pixels=positives,
            true_positive=int((decisions&(truth>0)).sum()),false_positive=int((decisions&(truth==0)).sum()),
            false_negative=int((~decisions&(truth>0)).sum())))
        for g,channels in GROUPS.items():
            for rep in range(args.repeats):permuted[g][rep].update(truth,predict(permute_group(x,channels,42+int(index)*101+rep)))
        if step<3:
            # Positive mean logit saliency on a deterministic centre crop; not full-scene integrated gradients.
            h,w=x.shape[-2:];hh,ww=min(128,h),min(128,w);top,left=(h-hh)//2,(w-ww)//2
            crop=x[...,top:top+hh,left:left+ww].unsqueeze(0).to(args.device).requires_grad_(True)
            logits=model(crop);gradient=torch.autograd.grad(logits.mean(),crop)[0]
            saliency=(gradient*crop).abs().mean((0,1,2)).detach().cpu().numpy()
            np.savez_compressed(args.output/f'saliency_{step}.npz',saliency=saliency,
                probability=p[top:top+hh,left:left+ww],label=truth[top:top+hh,left:left+ww],sample_id=ids[index],crop_origin=[top,left])
        print(f'Analysed selection scene {step+1}/{len(chosen)}: {ids[index]}',flush=True)
    base=baseline.metrics(cal['threshold'])
    importance={g:{'runs':[v.metrics(cal['threshold']) for v in values],
        'mean_ap_drop':None if base['ap'] is None else float(np.mean([base['ap']-v.metrics(cal['threshold'])['ap'] for v in values])),
        'interpretation':'descriptive permutation dependence, not causal attribution'} for g,values in permuted.items()}
    result=dict(status='completed',partition='2020 selection only',sampled=len(chosen)<len(data),
        scene_count=len(chosen),eligible_scene_count=len(data),sample_ids=[ids[i] for i in chosen],repeats=args.repeats,
        checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),baseline=base,importance=importance,
        wind_pixel_strata={g:h.metrics(cal['threshold']) for g,h in wind.items()},
        target_scene_positive_count_proxy={g:h.metrics(cal['threshold']) for g,h in sizes.items()},
        event_metrics={g:h.metrics(cal['threshold']) for g,h in events.items()},scene_errors=records,
        limitations=['No model threshold or calibration retuning','Positive target pixel count is a scene activity proxy, not burned-area fire size',
                    'Sampled events may have incomplete event coverage','Saliency uses three centre crops and mean raw logit gradient times input',
                    'Raw wind values are decoded using frozen train scaling; imputed missing values are not independently verified',
                    'No confidence intervals or causal attribution are claimed'])
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if base['ap'] is not None:
        fig,ax=plt.subplots(figsize=(9,4))
        ax.bar(list(importance),[r['mean_ap_drop'] for r in importance.values()])
        ax.axhline(0,color='black',lw=.6);ax.set(ylabel='Baseline AP minus permuted AP',
            title=f'Frozen WFTS selection explanations | {len(chosen)} scenes | descriptive dependence')
        ax.tick_params(axis='x',rotation=15);fig.tight_layout();fig.savefig(args.output/'group_permutation.png',dpi=150);plt.close(fig)
    for saved_map in sorted(args.output.glob('saliency_*.npz')):
        with np.load(saved_map,allow_pickle=False) as values:
            fig,axes=plt.subplots(1,3,figsize=(12,4))
            for ax,key,title in zip(axes,['label','probability','saliency'],['Satellite target','Calibrated prediction','Absolute gradient times input']):
                image=ax.imshow(values[key],cmap='magma');ax.set_title(title);ax.axis('off');fig.colorbar(image,ax=ax,shrink=.6)
            fig.suptitle(str(values['sample_id'])+' | centre crop only, not a causal explanation')
            fig.tight_layout();fig.savefig(saved_map.with_suffix('.png'),dpi=150);plt.close(fig)
    archive.zip.close()


if __name__=='__main__':main()
