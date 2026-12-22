"""Combine saved benchmark results and an interrupted model's raw PyTorch files.

Kaggle may download .pt files with a .zip suffix: do not extract their tensor
storage members. Load with weights_only=True and preserve the original bytes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import torch
from src.benchmarks.models import ForecastNet

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous',required=True,type=Path)
    p.add_argument('--last',required=True,type=Path)
    p.add_argument('--best',required=True,type=Path)
    a=p.parse_args()
    saved=torch.load(a.last,map_location='cpu',weights_only=True)
    best=torch.load(a.best,map_location='cpu',weights_only=True)
    if set(best)!=set(saved['best_model']) or not all(torch.equal(best[k],saved['best_model'][k]) for k in best):
        raise ValueError('Best model does not match the last checkpoint')
    epoch=saved['epoch'];history=saved['history']
    if [row['epoch'] for row in history]!=list(range(1,epoch+1)):
        raise ValueError('Checkpoint history is incomplete')
    if max(row['selection_ap'] for row in history)!=saved['best']:
        raise ValueError('Best score differs from checkpoint history')
    with zipfile.ZipFile(a.previous) as previous:
        if previous.testzip():raise ValueError('Corrupt previous recovery')
        prefix='fold_0/seed_42/'
        progress=json.loads(previous.read(prefix+'progress.json'))
        config=json.loads(previous.read(prefix+'config.json'))
        experiment=progress['next_experiment']
        if experiment!='convlstm_d3_bce':raise ValueError('This recovery expects the interrupted three-day BCE experiment')
        net=ForecastNet(width=config['config']['filters'],temporal=True)
        net.load_state_dict(saved['model'],strict=True)
        net.load_state_dict(best,strict=True)
        branch=prefix+experiment+'/'
        if branch+'validation.json' in previous.namelist():raise ValueError('Experiment already marked complete')
        progress.update(status='training_interrupted',resume_completed_epoch=epoch,
                        resume_next_epoch=epoch+1,
                        warning='Training not complete. Resume from last.pt; retain outputs outside the session.')
        additions={branch+'last.pt':a.last.read_bytes(),branch+'best.pt':a.best.read_bytes(),
                   branch+'history.json':json.dumps(history,indent=2).encode(),
                   prefix+'progress.json':json.dumps(progress,indent=2).encode()}
        out=ROOT/'artifacts/wfts_recovery';out.mkdir(parents=True,exist_ok=True)
        target=out/f'EmberWatch_WFTS_recovery_d3_epoch{epoch}.zip'
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as result:
            for name in previous.namelist():
                if name not in additions:result.writestr(name,previous.read(name))
            for name,contents in additions.items():result.writestr(name,contents)
    with zipfile.ZipFile(target) as result:
        if result.testzip():raise ValueError('Generated archive failed integrity check')
    print(json.dumps(dict(recovery=str(target),resume_epoch=epoch+1,
                         best_epoch=max(history,key=lambda r:r['selection_ap'])['epoch'],
                         cuda_rng_devices=len(saved['rng']['cuda']),sha256=hashlib.sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
