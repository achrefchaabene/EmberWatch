"""Synthetic end-to-end plumbing check, explicitly not a scientific benchmark."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from src.benchmarks.wfts import Archive
from scripts.run_wfts_benchmark import run


def main():
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1]
    folder=root/'artifacts/benchmark_smoke';folder.mkdir(exist_ok=True)
    path=folder/'synthetic.zip'
    # Each year has one event per validation hash partition, so the complete pipeline runs.
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        rng=np.random.default_rng(42)
        for year in range(2018,2022):
            events=[]
            for part in (0,1):
                event=next(f'fire_{i}' for i in range(100) if int(hashlib.sha256(f'{year}/fire_{i}'.encode()).hexdigest()[:8],16)%2==part)
                events.append(event)
            for event in events:
                for day in range(1,8):
                    raw=rng.normal(size=(23,32,32)).astype('float32');raw[16]=1
                    raw[22]=np.nan;raw[22,day:day+4,day:day+4]=1330
                    raw[7]=45;raw[13]=90;raw[19]=180
                    with MemoryFile() as mem:
                        with mem.open(driver='GTiff',width=32,height=32,count=23,dtype='float32',
                                      crs='EPSG:4326',transform=from_origin(0,1,.01,.01)) as ds:ds.write(raw)
                        archive.writestr(f'WildfireSpreadTS/{year}/{event}/{year}-08-{day:02}.tif',mem.read())
    cfg=json.loads((root/'configs/wfts_kaggle.json').read_text())
    cfg.update(max_epochs=1,patience=1,batch_size=2,crop_size=32,filters=2,inference_tile=32,inference_halo=8,evaluation_bins=4096)
    stats={','.join(map(str,(2018,2019))):dict(means=[0]*23,stds=[1]*23)}
    code_hash=hashlib.sha256((root/'scripts/run_wfts_benchmark.py').read_bytes()+(root/'src/benchmarks/metrics.py').read_bytes()).hexdigest()[:12]
    results=folder/f'results_{code_hash}'
    run(Archive(path),cfg,stats,results,0,42,torch.device('cpu'))
    status=json.loads((results/'fold_0/seed_42/status.json').read_text())
    assert status['status']=='completed'
    studies=json.loads((results/'fold_0/seed_42/validation_study.json').read_text())
    assert len(studies)==10
    ids=json.loads((results/'fold_0/seed_42/splits.json').read_text())['ids']
    assert not set(ids['calibration']) & set(ids['selection'])
    staged=folder/f'staged_{code_hash}'
    # Isolate each invocation to verify one new experiment and reuse completed stages.
    if not (staged/'fold_0/seed_42/config.json').exists():
        run(Archive(path),cfg,stats,staged,0,42,torch.device('cpu'),max_new_experiments=1)
        progress=json.loads((staged/'fold_0/seed_42/progress.json').read_text())
        assert progress['validation_complete']==1
        assert not (staged/'fold_0/seed_42/status.json').exists()
        run(Archive(path),cfg,stats,staged,0,42,torch.device('cpu'),max_new_experiments=1)
        progress=json.loads((staged/'fold_0/seed_42/progress.json').read_text())
        assert progress['validation_complete']==2
    marker=dict(synthetic=True,scientific_result=False,experiments_completed=len(studies),status='passed',
                checks=['ZIP TIFF decode','year/event splits','all four losses','all input lengths',
                        'training/checkpoint reload','LR','calibration','held-out scoring','completion markers','staged execution'])
    (folder/'smoke_result.json').write_text(json.dumps(marker,indent=2))
    print(json.dumps(marker),flush=True)


if __name__=='__main__':main()
