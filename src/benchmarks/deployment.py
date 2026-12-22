"""Inference-only entry point for the selected WFTS model, not the Tunisia model."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from src.benchmarks.models import ForecastNet
from src.benchmarks.wfts import encode
from scripts.run_wfts_benchmark import predict_scene


class WFTSForecast:
    def __init__(self,bundle,device='cpu'):
        self.bundle=Path(bundle)
        self.manifest=json.loads((self.bundle/'manifest.json').read_text(encoding='utf-8'))
        for name,digest in self.manifest['files_sha256'].items():
            path=(self.bundle/name).resolve()
            if not path.is_relative_to(self.bundle.resolve()):raise ValueError('Unsafe bundle path')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Bundle checksum mismatch: {name}')
        self.config=json.loads((self.bundle/'config.json').read_text())
        self.calibration=json.loads((self.bundle/'calibration.json').read_text())
        self.device=torch.device(device)
        self.model=ForecastNet(width=self.config['config']['filters'],temporal=True).to(self.device)
        self.model.load_state_dict(torch.load(self.bundle/'best.pt',map_location='cpu',weights_only=True),strict=True)
        self.model.eval()

    def predict(self,raw,dates):
        raw=np.asarray(raw,dtype='float32')
        if raw.ndim!=4 or raw.shape[:2]!=(5,23):
            raise ValueError('Expected five WFTS raw days in T,C,H,W order with 23 bands; not the 20-channel Tunisia cube')
        if min(raw.shape[-2:])<32 or any(n%32 for n in raw.shape[-2:]):
            raise ValueError('H/W must be >=32 and divisible by 32; preserve georeferencing when cropping upstream')
        dates=np.asarray(dates,dtype='datetime64[D]')
        if dates.shape!=(5,) or np.isnat(dates).any() or not np.all(np.diff(dates)==np.timedelta64(1,'D')):
            raise ValueError('Exactly five consecutive ordered daily dates are required')
        stats=self.config['statistics']
        x=torch.from_numpy(encode(raw,stats['means'],stats['stds']))
        settings=self.config['config']
        p=predict_scene(self.model,x,settings['inference_tile'],settings['inference_halo'],self.device)
        p=np.clip(p,1e-7,1-1e-7)
        logits=self.calibration['coef']*np.log(p/(1-p))+self.calibration['intercept']
        probability=(1/(1+np.exp(-np.clip(logits,-80,80)))).astype('float32')
        return dict(probability=probability,alert=(probability>=self.calibration['threshold']),
                    issued_for=str(dates[-1]+np.timedelta64(1,'D')),source_date=str(dates[-1]),
                    input_days=5,model=self.manifest['model_id'],threshold=self.calibration['threshold'])
