"""WildfireSpreadTS ZIP reader. Never extracts the 48 GB archive.

Own controlled protocol: published year folds, common five-day sample domain,
train-only published statistics, deterministic full-scene validation/test.
This is not a numerical reproduction of the original paper's architectures.
"""
from collections import defaultdict, OrderedDict
from pathlib import Path
import hashlib
import re
import zipfile
import numpy as np
import rasterio
from rasterio.io import MemoryFile
import torch
from torch.utils.data import Dataset

FOLDS = [(2018,2019,2020,2021),(2018,2019,2021,2020),
         (2018,2020,2019,2021),(2018,2020,2021,2019),
         (2018,2021,2019,2020),(2018,2021,2020,2019),
         (2019,2020,2018,2021),(2019,2020,2021,2018),
         (2019,2021,2018,2020),(2019,2021,2020,2018),
         (2020,2021,2018,2019),(2020,2021,2019,2018)]
ANGLES = (7, 13, 19)


class Archive:
    def __init__(self, path, cache_bytes=256*1024**2):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(path)
        self.cache = OrderedDict()
        self.cache_bytes = cache_bytes
        self.used = 0
        self.events = defaultdict(list)
        for name in self.zip.namelist():
            match = re.search(r'(?:^|/)(201[89]|202[01])/([^/]+)/([^/]+\.tif)$', name, re.I)
            if match:
                year, event, _ = match.groups()
                self.events[(int(year), event)].append(name)
        for names in self.events.values():
            names.sort()
        if not self.events:
            raise ValueError('Expected ZIP paths .../2018/fire_name/YYYY-MM-DD.tif')

    def read(self, name):
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        with MemoryFile(self.zip.read(name)) as mem:
            with mem.open() as ds:
                value = ds.read().astype('float32')
        if value.shape[0] != 23:
            raise ValueError(f'Expected 23 raw bands: {name}: {value.shape}')
        while self.cache and self.used + value.nbytes > self.cache_bytes:
            _, old = self.cache.popitem(last=False)
            self.used -= old.nbytes
        if value.nbytes <= self.cache_bytes:
            self.cache[name] = value
            self.used += value.nbytes
        return value


def encode(x, means, stds):
    """43 channels: official 40 plus cos of each of the three angles."""
    x = x.copy()
    fire = np.floor(np.nan_to_num(x[:, -1], nan=0, posinf=0, neginf=0)/100)
    x[:, -1] = fire
    radians = np.deg2rad(x[:, ANGLES].copy())
    x[:, ANGLES] = np.sin(radians)
    lc_raw = x[:, 16].copy()
    valid_lc = np.isfinite(lc_raw) & (lc_raw >= 1) & (lc_raw <= 17)
    lc = np.clip(np.nan_to_num(lc_raw, nan=1), 1, 17).astype('int64')-1
    onehot = np.eye(17, dtype='float32')[lc].transpose(0,3,1,2)
    onehot *= valid_lc[:, None]
    x = (x - np.asarray(means)[None,:,None,None])/np.asarray(stds)[None,:,None,None]
    x = np.concatenate([x[:,:16], onehot, x[:,17:], (fire>0)[:,None], np.cos(radians)], axis=1)
    return np.nan_to_num(x, nan=0, posinf=0, neginf=0).astype('float32')


class Sequences(Dataset):
    def __init__(self, archive, years, stats, days=5, max_days=5, crop=128,
                 training=False, event_partition=None):
        self.archive, self.stats, self.days = archive, stats, days
        self.crop, self.training = crop, training
        if not 1 <= days <= max_days:
            raise ValueError('days must be within common max_days domain')
        self.samples = []
        for (year, event), files in sorted(archive.events.items()):
            if year not in years:
                continue
            # Stable event-level partition inside the published validation year.
            part = int(hashlib.sha256(f'{year}/{event}'.encode()).hexdigest()[:8],16)%2
            if event_partition is not None and part != event_partition:
                continue
            for target in range(max_days, len(files)):
                window = files[target-max_days:target+1]
                # Do not fabricate consecutive days if an event has gaps.
                dates = [np.datetime64(Path(n).stem[:10], 'D') for n in window]
                if any(b-a != np.timedelta64(1,'D') for a,b in zip(dates,dates[1:])):
                    continue
                self.samples.append((year,event,files,target))
        if not self.samples:
            raise ValueError(f'Empty split for years={years}, partition={event_partition}')

    def __len__(self):
        return len(self.samples)

    def sample_ids(self):
        return [f'{y}/{e}/{Path(f[t]).stem}' for y,e,f,t in self.samples]

    def __getitem__(self, index):
        _, _, files, target = self.samples[index]
        x = np.stack([self.archive.read(n) for n in files[target-self.days:target]])
        raw_y = self.archive.read(files[target])[-1]
        # Dataset uses NaN in the detection band to mean no fire, not missing labels.
        y = (np.nan_to_num(raw_y, nan=0, posinf=0, neginf=0)>0).astype('float32')
        h,w = y.shape
        if self.training:
            # Uniform random crops; no target-driven selection and no directional flips.
            side = min(self.crop,h,w)
            top = np.random.randint(h-side+1)
            left = np.random.randint(w-side+1)
            x,y = x[...,top:top+side,left:left+side], y[top:top+side,left:left+side]
            if side < self.crop:
                # Replicate inputs, but padded targets are excluded by a validity mask.
                valid = np.pad(np.ones_like(y),((0,self.crop-side),(0,self.crop-side)))
                x = np.pad(x,((0,0),(0,0),(0,self.crop-side),(0,self.crop-side)),mode='edge')
                y = np.pad(y,((0,self.crop-side),(0,self.crop-side)))
            else:
                valid = np.ones_like(y)
        else:
            # Full scene center-cropped to a multiple of 32, as upstream test policy.
            hh,ww = (h//32)*32,(w//32)*32
            if not hh or not ww:
                raise ValueError('Scene is smaller than 32 pixels')
            top,left = (h-hh)//2,(w-ww)//2
            x,y = x[...,top:top+hh,left:left+ww], y[top:top+hh,left:left+ww]
            valid = np.ones_like(y)
        x = encode(x, self.stats['means'], self.stats['stds'])
        return torch.from_numpy(x), torch.from_numpy(y[None]), torch.from_numpy(valid[None])
