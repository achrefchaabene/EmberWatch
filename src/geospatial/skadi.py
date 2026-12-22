"""Bilinear sampling of local Skadi HGT tiles; heights in EGM96 metres."""
import gzip,math
from pathlib import Path
import numpy as np

def interpolate(tile,u,v):
    n=tile.shape[0]
    if tile.shape!=(n,n) or n<2 or not (0<=u<=n-1 and 0<=v<=n-1):raise ValueError('Invalid raster coordinates')
    col=min(int(math.floor(u)),n-2);row=min(int(math.floor(v)),n-2);dx=u-col;dy=v-row
    z=tile[row:row+2,col:col+2].astype(float)
    if np.any(z==-32768) or not np.isfinite(z).all():raise ValueError('DEM void near requested location')
    return float(z[0,0]*(1-dx)*(1-dy)+z[0,1]*dx*(1-dy)+z[1,0]*(1-dx)*dy+z[1,1]*dx*dy)

class SkadiTerrain:
    def __init__(self,folder):self.folder=Path(folder);self.tiles={}
    def __call__(self,latitude,longitude):
        if not np.isfinite([latitude,longitude]).all() or not -90<latitude<90 or not -180<=longitude<180:raise ValueError('Invalid geographic coordinate')
        lat,lon=math.floor(latitude),math.floor(longitude);name=f"{'N' if lat>=0 else 'S'}{abs(lat):02d}{'E' if lon>=0 else 'W'}{abs(lon):03d}"
        if name not in self.tiles:
            path=self.folder/(name+'.hgt.gz')
            if not path.exists():raise ValueError('No local DEM coverage: '+name)
            with gzip.open(path,'rb') as f:data=f.read()
            n=math.isqrt(len(data)//2)
            if len(data)!=2*n*n or n not in [1201,3601]:raise ValueError('Unsupported HGT dimensions')
            self.tiles[name]=np.frombuffer(data,dtype='>i2').reshape(n,n)
        tile=self.tiles[name];n=tile.shape[0]-1
        return interpolate(tile,(longitude-lon)*n,(lat+1-latitude)*n)
