"""Acquire a Copernicus camera-area DEM and summarize frozen scene/event errors.

Never replaces production terrain, checkpoints, calibration or formal references.
"""
import csv, hashlib, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import requests
import rasterio
from rasterio.merge import merge
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.geospatial.skadi import SkadiTerrain
from src.geospatial.geolocation import intersect_terrain,position,R
from src.geospatial.hpwren import pixel_to_ray

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/role_c_closure_20261216'
RAW=ROOT/'data/raw/hpwren/copernicus_glo30'
ATTRIBUTION='produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved'

def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def download(url,path):
    if path.exists():return
    tmp=path.with_suffix(path.suffix+'.partial')
    with requests.get(url,stream=True,timeout=(20,90)) as r:
        r.raise_for_status()
        with tmp.open('wb') as f:
            for block in r.iter_content(1024**2):
                f.write(block)
                if f.tell()>160*1024**2:raise ValueError('Unexpected source size >160 MiB')
    tmp.replace(path);print('Downloaded '+path.name,flush=True)

class RasterTerrain:
    """Bilinear pixel-center GeoTIFF sampler; no vertical-datum conversion."""
    def __init__(self,path):
        with rasterio.open(path) as ds:
            if ds.crs.to_epsg()!=4326:raise ValueError('EPSG:4326 required')
            self.transform=ds.transform;self.data=ds.read(1);self.nodata=ds.nodata
    def __call__(self,lat,lon):
        col,row=(~self.transform)*(lon,lat);col-=.5;row-=.5
        c,r=math.floor(col),math.floor(row)
        if r<0 or c<0 or r+1>=self.data.shape[0] or c+1>=self.data.shape[1]:raise ValueError('Outside DEM sample support')
        z=self.data[r:r+2,c:c+2].astype(float)
        if not np.isfinite(z).all() or (self.nodata is not None and (z==self.nodata).any()):raise ValueError('DEM void')
        dx,dy=col-c,row-r
        return float(z[0,0]*(1-dx)*(1-dy)+z[0,1]*dx*(1-dy)+z[1,0]*(1-dx)*dy+z[1,1]*dx*dy)

def acquire():
    OUT.mkdir(exist_ok=True);RAW.mkdir(parents=True,exist_ok=True)
    manifest=[];paths=[]
    for west in [118,117]:
        name=f'Copernicus_DSM_COG_10_N33_00_W{west}_00_DEM'
        url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif';path=RAW/(name+'.tif')
        download(url,path)
        with rasterio.open(path) as ds:
            assert ds.crs.to_epsg()==4326 and ds.count==1 and ds.width==3600 and ds.height==3600
            manifest.append(dict(url=url,path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),
                crs=str(ds.crs),shape=[ds.height,ds.width],transform=list(ds.transform)[:6],nodata=ds.nodata))
        paths.append(path)
    datasets=[rasterio.open(p) for p in paths]
    try:
        # Snap to the native half-pixel-offset source grid, rather than shift it
        # to round degree boundaries and create a spurious empty edge column.
        t=datasets[0].transform
        c0=math.floor((-117.06-t.c)/t.a);c1=math.ceil((-116.78-t.c)/t.a)
        r0=math.floor((33.47-t.f)/t.e);r1=math.ceil((33.20-t.f)/t.e)
        west,north=t*(c0,r0);east,south=t*(c1,r1)
        data,transform=merge(datasets,bounds=(west,south,east,north),nodata=-9999,dtype='float32')
        profile=datasets[0].profile.copy();profile.update(driver='GTiff',width=data.shape[-1],height=data.shape[-2],transform=transform,
             count=1,nodata=-9999,dtype='float32',compress='deflate',tiled=True,blockxsize=256,blockysize=256)
    finally:
        for ds in datasets:ds.close()
    clipped=OUT/'copernicus_camera_area.tif'
    with rasterio.open(clipped,'w',**profile) as dst:
        dst.write(data);dst.update_tags(vertical_datum='EGM2008',units='metre',product='Copernicus GLO-30 DSM, cropped',attribution=ATTRIBUTION)
    assert np.isfinite(data).all() and not (data==-9999).any()
    cam=json.loads((ROOT/'artifacts/hpwren/boucher_hill_north_profile.json').read_text())
    cop=RasterTerrain(clipped);skadi=SkadiTerrain(ROOT/'data/raw/hpwren/terrain')
    heights={name:sampler(cam['latitude'],cam['longitude']) for name,sampler in [('copernicus_egm2008',cop),('skadi_egm96',skadi)]}
    rows=[]
    for pixel in [(1536,1600),(1200,1450),(1800,1450),(1536,1200)]:
        ray=pixel_to_ray(pixel,3072,2048,cam);hits={}
        for name,sampler in [('copernicus_egm2008',cop),('skadi_egm96',skadi)]:
            try:hits[name]=dict(status='hit',**intersect_terrain(cam['latitude'],cam['longitude'],heights[name]+35,ray,sampler))
            except ValueError as e:hits[name]=dict(status='no_hit',reason=str(e))
        row=dict(pixel=pixel,results=hits)
        if all(x['status']=='hit' for x in hits.values()):
            a,b=hits.values();north=math.radians(a['latitude']-b['latitude'])*R;east=math.radians(a['longitude']-b['longitude'])*R*math.cos(math.radians(cam['latitude']))
            row['horizontal_separation_m']=math.hypot(north,east)
        rows.append(row)
    # coverage of all directions out to 10 km, independent of ray-intersection outcome
    coverage=0
    for angle in range(0,360,5):
        a=math.radians(angle);lat,lon=position(cam['latitude'],cam['longitude'],10000*math.sin(a),10000*math.cos(a));cop(lat,lon);coverage+=1
    result=dict(date='2026-12-16',status='acquired_and_checked',product='Copernicus GLO-30 public DSM',
        horizontal_crs='EPSG:4326',vertical_datum='EGM2008',units='metre',sources=manifest,
        clip=dict(path=str(clipped.relative_to(ROOT)),sha256=sha(clipped),shape=list(data.shape),transform=list(transform)[:6],
                  valid_pixels=int(data.size),nodata_pixels=0),camera_ground_by_own_datum_m=heights,
        coverage_checks_at_10km=coverage,conditional_ray_sensitivity=rows,attribution=ATTRIBUTION,
        documentation=['https://registry.opendata.aws/copernicus-dem/','https://copernicus-dem-30m.s3.amazonaws.com/readme.html',
         'https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM'],
        limitations=['EGM2008 and EGM96 not transformed; elevations must not be subtracted as height accuracy',
         'Camera height reset to each DSM surface + assumed 35 m; not the same surveyed absolute camera position',
         'Both DEMs can share upstream information; this is not independent ground truth',
         'DSM includes canopy/buildings; surface is not guaranteed bare ground',
         'No API terrain, camera calibration, checkpoint, threshold or formal reference changed',
         'Pixel examples are synthetic geometry probes, not observed fires; no ≤2 degree or ground accuracy claim'])
    dump(OUT/'copernicus_evidence.json',result)
    print('Copernicus acquisition and 72 coverage probes passed',flush=True)

def frozen_errors():
    path=ROOT/'artifacts/wfts_explanations_final/analysis.json';analysis=json.loads(path.read_text())
    records=analysis['scene_errors'];assert len(records)==24
    events=defaultdict(list)
    for row in records:
        assert row['true_positive']+row['false_negative']==row['positive_pixels']
        events['/'.join(row['sample_id'].split('/')[:2])].append(row)
    def aggregate(items):
        tp=sum(r['true_positive'] for r in items);fp=sum(r['false_positive'] for r in items);fn=sum(r['false_negative'] for r in items)
        return dict(scenes=len(items),positive_pixels=sum(r['positive_pixels'] for r in items),tp=tp,fp=fp,fn=fn,
             precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
             f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
    event_rows=[dict(event_id=k,**aggregate(v)) for k,v in sorted(events.items())]
    bands={name:aggregate([r for r in records if pred(r['positive_pixels'])]) for name,pred in [
        ('zero',lambda n:n==0),('1_to_10',lambda n:1<=n<=10),('11_to_100',lambda n:11<=n<=100),('over_100',lambda n:n>100)]}
    result=dict(date='2026-12-16',source=str(path.relative_to(ROOT)),source_sha256=sha(path),partition=analysis['partition'],
       sampled=True,events=len(events),scenes=len(records),pooled_counts=aggregate(records),
       macro_f1_defined_events=float(np.mean([r['f1'] for r in event_rows if r['f1'] is not None])),
       undefined_event_f1=sum(r['f1'] is None for r in event_rows),scene_activity_bands=bands,event_rows=event_rows,
       missed_positive_scenes=[r for r in records if r['positive_pixels'] and not r['true_positive']],
       top_false_negative_scenes=sorted(records,key=lambda r:r['false_negative'],reverse=True)[:5],
       limitations=['No independent burned-area/perimeter/event-size labels present',
        'Positive pixel count measures sampled target-scene activity, not event hectares',
        'Some events have multiple sampled dates; do not sum pixel-days into burned area',
        'Event coverage is incomplete and uniformly sampled scenes do not uniformly sample events',
        'Macro F1 is descriptive over defined sampled events; undefined F1 events retained explicitly',
        'No threshold tuning, inference, training or new held-out test; C07 physical fire-size requirement remains partial'])
    assert result['pooled_counts']['tp']==2658 and result['pooled_counts']['fp']==2150 and result['pooled_counts']['fn']==2030
    dump(OUT/'frozen_error_review.json',result)
    with (OUT/'sampled_event_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(event_rows[0]));w.writeheader();w.writerows(event_rows)
    print('Frozen error review completed; no physical fire-size labels invented',flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    frozen_errors();acquire()
