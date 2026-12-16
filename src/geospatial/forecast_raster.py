"""Convert a geographic center-coordinate grid to a masked probability COG."""
import hashlib
import json
from pathlib import Path
import tempfile
import uuid
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.shutil import copy as raster_copy

NODATA=-9999.0


def export_delivery(payload,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    lat=np.asarray(payload['grid']['latitude'],dtype='float64')
    lon=np.asarray(payload['grid']['longitude'],dtype='float64')
    p=np.asarray(payload['probability_grid'],dtype='float32')
    mask=np.asarray(payload['eligible_mask'],dtype=bool)
    if p.shape!=(len(lat),len(lon)) or mask.shape!=p.shape:
        raise ValueError('Grid dimensions disagree')
    if len(lat)<2 or len(lon)<2 or not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError('At least two finite centers per axis required')
    dx,dy=float(lon[1]-lon[0]),float(lat[0]-lat[1])
    if dx<=0 or dy<=0 or not np.allclose(np.diff(lon),dx) or not np.allclose(np.diff(lat),-dy):
        raise ValueError('Expected regular longitude ascending / latitude descending grid')
    if not mask.any() or not np.isfinite(p[mask]).all() or ((p[mask]<0)|(p[mask]>1)).any():
        raise ValueError('Eligible probabilities must be finite and within [0,1]')
    transform=from_origin(lon[0]-dx/2,lat[0]+dy/2,dx,dy)
    identity=json.dumps(dict(model=payload['model'],date=payload['forecast_for'],
                            cube=payload['cube_sha256'],probabilities=hashlib.sha256(p.tobytes()).hexdigest()),sort_keys=True)
    forecast_id=str(uuid.uuid5(uuid.NAMESPACE_URL,'emberwatch:'+identity))
    path=folder/'probability.tif'
    with tempfile.TemporaryDirectory() as tmp:
        raw=Path(tmp)/'raw.tif'
        with rasterio.open(raw,'w',driver='GTiff',width=len(lon),height=len(lat),count=1,
                           dtype='float32',crs='EPSG:4326',transform=transform,nodata=NODATA) as dst:
            dst.write(np.where(mask,p,NODATA).astype('float32'),1)
            dst.set_band_description(1,'probability_of_fire_next_day')
            dst.update_tags(forecast_id=forecast_id,forecast_type=payload['forecast_type'],
                            calibration=payload['calibration'],AREA_OR_POINT='Area')
        raster_copy(raw,path,driver='COG',compress='DEFLATE',blocksize=128,overview_resampling='average')
    with rasterio.open(path) as ds:
        if ds.tags(ns='IMAGE_STRUCTURE').get('LAYOUT')!='COG':
            raise ValueError('GDAL did not produce COG layout')
        bounds=list(ds.bounds)
        affine=list(ds.transform)[:6]
    manifest=dict(schema_version='0.1.0-proposal',contract_status='proposed_for_role_b_review',
        forecast_id=forecast_id,fire_event_id=None,scope='country_grid',issued_for=payload['forecast_for'],
        source_date=payload['source_date'],forecast_type=payload['forecast_type'],input_days=3,
        calibrated=True,calibration=payload['calibration'],model=payload['model'],top_drivers=[],
        raster=dict(path='/api/v1/forecast/tunisia/raster',filename=path.name,crs='EPSG:4326',
            value='probability_of_fire_next_day',format='COG',dtype='float32',nodata=NODATA,
            width=len(lon),height=len(lat),resolution_degrees=[dx,dy],resolution_m=None,
            transform=affine,transform_order='a,b,c,d,e,f (x=a*col+b*row+c; y=d*col+e*row+f)',
            bounds=bounds,bounds_order='west,south,east,north',
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        threshold=payload['threshold'],cube_sha256=payload['cube_sha256'],
        limitations=['Historical replay, not a live alert.',
                      'Country-grid extension requires Role B agreement; no fire event ID is asserted.',
                      '0.25-degree grid is coarse; resolution_m is null because EPSG:4326 uses degrees.',
                      'Drivers not computed for this forecast; empty list is not an attribution result.'])
    # Determine actual sequence length from the saved model protocol, never from a default example.
    if 'convlstm' in payload['model']:
        if 'input_days' in payload:
            manifest['input_days']=int(payload['input_days'])
        else:
            raise ValueError('Temporal sequence length provenance missing')
    else:
        manifest['input_days']=1
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest
