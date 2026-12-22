"""Acquire bounded, native Sentinel COG windows; preserve provenance and SCL."""
import hashlib
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from rasterio.enums import Resampling
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/tunisia_case_2023/sentinel2'
BBOX = [8.60, 36.90, 8.85, 37.025]  # context, not a surveyed fire perimeter

def main():
    catalog = json.loads((OUT/'catalog.json').read_text())
    selected = [next(f for f in catalog['features'] if f['id'] == name) for name in
                ['S2A_32SMF_20230712_0_L2A','S2B_32SMF_20230727_0_L2A']]
    evidence = {'bbox_wgs84': BBOX, 'retrieved': '2026-12-15', 'scenes': [],
                'source': 'https://earth-search.aws.element84.com/v1',
                'scope': 'Native DN windows from public L2A COGs, not full SAFE products',
                'field_validated': False}
    rgb, nbrs, masks = [], [], []
    reference_grid = None
    for item in selected:
        folder = OUT/item['id']; folder.mkdir(exist_ok=True)
        arrays = {}; sources = {}
        for band in ['red','green','blue','nir','swir22','scl']:
            asset = item['assets'][band]; path = folder/f'{band}.tif'
            if not path.exists():
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                                  CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', GDAL_HTTP_TIMEOUT='45'):
                    with rasterio.open(asset['href']) as src:
                        bounds = transform_bounds('EPSG:4326',src.crs,*BBOX)
                        w = from_bounds(*bounds,transform=src.transform)
                        left,top = int(np.floor(w.col_off)),int(np.floor(w.row_off))
                        window = Window(left,top,int(np.ceil(w.col_off+w.width))-left,
                                        int(np.ceil(w.row_off+w.height))-top)
                        data = src.read(window=window)
                        profile=src.profile.copy()
                        profile.update(width=data.shape[2],height=data.shape[1],
                                       transform=src.window_transform(window),compress='deflate')
                        with rasterio.open(path,'w',**profile) as dst:dst.write(data)
                print('Saved',item['id'],band,flush=True)
            sources[band] = {'href':asset['href'],'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                             'raster_bands':asset.get('raster:bands')}
        with rasterio.open(folder/'swir22.tif') as target:
            shape=(target.height,target.width); transform=target.transform; crs=target.crs
        grid=(shape,transform,crs)
        if reference_grid is None:reference_grid=grid
        assert grid==reference_grid, 'Dates must share the same comparison grid'
        for band in sources:
            with rasterio.open(folder/f'{band}.tif') as src:
                # Same tile origin and bounds; explicit reprojection handles resolution rounding.
                from rasterio.warp import reproject
                a=np.zeros(shape,dtype=np.float32)
                reproject(src.read(1),a,src_transform=src.transform,src_crs=src.crs,
                          dst_transform=transform,dst_crs=crs,
                          resampling=Resampling.nearest if band=='scl' else Resampling.average)
                arrays[band]=a
        scl=arrays['scl'].astype('uint8')
        good=np.isin(scl,[4,5])  # land only: exclude water from burned-context indices
        valid=good.copy()
        reflectance={}
        for band in ['red','green','blue','nir','swir22']:
            meta=item['assets'][band]['raster:bands'][0]
            valid &= arrays[band] != meta.get('nodata',0)
            assert item['properties'].get('earthsearch:boa_offset_applied') is True
            # Legacy Earth Search COG DN already subtracts BOA offset despite asset -0.1.
            # Applying that metadata offset again would corrupt reflectance and NBR.
            reflectance[band]=arrays[band]*meta['scale']
        den=reflectance['nir']+reflectance['swir22']
        valid &= den>1e-6
        nbr=np.divide(reflectance['nir']-reflectance['swir22'],den,
                      out=np.full(shape,np.nan,dtype='float32'),where=valid)
        nbrs.append(nbr);masks.append(valid)
        rgb.append(np.clip(np.stack([reflectance[k] for k in ['red','green','blue']],axis=-1)/.30,0,1))
        values,counts=np.unique(scl,return_counts=True)
        evidence['scenes'].append({'id':item['id'],'datetime':item['properties']['datetime'],
            'tile_cloud_percent':item['properties']['eo:cloud_cover'],
            'aoi_scl_counts':{str(int(k)):int(v) for k,v in zip(values,counts)},
            'aoi_cloud_shadow_snow_percent':float(100*np.isin(scl,[3,8,9,10,11]).mean()),
            'aoi_valid_land_scl_4_5_percent':float(100*valid.mean()),
            'earthsearch_boa_offset_applied':True,
            'reflectance_rule':'DN * 0.0001; BOA offset already applied in COG; do not subtract again',
            'offset_reference':'https://github.com/Element84/earth-search/issues/9','assets':sources})
    common=masks[0]&masks[1]; delta=nbrs[0]-nbrs[1]
    delta[~common]=np.nan
    with rasterio.open(OUT/'dnbr_context.tif','w',driver='GTiff',height=shape[0],width=shape[1],
                       count=1,dtype='float32',crs=crs,transform=transform,nodata=-9999,compress='deflate') as dst:
        dst.write(np.where(common,delta,-9999).astype('float32'),1)
    evidence['comparison']={'common_valid_pixels':int(common.sum()),
        'common_valid_percent':float(100*common.mean()),'dnbr_median':float(np.nanmedian(delta)),
        'interpretation':'Descriptive spectral change only; no burned-area threshold or model accuracy claimed',
        'cloud_review':'SCL automated screening and visual RGB review; residual haze/smoke possible'}
    fig,ax=plt.subplots(1,3,figsize=(15,4.2),constrained_layout=True)
    for i,label in enumerate(['Before: 12 July 2023','After: 27 July 2023']):
        ax[i].imshow(rgb[i]);ax[i].set_title(label+'\nSentinel-2 L2A, fixed RGB scale');ax[i].axis('off')
    im=ax[2].imshow(delta,cmap='RdYlGn_r',vmin=-.5,vmax=.8)
    ax[2].set_title('NBR before minus after\nCommon SCL-valid pixels only');ax[2].axis('off')
    fig.colorbar(im,ax=ax[2],shrink=.7,label='dNBR (descriptive)')
    fig.savefig(OUT/'before_after.png',dpi=150);plt.close(fig)
    (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence['comparison']))

if __name__=='__main__':main()
