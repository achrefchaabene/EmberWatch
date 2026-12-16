"""Intersect an undistorted smoke-base pixel with a georeferenced DEM."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import rasterio
from rasterio.warp import transform
from src.geospatial.geolocation import ray_from_pixel,intersect_terrain

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--camera',type=Path,required=True);p.add_argument('--dem',type=Path,required=True);p.add_argument('--pixel',nargs=2,type=float,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    camera=json.loads(a.camera.read_text(encoding='utf-8'))
    if camera.get('pixels_undistorted') is not True: raise ValueError('Undistort pixels using the camera calibration first')
    if not camera.get('height_datum') or camera.get('dem_height_datum') != camera['height_datum']:
        raise ValueError('Declare matching height_datum and dem_height_datum after verifying the DEM documentation')
    if not (0 <= a.pixel[0] < camera['image_width'] and 0 <= a.pixel[1] < camera['image_height']):
        raise ValueError('Pixel is outside the calibrated image dimensions')
    ray=ray_from_pixel(a.pixel,camera['intrinsic'],camera['camera_to_enu'])
    with rasterio.open(a.dem) as dem:
        if not dem.crs: raise ValueError('DEM requires a CRS')
        def terrain(lat,lon):
            xx,yy=transform('EPSG:4326',dem.crs,[lon],[lat]);row,col=dem.index(xx[0],yy[0])
            if not (0<=row<dem.height and 0<=col<dem.width): return np.nan
            v=next(dem.sample([(xx[0],yy[0])],masked=True))[0]
            return np.nan if np.ma.is_masked(v) else float(v)
        result=intersect_terrain(camera['latitude'],camera['longitude'],camera['elevation_m'],ray,terrain)
    result.update(camera_id=camera['camera_id'],height_datum=camera['height_datum'],method='local ENU ray / DEM first sampled crossing',field_validated=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
