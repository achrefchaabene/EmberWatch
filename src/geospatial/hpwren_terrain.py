"""Conditional ground intersections for the HPWREN case; not observed fire GPS."""
import json,math
from pathlib import Path
from functools import lru_cache
from src.geospatial.skadi import SkadiTerrain
from src.geospatial.hpwren import pixel_to_ray
from src.geospatial.geolocation import intersect_terrain
ROOT=Path(__file__).resolve().parents[2]

@lru_cache(maxsize=1)
def terrain():return SkadiTerrain(ROOT/'data/raw/hpwren/terrain')

def ground_intersection(x,y,profile,image):
    sampler=terrain();ground=sampler(profile['latitude'],profile['longitude']);agl=float(profile['camera_agl_raw']);height=ground+agl
    ray=pixel_to_ray([x,y],image['width'],image['height'],profile)
    common=dict(field_validated=False,height_assumed=True,height_basis='Skadi EGM96 ground + published AGL interpreted as metres; mounting height not independently verified',dem_ground_elevation_m=ground,assumed_camera_elevation_m=height,vertical_datum='EGM96',max_range_m=10000,method='Local ENU ray / bilinear DEM, sampled at 10-m slant intervals; curvature/refraction omitted')
    try:hit=intersect_terrain(profile['latitude'],profile['longitude'],height,ray,sampler)
    except ValueError as error:return dict(**common,status='no_intersection',reason=str(error))
    variants=[]
    for label,h in [('height_minus_5m',height-5),('height_plus_5m',height+5),('published_site_elevation_plus_agl',float(profile['site_elevation_raw'])+agl)]:
        try:variants.append(dict(label=label,assumed_height_m=h,**intersect_terrain(profile['latitude'],profile['longitude'],h,ray,sampler)))
        except ValueError as error:variants.append(dict(label=label,assumed_height_m=h,status='no_intersection',reason=str(error)))
    distances=[v['slant_distance_m'] for v in variants if 'slant_distance_m' in v]+[hit['slant_distance_m']]
    return dict(**common,height_sensitive=(max(distances)-min(distances)>100),sensitivity_slant_range_m=[min(distances),max(distances)],status='modeled_ground_intersection',position_type='conditional terrain point; not an observed fire location',**hit,height_sensitivity=variants)

def bearing_to(latitude,longitude,target_latitude,target_longitude):
    """Spherical initial bearing; catalog check, not survey-grade geodesy."""
    a,b=map(math.radians,[latitude,target_latitude]);d=math.radians(target_longitude-longitude)
    return math.degrees(math.atan2(math.sin(d)*math.cos(b),math.cos(a)*math.sin(b)-math.sin(a)*math.cos(b)*math.cos(d)))%360
