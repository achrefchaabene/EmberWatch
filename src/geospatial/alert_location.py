"""Detection-to-ray adapter with explicit, uncalibrated sensitivity geometry."""
from copy import deepcopy
from datetime import datetime
import math
import numpy as np
from src.geospatial.hpwren import pixel_to_ray, angles
from src.geospatial.geolocation import intersect_terrain


def convex_hull(points):
    """Monotone chain in local lon/lat coordinates; suitable only for this local case."""
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return None
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    low=[];high=[]
    for group, sequence in ((low,points),(high,reversed(points))):
        for p in sequence:
            while len(group)>1 and cross(group[-2],group[-1],p)<=0:group.pop()
            group.append(p)
    hull=low[:-1]+high[:-1]
    return {'type':'Polygon','coordinates':[[list(p) for p in hull+[hull[0]]]]} if len(hull)>=3 else None


def geolocate_alert(payload,profile,image,terrain):
    """Use original image pixels and a supplied smoke-base point, never a plume top."""
    if payload.get('camera_id') != image['camera_id']:
        raise ValueError('No calibration available for this camera_id')
    if payload.get('image_size') != [image['width'],image['height']]:
        raise ValueError('image_size must match the calibrated original image, not a tile')
    stamp=str(payload.get('timestamp',''))
    try:
        parsed=datetime.fromisoformat(stamp.replace('Z','+00:00'))
        if parsed.utcoffset() is None:raise ValueError()
    except (TypeError,ValueError):raise ValueError('A timezone-aware detection timestamp is required')
    box=np.asarray(payload.get('box'),dtype=float)
    if box.shape!=(4,) or not np.isfinite(box).all():raise ValueError('Finite box [x1,y1,x2,y2] required')
    x1,y1,x2,y2=box;w,h=image['width'],image['height']
    if not (0<=x1<x2<=w and 0<=y1<y2<=h):raise ValueError('Box outside original image or degenerate')
    base=np.asarray(payload.get('smoke_base_pixel'),dtype=float)
    if base.shape!=(2,) or not np.isfinite(base).all() or not (x1<=base[0]<=x2 and y1<=base[1]<=y2):
        raise ValueError('Explicit smoke_base_pixel inside the box is required')
    assumptions=payload.get('sensitivity',{})
    policy=payload.get('location_policy','conditional_ground')
    if policy not in ('conditional_ground','bearing_only'):
        raise ValueError('location_policy must be conditional_ground or bearing_only')
    for flag in ('ground_contact_verified','calibration_applicability_verified'):
        if flag in payload and type(payload[flag]) is not bool:
            raise ValueError(flag+' must be a JSON boolean when supplied')
    if not isinstance(assumptions,dict):raise ValueError('sensitivity must be an object')
    yaw=float(assumptions.get('yaw_degrees',1));pitch=float(assumptions.get('pitch_degrees',.5));height_delta=float(assumptions.get('height_m',5))
    if not all(math.isfinite(v) for v in [yaw,pitch,height_delta]) or not (0<yaw<=5 and 0<pitch<=5 and 0<height_delta<=20):
        raise ValueError('Sensitivity limits: yaw/pitch in (0,5] degrees, height in (0,20] m')
    ray=pixel_to_ray(base,w,h,profile)
    result=dict(schema_version='0.1.0-proposal',alert_id=payload.get('alert_id'),camera_id=image['camera_id'],
        timestamp=stamp,box=box.tolist(),smoke_base_pixel=base.tolist(),**angles(ray),enu_ray=ray.tolist(),
        field_validated=False,approximate=True,source='supplied detection; not independent fire ground truth',
        calibration_date=profile['published_calibration'].get('calibration_date'),
        calibration_applicability_verified=False,location=None,
        uncertainty={'kind':'sampled_sensitivity_envelope_not_confidence_region','crs':'EPSG:4326',
                     'assumed_bounds':{'yaw_degrees':yaw,'pitch_degrees':pitch,'height_m':height_delta},
                     'geometry':None,'complete':False,'confidence_level':None})
    # A visible ridge/plume emergence is not the fire ground contact. Respect
    # explicit restrictions before even sampling terrain; never fabricate a hit.
    restrictions=[]
    if policy=='bearing_only':restrictions.append('Requested bearing-only review')
    if payload.get('ground_contact_verified') is False:restrictions.append('Smoke-base ground contact not verified')
    if payload.get('calibration_applicability_verified') is False:restrictions.append('Calibration applicability not verified for this capture')
    result['location_policy']=policy
    if restrictions:
        result.update(status='bearing_only',reason='; '.join(restrictions),
            direction_status='hypothetical_under_supplied_calibration',
            ground_contact_verified=payload.get('ground_contact_verified'),
            smoke_base_method=payload.get('smoke_base_method'),
            detection_status=payload.get('detection_status'))
        return result
    try:
        ground=float(terrain(profile['latitude'],profile['longitude']))
        camera_height=ground+float(profile['camera_agl_raw'])
        nominal=intersect_terrain(profile['latitude'],profile['longitude'],camera_height,ray,terrain)
    except (OSError,ValueError,FileNotFoundError) as exc:
        result.update(status='bearing_only',reason=str(exc));return result
    result.update(status='conditional_ground_location',location=nominal,
        height_basis='DEM ground plus published AGL interpreted as metres; unverified',
        vertical_datum='EGM96 for local Skadi case',max_range_m=10000)
    hits=[];failures=0
    for dy in [-yaw,0,yaw]:
        for dp in [-pitch,0,pitch]:
            changed=deepcopy(profile)
            changed['published_calibration']['yaw']+=dy
            changed['published_calibration']['pitch']+=dp
            direction=pixel_to_ray(base,w,h,changed)
            for dz in [-height_delta,0,height_delta]:
                try:
                    point=intersect_terrain(profile['latitude'],profile['longitude'],camera_height+dz,direction,terrain)
                    hits.append([point['longitude'],point['latitude']])
                except ValueError:failures+=1
    # A missing intersection can imply an unbounded/open region. Do not close it into a finite polygon.
    result['uncertainty'].update(samples=27,successful_samples=len(hits),failed_samples=failures,
        complete=failures==0,geometry=convex_hull(hits) if failures==0 else None,
        limitation='Finite perturbation grid under assumed bounds; not a probabilistic guarantee or field validation')
    return result
