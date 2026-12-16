"""Check reference review declarations; code cannot certify their truth."""
from datetime import datetime
import math

def required(row,key):
    raw=row.get(key,'')
    value='' if raw is None else str(raw).strip()
    if not value:raise ValueError(f'Reference field required: {key}')
    return value

def number(row,key,minimum=None):
    try:value=float(required(row,key))
    except (TypeError,ValueError) as exc:raise ValueError(f'Invalid reference number: {key}') from exc
    if not math.isfinite(value) or (minimum is not None and value<minimum):raise ValueError(f'Invalid reference number: {key}')
    return value

def timestamp(value):
    try:stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
    except ValueError as exc:raise ValueError('Invalid reference timestamp') from exc
    if stamp.utcoffset() is None:raise ValueError('Reference timestamp requires a timezone')
    return stamp

def validate_reference_rows(rows,image,kind):
    if kind not in ['angular','ground']:raise ValueError('Unknown reference kind')
    if not rows:raise ValueError('No independently reviewed references supplied')
    ids=set();pixels=set();result=[]
    for raw in rows:
        row=dict(raw)
        if required(row,'review_status')!='reviewed_independent':
            raise ValueError('Reference is not reviewed_independent; provisional/draft annotations cannot be scored')
        if required(row,'used_for_pose_fitting').lower()!='false':
            raise ValueError('Reference must be held out: used_for_pose_fitting must be false')
        for key in ['reference_id','reference_source','independent_reviewer','calibration_applicability_source']:row[key]=required(row,key)
        if row['reference_id'] in ids:raise ValueError('Duplicate reference_id')
        ids.add(row['reference_id'])
        if required(row,'camera_id')!=image['camera_id']:raise ValueError('Reference belongs to another camera')
        if timestamp(required(row,'image_timestamp_utc'))!=timestamp(image['capture_timestamp_utc_from_archive_filename']):raise ValueError('Reference belongs to another image timestamp')
        x,y=(number(row,key) for key in ['pixel_x','pixel_y'])
        if not (0<=x<image['width'] and 0<=y<image['height']):raise ValueError('Reference pixel outside original image')
        if (x,y) in pixels:raise ValueError('Duplicate reference pixel')
        pixels.add((x,y));row.update(pixel_x=x,pixel_y=y,pixel_uncertainty_px=number(row,'pixel_uncertainty_px',0))
        if kind=='angular':
            ref=number(row,'reference_bearing_degrees')
            if not 0<=ref<360:raise ValueError('Reference bearing must be in [0,360)')
            if required(row,'bearing_frame')!='true_north':raise ValueError('Reference bearing must use true_north')
            required(row,'reference_method')
            row.update(reference_bearing_degrees=ref,reference_bearing_uncertainty_degrees=number(row,'reference_bearing_uncertainty_degrees',0))
        else:
            if required(row,'coordinate_crs')!='EPSG:4326':raise ValueError('Ground references must be in EPSG:4326; transform and review other datums first')
            if required(row,'ground_contact_confirmed').lower()!='true':raise ValueError('Ground contact must be confirmed')
            required(row,'camera_height_source')
            lat,lon=(number(row,key) for key in ['reference_latitude','reference_longitude'])
            if not (-90<=lat<=90 and -180<=lon<=180):raise ValueError('Invalid reference coordinates')
            row.update(reference_latitude=lat,reference_longitude=lon,reference_uncertainty_m=number(row,'reference_uncertainty_m',0))
        result.append(row)
    return result
