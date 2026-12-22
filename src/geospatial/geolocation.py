"""Local camera-ray/terrain intersection. Inputs must share a height datum.

Camera convention: x right, y down, z forward. Rotation maps camera to
ENU (east, north, up). Pixels must already be undistorted. Local tangent
approximation ignores Earth curvature/refraction; limit range to 10 km.
The smoke-base pixel, not the plume top, is the intended terrain contact.
"""
import math
import numpy as np

R = 6371008.8

def ray_from_pixel(pixel, intrinsic, camera_to_enu):
    k=np.asarray(intrinsic,dtype=float);rotation=np.asarray(camera_to_enu,dtype=float)
    if k.shape!=(3,3) or rotation.shape!=(3,3) or not np.isfinite(k).all() or not np.isfinite(rotation).all():
        raise ValueError('Finite 3x3 intrinsic and rotation matrices required')
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rotation),1,atol=1e-6):
        raise ValueError('camera_to_enu must be a proper rotation')
    if k[0,0]<=0 or k[1,1]<=0 or not np.allclose(k[2],[0,0,1]):
        raise ValueError('Invalid pinhole intrinsics')
    if len(pixel)!=2 or not np.isfinite(pixel).all(): raise ValueError('Finite pixel coordinates required')
    direction=rotation@np.linalg.solve(k,np.array([*pixel,1.]))
    return direction/np.linalg.norm(direction)

def position(latitude,longitude,east,north):
    return latitude+math.degrees(north/R), longitude+math.degrees(east/(R*math.cos(math.radians(latitude))))

def intersect_terrain(latitude,longitude,height_m,ray,terrain,max_range_m=10000,step_m=10):
    if not (-85<latitude<85 and -180<=longitude<=180 and np.isfinite(height_m)):
        raise ValueError('Invalid camera position')
    if not 0<step_m<=max_range_m<=10000: raise ValueError('Require 0 < step <= range <= 10000 m')
    ray=np.asarray(ray,dtype=float)
    if ray.shape!=(3,) or not np.isfinite(ray).all() or np.linalg.norm(ray)==0: raise ValueError('Invalid ray')
    ray=ray/np.linalg.norm(ray)
    def clearance(distance):
        east,north,up=ray*distance;lat,lon=position(latitude,longitude,east,north);ground=float(terrain(lat,lon))
        if not np.isfinite(ground): raise ValueError('Ray exits valid DEM coverage')
        return height_m+up-ground,lat,lon,ground
    if clearance(0)[0]<=0: raise ValueError('Camera must be above terrain in the same vertical datum')
    previous=0.
    for distance in np.append(np.arange(step_m,max_range_m,step_m),max_range_m):
        if clearance(distance)[0]<=0:
            lo,hi=previous,float(distance)
            for _ in range(35):
                mid=(lo+hi)/2
                if clearance(mid)[0]>0:lo=mid
                else:hi=mid
            _,lat,lon,ground=clearance(hi)
            return dict(latitude=lat,longitude=lon,elevation_m=ground,slant_distance_m=hi,bearing_degrees=float(math.degrees(math.atan2(ray[0],ray[1]))%360))
        previous=float(distance)
    raise ValueError('No terrain intersection inside configured range')

def bearing_error(predicted,reference):
    return abs((predicted-reference+180)%360-180)
