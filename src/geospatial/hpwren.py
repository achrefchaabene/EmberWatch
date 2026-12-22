"""HPWREN native fisheye pixel/ENU adapter.

Derived from the published HPWREN camera renderer: fragmentShader and
setCalibrationValues in https://www.hpwren.ucsd.edu/cameras/ (cached snapshot).
Normalized image coordinates use width for both axes. Centre offsets are
published for a 3072-pixel-wide frame. Output is ENU, not camera coordinates.
This reproduces a published projection model; it is not independent calibration.
"""
import math
import numpy as np

def basis(profile):
    c=profile['published_calibration']
    yaw,pitch,roll=np.radians([profile['nominal_azimuth_degrees']+c['yaw'],c['pitch'],c['roll']])
    bore=np.array([np.cos(pitch)*np.sin(yaw),np.cos(pitch)*np.cos(yaw),np.sin(pitch)])
    right=np.array([bore[1],-bore[0],0.]);right/=np.linalg.norm(right)
    angle=-roll
    right=right*np.cos(angle)+np.cross(bore,right)*np.sin(angle)+bore*np.dot(bore,right)*(1-np.cos(angle))
    up=np.cross(right,bore)
    return bore,right,up

def radius(theta,profile):
    c=profile['published_calibration'];k=c['k_ratio']/np.radians(profile['nominal_horizontal_fov_degrees'])
    return k*theta*(1+c['k1']*theta**2+c['k2']*theta**4)

def pixel_to_ray(pixel,width,height,profile):
    x,y=map(float,pixel)
    if width<=0 or height<=0 or not np.isfinite([x,y]).all() or not (0<=x<width and 0<=y<height):
        raise ValueError('Pixel outside the original full-resolution image')
    c=profile['published_calibration'];bore,right,up=basis(profile)
    delta=np.array([x/width-.5-c['cx']/3072,(height/2-y)/width+c['cy']/3072]);r=float(np.linalg.norm(delta))
    theta_grid=np.linspace(0,np.pi/2,256)
    derivative=1+3*c['k1']*theta_grid**2+5*c['k2']*theta_grid**4
    if np.any(derivative<=0):raise ValueError('Non-monotonic lens; unsupported inversion domain')
    if r>radius(np.pi/2,profile):raise ValueError('Pixel outside supported forward lens hemisphere')
    if r<1e-14:return bore
    lo,hi=0.,np.pi/2
    for _ in range(60):
        mid=(lo+hi)/2
        if radius(mid,profile)<r:lo=mid
        else:hi=mid
    theta=(lo+hi)/2
    ray=np.cos(theta)*bore+np.sin(theta)*(delta[0]*right+delta[1]*up)/r
    return ray/np.linalg.norm(ray)

def ray_to_pixel(ray,width,height,profile):
    """Forward projection for model consistency tests; not a reference bearing."""
    direction=np.asarray(ray,dtype=float)
    if direction.shape!=(3,) or not np.isfinite(direction).all() or np.linalg.norm(direction)==0:raise ValueError('Invalid direction')
    direction=direction/np.linalg.norm(direction);bore,right,up=basis(profile)
    cosine=float(np.dot(direction,bore))
    if cosine<0:raise ValueError('Direction behind camera')
    theta=math.acos(np.clip(cosine,-1,1));xy=np.array([np.dot(direction,right),np.dot(direction,up)])
    if np.linalg.norm(xy)>1e-14:xy=radius(theta,profile)*xy/np.linalg.norm(xy)
    c=profile['published_calibration'];xy+=np.array([c['cx']/3072,-c['cy']/3072])
    return np.array([(xy[0]+.5)*width,height/2-xy[1]*width])

def angles(ray):
    return dict(azimuth_degrees=math.degrees(math.atan2(ray[0],ray[1]))%360,
                elevation_degrees=math.degrees(math.atan2(ray[2],math.hypot(ray[0],ray[1]))))
