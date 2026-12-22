"""Country polygon inclusion without a Shapely dependency."""
import numpy as np
from matplotlib.path import Path

def contains_points(geometry,points):
    points=np.asarray(points,dtype=float).reshape(-1,2)
    if geometry['type'] not in ('Polygon','MultiPolygon'):raise ValueError('Polygon geometry required')
    polygons=geometry['coordinates'] if geometry['type']=='MultiPolygon' else [geometry['coordinates']]
    inside=np.zeros(len(points),dtype=bool)
    for polygon in polygons:
        accepted=Path(polygon[0]).contains_points(points,radius=1e-10)
        for hole in polygon[1:]:accepted &= ~Path(hole).contains_points(points,radius=1e-10)
        inside |= accepted
    return inside
