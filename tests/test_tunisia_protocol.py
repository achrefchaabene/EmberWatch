import unittest
import numpy as np
import xarray as xr
from src.data.tunisia_protocol import indices,fit_scaler,scale
from src.geospatial.geolocation import ray_from_pixel,intersect_terrain,bearing_error,R

class ProtocolTests(unittest.TestCase):
 def test_split_boundaries(self):
  dates=np.arange('2019-01-01','2026-01-01',dtype='datetime64[D]')
  c=xr.Dataset({'target_is_available':('valid_time',np.ones(len(dates)))},coords={'valid_time':dates})
  sets=[]
  for name in ['train','calibration','selection','test']:
   ix=indices(c,name,3);source=dates[ix];target=source+np.timedelta64(1,'D');sets.append(set(target.astype(str)))
   self.assertTrue(np.all(source<target))
   self.assertFalse(any(str(d) in ['2022-12-31','2023-06-30','2023-12-31','2025-12-31'] for d in source))
  for i,a in enumerate(sets):
   for b in sets[i+1:]: self.assertFalse(a&b)
 def test_scaling_train_and_mask_only(self):
  dates=np.array(['2020-01-01','2023-01-01'],dtype='datetime64[D]')
  c=xr.Dataset({'target_is_available':('valid_time',[1,1]),'is_tunisia_cell':(('latitude','longitude'),[[1,0],[1,0]])},coords={'valid_time':dates})
  x=np.zeros((2,2,2,2),dtype='float32');x[0,:,:,1]=[[2,999],[4,999]];x[1,...,1]=1000
  mean,std=fit_scaler(x,c);self.assertEqual(float(mean[0]),3);self.assertEqual(float(std[0]),1)
  self.assertEqual(float(scale(x,mean,std)[1,0,0,1]),997)

class GeolocationTests(unittest.TestCase):
 def test_flat_terrain_known_intersection(self):
  theta=np.radians(45);rotation=np.array([[1,0,0],[0,-np.sin(theta),np.cos(theta)],[0,-np.cos(theta),-np.sin(theta)]])
  ray=ray_from_pixel([320,240],[[500,0,320],[0,500,240],[0,0,1]],rotation)
  r=intersect_terrain(36,10,100,ray,lambda lat,lon:0)
  self.assertAlmostEqual(r['slant_distance_m'],100*np.sqrt(2),places=5)
  self.assertAlmostEqual((r['latitude']-36)*np.pi/180*R,100,places=5)
  self.assertAlmostEqual(r['longitude'],10);self.assertAlmostEqual(r['bearing_degrees'],0)
 def test_no_intersection_and_invalid_rotation(self):
  with self.assertRaises(ValueError):intersect_terrain(36,10,100,[0,0,1],lambda lat,lon:0,max_range_m=100)
  with self.assertRaises(ValueError):ray_from_pixel([0,0],np.eye(3),np.ones((3,3)))
 def test_missing_dem_and_height(self):
  with self.assertRaises(ValueError):intersect_terrain(36,10,100,[0,0,-1],lambda lat,lon:np.nan)
  with self.assertRaises(ValueError):intersect_terrain(36,10,-1,[0,0,-1],lambda lat,lon:0)
 def test_bearing_wrap(self):self.assertEqual(bearing_error(359,1),2)

class LabelTests(unittest.TestCase):
 def test_hotspot_taxonomy(self):
  from src.data.firms_labels import is_presumed_vegetation
  self.assertTrue(is_presumed_vegetation('0'))
  for value in ['1','2','3','',None,'unknown']:
   self.assertFalse(is_presumed_vegetation(value))
 def test_country_polygon_holes_and_islands(self):
  from src.geospatial.boundaries import contains_points
  geometry={'type':'MultiPolygon','coordinates':[
   [[[0,0],[4,0],[4,4],[0,4],[0,0]],[[1,1],[2,1],[2,2],[1,2],[1,1]]],
   [[[6,6],[7,6],[7,7],[6,7],[6,6]]]]}
  actual=contains_points(geometry,[[.5,.5],[1.5,1.5],[5,5],[6.5,6.5]])
  np.testing.assert_array_equal(actual,[True,False,False,True])

if __name__=='__main__':unittest.main()
