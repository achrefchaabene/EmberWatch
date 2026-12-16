import unittest,json
from pathlib import Path
import numpy as np
from src.geospatial.hpwren import basis,pixel_to_ray,ray_to_pixel,angles
from src.geospatial.geolocation import bearing_error

class NativeLensTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  root=Path(__file__).resolve().parents[1];cls.profile=json.loads((root/'artifacts/hpwren/boucher_hill_north_profile.json').read_text(encoding='utf-8'))
 def test_published_optical_axis(self):
  p=self.profile;c=p['published_calibration'];pixel=[1536+c['cx'],1024+c['cy']]
  a=angles(pixel_to_ray(pixel,3072,2048,p));self.assertLess(bearing_error(a['azimuth_degrees'],p['nominal_azimuth_degrees']+c['yaw']),1e-10);self.assertAlmostEqual(a['elevation_degrees'],c['pitch'],places=10)
 def test_orthonormal_enu_frame(self):
  b,r,u=basis(self.profile);np.testing.assert_allclose(np.stack([r,u,b])@np.stack([r,u,b]).T,np.eye(3),atol=1e-12)
 def test_image_grid_round_trip(self):
  for x in np.linspace(200,2800,8):
   for y in np.linspace(200,1800,6):
    ray=pixel_to_ray([x,y],3072,2048,self.profile);np.testing.assert_allclose(ray_to_pixel(ray,3072,2048,self.profile),[x,y],atol=1e-8)
 def test_resize_preserves_rays(self):
  np.testing.assert_allclose(pixel_to_ray([2000,1200],3072,2048,self.profile),pixel_to_ray([1000,600],1536,1024,self.profile),atol=1e-12)
 def test_invalid_pixel_rejected(self):
  for p in [[-1,0],[3072,100],[100,float('nan')]]:
   with self.assertRaises(ValueError):pixel_to_ray(p,3072,2048,self.profile)

class TerrainTests(unittest.TestCase):
 def test_bilinear_plane(self):
  from src.geospatial.skadi import interpolate
  grid=np.array([[10,12],[13,15]],dtype='int16');self.assertAlmostEqual(interpolate(grid,.25,.5),12)
 def test_void_and_bounds(self):
  from src.geospatial.skadi import interpolate
  with self.assertRaises(ValueError):interpolate(np.array([[1,2],[3,-32768]]),.5,.5)
  with self.assertRaises(ValueError):interpolate(np.ones((2,2)),-.1,.5)
 def test_local_real_terrain_hit_and_distant_rejection(self):
  from src.geospatial.hpwren_terrain import ground_intersection
  root=Path(__file__).resolve().parents[1];folder=root/'artifacts/hpwren';profile=json.loads((folder/'boucher_hill_north_profile.json').read_text(encoding='utf-8'));image=json.loads((folder/'image_manifest.json').read_text(encoding='utf-8'))
  hit=ground_intersection(1536,1300,profile,image);self.assertEqual(hit['status'],'modeled_ground_intersection');self.assertFalse(hit['field_validated']);self.assertTrue(hit['height_assumed']);self.assertGreater(hit['slant_distance_m'],1000);self.assertLess(hit['slant_distance_m'],3000)
  self.assertEqual(ground_intersection(2190,978,profile,image)['status'],'no_intersection')
 def test_height_sensitivity_is_exposed(self):
  from src.geospatial.hpwren_terrain import ground_intersection
  root=Path(__file__).resolve().parents[1];folder=root/'artifacts/hpwren';profile=json.loads((folder/'boucher_hill_north_profile.json').read_text(encoding='utf-8'));image=json.loads((folder/'image_manifest.json').read_text(encoding='utf-8'))
  self.assertTrue(ground_intersection(2200,1500,profile,image)['height_sensitive'])
