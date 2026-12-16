import json,unittest
from pathlib import Path
import numpy as np
import torch
from scripts.analyze_wfts_final import GROUPS,permute_group
from src.geospatial.alert_location import convex_hull,geolocate_alert

ROOT=Path(__file__).resolve().parents[1]

class ExplanationTests(unittest.TestCase):
 def test_groups_cover_encoded_features_once(self):
  values=[i for group in GROUPS.values() for i in group]
  self.assertEqual(sorted(values),list(range(43)))
 def test_permutation_preserves_time_and_categorical_coupling(self):
  x=torch.arange(5*43*32*32).reshape(5,43,32,32).float();original=x.clone()
  out=permute_group(x,[38,39],42)
  torch.testing.assert_close(x,original);torch.testing.assert_close(out[:,0],x[:,0])
  self.assertFalse(torch.equal(out[:,38],x[:,38]));torch.testing.assert_close(out[:,39]-out[:,38],x[:,39]-x[:,38])
  torch.testing.assert_close(out[1,38]-out[0,38],x[1,38]-x[0,38])
  torch.testing.assert_close(out,permute_group(x,[38,39],42))

class AlertLocationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  folder=ROOT/'artifacts/hpwren'
  cls.profile=json.loads((folder/'boucher_hill_north_profile.json').read_text())
  cls.image=json.loads((folder/'image_manifest.json').read_text())
 def payload(self):
  return dict(camera_id=self.image['camera_id'],image_size=[3072,2048],timestamp='2026-10-05T20:30:04Z',
              box=[1450,1400,1600,1650],smoke_base_pixel=[1536,1600],alert_id='synthetic-software-test')
 def test_flat_terrain_has_explicit_nonprobabilistic_envelope(self):
  result=geolocate_alert(self.payload(),self.profile,self.image,lambda lat,lon:1000.)
  self.assertEqual(result['status'],'conditional_ground_location');self.assertFalse(result['field_validated'])
  self.assertTrue(result['uncertainty']['complete']);self.assertIsNone(result['uncertainty']['confidence_level'])
  self.assertEqual(result['uncertainty']['samples'],27);self.assertEqual(result['uncertainty']['geometry']['type'],'Polygon')
  ring=result['uncertainty']['geometry']['coordinates'][0];self.assertEqual(ring[0],ring[-1])
 def test_unknown_camera_tile_coordinates_and_missing_base_rejected(self):
  for key,value in [('camera_id','other'),('image_size',[640,640]),('smoke_base_pixel',None),('timestamp','2026-01-01')]:
   p=self.payload();p[key]=value
   with self.assertRaises(ValueError):geolocate_alert(p,self.profile,self.image,lambda a,b:1000.)
 def test_invalid_sensitivity_and_box_rejected(self):
  for box in [[0,0,0,20],[1600,1650,1450,1400],[0,0,float('inf'),20]]:
   p=self.payload();p['box']=box
   with self.assertRaises(ValueError):geolocate_alert(p,self.profile,self.image,lambda a,b:1000.)
  p=self.payload();p['sensitivity']={'yaw_degrees':float('nan')}
  with self.assertRaises(ValueError):geolocate_alert(p,self.profile,self.image,lambda a,b:1000.)
 def test_missing_terrain_preserves_bearing(self):
  def missing(a,b):raise ValueError('DEM coverage missing')
  result=geolocate_alert(self.payload(),self.profile,self.image,missing)
  self.assertEqual(result['status'],'bearing_only');self.assertIsNone(result['location'])
  self.assertIsNone(result['uncertainty']['geometry'])
 def test_degenerate_hull_not_presented_as_area(self):
  self.assertIsNone(convex_hull([[1,1],[2,2],[3,3]]))
 def test_ground_distance_metric(self):
  from scripts.evaluate_m5_ground import distance_m
  self.assertEqual(distance_m(33,-117,33,-117),0)
  self.assertAlmostEqual(distance_m(0,0,.001,0),111.195,places=2)

class EvidenceTests(unittest.TestCase):
 def test_tunisia_case_provenance_and_target_limitations(self):
  import hashlib
  folder=ROOT/'artifacts/tunisia_case_2023';evidence=json.loads((folder/'case_evidence.json').read_text())
  self.assertEqual(evidence['target_date'],'2023-07-27')
  self.assertEqual(evidence['independent_source']['sha256'],hashlib.sha256((folder/'UNOSAT_3647_20230727.pdf').read_bytes()).hexdigest())
  self.assertEqual(sum(evidence['daily_context_detections'].values()),97)
  self.assertEqual(evidence['daily_context_detections']['2023-07-27'],0)
  self.assertIn('NOT a blind test',evidence['evaluation_role'])
 def test_analysis_notebook_and_inputs_compile_and_match(self):
  import zipfile,hashlib
  nb=json.loads((ROOT/'notebooks/EmberWatch_WFTS_FINAL_ANALYSIS.ipynb').read_text())
  for cell in nb['cells']:
   if cell['cell_type']=='code':compile(''.join(cell['source']),'analysis-cell','exec')
  with zipfile.ZipFile(ROOT/'artifacts/EmberWatch_WFTS_analysis_inputs.zip') as z:
   hashes=json.loads(z.read('checksums.json'))
   for name,digest in hashes.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)

if __name__=='__main__':unittest.main()
