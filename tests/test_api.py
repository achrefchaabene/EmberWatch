import unittest,json
from pathlib import Path
from fastapi.testclient import TestClient
from src.api.main import app,PROJECT_ROOT

class ApiTests(unittest.TestCase):
 def setUp(self):self.client=TestClient(app)
 def test_map_and_boundaries(self):
  response=self.client.get('/');self.assertEqual(response.status_code,200);self.assertIn('/api/v1/forecast/tunisia/latest',response.text)
  geometry=self.client.get('/api/v1/tunisia/boundary');self.assertEqual(geometry.status_code,200);self.assertIn(geometry.json()['type'],['Polygon','MultiPolygon'])
 def test_forecast_and_geojson_agree(self):
  response=self.client.get('/api/v1/forecast/tunisia/latest');self.assertEqual(response.status_code,200);p=response.json()
  self.assertEqual(len(p['probability_grid']),len(p['grid']['latitude']))
  self.assertEqual(len(p['probability_grid'][0]),len(p['grid']['longitude']))
  alerts=self.client.get('/api/v1/forecast/tunisia/alerts');self.assertEqual(alerts.status_code,200)
  self.assertEqual(len(alerts.json()['features']),sum(map(sum,p['alert_mask'])))
  for row in p['probability_grid']:
   self.assertTrue(all(0<=v<=1 for v in row))
  if 'eligible_mask' in p:
   for a,m in zip(p['alert_mask'],p['eligible_mask']):self.assertTrue(all(not flag or inside for flag,inside in zip(a,m)))
  self.assertEqual(p['forecast_type'],'historical_replay')
 def test_simulation_is_explicitly_synthetic(self):
  response=self.client.get('/api/v1/m5/simulation');self.assertEqual(response.status_code,200);data=response.json()
  self.assertTrue(data['simulation']);self.assertFalse(data['field_validated'])
  self.assertEqual(len(data['targets']),23);self.assertEqual(len(data['scenarios']),4)
  ideal=data['scenarios'][0]['summary'];self.assertEqual(ideal['failures'],0);self.assertLess(ideal['max_position_error_m'],1e-4)
  self.assertIn('SIMULATION UNIQUEMENT',self.client.get('/m5-simulation').text)
 def test_hpwren_real_image_and_ray(self):
  meta=self.client.get('/api/v1/m5/hpwren/metadata').json();self.assertEqual(meta['image']['width'],3072)
  image=self.client.get('/api/v1/m5/hpwren/image');self.assertEqual(image.status_code,200);self.assertEqual(image.headers['content-type'],'image/jpeg')
  response=self.client.get('/api/v1/m5/hpwren/ray?x=1536&y=1024');self.assertEqual(response.status_code,200);self.assertFalse(response.json()['field_validated']);self.assertEqual(len(response.json()['enu_ray']),3)
  self.assertEqual(self.client.get('/api/v1/m5/hpwren/ray?x=-1&y=10').status_code,400)
  self.assertIn('Précision terrain non validée',self.client.get('/m5-hpwren').text)
  hit=self.client.get('/api/v1/m5/hpwren/ray?x=1536&y=1300&ground=true').json()['ground'];self.assertEqual(hit['status'],'modeled_ground_intersection');self.assertFalse(hit['field_validated']);self.assertTrue(hit['height_assumed'])
 def test_health(self):self.assertEqual(self.client.get('/health').json(),{'status':'ok'})
if __name__=='__main__':unittest.main()
