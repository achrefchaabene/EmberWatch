import copy,io,json,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
from src.api.main import app
from src.geospatial.detection_handoff import normalize_m2_alert

ROOT=Path(__file__).resolve().parents[1]

class RealHandoffApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app)
        cls.source=json.loads((ROOT/'artifacts/m5_mouhib_fairview_20261216/m2_alert_bh-n-mobo-c_fairview.json').read_text())
    def test_received_v1_posts_directly_without_inventing_ground(self):
        response=self.client.post('/api/v1/m5/geolocate',json=self.source)
        self.assertEqual(response.status_code,200);r=response.json()
        self.assertEqual(r['source_detection'],self.source);self.assertTrue(r['source_detection_preserved'])
        self.assertEqual(r['status'],'bearing_only');self.assertIsNone(r['location']);self.assertIsNone(r['uncertainty']['geometry'])
        self.assertEqual(r['detection_status'],'PENDING_CONFIRMATION');self.assertFalse(r['field_validated'])
    def test_unreviewed_v1_cannot_enable_ground_with_extra_flags(self):
        source=dict(self.source,location_policy='conditional_ground',ground_contact_verified=True,calibration_applicability_verified=True)
        r=self.client.post('/api/v1/m5/geolocate',json=source).json()
        self.assertEqual(r['status'],'bearing_only');self.assertIsNone(r['location'])
        self.assertEqual(r['source_detection'],source)
    def test_wrong_coordinate_frame_rejected_through_api(self):
        source=dict(self.source,coordinate_frame='tile_pixels')
        self.assertEqual(self.client.post('/api/v1/m5/geolocate',json=source).status_code,400)
    def test_human_dismissal_preserved_and_invalid_status_rejected(self):
        source=dict(self.source,status='DISMISSED')
        self.assertEqual(self.client.post('/api/v1/m5/geolocate',json=source).json()['detection_status'],'DISMISSED')
        self.assertEqual(self.client.post('/api/v1/m5/geolocate',json=dict(source,status='AUTO_CONFIRMED')).status_code,400)
    def test_normalized_arrays_do_not_alias_source(self):
        source=copy.deepcopy(self.source);before=copy.deepcopy(source);mapped=normalize_m2_alert(source)
        mapped['box'][0]=0;mapped['smoke_base_pixel'][0]=0
        self.assertEqual(source,before)
    def test_example_and_original_image_routes(self):
        r=self.client.get('/api/v1/m5/examples/fairview');self.assertEqual(r.status_code,200)
        self.assertFalse(r.json()['synthetic']);self.assertEqual(r.json()['detection'],self.source)
        image=self.client.get(r.json()['image_url']);self.assertEqual(image.status_code,200)
        with Image.open(io.BytesIO(image.content)) as im:self.assertEqual(im.size,(3072,2048))
        page=self.client.get('/m5-alert');self.assertIn('load-real',page.text);self.assertIn('Direction hypothetique',page.text)
    def test_dashboard_post_preflight_is_supported(self):
        response=self.client.options('/api/v1/m5/geolocate',headers={'Origin':'http://localhost:5173',
            'Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type'})
        self.assertEqual(response.status_code,200)
        self.assertIn('POST',response.headers['access-control-allow-methods'])

if __name__=='__main__':unittest.main()
