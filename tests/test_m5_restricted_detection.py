import copy,json,unittest
from pathlib import Path
from src.geospatial.alert_location import geolocate_alert
from scripts.review_mouhib_m5_example import normalize

ROOT=Path(__file__).resolve().parents[1]

class RestrictedDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile=json.loads((ROOT/'artifacts/hpwren/boucher_hill_north_profile.json').read_text())
        cls.image=dict(camera_id='bh-n-mobo-c',width=3072,height=2048)
    def payload(self):
        return dict(camera_id='bh-n-mobo-c',image_size=[3072,2048],timestamp='2022-09-05T22:49:09Z',
            box=[1466,924.3,1589.7,1012.2],smoke_base_pixel=[1527.8,1011.3])
    def forbidden(self,*args):raise AssertionError('Terrain must not be used')
    def test_bearing_only_never_intersects_terrain_or_changes_human_status(self):
        p=dict(self.payload(),location_policy='bearing_only',detection_status='PENDING_CONFIRMATION')
        r=geolocate_alert(p,self.profile,self.image,self.forbidden)
        self.assertEqual(r['status'],'bearing_only');self.assertIsNone(r['location'])
        self.assertIsNone(r['uncertainty']['geometry']);self.assertFalse(r['field_validated'])
        self.assertEqual(r['detection_status'],'PENDING_CONFIRMATION')
        self.assertEqual(r['direction_status'],'hypothetical_under_supplied_calibration')
    def test_explicit_unverified_capture_or_ground_overrides_ground_policy(self):
        for field in ['ground_contact_verified','calibration_applicability_verified']:
            with self.subTest(field=field):
                p=dict(self.payload(),location_policy='conditional_ground',**{field:False})
                self.assertEqual(geolocate_alert(p,self.profile,self.image,self.forbidden)['status'],'bearing_only')
    def test_unknown_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'location_policy'):
            geolocate_alert(dict(self.payload(),location_policy='guaranteed'),self.profile,self.image,self.forbidden)
        for flag in ['ground_contact_verified','calibration_applicability_verified']:
            for value in ['false',0,None]:
                with self.subTest(flag=flag,value=value):
                    with self.assertRaisesRegex(ValueError,'JSON boolean'):
                        geolocate_alert(dict(self.payload(),**{flag:value}),self.profile,self.image,self.forbidden)
    def source(self):
        p=self.payload()
        return dict(schema_version='1.0',coordinate_frame='original_image_pixels',alert_id='synthetic-test',
            camera_id=p['camera_id'],image_width=3072,image_height=2048,t_first_detection=p['timestamp'],
            box=p['box'],smoke_base_px=p['smoke_base_pixel'],smoke_base_method='unreviewed heuristic',status='PENDING_CONFIRMATION')
    def test_normalization_preserves_source_and_restricts_location(self):
        s=self.source();before=copy.deepcopy(s);p=normalize(s)
        self.assertEqual(s,before);self.assertEqual(p['image_size'],[3072,2048])
        self.assertEqual(p['timestamp'],s['t_first_detection']);self.assertEqual(p['location_policy'],'bearing_only')
        self.assertFalse(p['ground_contact_verified']);self.assertFalse(p['calibration_applicability_verified'])
    def test_nonoriginal_coordinates_not_silently_normalized(self):
        s=self.source();s['coordinate_frame']='letterbox_640'
        with self.assertRaisesRegex(ValueError,'Original-image'):normalize(s)

if __name__=='__main__':unittest.main()
