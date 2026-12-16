import hashlib
import json
from pathlib import Path
import unittest
import zipfile
import numpy as np
import torch
from src.benchmarks.deployment import WFTSForecast

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'artifacts/role_c_delivery'


class WFTSDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.predictor=WFTSForecast(PACKAGE/'bundle')
        with np.load(PACKAGE/'synthetic_input.npz',allow_pickle=False) as example:
            cls.raw=example['raw'].copy();cls.dates=example['dates'].copy()

    def test_real_checkpoint_load_and_output_contract(self):
        result=self.predictor.predict(self.raw,self.dates)
        self.assertEqual(result['probability'].shape,(32,32))
        self.assertTrue(np.isfinite(result['probability']).all())
        self.assertTrue(((result['probability']>=0)&(result['probability']<=1)).all())
        np.testing.assert_array_equal(result['alert'],result['probability']>=.2569427490234375)
        self.assertEqual(result['issued_for'],'2021-08-06')
        self.assertEqual(result['input_days'],5)
        self.assertTrue(np.isnan(self.raw[:,-1]).all())

    def test_rejects_wrong_days_channels_and_unordered_dates(self):
        for bad in [self.raw[:3],self.raw[:,:20],self.raw[...,:31,:]]:
            with self.assertRaises(ValueError):self.predictor.predict(bad,self.dates)
        for dates in [self.dates[::-1],self.dates[:3],['2021-08-01']*5]:
            with self.assertRaises(ValueError):self.predictor.predict(self.raw,dates)

    def test_package_checksums_and_selected_threshold_provenance(self):
        with zipfile.ZipFile(ROOT/'artifacts/EmberWatch_Role_C_handoff.zip') as z:
            self.assertIsNone(z.testzip())
            inventory=json.loads(z.read('checksums.json'))
            for name,digest in inventory.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest,name)
            card=z.read('docs/M6_WFTS_MODEL_CARD.md').decode()
            self.assertIn('0.581827',card)
            manifest=json.loads(z.read('bundle/manifest.json'))
            self.assertEqual(manifest['encoded_channels'],43)
            self.assertEqual(len(manifest['raw_band_order']),23)
            self.assertEqual(manifest['raw_band_order'][-1],'Active fire')
        validation=json.loads((ROOT/'artifacts/wfts_final/fold_0/seed_42/convlstm_d5_bce/validation.json').read_text())
        self.assertEqual(self.predictor.calibration,validation['calibration'])


if __name__=='__main__':unittest.main()
