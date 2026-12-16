import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import uuid
from unittest.mock import patch
import numpy as np
import torch
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from src.benchmarks.wfts import Archive,Sequences,encode
from src.benchmarks.models import ForecastNet,loss_value
from src.benchmarks.metrics import Histogram
from src.geospatial.forecast_raster import export_delivery
from jsonschema import Draft202012Validator,ValidationError

ROOT=Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_loss_ignores_invalid_pixels_and_is_differentiable(self):
        for name in ['bce','focal','dice','tversky']:
            logits=torch.tensor([[[[.1,.2],[.3,.4]]]],requires_grad=True)
            y=torch.tensor([[[[1.,0.],[0.,1.]]]])
            mask=torch.tensor([[[[1.,0.],[1.,1.]]]])
            baseline=loss_value(logits,y,mask,name)
            changed=logits.detach().clone();changed[0,0,0,1]=100
            self.assertAlmostEqual(float(baseline.detach()),float(loss_value(changed,y,mask,name)),places=6)
            baseline.backward()
            self.assertEqual(float(logits.grad[0,0,0,1]),0)
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_temporal_network_uses_history_and_unet_only_last_day(self):
        torch.manual_seed(42)
        x=torch.randn(1,3,43,32,32);changed=x.clone();changed[:,0]+=3
        for temporal in [False,True]:
            model=ForecastNet(width=2,temporal=temporal)
            a,b=model(x),model(changed)
            self.assertEqual(tuple(a.shape),(1,1,32,32))
            self.assertEqual(torch.equal(a,b),not temporal)

    def test_encoding_corrects_angles_landcover_and_fire(self):
        raw=np.zeros((1,23,2,2),dtype='float32');raw[:,16]=1
        raw[:,7,0,1]=180;raw[:,-1,1,0]=1330
        x=encode(raw,np.zeros(23),np.ones(23))
        self.assertEqual(x.shape,(1,43,2,2))
        self.assertAlmostEqual(x[0,-3,0,0],1)
        self.assertAlmostEqual(x[0,-3,0,1],-1)
        self.assertEqual(x[0,-4,1,0],1)
        self.assertEqual(x[0,38,1,0],13)
        self.assertEqual(x[0,16,0,0],1)

    def test_histogram_threshold_mask_and_calibration(self):
        h=Histogram(65536);h.update([0,0,1,1,1],[0,.2,.8,1,.1],[1,1,1,1,0])
        m=h.metrics(h.threshold())
        self.assertEqual(m['f1'],1);self.assertEqual(m['ap'],1);self.assertEqual(m['pixels'],4)
        a,b=h.platt();self.assertGreater(a,0)
        self.assertEqual(h.calibrated(a,b).metrics(h.calibrated(a,b).threshold())['f1'],1)
        with self.assertRaises(ValueError):h.update([1],[float('nan')])

    def test_embedded_notebook_matches_sources_and_validates(self):
        import nbformat
        path=ROOT/'notebooks/EmberWatch_WildfireSpreadTS_Kaggle.ipynb'
        nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        source=nb.cells[2].source
        tree=ast.parse(source)
        files=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='FILES' for t in n.targets)))
        for name,content in files.items():self.assertEqual(content,(ROOT/name).read_text(encoding='utf-8'))

    def test_epoch_resume_matches_uninterrupted_training(self):
        from scripts.run_wfts_benchmark import fit_network,seed_all
        from torch.utils.data import TensorDataset
        folder=ROOT/'artifacts/benchmark_smoke'/uuid.uuid4().hex
        full,resumed=folder/'full',folder/'resumed'
        full.mkdir(parents=True);resumed.mkdir()
        torch.manual_seed(7)
        x=torch.randn(4,2,43,16,16)
        y=(torch.rand(4,1,16,16)>.8).float()
        train=TensorDataset(x,y,torch.ones_like(y))
        cfg=dict(filters=2,learning_rate=.001,batch_size=2,max_epochs=3,patience=5)
        class Score:
            def metrics(self):return {'ap':.5}
        seed_all(42)
        with patch('scripts.run_wfts_benchmark.evaluate',return_value=Score()):
            fit_network(train,train,cfg,torch.device('cpu'),True,'bce',full)
        seed_all(42)
        with patch('scripts.run_wfts_benchmark.evaluate',side_effect=[Score(),RuntimeError('simulated interruption')]):
            with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                fit_network(train,train,cfg,torch.device('cpu'),True,'bce',resumed)
        self.assertEqual(torch.load(resumed/'last.pt',weights_only=True)['epoch'],1)
        seed_all(999)  # Checkpoint must restore the RNG, not depend on caller state.
        with patch('scripts.run_wfts_benchmark.evaluate',return_value=Score()):
            fit_network(train,train,cfg,torch.device('cpu'),True,'bce',resumed)
        a=torch.load(full/'last.pt',weights_only=True);b=torch.load(resumed/'last.pt',weights_only=True)
        self.assertEqual(a['history'],b['history'])
        self.assertEqual(b['epoch'],3)
        for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)


class DeliveryTests(unittest.TestCase):
    def test_live_raster_pixel_centers_nodata_and_contract(self):
        path=ROOT/'artifacts/forecast_delivery'
        manifest=json.loads((path/'manifest.json').read_text())
        payload=json.loads((ROOT/'artifacts/tunisia_forecast_latest.json').read_text())
        schema=json.loads((ROOT/'docs/contracts/forecast.schema.json').read_text())
        validator=Draft202012Validator(schema,format_checker=Draft202012Validator.FORMAT_CHECKER)
        validator.validate(manifest)
        with rasterio.open(path/'probability.tif') as ds:
            self.assertEqual(ds.tags(ns='IMAGE_STRUCTURE')['LAYOUT'],'COG')
            self.assertEqual(ds.crs.to_epsg(),4326)
            data=ds.read(1,masked=True)
            eligible=np.array(payload['eligible_mask'],dtype=bool)
            np.testing.assert_array_equal(data.mask,~eligible)
            np.testing.assert_allclose(data.data[eligible],np.array(payload['probability_grid'])[eligible],rtol=1e-6)
            for row in range(ds.height):
                for col in range(ds.width):
                    lon,lat=ds.xy(row,col)
                    self.assertAlmostEqual(lon,payload['grid']['longitude'][col])
                    self.assertAlmostEqual(lat,payload['grid']['latitude'][row])
        self.assertEqual(hashlib.sha256((path/'probability.tif').read_bytes()).hexdigest(),manifest['raster']['sha256'])
        manifest['scope']='fire_event'
        with self.assertRaises(ValidationError):validator.validate(manifest)

    def test_invalid_grid_rejected_before_writing(self):
        payload=json.loads((ROOT/'artifacts/tunisia_forecast_latest.json').read_text())
        payload['grid']['latitude']=payload['grid']['latitude'][::-1]
        with self.assertRaises(ValueError):export_delivery(payload,ROOT/'artifacts/forecast_delivery')

    def test_delivery_api(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        client=TestClient(app)
        manifest=client.get('/api/v1/forecast/tunisia/manifest')
        self.assertEqual(manifest.status_code,200)
        self.assertEqual(manifest.json()['contract_status'],'proposed_for_role_b_review')
        raster=client.get('/api/v1/forecast/tunisia/raster')
        self.assertEqual(raster.status_code,200)
        self.assertEqual(raster.headers['content-type'],'image/tiff')
        self.assertEqual(hashlib.sha256(raster.content).hexdigest(),manifest.json()['raster']['sha256'])


if __name__=='__main__':unittest.main()
