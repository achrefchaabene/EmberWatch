"""Coordinate/NoData contract of the isolated Copernicus review sampler."""
import tempfile,unittest
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scripts.complete_role_c_evidence import RasterTerrain

class TestReviewRasterTerrain(unittest.TestCase):
    def make(self,folder,values,crs='EPSG:4326'):
        path=Path(folder)/'fixture.tif'
        with rasterio.open(path,'w',driver='GTiff',width=3,height=3,count=1,dtype='float32',
                           crs=crs,transform=from_origin(-117,34,.01,.01),nodata=-9999) as ds:
            ds.write(np.asarray(values,dtype='float32'),1)
        return RasterTerrain(path)
    def test_pixel_center_and_bilinear_plane(self):
        with tempfile.TemporaryDirectory() as folder:
            sampler=self.make(folder,[[0,10,20],[20,30,40],[40,50,60]])
            self.assertAlmostEqual(sampler(33.995,-116.995),0)
            self.assertAlmostEqual(sampler(33.99,-116.99),15)
    def test_nodata_neighbour_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            sampler=self.make(folder,[[0,10,20],[20,-9999,40],[40,50,60]])
            with self.assertRaisesRegex(ValueError,'void'):sampler(33.99,-116.99)
    def test_outside_bilinear_support_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            sampler=self.make(folder,np.zeros((3,3)))
            with self.assertRaisesRegex(ValueError,'Outside'):sampler(34.1,-117.1)
    def test_non_geographic_input_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'EPSG:4326'):self.make(folder,np.zeros((3,3)),crs='EPSG:3857')

if __name__=='__main__':unittest.main()
