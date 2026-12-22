"""Tiny fake HTTP transfers only: never download WFTS or use the network in tests."""
import hashlib
import io
import json
import contextlib
from pathlib import Path
import tempfile
import sys
import zipfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import URLError,HTTPError
from src.benchmarks.download import download_archive


class Response(io.BytesIO):
 def __init__(self,body,status=200,headers=None):
  super().__init__(body);self.status=status;self.headers=headers or {}


class DownloadTests(unittest.TestCase):
 def setUp(self):
  self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
  self.path=Path(self.directory.name)/'WildfireSpreadTS.zip'
  self.body=b'0123456789';self.md5=hashlib.md5(self.body).hexdigest()
 def run_download(self,opener,**kwargs):
  return download_archive('https://example.invalid/data',self.path,len(self.body),self.md5,
      reserve_bytes=0,opener=opener,sleep=lambda _:None,progress=lambda _:None,**kwargs)
 def test_full_download_verified_and_existing_file_reused(self):
  self.run_download(lambda *a,**k:Response(self.body,headers={'Content-Length':'10'}))
  self.assertEqual(self.path.read_bytes(),self.body)
  self.run_download(lambda *a,**k:self.fail('Existing verified file should not be fetched'))
  self.assertFalse(self.path.with_suffix('.zip.part').exists())
 def test_resume_range_keeps_prefix(self):
  self.path.with_suffix('.zip.part').write_bytes(self.body[:4])
  def open_request(request,**kwargs):
   self.assertEqual(request.get_header('Range'),'bytes=4-')
   return Response(self.body[4:],206,{'Content-Range':'bytes 4-9/10','Content-Length':'6'})
  self.run_download(open_request);self.assertEqual(self.path.read_bytes(),self.body)
 def test_ignored_range_restarts_without_duplicate_prefix(self):
  self.path.with_suffix('.zip.part').write_bytes(self.body[:4])
  self.run_download(lambda *a,**k:Response(self.body))
  self.assertEqual(self.path.read_bytes(),self.body)
 def test_truncated_transfer_resumes_on_next_request(self):
  calls=[]
  def open_request(request,**kwargs):
   calls.append(request.get_header('Range'))
   return Response(self.body[:3],headers={'Content-Length':'10'}) if len(calls)==1 else Response(self.body[3:],206,{'Content-Range':'bytes 3-9/10'})
  self.run_download(open_request);self.assertEqual(calls,[None,'bytes=3-'])
  self.assertEqual(self.path.read_bytes(),self.body)
 def test_wrong_range_or_compression_does_not_touch_partial(self):
  part=self.path.with_suffix('.zip.part');part.write_bytes(self.body[:4])
  for headers in [{'Content-Range':'bytes 0-5/10'},{'Content-Range':'bytes 4-9/99'},
                  {'Content-Range':'bytes 4-9/10','Content-Encoding':'gzip'}]:
   with self.assertRaises(ValueError):self.run_download(lambda *a,**k:Response(b'xxxxxx',206,headers))
   self.assertEqual(part.read_bytes(),self.body[:4])
 def test_bad_md5_is_not_promoted(self):
  with self.assertRaisesRegex(ValueError,'MD5 mismatch'):
   self.run_download(lambda *a,**k:Response(b'badcontent'))
  self.assertFalse(self.path.exists());self.assertTrue(self.path.with_suffix('.zip.part').exists())
 def test_disk_budget_prevents_request(self):
  with patch('src.benchmarks.download.shutil.disk_usage',return_value=SimpleNamespace(free=5)):
   with self.assertRaisesRegex(OSError,'Insufficient free space'):
    self.run_download(lambda *a,**k:self.fail('No request allowed without space'))
  self.assertFalse(self.path.exists());self.assertFalse(self.path.with_suffix('.zip.part').exists())
 def test_network_failure_preserves_partial_and_is_bounded(self):
  part=self.path.with_suffix('.zip.part');part.write_bytes(self.body[:4]);calls=[]
  def fail(*args,**kwargs):calls.append(1);raise URLError('network unavailable')
  with self.assertRaisesRegex(RuntimeError,'Internet'):self.run_download(fail,attempts=2)
  self.assertEqual(len(calls),2);self.assertEqual(part.read_bytes(),self.body[:4])
 def test_denied_access_has_actionable_error(self):
  def denied(*args,**kwargs):raise HTTPError('https://example.invalid/data',403,'denied',{},None)
  with self.assertRaisesRegex(RuntimeError,'permissions'):self.run_download(denied)
 def test_complete_partial_is_verified_without_network(self):
  self.path.with_suffix('.zip.part').write_bytes(self.body)
  self.run_download(lambda *a,**k:self.fail('Complete partial only needs verification'))
  self.assertEqual(self.path.read_bytes(),self.body)
 def test_invalid_segment_length_is_rejected_before_write(self):
  with self.assertRaisesRegex(ValueError,'Content-Length'):
   self.run_download(lambda *a,**k:Response(self.body,200,{'Content-Length':'11'}))
  self.assertFalse(self.path.with_suffix('.zip.part').exists())


class NotebookBootstrapTests(unittest.TestCase):
 def bootstrap(self,extracted):
  root=Path(__file__).resolve().parents[1]
  notebook=json.loads((root/'notebooks/EmberWatch_WFTS_FINAL_ANALYSIS.ipynb').read_text())
  source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
  with tempfile.TemporaryDirectory() as temporary:
   folder=Path(temporary);inputs=folder/'input';inputs.mkdir();work=folder/'working'
   original=root/'artifacts/EmberWatch_WFTS_analysis_inputs.zip'
   if extracted:
    with zipfile.ZipFile(original) as z:z.extractall(inputs/'analysis')
   else:(inputs/original.name).write_bytes(original.read_bytes())
   source=source.replace('/kaggle/input',inputs.as_posix()).replace('/kaggle/working/analysis_project',work.as_posix())
   old=list(sys.path)
   try:
    with contextlib.redirect_stdout(io.StringIO()):exec(compile(source,'notebook-bootstrap','exec'),{})
   finally:sys.path[:]=old
   self.assertTrue((work/'src/benchmarks/download.py').is_file())
   self.assertTrue((work/'artifacts/wfts_final/fold_0/seed_42/convlstm_d5_bce/best.pt').is_file())
 def test_input_zip_bootstrap_without_network(self):self.bootstrap(False)
 def test_kaggle_extracted_folder_bootstrap_without_network(self):self.bootstrap(True)

if __name__=='__main__':unittest.main()
