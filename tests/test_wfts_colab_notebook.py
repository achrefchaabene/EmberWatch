"""Verify Colab adaptation preserves the frozen protocol without cloud execution."""
import ast,json,unittest,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class ColabNotebookTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.nb=json.loads((ROOT/'notebooks/EmberWatch_WFTS_ANALYSIS_COLAB_GPU.ipynb').read_text())
  cls.code=[''.join(c['source']) for c in cls.nb['cells'] if c['cell_type']=='code']
 def test_cells_compile_and_do_not_use_kaggle_paths(self):
  for code in self.code:
   compile(code,'colab-cell','exec');self.assertNotIn('/kaggle/',code)
 def test_gpu_check_precedes_upload_and_large_download(self):
  self.assertIn('assert torch.cuda.is_available()',self.code[0])
  self.assertIn('files.upload()',self.code[1])
  self.assertIn('downloader.download_archive',self.code[3])
 def test_frozen_inputs_and_analysis_defaults_unchanged(self):
  expected=next(ast.literal_eval(n.value) for n in ast.parse(self.code[2]).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPECTED' for t in n.targets))
  with zipfile.ZipFile(ROOT/'artifacts/EmberWatch_WFTS_analysis_inputs.zip') as z:
   for name,digest in expected.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)
  self.assertIn('MAX_SCENES=24',self.code[4]);self.assertIn('REPEATS=3',self.code[4])
  self.assertIn("'--device','cuda'",self.code[4])
  self.assertIn('files.download(archive)',self.code[-1])

if __name__=='__main__':unittest.main()
