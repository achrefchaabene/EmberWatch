"""Adapt the verified Kaggle analysis to a GPU-only Colab runtime."""
import copy,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def cell(kind,source):
    return dict(cell_type=kind,metadata={},source=source,**({'execution_count':None,'outputs':[]} if kind=='code' else {}))

def main():
    original=json.loads((ROOT/'notebooks/EmberWatch_WFTS_FINAL_ANALYSIS.ipynb').read_text())
    nb=copy.deepcopy(original)
    nb['metadata']['accelerator']='GPU'
    nb['metadata']['colab']={'name':'EmberWatch_WFTS_ANALYSIS_COLAB_GPU.ipynb','provenance':[]}
    setup=cell('code', '''# 1. Check GPU BEFORE installing anything or downloading raw data.
import sys,subprocess,importlib.util,shutil
from pathlib import Path
import google.colab
import torch
assert torch.cuda.is_available(), 'Select Runtime > Change runtime type > GPU and reconnect. No raw data has been downloaded.'
print('GPU:',torch.cuda.get_device_name(0),'| PyTorch:',torch.__version__)
required={'numpy':'numpy','scipy':'scipy','sklearn':'scikit-learn','rasterio':'rasterio','matplotlib':'matplotlib'}
missing=[package for module,package in required.items() if importlib.util.find_spec(module) is None]
if missing:subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True)
print('Free runtime disk:',round(shutil.disk_usage('/content').free/1e9,1),'GB')
print('The downloader will require the remaining archive bytes plus an 8 GiB reserve.')''')
    upload=cell('code', '''# 2. Upload ONLY the 1.6 MB analysis-input ZIP, never the 48 GB raw archive.
from google.colab import files
input_root=Path('/content/emberwatch_inputs');input_root.mkdir(exist_ok=True)
if not list(input_root.glob('*analysis_inputs*.zip')) and not list(input_root.rglob('checksums.json')):
    print('Choose EmberWatch_WFTS_analysis_inputs.zip from your PC.')
    uploaded=files.upload()
    for name,content in uploaded.items():
        if 'analysis_inputs' not in name or not name.lower().endswith('.zip') or len(content)>16*1024**2:
            raise ValueError('Select only the small EmberWatch_WFTS_analysis_inputs.zip')
        (input_root/Path(name).name).write_bytes(content)
else:print('An analysis-input candidate is already uploaded; the next cell verifies its hashes.')''')
    instructions=cell('markdown', '''# EmberWatch frozen WFTS analysis on Colab GPU

This version uses GPU, not CPU. Open it in Google Colab and choose **Runtime → Change runtime type → GPU** before running.
Upload only the small `EmberWatch_WFTS_analysis_inputs.zip` when cell 2 asks.
The original 48.36 GB WFTS archive downloads directly to the Colab runtime, with a disk-space check, partial-file resume and MD5 verification. No PC download is needed and no model is retrained.

The frozen model, validation selection IDs, calibration, threshold, 24 sampled scenes and 3 permutation repeats are unchanged from the Kaggle analysis. This remains a descriptive validation analysis, not a new test benchmark or causal explanation.

Colab GPU availability and runtime duration are not guaranteed. If GPU is unavailable, cell 1 stops before the large download. Raw files in `/content` are temporary; resume works only if the partial file still exists in the same runtime. Do not change runtime type during a download. Save the final explanation ZIP before the runtime ends.

Official resource limits: https://research.google.com/colaboratory/faq.html''')
    translated=[]
    for existing in nb['cells'][1:]:
        source=''.join(existing['source'])
        for old,new in [('/kaggle/working/analysis_project','/content/analysis_project'),
                        ('/kaggle/temp/emberwatch_data','/content/emberwatch_data'),
                        ('/kaggle/working/','/content/'),('/kaggle/input','/content/emberwatch_inputs'),
                        ('Run this notebook on Kaggle','Run this notebook on Colab'),
                        ('# Download directly on Kaggle','# Download directly on Colab')]:
            source=source.replace(old,new)
        if source.startswith('MAX_SCENES='):
            source="assert torch.cuda.is_available(), 'A GPU runtime is required for this notebook'\n"+source
            source=source.replace("'cuda' if torch.cuda.is_available() else 'cpu'","'cuda'")
        if source.startswith('import shutil'):
            source=source.replace("print(shutil.make_archive('/content/EmberWatch_WFTS_explanations','zip',OUTPUT))",
                "archive=shutil.make_archive('/content/EmberWatch_WFTS_explanations','zip',OUTPUT)\nprint('Download:',archive)\nfrom google.colab import files\nfiles.download(archive)")
        translated.append(cell('code',source))
    nb['cells']=[instructions,setup,upload,*translated]
    for item in nb['cells']:
        if item['cell_type']=='code':compile(item['source'],'colab-cell','exec')
    out=ROOT/'notebooks/EmberWatch_WFTS_ANALYSIS_COLAB_GPU.ipynb'
    out.write_text(json.dumps(nb,indent=1),encoding='utf-8')
    assert out.stat().st_size<1_000_000
    print(json.dumps(dict(notebook=str(out),bytes=out.stat().st_size,uses_existing_analysis_input_zip=True,
                         gpu_required=True,cloud_execution_performed=False)))

if __name__=='__main__':main()
