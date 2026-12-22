"""Prepare a Kaggle explanation notebook with direct, verified WFTS download."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    files=['scripts/analyze_wfts_final.py','scripts/run_wfts_benchmark.py','src/__init__.py',
           'src/benchmarks/__init__.py','src/benchmarks/wfts.py','src/benchmarks/models.py','src/benchmarks/metrics.py',
           'src/benchmarks/download.py']
    run=ROOT/'artifacts/wfts_final/fold_0/seed_42'
    for name in ['config.json','splits.json','convlstm_d5_bce/best.pt','convlstm_d5_bce/validation.json']:
        files.append((run/name).relative_to(ROOT).as_posix())
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files}
    output=ROOT/'artifacts/EmberWatch_WFTS_analysis_inputs.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(ROOT/n,n)
        z.writestr('checksums.json',json.dumps(hashes,indent=2))
    def cell(kind,source):
        return dict(cell_type=kind,metadata={},source=source,**({'outputs':[],'execution_count':None} if kind=='code' else {}))
    cells=[cell('markdown','# Frozen WFTS validation explanations\n\nUpload this notebook and attach **only the small `EmberWatch_WFTS_analysis_inputs.zip`** as Kaggle Input. Kaggle may extract that ZIP automatically; both formats are supported. Enable GPU and Internet. The next cell first checks for an existing original WildfireSpreadTS ZIP in Inputs. Otherwise it downloads 48.36 GB directly to `/kaggle/temp`, after a disk-space check, without extracting a second copy. No PC download needed. Partial downloads resume only while the partial file still exists; a new Kaggle session can remove it. The original size and MD5 must match. This does not train, tune or touch test data. Default: 24 uniformly sampled selection scenes and 3 permutation repeats. Set MAX_SCENES=0 for all selection scenes. Descriptive analysis, not a new benchmark or causal/field-accuracy claim. Save the final explanation ZIP outside the session.'),
    cell('code', '''from pathlib import Path
import hashlib,json,zipfile,subprocess,sys
import torch
EXPECTED = EXPECTED_PLACEHOLDER
input_root=Path('/kaggle/input')
assert input_root.is_dir(), 'Run this notebook on Kaggle; no data download to your PC is performed'
matches=[]
for manifest in input_root.rglob('checksums.json'):
    folder=manifest.parent
    if all((folder/name).is_file() and hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest for name,digest in EXPECTED.items()):
        matches.append(('folder',folder))
if not matches:
    for archive in input_root.rglob('*.zip'):
        if 'analysis_inputs' not in archive.name:continue
        try:
            with zipfile.ZipFile(archive) as z:
                if all(name in z.namelist() and hashlib.sha256(z.read(name)).hexdigest()==digest for name,digest in EXPECTED.items()):
                    matches.append(('zip',archive))
        except zipfile.BadZipFile:continue
assert matches, 'Attach the NEW EmberWatch_WFTS_analysis_inputs.zip linked with this notebook (old versions will not match)'
kind,location=sorted(matches,key=lambda item:str(item[1]))[0]
work=Path('/kaggle/working/analysis_project');work.mkdir(exist_ok=True)
def install_files(read):
    for name,digest in EXPECTED.items():
        target=(work/name).resolve()
        assert target.is_relative_to(work.resolve()), 'Unsafe archive path'
        content=read(name);assert hashlib.sha256(content).hexdigest()==digest, name
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
if kind=='zip':
    with zipfile.ZipFile(location) as z:install_files(z.read)
else:install_files(lambda name:(location/name).read_bytes())
sys.path.insert(0,str(work))
print('Verified analysis code and weights:',location)
print('Device:', 'cuda' if torch.cuda.is_available() else 'cpu')'''.replace('EXPECTED_PLACEHOLDER',repr(hashes))),
    cell('code', '''# Download directly on Kaggle if the original ZIP is not already an Input.
import importlib.util
spec=importlib.util.spec_from_file_location('wfts_downloader',work/'src/benchmarks/download.py')
downloader=importlib.util.module_from_spec(spec);spec.loader.exec_module(downloader)
config=json.loads((work/'artifacts/wfts_final/fold_0/seed_42/config.json').read_text())['config']
archives=list(Path('/kaggle/input').rglob('WildfireSpreadTS.zip'))
assert len(archives)<=1, 'Multiple original archives attached; keep one explicit source'
if archives:
    ARCHIVE=downloader.verify_archive(archives[0],config['archive_size'],config['archive_md5'])
    print('Verified attached original archive:',ARCHIVE)
else:
    ARCHIVE=downloader.download_archive(config['archive_url'],Path('/kaggle/temp/emberwatch_data/WildfireSpreadTS.zip'),
                             config['archive_size'],config['archive_md5'])
print('Ready for frozen-model analysis:',ARCHIVE)'''),
    cell('code', '''MAX_SCENES=24
REPEATS=3
OUTPUT=Path('/kaggle/working/wfts_explanations')
subprocess.run([sys.executable,str(work/'scripts/analyze_wfts_final.py'),
    '--archive',str(ARCHIVE),'--results',str(work/'artifacts/wfts_final/fold_0/seed_42'),
    '--output',str(OUTPUT),'--max-scenes',str(MAX_SCENES),'--repeats',str(REPEATS),
    '--device','cuda' if torch.cuda.is_available() else 'cpu'],check=True,cwd=work)'''),
    cell('code', '''import shutil
result=json.loads((OUTPUT/'analysis.json').read_text())
assert result['status']=='completed' and result['partition']=='2020 selection only'
print('Scenes:',result['scene_count'],'sampled:',result['sampled'])
print(json.dumps(result['importance'],indent=2))
print(shutil.make_archive('/kaggle/working/EmberWatch_WFTS_explanations','zip',OUTPUT))''')]
    nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},nbformat=4,nbformat_minor=5)
    path=ROOT/'notebooks/EmberWatch_WFTS_FINAL_ANALYSIS.ipynb';path.write_text(json.dumps(nb,indent=1),encoding='utf-8')
    assert path.stat().st_size<1_000_000
    print(json.dumps(dict(notebook=str(path),inputs=str(output),input_bytes=output.stat().st_size,scientific_analysis_executed=False)))

if __name__=='__main__':main()
