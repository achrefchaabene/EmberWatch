"""Build an uploadable, self-contained Kaggle notebook from reviewed local code."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def extract_statistics():
    # Parse numeric literals only; never execute downloaded upstream Python.
    source=ROOT/'artifacts/benchmark_sources/wfts_utils.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    expression=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='stats_per_training_year_combo' for t in n.targets))
    class ArraysToLists(ast.NodeTransformer):
        def visit_Call(self,node):
            if not (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id=='np' and node.func.attr=='array'):
                raise ValueError('Unexpected executable expression in statistics')
            return node.args[0]
    values=ast.literal_eval(ArraysToLists().visit(expression))
    result={}
    for years,item in values.items():
        for key in ('means','stds'):
            for index in (7,13,16,19):
                item[key][index]=0 if key=='means' else 1
        result[','.join(map(str,years))]=dict(means=item['means'],stds=item['stds'])
    (ROOT/'configs/wfts_train_statistics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


def main():
    extract_statistics()
    names=['src/__init__.py','src/benchmarks/__init__.py','src/benchmarks/wfts.py','src/benchmarks/models.py',
           'src/benchmarks/metrics.py','scripts/run_wfts_benchmark.py',
           'configs/wfts_kaggle.json','configs/wfts_train_statistics.json']
    payload={name:(ROOT/name).read_text(encoding='utf-8') for name in names}
    cells=[]
    def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
    def code(text):
        ast.parse(text)
        cells.append(dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=text.splitlines(True)))
    md('''# EmberWatch — WildfireSpreadTS GPU benchmark

**Recovery edition: epoch checkpoints and staged runs.** Enable **GPU** and **Internet** in Settings.
This notebook embeds the project code: no GitHub push or private credentials required.

Published year fold 0 (2018–2019 train, 2020 validation, 2021 test) by default.
One seed/fold is an initial experiment, not a published 12-fold mean.
Choose all fold IDs and additional seeds in the configuration cell **before running**.

Comparisons: persistence, sampled pixel logistic regression, last-day 2D U-Net,
and U-Net with ConvLSTM bottleneck. Controlled temporal study: 1/2/3/5 days at BCE.
Controlled loss study: BCE/focal/Dice/Tversky at 5 days. Only the chosen temporal
configuration reaches test. Validation splits by event into calibration and
selection/threshold subsets. All experiments use the same five-day eligible targets.

This is a **project benchmark on published data/folds**, not an exact paper reproduction.
Differences: compact architectures, uniform training crops, corrected sin+cos angles,
deterministic full-scene validation, event-partition calibration, capped LR training
pixels, common context domain, tiled inference, fixed budget/early stopping.
AP/Brier/ECE use 65,536-bin probability histograms to keep memory bounded.
Seeds and software versions are saved. CUDA determinism is best-effort with warnings.

Data: [Zenodo 8006177](https://zenodo.org/records/8006177), CC-BY-4.0.
Source/statistics/folds: [Gerard et al., WildfireSpreadTS](https://github.com/SebastianGer/WildfireSpreadTS),
reviewed commit f62dc49f2c2a6d249c071533ae5340c0d01bfb95.

## Storage
The archive is **48.36 GB decimal**. We read TIFF members directly from ZIP and
keep a bounded decoded-image RAM cache; no extracted duplicate or HDF5 copy.
This is slower than the authors' HDF5 route. Prefer attaching the original ZIP
as a Kaggle input, then set ARCHIVE below. Otherwise the downloader checks actual
free space and keeps 8 GB spare; it stops before downloading if space is insufficient.
Downloading and all experiments may exceed a single Kaggle session. Save notebook
outputs/checkpoints. Completed validation experiments can resume from the output folder;
last.pt resumes after the last completed epoch, including optimizer and RNG state.
An interrupted epoch itself restarts. These files are still temporary until saved
as Kaggle version outputs or downloaded. They cannot survive a deleted session by themselves.

## Safe execution
Default: ONE new experiment per run, then export a partial recovery ZIP.
Use **Save Version → Save & Run All** for a background run with saved outputs.
Verify that the version completed and its Output contains wfts_results/recovery ZIP.
Before a later session, attach that saved notebook output through Add Input and
set RESTORE_ZIP or RESTORE_FROM below. Do not restart blindly from an empty session.
An interrupted background job is not guaranteed to publish partial outputs.
The full data archive remains temporary unless separately attached as an input;
a new session without a data input must download it again.
''')
    code('''import importlib.util, subprocess, sys, shutil
missing=[package for package in ["numpy","rasterio","sklearn","torch"] if importlib.util.find_spec(package) is None]
if missing:
    subprocess.check_call([sys.executable,"-m","pip","install",*["scikit-learn" if x=="sklearn" else x for x in missing]])
import torch
print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda,
      "CUDA available:", torch.cuda.is_available(), "device count:", torch.cuda.device_count())
if not torch.cuda.is_available():
    if shutil.which("nvidia-smi"):
        diagnostic=subprocess.run(["nvidia-smi"],capture_output=True,text=True)
        print(diagnostic.stdout or diagnostic.stderr)
    raise RuntimeError(
        "No usable CUDA GPU in this session. In Kaggle: check account phone verification "
        "and accelerator quota, select Settings > Accelerator > an available GPU, then "
        "stop/restart the session and rerun this cell. If enabling Internet is denied, "
        "resolve the account/notebook permission separately; Python cannot grant it. "
        "Do not remove this check to run the full benchmark on CPU."
    )
print(torch.__version__, torch.cuda.get_device_name(0))
''')
    code('from pathlib import Path\nimport json, os\nROOT=Path("/kaggle/working/emberwatch_benchmark")\nROOT.mkdir(parents=True,exist_ok=True)\nFILES='+repr(payload)+'\nfor name,content in FILES.items():\n    path=ROOT/name\n    path.parent.mkdir(parents=True,exist_ok=True)\n    path.write_text(content,encoding="utf-8")\nos.chdir(ROOT)\n')
    code('''# Edit these before any fit/test. Paths must refer to this Kaggle session.
import json, shutil
from pathlib import Path
ARCHIVE = None  # e.g. "/kaggle/input/wildfirespreadts/WildfireSpreadTS.zip"
DOWNLOAD_DIR = Path("/kaggle/temp/emberwatch_data")
OUTPUT = Path("/kaggle/working/wfts_results")
MAX_NEW_EXPERIMENTS = 1  # safe staged mode; does not change scientific hyperparameters
RESTORE_FROM = None  # saved input folder containing fold_0/, e.g. /kaggle/input/.../wfts_results
RESTORE_ZIP = None   # alternatively, the downloaded/attached EmberWatch_WFTS_recovery.zip
if RESTORE_FROM and RESTORE_ZIP:
    raise ValueError("Choose one restore source")
if (RESTORE_FROM or RESTORE_ZIP) and not OUTPUT.exists():
    if RESTORE_FROM:
        source=Path(RESTORE_FROM)
        assert source.is_dir() and list(source.glob("fold_*/seed_*/config.json")), "Wrong saved output folder"
        shutil.copytree(source,OUTPUT)
    else:
        # Restore only a trusted archive produced by this notebook; reject path traversal.
        import zipfile
        with zipfile.ZipFile(RESTORE_ZIP) as saved:
            for name in saved.namelist():
                target=(OUTPUT/name).resolve()
                if not target.is_relative_to(OUTPUT.resolve()):
                    raise ValueError("Unsafe recovery archive member")
                if (saved.getinfo(name).external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Symlinks are not allowed in a recovery archive")
            saved.extractall(OUTPUT)
    print("Restored saved results to",OUTPUT)
CONFIG = json.loads((ROOT/"configs/wfts_kaggle.json").read_text())
CONFIG["fold_ids"] = [0]  # use list(range(12)) only for a complete 12-fold study
CONFIG["seeds"] = [42]   # optional repetitions: [42,43,44]
# Keep the registered 30 epochs/early-stop budget for comparable main/ablation runs.
(ROOT/"configs/run.json").write_text(json.dumps(CONFIG,indent=2))
print(json.dumps(CONFIG,indent=2))
''')
    code('''import hashlib, shutil, urllib.request
if ARCHIVE is None:
    candidates=list(Path("/kaggle/input").rglob("WildfireSpreadTS.zip"))
    if candidates:
        ARCHIVE=candidates[0]
    else:
        DOWNLOAD_DIR.mkdir(parents=True,exist_ok=True)
        ARCHIVE=DOWNLOAD_DIR/"WildfireSpreadTS.zip"
        if not ARCHIVE.exists():
            partial=ARCHIVE.with_suffix(".zip.partial")
            # Interrupted downloads restart cleanly; do not silently append an HTTP 200 response.
            needed=CONFIG["archive_size"] + 8*1024**3
            free=shutil.disk_usage(DOWNLOAD_DIR).free
            if free < needed:
                raise RuntimeError(f"Need {needed/1e9:.1f} GB free, found {free/1e9:.1f}. Attach the original ZIP as Kaggle input and set ARCHIVE. No full benchmark has run.")
            request=urllib.request.Request(CONFIG["archive_url"],headers={"User-Agent":"EmberWatch-research/1.0"})
            total=0
            with urllib.request.urlopen(request,timeout=120) as response, partial.open("wb") as output:
                while chunk:=response.read(8*1024**2):
                    output.write(chunk);total+=len(chunk)
                    if total//(1024**3) != (total-len(chunk))//(1024**3):
                        print(f"Downloaded {total/1e9:.1f} GB",flush=True)
            partial.replace(ARCHIVE)
ARCHIVE=Path(ARCHIVE)
assert ARCHIVE.stat().st_size==CONFIG["archive_size"], "Archive size mismatch; refuse training"
digest=hashlib.md5()
with ARCHIVE.open("rb") as handle:
    while chunk:=handle.read(16*1024**2):digest.update(chunk)
assert digest.hexdigest()==CONFIG["archive_md5"], "Zenodo MD5 mismatch; refuse training"
print("Verified original archive:",ARCHIVE)
''')
    code('''import subprocess, sys, os
os.chdir(ROOT)
assert Path(ARCHIVE).is_file(), "Data archive missing: run the verification cell first"
subprocess.run([sys.executable,"scripts/run_wfts_benchmark.py","--archive",str(ARCHIVE),
                "--config","configs/run.json","--output",str(OUTPUT),
                "--max-new-experiments",str(MAX_NEW_EXPERIMENTS)],check=True)
''')
    code('''# Completion is checked per requested fold/seed, not inferred from a single metrics file.
import json, shutil
statuses=[]
for fold in CONFIG["fold_ids"]:
    for seed in CONFIG["seeds"]:
        status=OUTPUT/f"fold_{fold}"/f"seed_{seed}"/"status.json"
        if status.exists():
            statuses.append(json.loads(status.read_text()))
        else:
            progress=status.with_name("progress.json")
            print(json.loads(progress.read_text()) if progress.exists() else f"Incomplete: {status.parent}")
print(json.dumps(statuses,indent=2))
assert OUTPUT.exists(), "No recovery files: inspect the training cell error"
complete=len(statuses)==len(CONFIG["fold_ids"])*len(CONFIG["seeds"]) and all(x["status"]=="completed" for x in statuses)
name="EmberWatch_WFTS_results" if complete else "EmberWatch_WFTS_recovery"
shutil.make_archive("/kaggle/working/"+name,"zip",OUTPUT)
print("FULL BENCHMARK COMPLETE" if complete else "PARTIAL STAGE ONLY — benchmark not complete")
print("Save/download",name+".zip", "before the session ends. Check saved version Output.")
''')
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python',version='3.11'),kaggle=dict(isInternetEnabled=True,isGpuEnabled=True)),cells=cells)
    for index,cell in enumerate(cells):cell['id']=f'emberwatch-{index:02}'
    target=ROOT/'notebooks/EmberWatch_WildfireSpreadTS_Kaggle.ipynb'
    target.write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf-8')
    print(f'Created {target}; {len(cells)} cells; {target.stat().st_size} bytes')


if __name__=='__main__':main()
