"""Make a small continuation notebook; recovery data must be attached as Kaggle input."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile
import nbformat

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recovery',type=Path)
    parser.add_argument('--session-budget-hours',type=float,default=None,
                        help='Gracefully stop training early enough to package partial outputs')
    args=parser.parse_args()
    with zipfile.ZipFile(args.recovery) as z:
        if z.testzip():raise ValueError('Corrupt recovery archive')
        prefix='fold_0/seed_42/'
        config=json.loads(z.read(prefix+'config.json'))
        progress=json.loads(z.read(prefix+'progress.json'))
        expected={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()
                  if not n.endswith('/')}
    for p in [ROOT/'scripts/run_wfts_benchmark.py',*[ROOT/'src/benchmarks'/n for n in ['wfts.py','models.py','metrics.py']]]:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=config['source_sha256'][p.name]:
            raise ValueError(f'Source changed: {p.name}')
    nb=nbformat.read(ROOT/'notebooks/EmberWatch_WildfireSpreadTS_Kaggle.ipynb',as_version=4)
    discovery='''
# Find the attached recovery, whether Kaggle kept the ZIP or extracted its files.
import hashlib, zipfile
EXPECTED_RECOVERY_FILES = EXPECTED_PLACEHOLDER
matches=[]
input_root=Path("/kaggle/input")
for item in input_root.rglob("config.json"):
    if item.parent.name != "seed_42" or item.parent.parent.name != "fold_0":
        continue
    candidate=item.parents[2]
    if all((candidate/name).is_file() and hashlib.sha256((candidate/name).read_bytes()).hexdigest()==digest
           for name,digest in EXPECTED_RECOVERY_FILES.items()):
        matches.append(("folder",candidate))
if not matches:
    for item in input_root.rglob("*.zip"):
        if "recovery" not in item.name.lower():continue
        try:
            with zipfile.ZipFile(item) as saved:
                if all(name in saved.namelist() and hashlib.sha256(saved.read(name)).hexdigest()==digest
                       for name,digest in EXPECTED_RECOVERY_FILES.items()):
                    matches.append(("zip",item))
        except zipfile.BadZipFile:
            continue
if not matches:
    raise RuntimeError("Attach the previous recovery ZIP as a Kaggle Input before running. "
                       "The attached files must match this continuation stage. "
                       "No data download or training has started.")
kind,location=matches[0]
if kind=="folder":RESTORE_FROM=str(location)
else:RESTORE_ZIP=str(location)
print("Verified attached recovery:",location)
'''.replace('EXPECTED_PLACEHOLDER',repr(expected))
    cell=nb.cells[3]
    needle='if RESTORE_FROM and RESTORE_ZIP:'
    assert needle in cell.source
    cell.source=cell.source.replace(needle,discovery+'\n'+needle,1)
    next_name=progress['next_experiment']
    if not next_name.replace('_','').isalnum():raise ValueError('Invalid next experiment')
    nb.cells[0].source=('**Light continuation — attach the previous recovery as Kaggle Input. '
                        f'Next: {next_name}. No model weights are embedded in this notebook.**\n\n'+nb.cells[0].source)
    if progress.get('resume_next_epoch'):
        nb.cells[0].source=(f'**Resume after epoch {progress["resume_completed_epoch"]}; '
                            f'next epoch {progress["resume_next_epoch"]}. Use the merged recovery ZIP.**\n\n'+nb.cells[0].source)
    if args.session_budget_hours is not None:
        if not 0<args.session_budget_hours<=11:raise ValueError('Use a budget >0 and <=11 hours')
        nb.cells[1].source='import time\nNOTEBOOK_STARTED=time.monotonic()\n'+nb.cells[1].source
        training=nb.cells[5]
        training.source=training.source[:training.source.index('subprocess.run(')]+'''
# Runtime guard: preserves the registered epoch budget; partial training resumes later.
import time
limit=SESSION_BUDGET_SECONDS
remaining=max(0,limit-(time.monotonic()-NOTEBOOK_STARTED))
command=[sys.executable,"scripts/run_wfts_benchmark.py","--archive",str(ARCHIVE),
         "--config","configs/run.json","--output",str(OUTPUT),
         "--max-new-experiments",str(MAX_NEW_EXPERIMENTS)]
if remaining<=0:
    print("SESSION BUDGET reached before training. Packaging restored recovery; benchmark incomplete.")
else:
    process=subprocess.Popen(command)
    try:
        returncode=process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        print("SESSION BUDGET reached. Stopping training and packaging the last complete epoch.",flush=True)
        process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill();process.wait()
    else:
        if returncode:raise subprocess.CalledProcessError(returncode,command)
'''.replace('SESSION_BUDGET_SECONDS',repr(args.session_budget_hours*3600))
        nb.cells[0].source=(f'**Runtime guard: training stops after {args.session_budget_hours:g} hours total '
                            '(including download), then packages recovery. '
                            'This leaves a margin before a 12-hour session timeout, not a persistence guarantee.**\n\n'+nb.cells[0].source)
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    nbformat.validate(nb)
    code_bytes=sum(len(c.source.encode()) for c in nb.cells if c.cell_type=='code')
    assert code_bytes<900000
    target=ROOT/f'notebooks/EmberWatch_WFTS_INPUT_{next_name}.ipynb'
    nbformat.write(nb,target)
    print(json.dumps(dict(notebook=str(target),source_bytes=code_bytes,next_experiment=next_name,
                          attach=args.recovery.name,verified_recovery_files=len(expected))))


if __name__=='__main__':main()
