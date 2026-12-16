"""Embed a small verified recovery ZIP into a self-contained continuation notebook."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recovery',type=Path)
    args=parser.parse_args()
    data=args.recovery.read_bytes()
    if len(data)>20*1024**2:
        raise ValueError('Large checkpoints should be attached as Kaggle inputs, not embedded in a notebook')
    with zipfile.ZipFile(args.recovery) as archive:
        bad=archive.testzip()
        if bad:raise ValueError(f'Corrupt member: {bad}')
        config=json.loads(archive.read('fold_0/seed_42/config.json'))
        progress=json.loads(archive.read('fold_0/seed_42/progress.json'))
        paths=[ROOT/'scripts/run_wfts_benchmark.py',*[ROOT/'src/benchmarks'/name
                for name in ['wfts.py','models.py','metrics.py']]]
        for path in paths:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=config['source_sha256'][path.name]:
                raise ValueError(f'Source differs from recovered run: {path.name}')
    notebook=json.loads((ROOT/'notebooks/EmberWatch_WildfireSpreadTS_Kaggle.ipynb').read_text(encoding='utf-8'))
    next_name=progress['next_experiment']
    if not next_name.replace('_','').isalnum():raise ValueError('Invalid experiment name')
    digest=hashlib.sha256(data).hexdigest()
    prefix=('import base64, hashlib\nfrom pathlib import Path\n'
            'recovery_path=Path("/kaggle/working/previous_wfts_recovery.zip")\n'
            f'recovery_bytes=base64.b64decode({base64.b64encode(data).decode()!r})\n'
            f'assert hashlib.sha256(recovery_bytes).hexdigest()=={digest!r}\n'
            'recovery_path.parent.mkdir(parents=True,exist_ok=True)\n'
            'recovery_path.write_bytes(recovery_bytes)\n')
    cell=notebook['cells'][3]
    source=''.join(cell['source'])
    assert 'RESTORE_ZIP = None' in source
    source=source.replace('RESTORE_ZIP = None','RESTORE_ZIP = str(recovery_path)',1)
    cell['source']=(prefix+source).splitlines(True)
    notebook['cells'][0]['source'].insert(0,
        f'**Continuation: {next_name}. Previous results are embedded and restored automatically.**\n\n')
    for cell in notebook['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
    target=ROOT/f'notebooks/EmberWatch_WFTS_continue_{next_name}.ipynb'
    target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    import nbformat
    nbformat.validate(nbformat.read(target,as_version=4))
    print(json.dumps(dict(notebook=str(target),next_experiment=next_name,
                         recovery_sha256=digest,completed=progress['validation_complete'])))


if __name__=='__main__':main()
