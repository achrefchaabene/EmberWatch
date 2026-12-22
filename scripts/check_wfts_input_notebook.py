"""Check lightweight recovery discovery against actual ZIP and extracted inputs."""
import argparse
import json
from pathlib import Path
import uuid
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('recovery',type=Path);p.add_argument('notebook',type=Path);a=p.parse_args()
    nb=json.loads(a.notebook.read_text(encoding='utf-8'))
    source=''.join(nb['cells'][3]['source'])
    begin=source.index('# Find the attached recovery')
    end=source.index('if RESTORE_FROM and RESTORE_ZIP:')
    discovery=source[begin:end]
    folder=ROOT/'artifacts/benchmark_smoke'/uuid.uuid4().hex
    zipped=folder/'zipped';unzipped=folder/'unzipped';empty=folder/'empty'
    for f in [zipped,unzipped,empty]:f.mkdir(parents=True)
    (zipped/'recovery.zip').write_bytes(a.recovery.read_bytes())
    with zipfile.ZipFile(a.recovery) as z:
        for name in z.namelist():
            target=(unzipped/name).resolve()
            if not target.is_relative_to(unzipped.resolve()):raise ValueError('Unsafe archive member')
        z.extractall(unzipped)
    for root,expected in [(zipped,'zip'),(unzipped,'folder')]:
        code=discovery.replace('input_root=Path("/kaggle/input")',f'input_root=Path({str(root)!r})')
        scope=dict(Path=Path,RESTORE_FROM=None,RESTORE_ZIP=None)
        exec(compile(code,'recovery_discovery','exec'),scope)
        assert scope['matches'][0][0]==expected
        assert (scope['RESTORE_FROM'] is not None)==(expected=='folder')
    try:
        exec(compile(discovery.replace('input_root=Path("/kaggle/input")',f'input_root=Path({str(empty)!r})'),'missing_input','exec'),
             dict(Path=Path,RESTORE_FROM=None,RESTORE_ZIP=None))
    except RuntimeError as error:
        assert 'Attach the previous recovery' in str(error)
    else:raise AssertionError('Missing recovery must stop before data download')
    print('PASS: ZIP input, extracted input, and missing-input guard')


if __name__=='__main__':main()
