"""Build a reviewable Role B handoff with selected weights, metadata and examples."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def main():
    result=ROOT/'artifacts/wfts_final/fold_0/seed_42'
    status=json.loads((result/'status.json').read_text())
    if status['status']!='completed':raise ValueError('Benchmark not complete')
    studies=json.loads((result/'validation_study.json').read_text())
    selected=max((r for r in studies if r['kind']=='convlstm'),key=lambda r:r['selection']['ap'])
    assert selected['name']=='convlstm_d5_bce'
    folder=ROOT/'artifacts/role_c_delivery';bundle=folder/'bundle';bundle.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(result/selected['name']/'best.pt',bundle/'best.pt')
    shutil.copyfile(result/'config.json',bundle/'config.json')
    dump(bundle/'calibration.json',selected['calibration'])
    source=ROOT/'artifacts/benchmark_sources/wfts_dataset.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    names=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='base_feature_names' for t in n.targets))
    manifest=dict(schema_version='1.0',model_id='emberwatch_wfts_convlstm_5d_bce_fold0_seed42',
        usage='research_benchmark_not_a_live_country_forecast',selected_by='2020 selection event partition AP',
        input_days=5,raw_shape=['T=5','C=23','H divisible by 32','W divisible by 32'],
        raw_band_order=names,encoded_channels=43,raw_fire_band='HHMM; NaN means no detection under WFTS convention',
        landcover='integer classes 1 to 17; unknown classes get zero one-hot vector',
        normalization='Frozen train-year means/stds in config.json; degrees replaced by sin plus appended cos',
        angular_raw_indices=[7,13,19],forecast_horizon_days=1,
        calibrated=True,threshold=selected['calibration']['threshold'],crs='must be supplied from original scene',
        cannot_accept='Tunisia 20-variable tensors or NDWS 12/13-channel patches',
        files_sha256={name:hashlib.sha256((bundle/name).read_bytes()).hexdigest()
                      for name in ['best.pt','config.json','calibration.json']})
    dump(bundle/'manifest.json',manifest)
    files=['src/__init__.py','src/benchmarks/__init__.py','src/benchmarks/models.py',
           'src/benchmarks/wfts.py','src/benchmarks/metrics.py','src/benchmarks/deployment.py',
           'scripts/run_wfts_benchmark.py','scripts/predict_wfts_bundle.py',
           'docs/M6_WFTS_MODEL_CARD.md','docs/WFTS_FINAL_RESULTS.md',
           'docs/EmberWatch_Bilan_Final_M6_AR_FR.docx',
           'docs/contracts/ROLE_B_FORECAST_HANDOFF.md','docs/contracts/forecast.schema.json',
           'docs/ROLE_C_DELIVERY_STATUS.md','docs/ROLE_B_DELIVERY_README.md',
           'docs/TUNISIA_CASE_2023.md','docs/contracts/M5_ALERT_HANDOFF.md',
           'artifacts/tunisia_case_2023/case_evidence.json','artifacts/tunisia_case_2023/replay_context.png',
           'artifacts/forecast_delivery/manifest.json','artifacts/forecast_delivery/probability.tif',
           'artifacts/wfts_final/test_comparison.csv','artifacts/wfts_final/validation_study.csv',
           'artifacts/wfts_final/test_comparison.png','artifacts/wfts_final/validation_ablations.png',
           'artifacts/wfts_final/test_reliability.png','artifacts/wfts_final/audit.json']
    for name in files:
        target=folder/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    (folder/'requirements.txt').write_text('numpy\nscipy\ntorch\nrasterio\nscikit-learn\n',encoding='utf-8')
    shutil.copyfile(ROOT/'docs/ROLE_B_DELIVERY_README.md',folder/'README.md')
    # Synthetic, unlabelled arrays for load/inference checks only.
    config=json.loads((bundle/'config.json').read_text())
    raw=np.broadcast_to(np.array(config['statistics']['means'],dtype='float32')[None,:,None,None],(5,23,32,32)).copy()
    raw[:,[7,13,19]]=0;raw[:,16]=1;raw[:,-1]=np.nan
    dates=np.arange(np.datetime64('2021-08-01'),np.datetime64('2021-08-06')).astype('datetime64[D]').astype(str)
    np.savez_compressed(folder/'synthetic_input.npz',raw=raw,dates=dates)
    dump(folder/'synthetic_input_metadata.json',dict(synthetic=True,scientific_result=False,
        limitation='These invented arrays only verify software plumbing. They are not an observed fire forecast.'))
    inventory={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
               for p in folder.rglob('*') if p.is_file() and p.name!='checksums.json'}
    dump(folder/'checksums.json',inventory)
    target=ROOT/'artifacts/EmberWatch_Role_C_handoff.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder))
    print(json.dumps(dict(package=str(target),bytes=target.stat().st_size,files=len(inventory)+1,
                         model=manifest['model_id'],sent_to_colleague=False)))


if __name__=='__main__':main()
