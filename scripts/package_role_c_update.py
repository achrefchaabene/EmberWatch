"""Package the December Role C update, evidence and analysis inputs for review."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    files=['src/geospatial/alert_location.py','src/api/main.py','src/api/m5_alert.html',
        'src/api/hpwren_camera.html','src/api/tunisia_map.html','scripts/analyze_wfts_final.py',
        'src/benchmarks/download.py','tests/test_wfts_download.py',
        'scripts/evaluate_m5_ground.py','scripts/build_wfts_analysis_notebook.py',
        'scripts/build_tunisia_independent_case.py','scripts/export_protocol_forecast.py',
        'tests/test_role_c_completion.py','docs/ROLE_C_DELIVERY_STATUS.md',
        'docs/M6_WFTS_MODEL_CARD.md','docs/TUNISIA_CASE_2023.md','docs/contracts/M5_ALERT_HANDOFF.md',
        'notebooks/EmberWatch_WFTS_FINAL_ANALYSIS.ipynb','artifacts/EmberWatch_WFTS_analysis_inputs.zip',
        'artifacts/tunisia_case_2023/case_evidence.json','artifacts/tunisia_case_2023/replay_context.png',
        'artifacts/tunisia_case_2023/tunisia_forecast_latest.json',
        'artifacts/tunisia_case_2023/tunisia_forecast_alerts.geojson',
        'artifacts/tunisia_case_2023/firms_context_20230724_27.csv',
        'artifacts/tunisia_case_2023/UNOSAT_3647_20230727.pdf',
        'artifacts/role_c_completion/synthetic_detection.json','artifacts/role_c_completion/synthetic_location.json',
        'artifacts/role_c_completion/ground_references_template.csv',
        'artifacts/role_c_completion/camera_click.png','artifacts/role_c_completion/m5_integration.png']
    files += ['docs/WFTS_EXPLANATIONS.md','docs/WFTS_FINAL_RESULTS.md']
    files += [str(p.relative_to(ROOT)).replace('\\','/') for p in sorted((ROOT/'artifacts/wfts_explanations_final').iterdir()) if p.is_file()]
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    evidence=dict(date='2026-12-14',python_unittest_discover=dict(passed=57,failed=0),
        javascript_runtime_checks=['map passed','M5 simulation passed','HPWREN click passed'],
        http_checks=['M5 POST on synthetic detection with real DEM passed','unknown camera returns 400','main replay still 2025-08-16'],
        browser_checks=['camera click shows direction','synthetic box returns sensitivity polygon'],
        scientific_wfts_explanations_executed=True,reason='Cloud CPU analysis received; 24 selection scenes, 3 repeats; local checkpoint SHA-256 matches',
        m5_field_validated=False,sentinel2_raw_before_after_pair_completed=False,
        role_a_real_detection_received=False,role_b_contract_accepted=False,
        frozen_forecast_weights_retrained=False,sha256=hashes)
    folder=ROOT/'artifacts/role_c_completion';(folder/'validation.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    target=ROOT/'artifacts/EmberWatch_Role_C_Update_20261214.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(ROOT/name,name)
        z.write(folder/'validation.json','validation.json')
        z.writestr('README.txt',
            'Role C update 14 December 2026. Apply to the existing EmberWatch project; this is not a standalone app.\n'
            'The M5 app needs the existing HPWREN metadata and local Skadi DEM. Read docs/contracts/M5_ALERT_HANDOFF.md.\n'
            'Attach the small analysis-input ZIP included here on Kaggle. With Internet enabled, the notebook downloads the original WildfireSpreadTS ZIP directly to Kaggle if not already attached.\n'
            'Disk-space check and size/MD5 validation are enforced. Resume requires the same partial file to still exist; a new session may delete it.\n'
            'No retraining. Real-scene WFTS explanation outputs received and verified; see docs/WFTS_EXPLANATIONS.md. Synthetic box examples are software tests, not observed fires.\n'
            'Tunisia July 2023 is a selection-period retrospective case, not an independent blind forecast test.\n'
            'The dated November Word reports remain historical; current status is in docs/ROLE_C_DELIVERY_STATUS.md.\n')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name,digest in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    print(json.dumps(dict(package=str(target),bytes=target.stat().st_size,files=len(files)+2)))

if __name__=='__main__':main()
