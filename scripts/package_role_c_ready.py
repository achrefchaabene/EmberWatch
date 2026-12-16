"""Bundle a coherent local replay and current evidence; no environment or raw WFTS."""
import hashlib,json,zipfile
from pathlib import Path
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/role_c_ready_20261216'

def main():
    current=json.loads((OUT/'verification.json').read_text())
    assert current['tests']['passed']==87
    assert json.loads((OUT/'api_verification.json').read_text())['checks_passed']==17
    assert [len(PdfReader(str(OUT/p)).pages) for p in ['qa_report/report.pdf','qa_register/register.pdf']]==[18,7]
    files=set()
    def add(rel):
        path=ROOT/rel
        if path.is_dir():
            files.update(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
        else:
            if not path.is_file():raise FileNotFoundError(path)
            files.add(path)
    for rel in ['src','configs','requirements.txt','requirements-demo.txt',
        'docs/EmberWatch_Role_C_Delivery_20261216_AR_FR.docx',
        'docs/EmberWatch_Role_C_Acceptance_Delivery_20261216_AR_FR.docx',
        'docs/EmberWatch_Role_C_Acceptance_Delivery_20261216_AR_FR.csv',
        'docs/ROLE_C_START_HERE_AR_FR.md','docs/ROLE_C_CURRENT_DELIVERY_STATUS.md',
        'docs/ROLE_C_RUNBOOK_AR_FR.md','docs/ROLE_C_ACCEPTANCE_DEMO.md','docs/contracts',
        'docs/M6_WFTS_MODEL_CARD.md','docs/WFTS_FINAL_RESULTS.md','docs/WFTS_EXPLANATIONS.md',
        'docs/TUNISIA_PROTOCOL_REPORT.md','docs/TUNISIA_CASE_2023.md',
        'docs/M5_FINAL_REVIEW_STATE.md','docs/M5_ANNOTATION_RECEIPT_AR_FR.md','docs/M5_MOUHIB_FAIRVIEW_REVIEW_AR_FR.md',
        'docs/ROLE_C_ETAT_ART_AR_FR.md','docs/ROLE_C_DEM_DECISION_AR_FR.md',
        'docs/WFTS_PROTOCOL_DEVIATIONS_AR_FR.md','docs/WFTS_ERROR_REVIEW_AR_FR.md',
        'docs/ROLE_C_REQUIREMENTS_AUDIT.md','docs/M5_USGS_REFERENCE_COMPARISON.md',
        'scripts/start_role_c_demo.ps1','scripts/verify_role_c_ready.py','scripts/predict_wfts_bundle.py',
        'scripts/review_mouhib_m5_example.py','scripts/review_m5_annotation_receipt.py',
        'scripts/evaluate_hpwren_bearings.py','scripts/evaluate_m5_ground.py',
        'scripts/complete_role_c_evidence.py','scripts/build_tunisia_terrain_features.py',
        'scripts/build_role_c_ready_report.py','scripts/build_role_c_final_report.py','scripts/build_role_c_closure_delivery.py',
        'scripts/package_role_c_ready.py',
        'tests/test_m5_real_handoff_api.py','tests/test_m5_restricted_detection.py','tests/test_role_c_dem_evidence.py',
        'artifacts/forecast_sample.json','artifacts/tunisia_forecast_latest.json','artifacts/tunisia_forecast_alerts.geojson',
        'artifacts/forecast_delivery','artifacts/m5_simulation/simulation.json',
        'artifacts/hpwren/boucher_hill_north_profile.json','artifacts/hpwren/image_manifest.json',
        'artifacts/hpwren/boucher_hill_north.jpg','artifacts/hpwren/terrain_case.json',
        'artifacts/hpwren/terrain_sources.json','artifacts/m5_reference_review',
        'data/raw/hpwren/terrain','data/raw/tunisia/boundaries/naturalearth_admin0_countries_10m.geojson',
        'artifacts/role_c_delivery/bundle','artifacts/role_c_delivery/synthetic_input.npz',
        'artifacts/role_c_completion/synthetic_detection.json',
        'artifacts/wfts_explanations_final',
        'artifacts/demo_20261215/EmberWatch_Demo_Role_C_AR_20261215.mp4',
        'artifacts/demo_20261215/EmberWatch_Demo_Role_C_AR_20261215.srt',
        'artifacts/demo_20261215/api_checks.json','artifacts/demo_20261215/video_verification.json',
        'artifacts/m5_mouhib_fairview_20261216','artifacts/m5_annotation_receipt_20261216']:
        add(rel)
    # Scientific result sources, without unused last/optimizer checkpoints.
    files.update(p for p in (ROOT/'artifacts/wfts_final').rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.png'))
    add('artifacts/wfts_final/fold_0/seed_42/convlstm_d5_bce/best.pt')
    files.update(p for p in (ROOT/'artifacts/protocol_v2').glob('*') if p.is_file() and p.suffix in ('.json','.png'))
    for name in ['convlstm.weights.npz','scaler.npz']:add('artifacts/protocol_v2/'+name)
    add('artifacts/ndws_baselines/results.json')
    files.update(p for p in (ROOT/'artifacts/tunisia_case_2023').rglob('*') if p.is_file() and p.suffix in ('.json','.png','.pdf'))
    for name in ['copernicus_camera_area.tif','copernicus_evidence.json','frozen_error_review.json',
                 'sampled_event_errors.csv','verification.json']:add('artifacts/role_c_closure_20261216/'+name)
    for name in ['tests.log','verification.json','api_verification.json','real_m5_api_response.json','acceptance_register.json']:
        add('artifacts/role_c_ready_20261216/'+name)
    # Old mail drafts are not part of the current technical delivery.
    files={p for p in files if not p.name.startswith('REPLY_TO_')}
    entries=[]
    for path in sorted(files):
        entries.append(dict(path=str(path.relative_to(ROOT)).replace('\\','/'),bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    qa=dict(report_pages=18,acceptance_pages=7,all_final_pages_visually_reviewed=True,
       tests=87,api_checks=17,live_browser_verified=True,
       scope='Local replay on project environment; fresh-machine installation and final Role B platform not certified')
    (OUT/'document_verification.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    target=ROOT/'artifacts/EmberWatch_Role_C_READY_20261216.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for path,item in zip(sorted(files),entries):archive.write(path,item['path'])
        archive.write(OUT/'document_verification.json','artifacts/role_c_ready_20261216/document_verification.json')
        archive.writestr('inventory.json',json.dumps(entries,ensure_ascii=False,indent=2))
        archive.writestr('START_HERE_AR_FR.txt',
            'EmberWatch Role C — version consolidée après retours, 16 décembre 2026\n\n'
            '1. Lire docs/ROLE_C_START_HERE_AR_FR.md et ROLE_C_CURRENT_DELIVERY_STATUS.md.\n'
            '2. Les deux Word Delivery/Acceptance_Delivery sont les versions actuelles.\n'
            '3. Sur le projet existant : .venv\\Scripts\\python.exe scripts\\verify_role_c_ready.py\n'
            '4. Démarrer scripts\\start_role_c_demo.ps1 -Port 8003 puis ouvrir http://127.0.0.1:8003/m5-alert.\n'
            '5. Charger Fairview puis Analyser : direction hypothétique seulement, pas de point de feu.\n\n'
            'Le paquet comprend code, replay, COG, terrain Skadi local, poids WFTS sélectionnés, exemples et preuves.\n'
            'L’environnement .venv, le ZIP WFTS 48 Go et les jeux de training ne sont pas inclus. Les grandes tuiles sources Copernicus ne sont pas incluses ; le crop et leur provenance le sont.\n'
            'requirements-demo.txt enregistre les quatre dépendances de replay testées sous Python 3.14 ; une installation neuve n’a pas été testée. Les outils d’analyse/tests/inférence de modèle exigent les dépendances complètes du projet.\n'
            '87 tests ont passé dans le workspace source ; trois fichiers de tests nouveaux sont joints, pas l’intégralité des fixtures des 87 tests. La commande de recette 17 contrôles utilise les fichiers livrés.\n'
            'La vidéo du 15/12 est historique et commentée par voix synthétique ; elle ne montre pas le nouveau chargement Fairview.\n'
            'Les références terrain/angulaires indépendantes restent zéro, les annotations IA restent pending, le contrat commun et le dashboard final restent à intégrer. Aucune nouvelle annotation n’est demandée à Mouhib par défaut.\n\n'
            'ابدأ بالدليل الحالي، لا بالحزم السابقة. العمل جاهز للعرض ضمن الداتا الموجودة، مع الحفاظ على الحدود العلمية. لا يوجد تدريب جديد أو موقع أرضي مختلق أو موافقة مفترضة.\n')
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for item in entries:assert hashlib.sha256(archive.read(item['path'])).hexdigest()==item['sha256']
    print(json.dumps(dict(archive=str(target),files=len(entries)+3,bytes=target.stat().st_size,
                         sha256=hashlib.sha256(target.read_bytes()).hexdigest()),ensure_ascii=False))

if __name__=='__main__':main()
