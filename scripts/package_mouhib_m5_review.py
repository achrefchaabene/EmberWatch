"""Package reviewed receipt and the restricted adapter, without external sending."""
import hashlib,json,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m5_mouhib_fairview_20261216'

def main():
    log=(OUT/'tests.log').read_text();assert 'Ran 80 tests' in log and log.rstrip().endswith('OK')
    review=json.loads((OUT/'review.json').read_text());assert review['m5_status']=='bearing_only'
    verify=dict(date='2026-12-16',passed=80,failed=0,skipped=0,new_restriction_tests=5,
         api_mode='TestClient local application',real_example_received=True,
         ground_location_emitted=False,field_accuracy_established=False,
         shared_contract_frozen=False,message_sent=False)
    (OUT/'verification.json').write_text(json.dumps(verify,indent=2),encoding='utf-8')
    paths=sorted(p for p in OUT.iterdir() if p.is_file())
    paths += [ROOT/p for p in ['src/geospatial/alert_location.py','tests/test_m5_restricted_detection.py',
        'scripts/review_mouhib_m5_example.py','scripts/package_mouhib_m5_review.py',
        'docs/M5_MOUHIB_FAIRVIEW_REVIEW_AR_FR.md','docs/contracts/M5_ALERT_HANDOFF.md']]
    manifest=[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),bytes=p.stat().st_size,
                   sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
    archive=ROOT/'artifacts/EmberWatch_M5_Fairview_Review_20261216.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p,item in zip(paths,manifest):z.write(p,item['path'])
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        z.writestr('README_AR_FR.txt',
            'Revue du paquet réel de Mouhib, Fairview bh-n-mobo-c.\n'
            'Lire docs/M5_MOUHIB_FAIRVIEW_REVIEW_AR_FR.md. Les originaux, snapshots GitHub, requête M5 normalisée et réponse bearing-only sont dans artifacts/m5_mouhib_fairview_20261216/.\n'
            'integration_envelope_PROPOSAL.json est proposé pour Role B, pas un contrat automatiquement accepté. Les code/tests joints proviennent du workspace ; revoir avant intégration.\n'
            'REPLY_TO_MOUHIB_DRAFT.txt contient un brouillon de réponse, non envoyé. Les poids M2 n’ont pas été réexécutés. 80 tests logiciels passent ; aucune précision terrain établie.\n'
            'المثال الحقيقي وصل وتثبتنا من البيانات وقاعدة الإنذار. حساب M5 يعطي اتجاهًا افتراضيًا فقط، دون موقع أرضي بسبب القمة والمعايرة غير المثبتة لصورة 2022. الحزمة لا تغلق مراجعة المعالم أو الدمج النهائي.\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for item in manifest:assert hashlib.sha256(z.read(item['path'])).hexdigest()==item['sha256']
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,files=len(manifest)+2),ensure_ascii=False))

if __name__=='__main__':main()
