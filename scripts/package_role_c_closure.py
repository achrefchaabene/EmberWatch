"""Reviewable completion package: docs, acquired crop, evidence, guide and demo."""
import hashlib,json,sys,zipfile
from pathlib import Path
from pypdf import PdfReader
from docx import Document
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_role_c_closure_delivery as c

ROOT=c.ROOT;OUT=c.OUT
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    c.update_criteria()
    paths=[ROOT/'docs/EmberWatch_Role_C_Final_20261216_AR_FR.docx',
           ROOT/'docs/EmberWatch_Role_C_Criteres_Acceptation_20261216_AR_FR.docx',
           ROOT/'docs/EmberWatch_Role_C_Criteres_Acceptation_20261216_AR_FR.csv']
    pages=[len(PdfReader(str(OUT/p)).pages) for p in ['qa_report/report.pdf','qa_register/register.pdf']]
    assert pages==[17,7],pages
    links=[r.target_ref for r in Document(paths[0]).part.rels.values() if r.reltype.endswith('/hyperlink')]
    assert len(links)>=10 and all(x.startswith('https://') for x in links)
    register=json.loads((OUT/'acceptance_register.json').read_text(encoding='utf-8'))
    assert len(register)==24 and {r['id']:r['state'] for r in register}['C12'].startswith('NON VALIDÉ')
    assert {r['id']:r['state'] for r in register}['C20'].startswith('ÉTABLI')
    proof=[]
    for sid,(title,rel) in c.b.SOURCES.items():
        p=Path(rel) if Path(rel).is_absolute() else ROOT/rel
        target=str(p.relative_to(ROOT)).replace('\\','/') if p.is_relative_to(ROOT) else 'requirements/'+p.name
        proof.append(dict(id=sid,title=title,path=str(p),archive_path=target,sha256=digest(p)))
        paths.append(p)
    (OUT/'source_manifest.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    qa=dict(date='2026-12-16',report_pages=17,register_pages=7,criteria=24,reviewed_all_final_pages=True,
            hyperlinks_checked=links,render_method='Microsoft Word PDF export, bundled Poppler rasterization; no bundled LibreOffice available',
            limitations=['No new scientific test or field validation','No production DEM/model/calibration change','No supervisor approval or colleague feedback invented'])
    (OUT/'document_verification.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
    extra=['copernicus_camera_area.tif','copernicus_evidence.json','frozen_error_review.json','sampled_event_errors.csv',
           'tests.log','verification.json','source_manifest.json','acceptance_register.json','document_verification.json']
    paths += [OUT/p for p in extra]
    paths += [ROOT/p for p in [
        'docs/ROLE_C_OWN_WORK_CLOSURE_20261216.md','docs/ROLE_C_ACCEPTANCE_DEMO.md','docs/ROLE_C_DELIVERY_STATUS.md',
        'scripts/complete_role_c_evidence.py','scripts/build_role_c_closure_delivery.py','scripts/build_role_c_final_report.py',
        'scripts/package_role_c_closure.py','scripts/build_tunisia_terrain_features.py','tests/test_role_c_dem_evidence.py',
        'artifacts/demo_20261215/EmberWatch_Demo_Role_C_AR_20261215.mp4',
        'artifacts/demo_20261215/EmberWatch_Demo_Role_C_AR_20261215.srt']]
    entries={}
    for p in paths:
        assert p.is_file(),p
        target=str(p.relative_to(ROOT)).replace('\\','/') if p.is_relative_to(ROOT) else 'requirements/'+p.name
        entries[target]=p
    inventory=[dict(path=name,bytes=p.stat().st_size,sha256=digest(p)) for name,p in entries.items()]
    archive=ROOT/'artifacts/EmberWatch_Role_C_Closure_20261216.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in entries.items():z.write(p,name)
        z.writestr('inventory.json',json.dumps(inventory,ensure_ascii=False,indent=2))
        z.writestr('README_AR_FR.txt',
          'EmberWatch — complément Role C, 16 décembre 2026\n\n'
          'Ouvrir les deux Word datés 20261216 dans docs/ : rapport 17 pages, registre 24 critères (7 pages). Le CSV est modifiable.\n'
          'docs/ROLE_C_OWN_WORK_CLOSURE_20261216.md résume les clôtures et les dépendances encore ouvertes.\n'
          'La revue ciblée, les écarts de protocole, la décision DEM et la revue des erreurs sont dans docs/.\n'
          'Les preuves et le crop Copernicus sont dans artifacts/role_c_closure_20261216/. Les grandes tuiles sources restent locales ; URLs et hashes permettent leur acquisition.\n'
          'Le guide est docs/ROLE_C_RUNBOOK_AR_FR.md. La vidéo et son SRT sont dans artifacts/demo_20261215/. Elle utilise voix synthétique, captures montées et fixture M5.\n'
          '75 tests Python passent. Le service reste Skadi/EGM96, la précision M5 terrain n’est pas validée, et la recette A/B reste ouverte.\n'
          'Ce complément ne remplace pas le bundle de poids déjà livré et ne constitue pas le D6 collectif.\n\n'
          'الحزمة تجمع التقرير المحدّث والجدول والمراجع والتضاريس والتحليل والاختبارات والدليل والفيديو.\n'
          'اقتناء Copernicus وفصل المراجع مكتملان ضمن نطاقهما. دقة M5 والدمج الحقيقي وقبول فروق البروتوكول لا تزال مفتوحة.\n'
          'لا توجد إعادة تدريب أو موافقة مفترضة، ولا أُرسلت رسائل للزملاء.\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for entry in inventory:assert hashlib.sha256(z.read(entry['path'])).hexdigest()==entry['sha256']
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,files=len(entries)+2,
                         sha256=digest(archive),report_pages=17,register_pages=7),ensure_ascii=False))

if __name__=='__main__':main()
