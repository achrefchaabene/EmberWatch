"""Package the final bilingual documents and their cited evidence snapshots."""
import hashlib,json,zipfile
from pathlib import Path
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/role_c_final_20261215'
docs=[ROOT/'docs/EmberWatch_Role_C_Final_20261215_AR_FR.docx',
      ROOT/'docs/EmberWatch_Role_C_Criteres_Acceptation_20261215_AR_FR.docx',
      ROOT/'docs/EmberWatch_Role_C_Criteres_Acceptation_20261215_AR_FR.csv']
sources=json.loads((OUT/'source_manifest.json').read_text(encoding='utf-8'))
register=json.loads((OUT/'acceptance_register.json').read_text(encoding='utf-8'))
assert len(register)==24 and len({r['id'] for r in register})==24
pages=[len(PdfReader(str(OUT/p)).pages) for p in ['qa_report/report.pdf','qa_register/register.pdf']]
assert pages==[12,7],pages
verification={'as_of':'2026-12-15','report_pages':pages[0],'register_pages':pages[1],
              'criteria':24,'all_final_pages_visually_reviewed':True,
              'render_method':'Native Microsoft Word PDF export; bundled Poppler rasterization. Bundled LibreOffice unavailable.',
              'scope':'Role C contribution; no whole-team acceptance, no new field/scientific evaluation',
              'documents':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in docs}}
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
archive=ROOT/'artifacts/EmberWatch_Role_C_Rapport_Acceptation_20261215.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in docs:z.write(p,'documents/'+p.name)
    for name in ['source_manifest.json','acceptance_register.json','verification.json']:z.write(OUT/name,name)
    for source in sources:
        p=Path(source['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==source['sha256']
        z.write(p,'sources/'+source['id']+'_'+p.name)
    z.writestr('README_AR_FR.txt','Rapport Role C et registre de 24 critères, état au 15 décembre 2026.\nLes documents Word sont dans documents/. Le CSV est modifiable dans Excel. Les pièces citées sont copiées dans sources/ avec leur ID S01–S18. source_manifest.json contient leurs empreintes originales.\nLes documents exposent les résultats et les limites ; ils ne constituent pas une acceptation collective ou une validation terrain M5.\nتحتوي الحزمة على التقرير والجدول بالعربية والفرنسية والمراجع. حالة مثبت ضمن النطاق لا تعني قبول المشروع كاملًا. دقة M5 الميدانية والدمج النهائي ما زالا مفتوحين.\n')
with zipfile.ZipFile(archive) as z:assert z.testzip() is None;count=len(z.namelist())
print(json.dumps({'archive':str(archive),'files':count,'bytes':archive.stat().st_size,'verification':verification},ensure_ascii=False))
