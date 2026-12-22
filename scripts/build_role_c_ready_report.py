"""Make the current delivery docs include both Mouhib receipts and direct API/UI."""
import csv,json,sys
from pathlib import Path
from docx import Document
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_role_c_final_report as b
from build_role_c_closure_delivery import update_criteria

ROOT=b.ROOT;OUT=ROOT/'artifacts/role_c_ready_20261216'

def main():
    log=(OUT/'tests.log').read_text();assert 'Ran 87 tests' in log and log.rstrip().endswith('OK')
    assert json.loads((OUT/'api_verification.json').read_text())['checks_passed']==17
    update_criteria()
    for i,r in enumerate(b.CRITERIA):
        cid,src,req,state,ev,close=r
        if cid=='C12':
            ev='2 propositions San Jacinto/Gordon reçues par IA/PeakFinder ; pending ; 0 référence indépendante acceptée. CSV rejeté avant score. S25.\nالمراجعة المستقلة والدقة ≤2° غير مثبتتين.'
        elif cid=='C16':
            state='PARTIEL / جزئي'
            ev='Vrai JSON M2 reçu ; mapping v1 direct, image et UI/API bearing-only testés. Pose 2022/contact sol non validés. S25/S26.\nالمثال الحقيقي يخدم، بلا موقع أرضي مختلق.'
            close='Role B : intégrer l’exemple restreint et conserver statut humain ; terrain seulement avec références/pose applicables.\nدمج المنصة النهائية يبقى مشتركًا، دون طلب annotation جديدة تلقائيًا.'
        elif cid=='C19':
            ev='87 tests Python et 17 contrôles API passent ; chargement/analyse UI observés en navigateur. S26.\nالأدلة تخص النسخة المحلية لا أداء ميدانيًا.'
        b.CRITERIA[i]=(cid,src,req,state,ev,close)
    doc=Document(ROOT/'docs/EmberWatch_Role_C_Final_20261216_AR_FR.docx')
    replacements={
      '75 tests Python ; 12 contrôles API':'87 tests Python ; 17 contrôles API',
      '75 tests Python, 0 échec/skip':'87 tests Python, 0 échec/skip',
      'PV S24 : 75 tests, dont 4 nouveaux contrôles du sampler DEM.':'Dernier PV S26 : 87 tests, dont le mapping v1 et les restrictions M5.',
      '12 contrôles API locaux':'17 contrôles API locaux',
      'S13 : pages, fixture M5 et rejets explicites.':'S26 : pages, raster, exemple réel v1, fixture et rejets explicites.',
      'Revoir les annotations de repères avant comparaison ; fournir sortie de détection compatible avec caméra/pose/image.':'Détection réelle et corroboration IA reçues ; aucune nouvelle annotation demandée par défaut. Références/pose indépendantes à organiser collectivement.',
      'يلزم مثال حقيقي بمرجع كاميرا صالح، لا box عشوائية.':'المثال الحقيقي والتأييد بمساعدة IA وصلا؛ الدقة والدمج الكامل يبقيان مسألتين منفصلتين.',
      'Après retours : figer un exemple réel compatible, archiver requête/réponse et version, tester A → M5 → dashboard avec rejet d’erreurs, puis tester forecast/masque/date.':'Retours reçus : le JSON réel est archivé et passe directement dans l’API/affichage local en bearing-only. La recette du dashboard commun et les validations indépendantes restent ouvertes.',
      'بعد الردود نختبر سلسلة حقيقية ونحفظ الأدلة.':'وصلت الردود، واختُبر المثال الحقيقي في الواجهة المحلية مع حفظ الأصل، دون ادعاء دمج dashboard النهائي.',
      'C12/C14/C16':'C12/C14/C16 (réceptions détaillées en fin de rapport)',
    }
    paras=list(doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:paras+=list(c.paragraphs)
    for p in paras:
        for run in p.runs:
            value=run.text
            for old,new in replacements.items():value=value.replace(old,new)
            if value!=run.text:run.text=value
    b.heading(doc,'Version de livraison après retours / نسخة التسليم بعد الردود',True)
    b.duo(doc,'Mouhib a fourni la vraie détection Fairview et une corroboration IA des repères. Le serveur accepte maintenant son record v1 directement, conserve les données et la confirmation humaine, et la page M5 charge l’image/JSON par bouton. Le parcours a été observé dans le navigateur local à 127.0.0.1:8003.',
      'بالداتا الموجودة، مسار الكشف الحقيقي إلى M5 يخدم في الواجهة المحلية. لا نحتاج نطلب من موهيب نفس الملفات مرة أخرى. التطبيق يحافظ على معنى البيانات وحدودها بدل اختلاق موقع للحريق.')
    b.table(doc,['Contrôle final','Résultat / النتيجة'],[
      ['Python','87 tests, 0 échec, 0 skip ; source : tests.log'],
      ['API','17 contrôles : carte, COG, exemple réel, fixture et rejets'],
      ['M2 réel','80 scores ; première alerte +360 s ; 39 frames avant ignition sans alerte'],
      ['M5 réel','bearing_only ; location=null ; geometry=null ; PENDING_CONFIRMATION conservé'],
      ['Annotations','2 pixels IA corroborés ; 0 référence indépendante acceptée'],
      ['Modèles','Poids et calibration WFTS inchangés ; pas de nouvel entraînement']],[2,4.5])
    b.duo(doc,'Le point de base heuristique est au niveau d’une crête ; la pose 2026 ne prouve pas la pose 2022. Les annotations 2026 proviennent d’un assistant IA et restent pending_independent_review. Ni leur accord de 5 px, ni un second DEM ne certifient une précision ≤2°. Les limites scientifiques restent explicites.',
      'نقطة ظهور الدخان فوق القمة ليست قدم الحريق. المعالم المقترحة تساعد في التوثيق، لكنها ليست قياسات مستقلة. الجزء جاهز للعرض ضمن هذه الحدود؛ لا ندّعي قبولًا ميدانيًا أو عقدًا مشتركًا لم يُثبت.')
    b.p(doc,'S25 : docs/M5_MOUHIB_FAIRVIEW_REVIEW_AR_FR.md ; docs/M5_ANNOTATION_RECEIPT_AR_FR.md. Sources originales, fiches, images et manifests sont dans les dossiers de réception correspondants.')
    b.p(doc,'S26 : artifacts/role_c_ready_20261216/api_verification.json ; tests.log ; verification.json. Point d’entrée actuel : docs/ROLE_C_START_HERE_AR_FR.md.')
    b.p(doc,'Les autres tableaux décrivent le même bilan scientifique ; leurs PV historiques restent datés. La vidéo du 15/12 est conservée comme démonstration antérieure, sans faire croire qu’elle montre déjà le nouveau bouton Fairview.')
    report=ROOT/'docs/EmberWatch_Role_C_Delivery_20261216_AR_FR.docx';doc.save(report)
    build=OUT/'build';build.mkdir(exist_ok=True);b.DEST=build
    old,csvpath=b.register();reg=Document(old)
    for p in list(reg.paragraphs)+[p for s in reg.sections for p in s.footer.paragraphs]:
        for run in p.runs:
            value=run.text.replace('15 décembre 2026','16 décembre 2026').replace('S01–S18','S01–S26')
            if value!=run.text:run.text=value
    reg.add_paragraph('S25 : revues Fairview/annotations ; S26 : PV logiciel courant et guide START_HERE. Les références S01–S24 restent dans le rapport. Les propositions ne sont pas des signatures d’acceptation.')
    path=ROOT/'docs/EmberWatch_Role_C_Acceptance_Delivery_20261216_AR_FR.docx';reg.save(path)
    csvout=ROOT/'docs/EmberWatch_Role_C_Acceptance_Delivery_20261216_AR_FR.csv';csvout.write_bytes(csvpath.read_bytes())
    (OUT/'acceptance_register.json').write_text(json.dumps([dict(zip(['id','source','criterion','state','evidence','closure'],r)) for r in b.CRITERIA],ensure_ascii=False,indent=2),encoding='utf-8')
    print(report);print(path)

if __name__=='__main__':main()
