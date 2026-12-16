"""Consolidate 16-Dec evidence without overwriting the 15-Dec deliveries."""
import hashlib,json,re,sys
from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.opc.constants import RELATIONSHIP_TYPE as RT
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_role_c_final_report as b

ROOT=b.ROOT
OUT=ROOT/'artifacts/role_c_closure_20261216'

def update_criteria():
    b.SOURCES.update({
        'S19':('État de l’art ciblé et bibliographie','docs/ROLE_C_ETAT_ART_AR_FR.md'),
        'S20':('Écarts du protocole WFTS et décision proposée','docs/WFTS_PROTOCOL_DEVIATIONS_AR_FR.md'),
        'S21':('Copernicus acquis, datums et décision M5','docs/ROLE_C_DEM_DECISION_AR_FR.md'),
        'S22':('Provenance et contrôle du DEM Copernicus','artifacts/role_c_closure_20261216/copernicus_evidence.json'),
        'S23':('Revue des erreurs par scène/événement','docs/WFTS_ERROR_REVIEW_AR_FR.md'),
        'S24':('Vérification complémentaire du 16 décembre','artifacts/role_c_closure_20261216/verification.json'),
    })
    for index,r in enumerate(b.CRITERIA):
        cid,src,req,state,ev,close=r
        if cid=='C03':
            ev='Écarts code/publication inventoriés et proposition prête à examiner. Pas de reproduction stricte ni accord. S20.\nفروق البروتوكول موثقة؛ الموافقة ليست مفترضة.'
        elif cid=='C07':
            ev='Vent et activité : 24 scènes, 21 événements ; comptes/macro descriptifs revus. Aucune taille physique indépendante. S07/S23.\nالحجم الحقيقي يبقى غير مقاس.'
        elif cid=='C19':
            ev='75 tests Python, 0 échec/skip le 16/12 ; 12 contrôles API conservés du 15/12. S13/S24.\n4 اختبارات جديدة تخص sampler مراجعة DEM.'
        elif cid=='C20':
            state='ÉTABLI / مثبت'
            ev='2 tuiles Copernicus GLO-30 acquises ; extrait caméra, hashes, datum et 72 sondages de couverture vérifiés. S21/S22.\nمطلب الاقتناء متحقق، لا دقة الميدان.'
            close='Acquisition T11 fournie. Intégration en service et revue hauteur/datum restent séparées en C13.\nالمصدر موجود؛ تبديل DEM في التطبيق يحتاج مراجعة.'
        elif cid=='C21':
            state='ÉTABLI / مثبت'
            ev='Revue narrative ciblée de 10 références primaires, comparaison cibles/modèles et choix projet. S19.\nفصل الجزء C جاهز، دون ادعاء revue systématique.'
            close='Intégrer cette contribution avec l’état de l’art A/B et revue de l’encadrant.\nالدمج الجماعي في D6 يبقى مفتوحًا في C22.'
        b.CRITERIA[index]=(cid,src,req,state,ev,close)

REPLACEMENTS={
 '15 décembre 2026':'16 décembre 2026',
 '71 tests Python':'75 tests Python',
 '71 tests Python, 0 échec/skip':'75 tests Python, 0 échec/skip',
 'PV S12 : géométrie, contrôles de références et autres tests.':'PV S24 : 75 tests, dont 4 nouveaux contrôles du sampler DEM.',
 'FIRMS, ERA5, SRTM, WorldCover 2021':'FIRMS, ERA5, Skadi HGT, WorldCover 2021',
 'ERA5, SRTM et fractions WorldCover':'ERA5, Skadi blended HGT et fractions WorldCover',
 'Le tracker cite Copernicus : la substitution n’est pas une conformité automatique.':'Copernicus GLO-30 est maintenant acquis séparément ; le service existant conserve Skadi/EGM96. Voir S21/S22.',
 'مصدر Skadi المستعمل يختلف عن Copernicus المطلوب في tracker؛ يلزم قبول البديل أو توفير المصدر المطلوب.':'مصدر Copernicus متوفّر الآن للمراجعة، والتطبيق ما زال على Skadi حتى حسم مرجع الارتفاع.',
 'Maintenir bundle/configs/hashes ; compléter état de l’art et distinction taille/proxy ; documenter substitution DEM et écarts protocole.':'Maintenir bundle/configs/hashes ; état de l’art, acquisition Copernicus et revue erreurs fournis ; préparer décisions protocole/hauteur/datum.',
 'Les éléments partiels C03/C07/C13/C15/C20/C21 restent explicitement ouverts':'Les éléments C20/C21 sont désormais établis dans leur périmètre. C03/C07/C13/C15 restent partiels',
 'لا نحتاج تدريبًا جديدًا لإنهاء التجارب المحدّدة التي اكتملت. لكن ليس كل المتبقّي انتظار زملاء فقط: مراجعة الأدبيات، حدود البروتوكول ومصدر DEM وتحليل الحجم وعدم اليقين تحتاج معالجة أو قبولًا موثّقًا.':'اكتمل فصل المراجع واقتناء Copernicus وتحليل الأخطاء المتاح. المتبقي هو قبول فروق البروتوكول، ومراجع أحجام حرائق مستقلة، وارتفاع/وضعية الكاميرا وعدم اليقين؛ هذه لا تُغلق بتحرير وثيقة.',
 'Les références S01–S18 sont détaillées':'Les références S01–S24 sont détaillées',
 'aucune nouvelle acquisition web ni nouvelle évaluation scientifique n’est annoncée.':'une revue bibliographique et un DEM ont été ajoutés le 16 décembre, sans nouvelle évaluation scientifique du modèle.',
}

def replace_doc(doc):
    paras=list(doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:paras.extend(c.paragraphs)
    for s in doc.sections:paras.extend(s.footer.paragraphs)
    for p in paras:
        for run in p.runs:
            text=run.text
            for old,new in REPLACEMENTS.items():text=text.replace(old,new)
            # Assigning text even when unchanged destroys native page-break runs.
            if text!=run.text:run.text=text

def rich(p,text):
    last=0
    for match in re.finditer(r'\[([^\]]+)\]\((https?://[^)]+)\)',text):
        p.add_run(text[last:match.start()].replace('**','').replace('`',''))
        h=OxmlElement('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(match.group(2),RT.HYPERLINK,is_external=True))
        rr=OxmlElement('w:r');v=OxmlElement('w:t');v.text=match.group(1);rr.append(v);h.append(rr);p._p.append(h);last=match.end()
    p.add_run(text[last:].replace('**','').replace('`',''))

def append_markdown(doc,path):
    doc.add_page_break()
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        if line.startswith('# '):q=doc.add_heading(line[2:],1)
        elif line.startswith('## '):q=doc.add_heading(line[3:],2)
        elif line.startswith('|'):continue  # protocol/error tables are already in the review notes and main report
        else:
            q=doc.add_paragraph();rich(q,line.removeprefix('- '))
        if any('\u0600'<=c<='\u06ff' for c in line) and not re.search(r'[A-Za-z]{8}',line):b.rtl(q)

def main():
    assert json.loads((OUT/'verification.json').read_text())['python_tests']['passed']==75
    update_criteria();build=OUT/'build';build.mkdir(exist_ok=True);b.DEST=build
    old=b.report();reg,csv=b.register()
    d=Document(old);replace_doc(d)
    b.heading(d,'Complément du 16 décembre / ما أُنجز في انتظار الفريق',True)
    b.duo(d,'Copernicus acquis et contrôlé ; quatre sondages de rayons avec chaque DEM donnent des séparations de 5,26 à 37,39 m sous hypothèses distinctes de hauteur. Il ne s’agit pas d’erreurs terrain. 24 scènes/21 événements ont été réagrégés sans réentraîner. 75 tests Python passent. [S21–S24]',
       'اقتناء Copernicus وتحليل الأخطاء واختبارات sampler جاهزة. اختلاف نقاط التقاطع لا يمثّل خطأ ميدانيًا لأن الارتفاعات والمراجع مختلفة. لا تتغير أوزان WFTS أو معايرته أو التطبيق الحالي.')
    b.table(d,['Élément','État après complément'],[
        ['C20, Copernicus','Établi pour acquisition locale ; service Skadi inchangé'],
        ['C21, état de l’art','Établi pour contribution ciblée Role C, 10 références primaires'],
        ['C03, protocole','Dossier de différences prêt ; accord encadrant non reçu'],
        ['C07, taille physique','Proxy/événements revus ; références de superficies absentes'],
        ['C12/C14/C16','Références M5 et intégration réelle A/B toujours ouvertes']],[2.2,4.3])
    b.sources(d,['S19','S20','S21','S22','S23','S24'])
    append_markdown(d,ROOT/'docs/ROLE_C_ETAT_ART_AR_FR.md')
    b.heading(d,'Décisions techniques prêtes à examiner / قرارات تقنية للمراجعة',True)
    b.duo(d,'Le dossier S20 compare notre code au protocole publié. Proposition : conserver une comparaison interne sur fold 0 avec écarts explicites. Une reproduction stricte serait une nouvelle campagne séparée. Aucune signature d’acceptation n’est créée.',
       'فروق البروتوكول موثقة والمقترح جاهز للنقاش. لا نفترض موافقة المشرف ولا نعيد الاختيار على test معروف.')
    b.duo(d,'Le dossier S21 sépare acquisition Copernicus/EGM2008, terrain actuel Skadi/EGM96 et pose caméra. La provenance du terrain Tunisie est rectifiée vers Skadi blended ; seuls les libellés futurs changent, les anciens cubes et poids restent figés.',
       'صحّحنا وصف مصدر التضاريس؛ اسم SRTM في ملف قديم لا يثبت مصدرًا خالصًا. لا نعيد كتابة بيانات التدريب أو بصمات الأوزان.')
    b.duo(d,'Revue S23 : F1 pooled 0,559815 ; F1 macro sur 13 événements définis 0,317922 ; 8 F1 indéfinis conservés. Les 24 scènes échantillonnées couvrent 21 événements incomplets. Aucun hectare ni AP supplémentaire n’est inventé.',
       'هذه مقاييس وصفية لإعادة تجميع نفس العيّنة، وليست تقييمًا جديدًا أو قياسًا للمساحة. ما زال يلزم ربط مستقل بأحجام الحرائق لتلبية ذلك الجزء من المطلب.')
    b.table(d,['Activité cible','Scènes','Positifs','F1 pooled'],[['0','10','0','0,0000'],['1–10','3','12','0,2500'],['11–100','2','108','0,2727'],['>100','9','4568','0,5719']],[2.1,1.1,1.5,1.8])
    b.p(d,'Détails, CSV, provenance et limites sont dans les pièces S20–S24 de la nouvelle archive. Les cas d’intégration prêts à compléter restent dans ROLE_C_ACCEPTANCE_DEMO.md ; aucun retour de collègue n’a été inventé.')
    target=ROOT/'docs/EmberWatch_Role_C_Final_20261216_AR_FR.docx';d.save(target)
    d=Document(reg);replace_doc(d);rpath=ROOT/'docs/EmberWatch_Role_C_Criteres_Acceptation_20261216_AR_FR.docx';d.save(rpath)
    cpath=ROOT/'docs/EmberWatch_Role_C_Criteres_Acceptation_20261216_AR_FR.csv';cpath.write_bytes(csv.read_bytes())
    sources=[]
    for sid,(title,rel) in b.SOURCES.items():
        path=Path(rel) if Path(rel).is_absolute() else ROOT/rel;assert path.exists(),path
        sources.append(dict(id=sid,title=title,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (OUT/'source_manifest.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'acceptance_register.json').write_text(json.dumps([dict(zip(['id','source','criterion','state','evidence','closure'],r)) for r in b.CRITERIA],ensure_ascii=False,indent=2),encoding='utf-8')
    print(target);print(rpath);print(cpath)

if __name__=='__main__':main()
