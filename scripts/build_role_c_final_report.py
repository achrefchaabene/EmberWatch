"""Evidence-linked bilingual Role C report and acceptance register, 15 Dec 2026."""
import csv, hashlib, json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs'
BASE='EmberWatch_Role_C_Final_20261215_AR_FR'

SOURCES={
 'S01':('Cahier des Charges v1.0, octobre 2026','C:/Users/moham/Downloads/EmberWatch_Cahier_des_Charges.docx'),
 'S02':('Team Roles, adaptation à trois membres','C:/Users/moham/Downloads/EmberWatch_Team_Roles (1).pdf'),
 'S03':('Sprint Tracker, Tasks et Milestones & Metrics','C:/Users/moham/Downloads/EmberWatch_Sprint_Tracker.xlsx'),
 'S04':('Résultats WFTS et protocole','docs/WFTS_FINAL_RESULTS.md'),
 'S05':('Model card WFTS','docs/M6_WFTS_MODEL_CARD.md'),
 'S06':('Audit de réception du benchmark','artifacts/wfts_final/audit.json'),
 'S07':('Explications WFTS et erreurs','docs/WFTS_EXPLANATIONS.md'),
 'S08':('Protocole Tunisie et limites FIRMS','docs/TUNISIA_PROTOCOL_REPORT.md'),
 'S09':('Cas Tunisie et sources satellite','docs/TUNISIA_CASE_2023.md'),
 'S10':('Contrat forecast proposé','docs/contracts/ROLE_B_FORECAST_HANDOFF.md'),
 'S11':('M5, revue indépendante et limites','docs/M5_FINAL_REVIEW_STATE.md'),
 'S12':('Vérification logicielle M5','artifacts/m5_reference_review/verification.json'),
 'S13':('Tests API locaux, 12 contrôles','artifacts/demo_20261215/api_checks.json'),
 'S14':('Vérification de la démo commentée','artifacts/demo_20261215/video_verification.json'),
 'S15':('Guide de fonctionnement arabe/français','docs/ROLE_C_RUNBOOK_AR_FR.md'),
 'S16':('Audit des exigences et tâches','docs/ROLE_C_REQUIREMENTS_AUDIT.md'),
 'S17':('Références officielles USGS/GNIS','docs/M5_USGS_REFERENCE_COMPARISON.md'),
 'S18':('Données baselines NDWS','artifacts/ndws_baselines/results.json'),
}

# ID, source requirement, bilingual requirement, state, bilingual evidence, bilingual closure
CRITERIA=[
 ('C01','§7 M1, §10; T10/T18','Datacubes, normalisation et splits versionnés\nمكعّبات البيانات والتطبيع والتقسيم','ÉTABLI / مثبت',
  'WFTS : loader, statistiques train, dates/événements et config conservés. S05/S06.\nحفظ loader وإحصائيات التدريب والتواريخ والإعدادات.',
  'Conserver ces artefacts et leurs empreintes dans la version livrée.\nتثبيت نفس الملفات والبصمات في النسخة المسلّمة.'),
 ('C02','§7 M6, §11; T19/T25/T32','AP/F1 et comparaison persistence/LR/U-Net\nالمقارنة مع النماذج المرجعية','ÉTABLI / مثبت',
  '4 modèles test 2021 ; ConvLSTM AP 0,581827, F1 0,578250 > persistence/LR. Fold 0, seed 42. S04–S06.\nالنتائج تخص تقسيمًا وبذرة واحدة.',
  'Acceptable dans ce périmètre mesuré ; pas de moyenne multi-fold.\nلا تُعمّم النتيجة على تقسيمات أو مناطق أخرى.'),
 ('C03','§7 M6 : protocole des publications','Comparabilité au protocole publié\nقابلية المقارنة مع الدراسة الأصلية','PARTIEL / جزئي',
  'Années/fold officiels, cibles communes. Architecture, crops, LR, validation et histogrammes adaptés. S05.\nالبروتوكول مستند للأصل مع اختلافات معلنة.',
  'Faire examiner les écarts par l’encadrant ; reproduction stricte si exigée.\nمراجعة الاختلافات؛ إعادة مطابقة البروتوكول إن طُلبت.'),
 ('C04','§11.1; T32/T38','Ablations 1/2/3/5 jours et 4 pertes\nدراسة الأيام ودوال الخسارة','ÉTABLI / مثبت',
  '10 expériences validation terminées ; choix 5 jours BCE. Échecs Dice/Tversky conservés. S04/S06.\nالاختيار على validation مع حفظ النتائج السلبية.',
  'Ne pas retoucher les choix à partir du test 2021.\nعدم إعادة الاختيار بناءً على نتائج الاختبار.'),
 ('C05','§7 M6, §11; T39','Calibration, reliability et ECE\nالمعايرة ومخطط الموثوقية','ÉTABLI / مثبت',
  'Platt sur événements calibration ; Brier/ECE bruts et calibrés, seuil sélection conservé. S04/S05.\nالمعايرة مستقلة عن test.',
  'Présenter aussi support et rareté ; ECE faible ne prouve pas la fiabilité de chaque cas.\nعرض أعداد العينات وحدود الحدث النادر.'),
 ('C06','§7 M6, §11.1; T51','Permutation et saliency du modèle final\nتفسير سلوك الموديل النهائي','ÉTABLI / مثبت',
  '24/1682 scènes selection 2020 ; 3 répétitions, 3 crops ; checkpoint identique. S07.\nتحليل وصفي على عيّنة، دون سببية.',
  'Conserver le périmètre échantillonné et les limites dans le rapport.\nعدم تقديم العيّنة كتقييم شامل أو نتيجة test.'),
 ('C07','§11.1; T64','Erreurs par vent et taille de feu\nالأخطاء حسب الرياح وحجم الحريق','PARTIEL / جزئي',
  'Strates vent et activité en pixels disponibles. Activité ≠ superficie indépendante d’un incendie. S07/S08.\nالتحليل حسب الحجم الحقيقي غير مكتمل.',
  'Ajouter tailles d’événements indépendantes ou faire accepter explicitement le proxy.\nإضافة أحجام حرائق موثقة أو قبول حدود المؤشر البديل.'),
 ('C08','§7 M6; D2/D4','Bundle portable et model card\nحزمة inference وبطاقة الموديل','ÉTABLI / مثبت',
  'Poids, prétraitement, seuil et carte fournis ; inférence CPU synthétique exécutée. S05/S15.\nلا يُختلق CRS لملف NPZ غير جغرافي.',
  'Exiger CRS/transform amont avant placement d’une scène WFTS sur carte.\nيلزم المرجع الجغرافي الأصلي قبل العرض المكاني.'),
 ('C09','§8, §10; T50','COG, CRS, affine, date et NoData\nالراستر ومرجعه وتاريخه وقناع البيانات','ÉTABLI / مثبت',
  'Replay Tunisie : 18×32, EPSG:4326, 0,25°, NoData −9999 ; manifest et hashes. S10/S13.\nالتاريخ المستهدف 16-08-2025.',
  'Vérifier le même alignement/masque dans le dashboard final.\nإعادة التحقق من التطابق في المنصّة المدمجة.'),
 ('C10','§8; T50','Contrat forecast accepté et versionné\nقبول وتثبيت عقد تبادل التوقّع','À INTÉGRER / للدمج',
  'Version 0.1.0-proposal ; extension country_grid et fire_event_id=null proposées. S10.\nالاقتراح لا يساوي عقد v1 متفقًا عليه.',
  'Ghofrane : revue IDs/URLs/CRS ; validation de changement selon §8/17.\nتوثيق موافقة الفريق والمشرف عند تغيير العقد.'),
 ('C11','§7 M5; T33','Pixel vers azimut et tests synthétiques\nحساب الاتجاه واختبارات هندسية افتراضية','ÉTABLI / مثبت',
  'Modèle pinhole simulé et adaptateur fisheye HPWREN ; tests géométriques. S11/S12.\nاختبار البرمجية لا يثبت دقة كاميرا واقعية.',
  'Garder distinctes simulation idéale et calibration réelle.\nالفصل بين الكاميرا الافتراضية والواقعية.'),
 ('C12','§7 M5 : erreur ≤2°','Précision angulaire sur cas calibrés\nدقة الاتجاه على حالات معايرة','NON VALIDÉ / غير مثبت',
  '0 repère indépendant accepté ; 1 candidat San Jacinto provisoire. S11/S12/S17.\nالفرق التشخيصي لا يثبت شرط درجتين.',
  'Mouhib/relecteur : identité, pixel, incertitudes et validité de pose ; évaluer ensuite.\nقياس الخطأ بعد مراجعة مستقلة حقيقية.'),
 ('C13','§7 M5; T44','Intersection DEM et étiquetage approximatif\nتقاطع الشعاع والتضاريس ووسم التقريب','PARTIEL / جزئي',
  'Calcul conditionnel disponible ; DEM Skadi/EGM96 et hauteur AGL supposée. S11/S13.\nالارتفاع وصلاحية المعايرة غير مثبتين مستقلًا.',
  'Documenter/remplacer les hypothèses hauteur/datum/pose ; accepter la substitution DEM.\nمراجعة الفرضيات ومصدر التضاريس.'),
 ('C14','§7 M5 : médiane/p90','Erreur de localisation sur positions connues\nخطأ الموقع على مرجع أرضي معلوم','NON VALIDÉ / غير مثبت',
  '0 cible terrain indépendante ; médiane/p90 réels non calculables. S11/S12.\nلا نعوّض الحقيقة الأرضية بموقع أنتجه الموديل.',
  'Fournir coordonnées WGS84 revues, contact sol et incertitude ; compter les échecs.\nحساب median/p90 مع توثيق حالات الفشل.'),
 ('C15','§4 P3, §7 M5; T45','Zone d’incertitude et information opérateur\nمنطقة عدم اليقين ومعلومة المستعمل','PARTIEL / جزئي',
  'Enveloppe 27 perturbations ; confidence_level=null ; field_validated=false. Vue locale disponible. S11/S13.\nهذه حساسية وليست منطقة ثقة.',
  'Préserver le libellé puis faire examiner l’incertitude et l’affichage Role B.\nمراجعة عدم اليقين والعرض في dashboard.'),
 ('C16','§6/8, §7 M7','Détection réelle → M5 → dashboard\nالربط الحقيقي من الكشف إلى الخريطة','À INTÉGRER / للدمج',
  'POST et fixture synthétique testés ; aucune chaîne réelle d’équipe démontrée. S13/S15.\nbox D-Fire seule ne donne pas la pose HPWREN.',
  'Mouhib fournit une capture compatible ; Ghofrane intègre et archive requête/réponse.\nحفظ التحويلات والتوقيت والنتيجة المدمجة.'),
 ('C17','§11.1; T55/T63','Cas tunisien qualitatif FIRMS/Sentinel-2\nدراسة تونس النوعية ببيانات الأقمار','ÉTABLI / مثبت',
  'Replay 27-07-2023 ; UNOSAT et paire 12/27 juillet ; SCL/radiométrie/hashes conservés. S09.\nالحالة ضمن فترة الاختيار وليست test مستقلًا.',
  'Revue d’événement souhaitable ; ne pas annoncer une précision quantitative nouvelle.\nعدم مساواة المساحة المحروقة بالنار النشطة اليومية.'),
 ('C18','§9/11; T67; D6','Domain gap et limites explicites\nالفروق الجغرافية والمنهجية والحدود','ÉTABLI / مثبت',
  'WFTS US distinct du modèle Tunisie ; limites labels, résolution et périodes décrites. S05/S08/S09.\nلا نخلط نتائج قواعد مختلفة.',
  'Maintenir ces réserves dans la soutenance et le rapport collectif.\nالإبقاء على الحدود في العرض والتقرير.'),
 ('C19','§10; D1/D4','Tests et reproductibilité Role C\nالاختبارات وإمكانية إعادة التشغيل','ÉTABLI / مثبت',
  '71 tests Python réussis dans le PV ; 12 contrôles API, inférence fixture CPU. S12/S13/S15.\nليست شهادة جاهزية تشغيلية.',
  'Role B : recette CI/Docker et déploiement commun à vérifier séparément.\nاختبارات المنصّة النهائية مسؤولية مشتركة.'),
 ('C20','T11; §9','DEM Copernicus demandé au tracker\nمصدر التضاريس المذكور في المهام','PARTIEL / جزئي',
  'Terrain local Skadi utilisé ; livrable Copernicus non établi. S11/S16.\nاختلاف المصدر موثق ولا يُعتبر مطابقة تلقائية.',
  'Acquérir Copernicus si requis, ou consigner une substitution acceptée.\nتوفير المصدر المطلوب أو قبول البديل رسميًا.'),
 ('C21','T09; D6','État de l’art structuré et cité\nمراجعة علمية منظّمة بالمراجع','PARTIEL / جزئي',
  'Sources/protocole cités ; revue comparative exhaustive non établie par les pièces. S16.\nالتوثيق التقني لا يعوّض فصل état de l’art.',
  'Compléter le chapitre bibliographique avec les autres rôles avant D6.\nمقارنة الدراسات والأهداف والبروتوكولات في التقرير الجماعي.'),
 ('C22','D6, §14','Contribution finale Role C au rapport\nالمساهمة النهائية في تقرير الفريق','À INTÉGRER / للدمج',
  'Présent bilan bilingue et registre fournis ; D6 collectif 30–45 pages non constitué ici. S01/S02.\nهذا تقرير الجزء C فقط.',
  'Fusionner avec A/B, bibliographie et recette ; validation d’équipe/encadrant.\nدمج فصول الجميع ومراجعتها دون ادعاء قبول نهائي.'),
 ('C23','D7; §7 M7','Vidéo Role C et démonstration collective\nفيديو الجزء C والديمو الجماعية','PARTIEL / جزئي',
  'Vidéo 257,78 s, 8 chapitres, voix synthétique et captures montées vérifiées. S14.\nليست سلسلة FIgLib→confirmation→forecast كاملة.',
  'D7 : rejouer le parcours complet après intégration puis préparer la soutenance.\nتصوير/عرض الديمو المشتركة بعد الدمج.'),
 ('C24','Stage 2; T12/T56, adaptation S02/S03','Mesogeos danger et triangulation\nتوقّع الخطر والتثليث متعدد الكاميرات','OPTION / اختياري حسب النطاق',
  'Non réalisés ; Enhancement/stretch dans l’adaptation à 3. Edge + cas tunisien prioritaires. S02/S03/S16.\nلا تُحسب نتائج Mesogeos غير موجودة.',
  'Confirmer l’adaptation Stage 2 avec l’encadrant ; ne pas effacer l’exigence initiale sans accord.\nتوثيق تغيير النطاق وعدم افتراض الموافقة.'),
]

def rtl(p):
    p.alignment=2
    b=OxmlElement('w:bidi'); p._p.get_or_add_pPr().append(b)
    for r in p.runs:
        v=OxmlElement('w:rtl');r._r.get_or_add_rPr().append(v)

def create(landscape=False):
    d=Document();s=d.sections[0]
    s.page_width=Inches(11 if landscape else 8.5);s.page_height=Inches(8.5 if landscape else 11)
    s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1)
    for name,size in [('Normal',12),('Title',18),('Heading 1',15),('Heading 2',13)]:
        st=d.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
        rf=st.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in list(rf.attrib):
            if 'theme' in attr.lower():del rf.attrib[attr]
        for a in ('ascii','hAnsi','eastAsia','cs'):rf.set(qn('w:'+a),'Times New Roman')
        st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.1
    for b in d.styles.element.xpath('.//w:pBdr'):b.getparent().remove(b)
    f=s.footer.paragraphs[0];f.alignment=1
    r=f.add_run('EmberWatch, Role C, 15 décembre 2026 — ');r.font.size=Pt(10)
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
    d.core_properties.author='Achref';d.core_properties.subject='Bilan Role C et traçabilité des critères au 15 décembre 2026'
    return d

def p(d,text,ar=False):
    x=d.add_paragraph(text)
    if ar:rtl(x)
    return x

def duo(d,fr,ar):p(d,fr);p(d,ar,True)
def heading(d,text,new=False):
    if new:d.add_page_break()
    d.add_heading(text,1)

def table(d,headers,rows,widths=None,size=11):
    t=d.add_table(rows=1,cols=len(headers));t.autofit=False
    for c,text in zip(t.rows[0].cells,headers):c.text=text
    th=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(th)
    for values in rows:
        for c,text in zip(t.add_row().cells,values):
            c.text=''
            for k,line in enumerate(str(text).split('\n')):
                q=c.paragraphs[0] if k==0 else c.add_paragraph()
                q.add_run(line)
                if any('\u0600'<=ch<='\u06ff' for ch in line):rtl(q)
    for ri,row in enumerate(t.rows):
        pr=row._tr.get_or_add_trPr();v=OxmlElement('w:cantSplit');pr.append(v)
        for ci,c in enumerate(row.cells):
            if widths:c.width=Inches(widths[ci])
            tcpr=c._tc.get_or_add_tcPr()
            borders=OxmlElement('w:tcBorders')
            for edge in ('top','left','bottom','right'):
                x=OxmlElement('w:'+edge);x.set(qn('w:val'),'single');x.set(qn('w:sz'),'4');x.set(qn('w:color'),'D9D9D9');borders.append(x)
            tcpr.append(borders)
            if ri==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E7E6E6');tcpr.append(shade)
            for q in c.paragraphs:
                q.paragraph_format.space_after=Pt(4);q.paragraph_format.line_spacing=1
                for r in q.runs:r.font.size=Pt(size);r.bold=ri==0
    if widths:
        for col,w in zip(t.columns,widths):col.width=Inches(w)
    return t

def sources(d,ids):
    for sid in ids:
        label,path=SOURCES[sid]
        p(d,f'[{sid}] {label}')
        q=p(d,path.replace('/', '/\u200b').replace('_','_\u200b'))
        for r in q.runs:r.font.size=Pt(10)

def report():
    d=create();d.add_heading('EmberWatch — Rapport final Role C',0)
    p(d,'التقرير النهائي للجزء C — الجغرافيا والتوقّع الزمني',True)
    p(d,'Achref — version de consolidation du 15 décembre 2026')
    duo(d,'Le benchmark configuré, la calibration et les explications échantillonnées sont terminés. Les livrables logiciels et la démo locale sont disponibles. La précision terrain M5 et la chaîne réelle A → C → B restent à valider.',
        'اكتملت تجارب WFTS المحدّدة والمعايرة والتحليل التفسيري على العيّنة. البرمجيات ودليل التشغيل والديمو المحلية جاهزة. دقّة M5 الميدانية والربط الحقيقي بين أجزاء الفريق ما زالا يحتاجان التثبّت.')
    table(d,['Livrable / العنصر','Résultat établi / النتيجة'],[
      ['WFTS','10 expériences validation, 4 modèles test ; fold 0 / seed 42'],
      ['Modèle choisi / الموديل المختار','ConvLSTM 5 jours BCE ; AP 0,581827 ; F1 0,578250'],
      ['Explications / التفسير','24 scènes selection 2020 ; 3 permutations par groupe'],
      ['Tunisie / تونس','Replay, UNOSAT et fenêtres Sentinel-2 appariées'],
      ['M5','Géométrie et fixture disponibles ; ≤2° non établi'],
      ['Vérification / التثبّت','71 tests Python ; 12 contrôles API ; vidéo 4 min 18 s']],[2,4.5])
    duo(d,'« Final » désigne ici la consolidation des travaux Role C disponibles à cette date. Ce document ne vaut ni acceptation globale du projet, ni certification terrain, ni D6 collectif complet de 30–45 pages.',
        'كلمة نهائي تعني تجميع عمل الجزء C المتاح إلى هذا التاريخ، ولا تعني قبول المشروع بالكامل أو إثبات الدقّة الواقعية. هذا مساهمة في التقرير الجماعي وليس بديلًا عنه.')
    p(d,'Le registre séparé C01–C24 contient les exigences, preuves, réserves et conditions de clôture. Sources directrices : S01–S03 ; résultats : S04–S14.')

    heading(d,'1. Périmètre, responsabilités et critères / النطاق والمسؤوليات',True)
    duo(d,'Selon l’adaptation à trois membres, Achref possède M1 datacubes, M5 géolocalisation et M6 prévision, avec calibration, explicabilité et cas tunisien. Mouhib possède M2/M3 et l’edge ; Ghofrane possède M1 caméra, M4, M7, contrats et plateforme. La littérature, D6 et D7 sont partagés. [S02]',
        'دور أشرف هو إعداد مكعّبات البيانات، حساب الاتجاه والموقع M5 والتوقّع M6، مع المعايرة والتفسير ودراسة تونس. موهيب مسؤول عن الكشف بالصور والتسلسل؛ غفران عن بيانات الكاميرا والموثوقية والمنصّة. التقرير والمراجع والعرض مسؤولية مشتركة.')
    duo(d,'Le cahier demande AP/F1 et un modèle dépassant persistence/LR pour M6, une reliability diagram et ECE. Le F1 ≥0,80 concerne M3, pas M6. M5 demande erreur d’azimut ≤2° sur cas calibrés et erreurs de position médiane/p90 sur événements connus. [S01, §7/11]',
        'المطلوب في M6 هو عرض AP وF1 والتفوّق على persistence وlogistic مع قياس المعايرة. شرط F1 يساوي 0.80 يخص كشف الدخان M3. في M5 يلزم قياس خطأ الاتجاه والموقع على مراجع صالحة؛ نجاح الاختبارات وحده لا يكفي.')
    duo(d,'Le déploiement matériel d’un réseau réel est hors périmètre (§3.3). Une caméra publique documentée est utilisable, mais son identité, sa pose et sa calibration doivent convenir à l’image. Le tracker adapte Stage 2 vers edge et cas tunisien ; Mesogeos reste Enhancement. L’accord de changement de périmètre n’est pas démontré par une ligne de planning seule.',
        'امتلاك كاميرا حقيقية وتركيب شبكة ليس شرطًا للمشروع. يمكن استعمال صور عامة موثّقة بشرط صلاحية بيانات الكاميرا. تقليص نطاق Stage 2 يحتاج اتفاقًا موثّقًا؛ وجوده في جدول التخطيط لا يثبت وحده موافقة المشرف.')
    duo(d,'Les statuts du registre sont une lecture des preuves, pas une modification du Sprint Tracker ni une signature d’acceptation. Les courriels des collègues décrivent leur avancement ; ils ne sont pas convertis ici en tests indépendants.',
        'حالات الجدول تعبّر عن الأدلة المتاحة، ولا تغيّر حالات ملف المهام ولا تمثّل إمضاء قبول. ما أعلنه الزملاء في الرسائل لا نعرضه كتقييم أعدنا تنفيذه.')

    heading(d,'2. Données et séparation des usages / البيانات واستعمالاتها',True)
    table(d,['Source','Usage et limite / الاستعمال والحدود'],[
      ['WildfireSpreadTS','Zenodo 8006177, Gerard et al., 2018–2021, CC-BY-4.0. Benchmark temporel principal ; ZIP 48 359 369 821 octets.\nتجارب التوقّع متعددة الأيام على حرائق أمريكية.'],
      ['NDWS','Baselines locales sauvegardées : 14 979 train, 1 877 eval, 1 689 test. Ne pas mélanger les anciens scores U-Net de sous-ensemble au WFTS.\nمسار سابق مستقل، لا يُخلط بالبروتوكول النهائي.'],
      ['Tunisie','FIRMS, ERA5, SRTM, WorldCover 2021 ; 2019–2025 ; grille 0,25°. Modèle local distinct de WFTS.\nشبكة وطنية خشنة وليست حدود حريق دقيقة.'],
      ['Sentinel-2 / UNOSAT','Cas qualitatif juillet 2023 ; fenêtres COG natives et carte indépendante contextualisée.\nتغيّر الغطاء الأرضي لا يساوي label نار نشطة يومية.'],
      ['HPWREN / Skadi / GNIS','Image caméra et modèle optique, DEM local et sommets officiels pour préparer M5.\nالإحداثيات الرسمية وحدها لا تثبت تطابق القمة في الصورة.']],[1.65,4.85])
    duo(d,'Le ZIP WFTS original est identifié par MD5 dc1a04e63ccc70037b277d585b8fe761 et le code amont revu par commit f62dc49f2c2a6d249c071533ae5340c0d01bfb95. Les sorties finales reçues et leurs empreintes sont préservées. Le calcul cloud a été reçu et audité ; aucun nouveau traitement local des 48 Go n’est revendiqué. [S05/S06]',
        'حُفظت هوية أرشيف WFTS وبصماته ونسخة المصدر. النتائج النهائية أتت من التشغيل السحابي وتم تدقيقها محليًا. تشغيل الديمو لا يحتاج تنزيل الأرشيف الكبير من جديد.')
    p(d,'Sources : S05, S08, S09, S11, S17, S18. Les URLs et métadonnées d’acquisition sont conservées dans les notes et fichiers evidence associés.')

    heading(d,'3. Méthode WFTS et baselines / المنهج والنماذج المرجعية',True)
    duo(d,'Persistence pose « demain = aujourd’hui » ; elle mesure ce que vaut la simple continuité du feu. La régression logistique apprend une relation par pixel. U-Net ajoute le contexte spatial du dernier jour. ConvLSTM ajoute une mémoire temporelle au bottleneck d’un petit U-Net. Comparer ces modèles sur les mêmes cibles montre si la complexité temporelle apporte un gain mesuré. [S05]',
        'persistence تفترض أن نار الغد هي نار اليوم؛ وهي المرجع الأبسط. logistic تتعلّم علاقة بين متغيّرات كل بكسل والنتيجة. U-Net تستعمل الجوار المكاني في آخر يوم، وConvLSTM تضيف ذاكرة للأيام السابقة. المقارنة على نفس البيانات هي التي تبيّن قيمة التعقيد الإضافي.')
    duo(d,'Fold 0 : train 2018–2019, validation 2020, test 2021. Les événements validation sont séparés entre calibration et sélection par hash stable. Les modèles partagent les cibles admissibles à cinq jours consécutifs ; le seuil vient de la sélection, jamais du test.',
        'التدريب على 2018 و2019، التحقّق على 2020 والاختبار على 2021. أحداث التحقّق موزعة بين المعايرة والاختيار. كل المقارنات تستعمل نفس الأهداف، ولا نضبط العتبة على الاختبار.')
    duo(d,'Entrée brute 5×23×H×W, du jour ancien au récent ; encodage en 43 canaux/jour (catégories, angles et feu). Moyennes/écarts train figés ; valeurs manquantes traitées selon le wrapper. Adam 0,001, batch 4, crops 128, largeur 16, maximum 30 epochs, patience 5. Une expérience peut s’arrêter avant 30 ; le checkpoint choisi est epoch 15, arrêt epoch 20.',
        'المدخل خمسة أيام و23 قناة خام، تتحوّل إلى 43 قناة بعد الترميز. إحصائيات التطبيع مأخوذة من التدريب. العدد 30 هو حد أقصى للدورات وليس إلزامًا؛ أحسن أوزان الموديل المختار من الدورة 15 والتوقّف حصل في 20.')
    duo(d,'Le protocole utilise les années/folds publiés mais adapte architecture, crops, échantillonnage LR, validation et inférence tuilée. C’est un benchmark projet documenté, pas une reproduction numérique exacte de l’article. L’exigence de comparabilité stricte reste à examiner. [S01/S05]',
        'استعملنا تقسيم السنوات المنشور مع تغييرات واضحة في البنية والتدريب والتقييم. لذلك لا نقول إننا أعدنا نفس نتائج الورقة حرفيًا، ويلزم قبول هذه الفروق ضمن التقييم الرسمي.')

    heading(d,'4. Résultats test et études contrôlées / النتائج والدراسات',True)
    table(d,['Modèle','AP test','F1 test','Précision','Rappel'],[
      ['Persistence','0,287397','0,534697','0,534467','0,534927'],
      ['Pixel LR','0,361290','0,536181','0,542108','0,530382'],
      ['U-Net 1 jour','0,574486','0,573840','0,520237','0,639757'],
      ['ConvLSTM 5 j BCE','0,581827','0,578250','0,529902','0,636307']],[2,1.1,1.1,1.15,1.15])
    duo(d,'Test commun : 226 485 248 pixels connus, 728 700 positifs. Le ConvLSTM dépasse persistence/LR. Le gain sur U-Net est modeste : +0,007341 AP et +0,004410 F1, sans intervalle de confiance ni test de significativité. AP mesure la qualité de classement sur les seuils ; F1 = 2PR/(P+R) mesure un point de décision choisi en validation. [S04/S05]',
        'الموديل الزمني تفوّق على المرجعين البسيطين، لكن تحسّنه على U-Net صغير ولا توجد دلالة إحصائية مثبتة. AP تقيس ترتيب الاحتمالات عبر العتبات، وF1 تجمع precision وrecall عند العتبة المختارة على التحقّق.')
    table(d,['Jours BCE','AP validation','Perte à 5 jours','AP validation'],[
      ['1','0,421311','BCE','0,446720'],['2','0,434340','Focal','0,416859'],
      ['3','0,433016','Dice','0,226531'],['5','0,446720','Tversky','0,002483']],[1.25,1.75,1.75,1.75])
    duo(d,'Les dix expériences comprennent trois baselines et sept configurations temporelles distinctes ; la référence 5 jours BCE appartient aux deux études sans être comptée deux fois. BCE gagne ici ; Dice se dégrade et Tversky reste au niveau de prévalence. Ces résultats négatifs sont conservés, sans retuning motivé par le test.',
        'العشر تجارب تشمل ثلاثة مراجع وسبع إعدادات زمنية مختلفة. تجربة خمسة أيام BCE مشتركة بين دراسة الأيام والخسائر ولا نعدّها مرتين. النتائج الضعيفة لـDice وTversky محفوظة ولا نخفيها.')

    heading(d,'5. Calibration et explications / المعايرة والتفسير',True)
    duo(d,'Platt utilise coefficient 1,094343375 et intercept −0,022194969 ; seuil de probabilité calibrée 0,256942749. Brier mesure l’erreur quadratique des probabilités ; ECE compare confiance et fréquence observée par groupes. AP/Brier/ECE sont quantifiés avec 65 536 bins ; ECE regroupe en 15 classes. [S05]',
        'المعايرة تعدّل معنى الاحتمال، والعتبة تحدّد متى نطلق إشارة. Brier تقيس خطأ الاحتمالات وECE تقارن الاحتمال بالتكرار الملاحظ. الحدث النادر وكثرة الخلفية يمكن أن يجعلا ECE صغيرة دون ضمان كل حالة.')
    table(d,['ConvLSTM test','Brier','ECE'],[['Brut / خام','0,00192234','0,00104863'],['Calibré / معاير','0,00191488','0,00048969']],[3,1.75,1.75])
    duo(d,'Ne pas attribuer un gain de F1 à la seule calibration si le seuil change aussi. Les courbes reliability et les effectifs par bin accompagnent les chiffres. Le classement monotone reste pratiquement inchangé.',
        'إذا تغيّرت المعايرة والعتبة معًا، لا ننسب تحسّن F1 للمعايرة وحدها. نعرض منحنى الموثوقية وأعداد العينات مع الأرقام.')
    duo(d,'Explications figées : 24 scènes sur 1 682 de selection 2020, trois permutations par groupe, trois cartes gradient×entrée. L’empreinte des poids est identique au checkpoint final. AP/F1 de cette seule analyse : 0,552682/0,559815 ; ce ne sont pas les scores test 2021. [S07]',
        'حلّلنا الموديل بعد تثبيته دون إعادة تدريب، على 24 مشهدًا من بيانات الاختيار. أرقام هذه العيّنة تختلف طبيعيًا عن الاختبار ولا تعوّضه. الخرائط تصف حساسية محلية وليست تفسيرًا سببيًا للحريق.')
    table(d,['Groupe','Baisse moyenne AP'],[['Historique feu actif','0,369286'],['Végétation / land cover','0,019202'],['Spectral','0,013088'],['Terrain','−0,008812'],['Météo / sécheresse','−0,007815']],[4,2.5])
    p(d,'Vent >5 m/s : AP 0,351685, F1 0,369347, 997 pixels positifs. Différences descriptives, supports inégaux ; activité en pixels ≠ taille indépendante d’incendie. Valeurs négatives de permutation ≠ variables inutiles.')

    heading(d,'6. Tunisie et transfert géographique / تونس والفروق الجغرافية',True)
    duo(d,'Le modèle Tunisie est un autre ConvLSTM TensorFlow : trois jours, 20 variables, grille 32×18 à 0,25°, 241 cellules éligibles. FIRMS type 0 présumé végétation, ERA5, SRTM et fractions WorldCover servent au cube. Un brûlage agricole peut rester dans type 0 ; la provenance du champ Type doit être revue avant toute affirmation de précision « feu de forêt ». [S08]',
        'موديل تونس مختلف عن WFTS في الأوزان والقنوات والتقسيم. يتوقّع وجود كشف نار في خلية خشنة غدًا، وليس الحدود الفيزيائية لانتشار اللهب. بعض labels قد تشمل حرقًا زراعيًا؛ يلزم التثبّت من مصدر التصنيف.')
    duo(d,'Train 2019–2022, calibration/early stopping 2023 H1, seuil/sélection 2023 H2 ; comparaison développement 2024–2025 déjà consultée auparavant. ConvLSTM AP 0,1332/F1 0,2217 ; CNN 0,1178/0,2084 ; LR 0,0563/0,1556 ; persistence 0,0365/0,1744. Ce ne sont ni un nouveau test aveugle, ni des scores comparables aux AP WFTS.',
        'اختبار تونس استُعمل سابقًا أثناء التطوير، لذلك لا نعرضه كتعميم أعمى جديد. مشاركة 2023 H1 بين early stopping والمعايرة حدّ منهجي إضافي. اختلاف الهدف والدقّة والانتشار يمنع مقارنة أرقام تونس مباشرة بأرقام WFTS.')
    duo(d,'Cas 27 juillet 2023 : 3 jours jusqu’au 26, 19 cellules terrestres ; zéro label positif et zéro alerte ce jour-là dans le contexte. FIRMS du contexte : 23/72/2/0 détections du 24 au 27. Un jour sans positif ne permet pas de calculer une AP d’événement ni de conclure à une détection parfaite. [S09]',
        'يوم 27 جويلية لا توجد labels موجبة في منطقة المقارنة، لذلك غياب الإنذارات لا يثبت نجاحًا مثاليًا. الحريق السابق قد يترك أرضًا محروقة رغم غياب نار نشطة لحظة مرور القمر.')
    duo(d,'UNOSAT 3647 donne un contexte indépendant, préliminaire et sans validation terrain : environ 29 km² potentiellement brûlés dans toute sa zone d’analyse. Paire Sentinel-2 32SMF des 12/27 juillet : 12 fenêtres COG natives, grille commune 20 m, masque SCL, radiométrie et hashes conservés. Le dNBR reste descriptif, sans seuil de superficie ni attribution à un seul incendie.',
        'صور قبل وبعد وقاعدة UNOSAT توثّق تغيّرًا نوعيًا حول طبرقة. لا نعتبر كل التغيّر حريقًا واحدًا ولا نحسب دقّة توقع مقابل مساحة محروقة متراكمة. هذه الحالة ضمن فترة الاختيار وليست مرجع test مستقلًا جديدًا.')

    heading(d,'7. M5 : géométrie, preuves et précision / الهندسة والدقّة',True)
    duo(d,'Le pixel original devient un rayon grâce aux paramètres optiques/pose ; son azimut indique une direction. L’intersection du rayon avec le DEM produit une position conditionnelle de base de fumée. Simulation pinhole idéale et adaptateur fisheye HPWREN sont séparés. [S11]',
        'نحوّل بكسل قاعدة الدخان إلى شعاع ثم اتجاه، ونحسب تقاطعه مع التضاريس إن أمكن. معرفة الاتجاه وحدها لا تحدّد المسافة. الصور الواقعية تحتاج نفس الكاميرا وحجمها ومعايرتها وتوقيتها.')
    duo(d,'Caméra bh-n-mobo-c, image 3072×2048 du 5 octobre 2026 à 20:30:04 UTC. La hauteur AGL 35 est interprétée en mètres sans validation indépendante ; le DEM Skadi est en EGM96. La validité de pose/calibration pour cette capture reste à confirmer. Le tracker cite Copernicus : la substitution n’est pas une conformité automatique.',
        'بيانات الكاميرا وصورتها محفوظة، لكن ارتفاع التركيب وصلاحية الوضعية لم يثبتا مستقلًا. مصدر Skadi المستعمل يختلف عن Copernicus المطلوب في tracker؛ يلزم قبول البديل أو توفير المصدر المطلوب.')
    duo(d,'Le POST exige camera_id, taille originale, timestamp avec fuseau, box et smoke_base_pixel explicite dans la box. Il rejette caméra inconnue/base absente ; le mode sans DEM ne doit pas inventer un point. L’enveloppe issue de 27 perturbations yaw/pitch/hauteur est une sensibilité, pas une région de confiance : confidence_level=null, field_validated=false. [S13]',
        'نقطة قاعدة الدخان تُعطى صراحة ولا نستنتجها آليًا من أعلى الدخان. نرفض مدخلات غير صالحة، ولا نُلبس موقعًا مختلقًا لباس الحقيقة. المنطقة المرسومة تمثّل حساسية تحت فرضيات وليست ضمانًا إحصائيًا.')
    duo(d,'GNIS fournit trois sommets officiels (San Jacinto 248862, Morgan Hill 1661061, Gordon Point 271368). Un candidat San Jacinto au pixel (2202,974) reste provisoire ; son résidu diagnostique 0,220197° ne vaut pas validation indépendante. Les coordonnées NAD83 ne deviennent pas WGS84 par simple changement d’étiquette. Zéro référence angulaire/terrain est acceptée. [S11/S17]',
        'الإحداثيات الرسمية لا تكفي لتأكيد هوية القمة في الصورة. النقطة المقترحة من المساعد ليست مرجعًا مستقلًا، مهما كان الفرق العددي صغيرًا. شرط درجتين ودقّة الموقع median/p90 ما زالا غير مثبتين.')
    p(d,'Clôture : identité/pixel revus sans ajustement sur les mêmes repères, incertitudes et datums documentés, pose applicable, références tenues à l’écart du fitting. Les scripts refusent les brouillons avant écriture des métriques et comptent les échecs d’intersection. Leurs contrôles de déclaration ne certifient pas la vérité des références.')

    heading(d,'8. Intégration, tests et démonstration / الدمج والاختبارات',True)
    duo(d,'Le produit cartographique livré est un replay Tunisie, source 15 août 2025 et cible 16 août. COG float32 EPSG:4326, 0,25°, 18×32, NoData −9999 ; manifest, modèle, seuil et hashes accompagnent le raster. Masquer NoData et distinguer centres/coins des pixels. resolution_m=null évite une fausse précision métrique. [S10]',
        'راستر تونس تاريخي وليس خدمة إنذار مباشرة. يلزم إخفاء NoData وعرض التاريخ والموديل والدقّة الحقيقية. الراستر الوطني ليس توقّعًا دقيقًا لحادثة حريق مفردة.')
    duo(d,'Le contrat reste 0.1.0-proposal avec scope=country_grid et fire_event_id=null. Ghofrane doit examiner IDs, stockage/URLs, CRS, masques et version. Un forecast événement exige un véritable identifiant d’événement. Le bundle WFTS non géoréférencé ne remplace pas directement ce COG.',
        'العقد مقترح إلى أن يُراجع ويُثبّت. غفران تتثبّت من التوافق مع API/dashboard. لا نعطي ملف WFTS إحداثيات لم تكن موجودة في مدخله، ولا نخلط أوزانه بملفات موديل تونس.')
    table(d,['Vérification conservée','Portée réelle / ما يثبته'],[
      ['71 tests Python, 0 échec/skip','PV S12 : géométrie, contrôles de références et autres tests.\nسلامة برمجية ضمن الحالات المختبرة.'],
      ['12 contrôles API locaux','S13 : pages, fixture M5 et rejets explicites.\nلا يثبت ربط المنصّة النهائية بالكامل.'],
      ['Inférence CPU synthétique','Poids WFTS chargés et sorties NPZ produites.\nفحص مسار التشغيل لا نتيجة حريق حقيقي.'],
      ['Démo 257,78 s, 1280×720','8 chapitres, H.264/AAC, décodage sans erreur ; voix synthétique tunisienne.\nلقطات فعلية مركّبة بوقفات وليست capture متواصلة.']],[2.4,4.1])
    duo(d,'La démo montre filtre cartographique et calcul M5 avec fixture. Elle ne montre pas encore toute la séquence FIgLib → alerte → confirmation → localisation → forecast avec les sorties réelles de A/B. Elle contribue à D7 sans fermer sa recette collective. [S14/S15]',
        'الديمو تشرح عمل الجزء C وتعرض اختبارًا فعليًا للواجهة، لكن مثال M5 اصطناعي. الديمو الجماعية المطلوبة ما زالت مرتبطة بدمج الكشف الحقيقي والتأكيد وعرض النتائج في المنصّة النهائية.')

    heading(d,'9. Clôture proposée et travail restant / خطة الإغلاق والمتبقّي',True)
    table(d,['Responsable','Action et preuve de clôture / العمل ودليل إتمامه'],[
      ['Achref, Role C','Maintenir bundle/configs/hashes ; compléter état de l’art et distinction taille/proxy ; documenter substitution DEM et écarts protocole.\nتسليم النسخة الحالية مع هذه الحدود دون نسب قبول غير موجودة.'],
      ['Mouhib, Role A','Revoir les annotations de repères avant comparaison ; fournir sortie de détection compatible avec caméra/pose/image.\nيلزم مثال حقيقي بمرجع كاميرا صالح، لا box عشوائية.'],
      ['Ghofrane, Role B','Auditer contrats puis intégrer COG et M5 ; vérifier dates, NoData, coordonnées originales et messages de dégradation.\nتسجيل نتائج recette المشتركة والطلبات/الأجوبة.'],
      ['Équipe et encadrant','Accepter/réviser écarts de portée, protocole et sources ; fusionner D6 30–45 pages et recette D7.\nمراجعة مشتركة وتوثيق القرارات دون افتراض قبولها.']],[1.6,4.9])
    duo(d,'Après retours : figer un exemple réel compatible, archiver requête/réponse et version, tester A → M5 → dashboard avec rejet d’erreurs, puis tester forecast/masque/date. Les références M5 sont évaluées seulement après revue effective. Les changements de statut exigent une preuve nouvelle, pas une simple édition de CSV.',
        'بعد الردود نختبر سلسلة حقيقية ونحفظ الأدلة. لا نغيّر حالة annotation إلى مستقلة لمجرّد تشغيل السكربت. قياس الدقّة يبدأ بعد مراجعة حقيقية وهوية مرجع واضحة.')
    duo(d,'Aucun entraînement WFTS supplémentaire n’est nécessaire pour compléter le benchmark configuré. Une réplication multi-seed/fold serait une extension de robustesse. Les éléments partiels C03/C07/C13/C15/C20/C21 restent explicitement ouverts ; les retours A/B ne les ferment pas tous automatiquement.',
        'لا نحتاج تدريبًا جديدًا لإنهاء التجارب المحدّدة التي اكتملت. لكن ليس كل المتبقّي انتظار زملاء فقط: مراجعة الأدبيات، حدود البروتوكول ومصدر DEM وتحليل الحجم وعدم اليقين تحتاج معالجة أو قبولًا موثّقًا.')

    heading(d,'10. Sources et lecture des preuves / المراجع وقراءة الأدلة',True)
    p(d,'Références du cahier citées par section ; preuves locales datées et conservées. Les noms de fichiers ci-dessous sont relatifs à la racine EmberWatch, sauf S01–S03. Le manifeste de livraison fournit tailles et SHA-256 des pièces locales citées.')
    sources(d,['S01','S02','S03','S04','S05','S06','S07','S08','S09'])
    p(d,'Sources publiques identifiées dans les pièces : Gerard et al., WildfireSpreadTS (2023), Zenodo 8006177 ; NASA FIRMS ; Earth Search Sentinel-2 L2A ; UNOSAT produit 3647 ; HPWREN et USGS/GNIS. Ce rapport consolide les sources préservées ; aucune nouvelle acquisition web ni nouvelle évaluation scientifique n’est annoncée.')
    heading(d,'Sources opérationnelles / مراجع التشغيل',True)
    sources(d,['S10','S11','S12','S13','S14','S15','S16','S17','S18'])
    duo(d,'Le registre d’acceptation accompagne ce bilan. ÉTABLI signifie preuve disponible dans son périmètre ; PARTIEL signifie écart ou preuve incomplète ; NON VALIDÉ signifie référence/mesure nécessaire absente ; À INTÉGRER signifie recette commune non exécutée. Aucun pourcentage global d’achèvement n’est calculé.',
        'مثبت يعني وجود دليل ضمن نطاقه، وجزئي يعني وجود فرق أو نقص، وغير مثبت يعني غياب مرجع أو قياس لازم، وللدمج يعني أن الاختبار المشترك لم يُنفّذ بعد. لا نحسب نسبة إنجاز إجمالية تخفي اختلاف هذه الحالات.')
    dest=DEST/f'{BASE}.docx';d.save(dest);return dest

def register():
    d=create(True);d.add_heading('EmberWatch — Critères d’acceptation Role C',0)
    p(d,'جدول معايير القبول — العربية والفرنسية',True)
    duo(d,'État au 15 décembre 2026. C01–C24 : critères officiels, exigences fonctionnelles et tâches du tracker sont distingués dans la colonne Source. Le tableau n’est pas un procès-verbal d’acceptation signé.',
        'كل سطر يربط المطلب بمصدره والدليل والحالة وما يلزم لإغلاقه. مثبت ضمن النطاق لا يعني قبول المشروع بالكامل. لا تُعدّل هذه الوثيقة ملف Sprint Tracker الأصلي.')
    p(d,'Légende : ÉTABLI / مثبت ; PARTIEL / جزئي ; NON VALIDÉ / غير مثبت ; À INTÉGRER / للدمج ; OPTION / اختياري حسب النطاق. Les références S01–S18 sont détaillées à la fin du rapport joint.')
    # Four criteria per deliberately separated review sheet, sufficient room for bilingual prose.
    for start in range(0,len(CRITERIA),4):
        d.add_page_break();d.add_heading(f'Registre C{start+1:02}–C{min(start+4,24):02}',1)
        rows=[]
        for cid,source,req,state,ev,close in CRITERIA[start:start+4]:
            rows.append([cid+'\n'+source,req+'\n'+state,ev,close])
        table(d,['ID et source','Critère et état\nالمعيار والحالة','Preuve et portée\nالدليل وحدوده','Action de clôture\nما يلزم للإغلاق'],rows,[1.05,2.25,2.85,2.85],10.5)
    path=DEST/'EmberWatch_Role_C_Criteres_Acceptation_20261215_AR_FR.docx';d.save(path)
    csvpath=DEST/'EmberWatch_Role_C_Criteres_Acceptation_20261215_AR_FR.csv'
    with csvpath.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','source','critere_ar_fr','etat_ar_fr','preuve_ar_fr','cloture_ar_fr']);w.writerows(CRITERIA)
    return path,csvpath

def main():
    outputs=[report(),*register()]
    evidence=[]
    for sid,(title,rel) in SOURCES.items():
        path=Path(rel) if Path(rel).is_absolute() else ROOT/rel
        assert path.is_file(),path
        evidence.append({'id':sid,'title':title,'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    out=ROOT/'artifacts/role_c_final_20261215';out.mkdir(exist_ok=True)
    (out/'source_manifest.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'acceptance_register.json').write_text(json.dumps([dict(zip(['id','source','criterion','state','evidence','closure'],r)) for r in CRITERIA],ensure_ascii=False,indent=2),encoding='utf-8')
    for path in outputs:print(path)

if __name__=='__main__':main()
