"""Evidence-based bilingual report of Achref's work and three-member responsibilities."""
from pathlib import Path
import ast,json,re
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=Inches(.65);sec.left_margin=sec.right_margin=Inches(.75)
for name,size in [('Normal',11.5),('Title',23),('Heading 1',16),('Heading 2',12.5)]:
    st=doc.styles[name];st.font.name='Arial';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:cs'),'Arial')
    st.paragraph_format.line_spacing=1.1;st.paragraph_format.space_after=Pt(7)
    if name!='Normal':st.paragraph_format.keep_with_next=True
for n in doc.styles.element.xpath('.//w:pBdr'):n.getparent().remove(n)
tree=ast.parse((ROOT/'scripts/create_detailed_role_c_guide.py').read_text(encoding='utf-8'))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['write_runs','ar','fr','h','chapter','table']],type_ignores=[]),'reviewed_helpers','exec'),globals())
header=sec.header.paragraphs[0];write_runs(header,'EmberWatch   |   Travail individuel et responsabilités du groupe   |   23 novembre 2026',size=8.5)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
write_runs(footer,'Achref   •   Mouhib   •   Ghofrane   •   ',size=9)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
doc.core_properties.title='EmberWatch travail de Achref et responsabilités du groupe'
doc.core_properties.author='Rapport préparé pour Achref et le groupe EmberWatch'

write_runs(doc.add_paragraph(style='Title'),'إمبر ووتش خدمتي والمطلوب من كل عضو',True,size=23,bold=True)
write_runs(doc.add_paragraph(style='Title'),'Travail de Achref et responsabilités du groupe',size=20,bold=True)
ar('التقرير هذا يفسّر خدمتي كـRole C ويحدّد المطلوب من كل واحد في الفريق حسب وثيقة الأدوار: Mouhib وGhofrane وAchref. كل واحد مسؤول على فرع، والتسليم النهائي يلزم يربط الفروع مع بعضها.')
fr('Bilan au 23 novembre 2026. Le benchmark de prévision est terminé sur un fold et une seed. Le Role C reste ouvert sur les preuves M5, l’analyse du modèle final, le cas tunisien indépendant et l’intégration. Le statut réel des travaux A et B doit être confirmé par leurs auteurs et leurs livrables.')
table(['Membre','Rôle attribué','Question principale'],[
 ['Mouhib','A — Computer Vision','Y a-t-il de la fumée et quand apparaît-elle ?'],
 ['Ghofrane','B — Data Reliability Platform','Les données, les alertes et la plateforme sont-elles fiables ?'],
 ['Achref','C — Geospatial Forecasting','Où se situe la détection et que prévoit-on pour demain ?']],[1.05,2.7,3.25])
ar('المصدر العام هو cahier des charges v1.0 لشهر أكتوبر 2026، أمّا توزيع العمل بين الأسماء الثلاثة ناخذوه من Team Roles المكيّفة لثلاثة أعضاء. ما نستنتجوش من جدول التخطيط وحده أن الفريق وافق رسميًا على كل تغيير أو أن المهمات كملت.')
fr('Lecture des statuts : « réalisé » signifie preuve locale identifiée ; « à compléter » indique une preuve ou intégration manquante ; « à confirmer » concerne un travail dont les résultats actuels ne sont pas fournis. Aucun pourcentage global ni acceptation formelle ne sont inventés.')

chapter(1,'خدمتي في التوقّع والداتا','Achref Role C données et prévision M6')
ar('خدمتي تبدأ بتحضير datacube: نفس المنطقة، نفس الشبكة الجغرافية، ومتغيّرات موزّعة على أيّام متتالية. بعد نطبّع الداتا بإحصائيات التدريب فقط، ندرّب ونقارن الموديلات، ونخرج احتمالات اليوم الموالي مع metadata واضحة.')
table(['Bloc réalisé','Preuve et portée'],[
 ['WildfireSpreadTS','Archive originale vérifiée ; séquences multi-jours et protocole enregistré'],
 ['Références','Persistence sans entraînement puis logistic regression pixel et U-Net 2D'],
 ['Modèle temporel','ConvLSTM 1 2 3 et 5 jours avec BCE'],
 ['Étude des losses','BCE focal Dice Tversky à cinq jours ; résultats négatifs conservés'],
 ['Évaluation','10 expériences de validation et 4 modèles test ; calibration et seuil sur validation'],
 ['Livraison','Poids sélectionnés normalisation calibration exemple d’inférence et checksums']],[2.0,5.0])
ar('Baseline معناها طريقة مرجعية للمقارنة، موش dataset. Persistence تقول نار غدوة في نفس بلايص اليوم. LR طريقة إحصائية بسيطة، وU-Net تستغل البنية المكانية. نقارنوا ConvLSTM معاهم على نفس الأهداف باش نعرفوا هل الذاكرة الزمنية تزيد فائدة.')
fr('Train 2018–2019 ; validation 2020 séparée par événement entre calibration et sélection ; test 2021. Les nombres de jours décrivent la longueur du passé observé, pas un horizon de prévision de plusieurs jours : la cible reste le lendemain.')
fr('Les anciens essais NDWS restent distincts. La chaîne locale tunisienne utilise un autre modèle ConvLSTM à trois jours et vingt variables. WFTS utilise cinq jours, vingt-trois bandes brutes encodées en quarante-trois canaux. Les poids ne sont pas interchangeables.')

chapter(2,'النتائج وكيف نعرفوا الخدمة صحيحة','Résultats mesurés et tests du Role C')
test=json.loads((ROOT/'artifacts/wfts_final/fold_0/seed_42/test_results.json').read_text())
# Values in the final report are frozen audited measurements, not a new test run.
table(['Modèle','AP test','F1 test'],[
 ['Persistence','0.287397','0.534697'],['Logistic regression','0.361290','0.536181'],
 ['U-Net dernier jour','0.574486','0.573840'],['ConvLSTM cinq jours BCE','0.581827','0.578250']],[3.7,1.65,1.65])
ar('الموديل تختار بالـvalidation، موش بالـtest. ConvLSTM بخمسة أيام وBCE تفوّق على persistence وLR في AP وF1 ضمن هالبروتوكول. الفرق مع U-Net صغير؛ U-Net عندها recall وBrier أفضل شوية عند threshold متاعها. ما عناش برهان دلالة إحصائية للفرق.')
fr('Ces scores portent uniquement sur fold 0 et seed 42. AP mesure le classement des probabilités ; F1 combine précision et rappel à un seuil choisi. AP 0,5818 ne signifie pas une accuracy de 58 %. Les labels décrivent un produit satellite de feu actif, pas le périmètre exact de toute surface brûlée.')
table(['Vérification','État et sens'],[
 ['Chargement et intégrité','3 tests du bundle réussis le 19 novembre ; vrais poids et exemple synthétique'],
 ['API locale','5 routes ont répondu HTTP 200 le 19 novembre'],
 ['Interface','Filtre des cellules et changement de scénario M5 observés'],
 ['Limite des tests','HTTP 200 ne valide pas une précision scientifique ; suite globale non déclarée réussie'],
 ['Calibration','Reliability diagram et ECE/Brier disponibles ; ECE sélectionné après calibration 0.000490']],[2.1,4.9])
ar('اختبارات الكود تثبت أن البرنامج يخدم بالشكل المتوقع. المقارنة بالمرجع والـbaselines تثبت فائدته داخل الداتا. التثبّت في الواقع يلزمه مرجع مستقل. النقرة على صورة HPWREN ما أظهرتش نتيجة جديدة أثناء تصوير الديمو؛ نجاح API الاتجاه وحده لا يغلق اختبار الواجهة هذا.')

chapter(3,'شنوّة مازال عندي في تونس والكاميرا','Achref Role C travaux restant à clôturer')
h('M5 تحويل البكسل إلى اتجاه وموقع')
ar('الموجود: كاميرا افتراضية وأهداف معروفة، تحويل pixel إلى اتجاه، صورة HPWREN حقيقية مع نموذج عدسة، تقاطع شعاع مع DEM وحساسية لارتفاع مفترض. المحاكاة تختبر الحسابات. النتائج الأرضية الحالية مشروطة بفرضيات، موش GPS حريق مثبت.')
fr('À fermer : repères indépendants et calibration applicable ; erreur angulaire sur cas calibrés pour évaluer le critère ≤2° ; vérité terrain disponible pour médiane et percentile 90 des erreurs de position ; géométrie d’incertitude et marquage approximatif ; entrée de détection A et affichage B reliés.')
h('تونس وتحليل الموديل النهائي')
ar('الموجود: pipeline تونس وcube وcalibration وreplay تاريخي وCOG جغرافي. مازال نختاروا حالة أو زوز حرائق تونسية موثقة، مع تواريخ ومواقع وأدلة Sentinel-2 مستقلة قبل وبعد، ونفسّروا الفرق بين داتا أمريكا وتونس. خريطة وطنية خشنة وحدها ما تعوّضش دراسة حادثة موثقة.')
fr('Compléter aussi les groupes de canaux ou saliency et l’analyse des erreurs du WFTS final selon vent et taille des événements. Les anciennes permutations U-Net/Tunisie ne constituent pas une explication du modèle WFTS sélectionné. Le nombre de jours et les losses sont déjà étudiés ; pas de relance identique nécessaire.')
h('شنوّة نسلّم للفريق')
fr('Fournir le bundle de prévision et son README, le raster et son manifest, les modèles et versions, le schéma proposé, les hypothèses M5, les résultats et les chapitres Role C. Valider avec Ghofrane le cas national sans événement et les champs d’identification. Conserver des chemins et dates de prévision explicites.')
ar('يلزمني من Mouhib مثال detection فيه box على الصورة الأصلية ووقت وcamera_id. ويلزمني من Ghofrane صيغة contract المعتمدة، مسارات API المطلوبة، وكيفاش باش تعرض الموقع وعدم اليقين والـraster.')

chapter(4,'المطلوب من Mouhib','Mouhib Role A Computer Vision Lead')
fr('Mission attribuée : détecter la fumée dans les images, puis exploiter plusieurs frames pour déclencher une alerte tôt et de façon strictement en ligne. Responsabilité principale : M2 et M3, puis optimisation edge Stage 2. État actuel de ses modèles et métriques : à confirmer auprès de Mouhib.')
table(['Travail attendu','Preuve demandée à Mouhib'],[
 ['M2 baseline','YOLO avec tiling SAHI ; poids config et résultats sur test séparé'],
 ['M2 comparaison','Ablations résolution ou augmentation et comparaison RT-DETR prévues par la fiche'],
 ['M3 temporel','Modèle réel sur séquences ; comparaison frame seule et règle de persistance'],
 ['M3 décision','Seuil validation règle d’alerte instant de première détection et evidence frames'],
 ['Stage 2 edge','Export ONNX ou INT8 ; débit CPU et compromis de qualité mesurés']],[2.0,5.0])
fr('Critères à documenter : smoke mAP@0.5 ≥0,55 ; F1 séquence ≥0,80 ; délai moyen de première détection ≤5 min ; précision et rappel ; fausses alertes par caméra-jour ; évaluation de caméras non vues. Les nombres sont des exigences, pas des résultats déjà atteints.')
ar('Mouhib يجاوب على سؤال: وين الدخان في الصورة ووقتاش ظهر؟ يلزمه يبعث boxes وconfidence ووقت التنبيه ونسخة الموديل. باش نربط M5، نحتاج إحداثيات box على الصورة الأصلية، تعريف الكاميرا، وحجم الصورة؛ موش box على tile من غير تحويل.')
h('Demande pratique à Mouhib',False)
fr('Merci de partager un exemple reproductible sur une séquence test : images et horodatages, camera_id et sequence_id, box originale, confidence, instant d’alerte, modèle et version. Ajouter les poids et la commande d’inférence, le tableau mAP/F1/délai et les limites connues. Préciser comment est estimée la base de la fumée pour M5.')
ar('التنسيق بين الأعضاء: Ghofrane توفّر splits سليمة وhard negatives؛ Mouhib يدرّب ويقيّم ويربط الإنذار؛ Achref يحسب الاتجاه والموقع تحت فرضيات معلنة. كل طرف يختبر الحدود متاع الواجهة اللي يسلّمها.')

chapter(5,'المطلوب من Ghofrane','Ghofrane Role B Data Reliability Platform Lead')
fr('Mission attribuée : M1 caméra, M4 faux positifs, M7 plateforme et contrat partagé. Son message indique une première extraction de métadonnées FIgLib et des tests sur role-b ; cela reste un avancement déclaré, pas une vérification de sa branche dans ce rapport.')
table(['Travail attendu','Preuve demandée à Ghofrane'],[
 ['M1 caméra','FIgLib tiling splits par incendie et caméra rapport de fuite et replay'],
 ['M4 fiabilité','Taxonomie des faux positifs galerie annotée hard negatives et courbes de compromis'],
 ['M7 backend','API alertes lieux prévisions statuts et journal des actions opérateur'],
 ['M7 interface','Replay preuves confirmer ou rejeter carte couches dates et versions'],
 ['Plateforme','Contrat versionné tests CI Docker documentation et guide utilisateur']],[2.0,5.0])
fr('Critères à évaluer avec Mouhib : réduction des fausses alertes par caméra-jour d’au moins 30 % à rappel égal ; latence affichage ≤10 s après traitement du frame déclencheur ; dix caméras rejouées en parallèle ; trace des décisions humaines. La chaîne a également un budget de décision de détection ≤10 s ; ne pas confondre les deux délais.')
ar('Ghofrane ما يلزمهاش تعاود تدرّب موديل التوقّع متاعي. تاخذ sorties وmetadata وتعرضهم. أمّا M4 يحتاج تعاون فعلي مع Mouhib: هو يعاود التدريب على hard negatives وهي تقيس الإنذارات الغالطة وتبرّر operating point.')
h('Demande pratique à Ghofrane',False)
fr('Merci de confirmer le contrat v1 utilisé, les endpoints et l’exemple JSON attendu. Examiner le package Role C et préciser où afficher raster, date, version, localisation approximative et incertitude. Partager la branche ou PR M1 et ses tests pour revue, puis convenir d’un exemple commun de bout en bout.')
ar('الـcontract الحالي متاع Role C مقترح للمراجعة. يلزم اتفاق موثق على country_grid وfire_event_id الفارغ في replay الوطني، ومعايير CRS وNoData والوحدات. ما نسمّيوهش frozen قبل موافقة الفريق حسب الحوكمة المتفق عليها.')

chapter(6,'الربط والتسليم الجماعي','Intégration commune et livrables finaux')
fr('Chaîne de démonstration attendue : séquence FIgLib rejouée → détection et alerte A → confirmation ou rejet B → direction et position approximative C → carte B → prévision historique C affichée avec sa date. Les branches caméra et prévision peuvent utiliser des données différentes ; le scénario doit rendre cette limite explicite.')
table(['Interface','Contenu minimum à vérifier'],[
 ['A vers C et B','camera_id sequence_id temps UTC box pixels originaux taille image confidence preuves version'],
 ['C vers B pour M5','azimut élévation position WGS84 si estimable méthode hypothèses incertitude statut approximatif'],
 ['C vers B pour M6','forecast_id issued_for input_days raster CRS affine modèle calibration NoData et résolution'],
 ['B vers équipe','API et contrat versionnés trace confirmer ou rejeter test de replay et preuve de carte alignée']],[2.0,5.0])
fr('Collectif : D1 dépôt et reproductibilité ; D2 modèles et model cards ; D3 étude faux positifs ; D4 scripts d’évaluation ; D5 plateforme ; D6 rapport technique de 30–45 pages ; D7 vidéo de 3–5 min et soutenance de 25 min. Chaque membre fournit sa bibliographie, ses expériences, ses erreurs et ses chapitres. Réunion hebdomadaire de 45 min avec Salah Sammari selon les documents.')
ar('الديمو الصوتية المحلية متاع Role C موجودة، مدتها قرابة 3 دقايق و46 ثانية. هي شرح بلقطات من التطبيق، موش إثبات أن السيناريو الجماعي من كاميرا إلى confirmation ثم forecast كامل ومربوط. الفيديو النهائي للفريق يلزمه يبيّن الربط هذا.')
fr('Ordre proposé sans date imposée : chacun partage ses preuves ; l’équipe examine le contrat et un seul exemple commun ; on clôt les erreurs d’intégration ; Achref complète explications et cas Tunisie/M5 ; chacun fusionne ses chapitres et répète la démo. La priorisation à trois membres met edge et cas tunisien en avant ; Mesogeos danger et triangulation restent des extensions à confirmer, pas des tâches déclarées terminées.')
h('المراجع وحدود هذا التقرير')
fr('Sources : Team Roles trois membres pages 1–2 ; Cahier des Charges v1.0 sections 7 8 10 11 14 et 17 ; audit Role C ; résultats WFTS finaux ; vérification de la démo locale du 19 novembre. Le cahier général décrit initialement cinq à six étudiants ; les noms et responsabilités ci-dessus suivent la fiche adaptée à trois. Les statuts du tracker ne prouvent pas la réalisation. Aucun dépôt externe A/B n’a été audité et aucun message n’a été envoyé par ce rapport.')

# Complete visible table borders required by the current document skill.
for t in doc.tables:
    old=t._tbl.tblPr.find(qn('w:tblBorders'))
    if old is not None:t._tbl.tblPr.remove(old)
    borders=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
    t._tbl.tblPr.append(borders)
out=ROOT/'docs/EmberWatch_Khedmti_W_Roles_Groupe_AR_FR.docx';doc.save(out);print(out)
