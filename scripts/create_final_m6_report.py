"""Bilingual scientific report generated from audited benchmark JSON outputs."""
from pathlib import Path
import ast
import json
import re
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'docs/EmberWatch_Bilan_Final_M6_AR_FR.docx'
base=ROOT/'artifacts/wfts_final';run=base/'fold_0/seed_42'
test=json.loads((run/'test_results.json').read_text());studies=json.loads((run/'validation_study.json').read_text())
audit=json.loads((base/'audit.json').read_text());config=json.loads((run/'config.json').read_text())
ids=json.loads((run/'splits.json').read_text())['ids']
assert len(studies)==10 and len(test)==4
doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=Inches(.65);sec.left_margin=sec.right_margin=Inches(.75)
for name,size in [('Normal',11.5),('Title',23),('Heading 1',16),('Heading 2',12.5)]:
    style=doc.styles[name];style.font.name='Arial';style.font.size=Pt(size);style.font.color.rgb=RGBColor(0,0,0)
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:cs'),'Arial')
    style.paragraph_format.line_spacing=1.12;style.paragraph_format.space_after=Pt(7)
    if name!='Normal':style.paragraph_format.keep_with_next=True
for node in doc.styles.element.xpath('.//w:pBdr'):node.getparent().remove(node)
# Reuse reviewed Arabic direction/table helpers, without running the old report.
tree=ast.parse((ROOT/'scripts/create_detailed_role_c_guide.py').read_text(encoding='utf-8'))
helpers=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)
    and n.name in ['write_runs','ar','fr','h','chapter','table']],type_ignores=[])
exec(compile(helpers,'reviewed_report_helpers','exec'),globals())
header=sec.header.paragraphs[0];write_runs(header,'EmberWatch   |   Role C   |   Bilan après le benchmark',size=9)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
write_runs(footer,'M6   •   WFTS fold 0 seed 42   •   ',size=9)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
doc.core_properties.title='EmberWatch bilan final du benchmark M6'
doc.core_properties.author='EmberWatch Role C — dossier pour Achref et intégration Role B'

write_runs(doc.add_paragraph(style='Title'),'إمبر ووتش حصيلة التقييم النهائي للموديل',True,size=23,bold=True)
write_runs(doc.add_paragraph(style='Title'),'EmberWatch bilan final du benchmark M6',False,size=21,bold=True)
fr('Version après les dix expériences et le test final — rapport bilingue arabe et français',bold=True)
ar('كملنا التجارب العشرة على WildfireSpreadTS وقيّمنا أربعة موديلات على test. الاختيار صار بالـvalidation، والموديل المختار هو ConvLSTM بخمسة أيّام وBCE. على test جاب AP تقريبية 0.581827 وF1 تساوي 0.578250، وتفوّق على persistence وLR في الزوز مقاييس ضمن هالبروتوكول.')
fr('Cette conclusion porte sur fold 0, seed 42 : elle ne remplace ni une moyenne multi-fold ni une validation terrain. Le modèle dépasse légèrement U-Net en AP/F1, mais U-Net a un Brier et un recall marginalement meilleurs à son propre seuil. Nous conservons cette nuance au lieu de présenter un vainqueur universel.')
table(['Livrable','État vérifié'],[
    ['Étude jours et losses','10 expériences de validation terminées'],
    ['Test réservé','4 modèles évalués sur les mêmes 226 485 248 pixels'],
    ['Modèle choisi','ConvLSTM 5 jours BCE — checkpoint epoch 15'],
    ['Role C complet','Non — preuves M5, cas Tunisie et intégration restent à compléter']],[2,5])
ar('التقرير هذا يحدّث الوضع العلمي بعد Kaggle ويكمّل الدليل التعليمي القديم المؤرّخ في 11 نوفمبر. ليس D6 الجماعية كاملة ولا قرار قبول رسمي للمشروع. الملفات الأصلية والـchecksums محفوظة محليًا؛ ما عملناش نشرًا أو إرسالًا لغفران.')

chapter(1,'الداتا والبروتوكول ومنع تسريب المستقبل','Données et protocole enregistré')
ar('الـdataset هي WildfireSpreadTS للباحثين Gerard وزملائه، من Zenodo 8006177. حجم ZIP الأصلي 48.36 GB، وتحقّقنا من الحجم وMD5 قبل التشغيل. Kaggle وفّرت GPU فقط؛ ملفات recovery تحتوي نتائج وأوزان وليست نسخة من الداتا الخام.')
table(['Partition','Années et rôle','Séquences'],[
    ['Train','2018–2019 — poids et statistiques',str(len(ids['train']))],
    ['Calibration','Événements 2020 — probabilités',str(len(ids['calibration']))],
    ['Selection','Autres événements 2020 — modèle et seuil',str(len(ids['selection']))],
    ['Test','2021 — bilan après choix',str(len(ids['test']))]],[1.2,4.4,1.4])
fr('La séparation calibration/selection se fait par événement et hash fixe. Le même domaine de cibles exige cinq dates précédentes consécutives pour toutes les références. Ainsi les études 1/2/3/5 jours ne changent pas discrètement de population. Les identifiants des échantillons restent dans splits.json.')
ar('ما استعملناش test لاختيار loss ولا عدد الأيام ولا threshold. AP/F1 هنا pooled pixel metrics، موش moyenne على كل incendie. الاستقلال بين البكسلات موش مضمون؛ ما نعاملهمش كأنهم 226 مليون تجربة مستقلة لحساب دلالة إحصائية.')
fr('Le reader et les architectures sont propres au projet. La correction sin/cos, les crops uniformes, la validation déterministe, le découpage de calibration, le plafond d’échantillonnage LR et le calcul par tuiles diffèrent de l’article. Nous utilisons les années du fold publié sans revendiquer une reproduction exacte de ses scores.')

chapter(2,'الموديلات والـbaseline والتدريب','Comparateurs et entraînement')
table(['Modèle','Entrée utile','Rôle'],[
    ['Persistence','Masque de feu courant','Référence sans entraînement'],
    ['LR pixel','Variables du dernier jour','Référence statistique simple'],
    ['U-Net 2D','Dernier jour et voisinage','Référence spatiale apprise'],
    ['ConvLSTM dans U-Net','1 à 5 jours observés','Mémoire temporelle à comparer']],[1.7,2.5,2.8])
ar('Baseline طريقة مرجعية، موش dataset. Persistence تفترض الاستمرار، وLR تختبر هل العلاقة البسيطة تكفي. U-Net تختبر فائدة البنية المكانية. ConvLSTM يلزم تبرّر الذاكرة والكلفة الإضافية بنفس الداتا ونفس التقييم.')
fr('Les TIFF ont 23 bandes brutes. Après one-hot du land cover, ajout du masque feu et des cosinus d’angles, le réseau reçoit 43 canaux. Les statistiques sont celles des années train. L’inférence reçoit cinq jours T×C×H×W et prédit le lendemain, pas cinq jours dans le futur.')
table(['Paramètre','Valeur'],[
    ['Seed et largeur','42 ; 16 filtres de base'],['Optimizer et LR','Adam ; 0.001'],
    ['Batch et crop','4 ; 128×128'],['Budget','30 epochs maximum ; patience 5 sur AP selection'],
    ['Inférence','Scènes entières recadrées au multiple de 32 ; tuiles 256, halo 64'],
    ['Checkpoint retenu BCE','epoch 15 ; arrêt en epoch 20']],[2.3,4.7])
ar('تجزئة التشغيل على Kaggle واستئناف checkpoints ما تبدّلش سقف 30 epochs ولا قاعدة الاختيار. حالة optimizer والـrandom ترجع مع last.pt. توقّف الوقت مختلف عن early stopping؛ الأخير يتبع عدم تحسّن AP خمس دورات متتالية.')

chapter(3,'نتائج تغيير عدد الأيّام','Ablation temporelle sur validation uniquement')
ar('نثبّتوا architecture وBCE ونغيّروا طول الماضي فقط. نفس أهداف التقييم تستعمل في التجارب الأربع، ونفس إعدادات التدريب والـseed. الأيام تعني تواريخ الرصد الداخلة، موش ساعات تشغيل ولا epochs.')
rows=[]
for d in [1,2,3,5]:
    r=next(r for r in studies if r['name']==f'convlstm_d{d}_bce');m=r['selection'];rows.append([d,f'{m["ap"]:.6f}',f'{m["f1"]:.6f}'])
table(['Jours observés','AP quantifiée validation','F1 validation'],rows,[1.5,2.75,2.75])
doc.add_picture(str(base/'validation_ablations.png'),width=Inches(7))
fr('Le meilleur AP temporel enregistré est obtenu avec cinq jours. Deux et trois jours sont proches, et trois jours n’améliorent pas strictement l’AP de deux jours. Une seule seed ne permet pas d’affirmer que tout ajout d’historique améliore toujours le modèle.')
ar('الرسم على اليمين يخص دراسة losses على نفس الخمسة أيّام، وما نقارنوش أرقامه بنتائج test. الجدول التالي يوضح كل loss ويحتفظ بالنتائج السلبية.')

chapter(4,'نتائج مقارنة الخسائر وعدم الاستقرار','Ablation BCE Focal Dice et Tversky')
rows=[]
for loss in ['bce','focal','dice','tversky']:
    r=next(r for r in studies if r['name']==f'convlstm_d5_{loss}');m=r['selection']
    hist=json.loads((run/r['name']/'history.json').read_text())
    rows.append([loss,f'{m["ap"]:.6f}',f'{m["f1"]:.6f}',str(len(hist)),str(max(hist,key=lambda x:x['selection_ap'])['epoch'])])
table(['Loss','AP validation','F1 validation','Epochs','Meilleure epoch'],rows,[1.2,1.5,1.5,1.1,1.7])
ar('BCE أفضل loss في هالإعداد. Focal ما حسّنتش النتيجة. Dice سجّلت أفضل checkpoint في البداية ثم AP هبطت بقوة؛ الكود رجّع أفضل موديل قديم بدل آخر واحد متدهور. Tversky بقات تقريبًا عند نسبة الإيجابيات في AP، وهو أداء ضعيف جدًا.')
fr('Ces résultats négatifs sont conservés. Ils peuvent indiquer une sensibilité du couple perte/optimizer aux classes rares, mais les logs seuls n’identifient pas la cause exacte. Nous ne concluons pas que Dice/Tversky sont toujours mauvaises. Nous n’avons pas modifié leurs hyperparamètres après lecture du test pour effacer ces échecs.')
ar('لو نحبّوا دراسة تحسين إضافية للـlosses، نسجّلوها كتجارب جديدة مبنية على train وvalidation، ونحافظوا على هوية النتائج القديمة. بما أن test الحالي شوهد، نحتاجوا احتياطًا أو test جديدة لأي ادعاء مستقل لاحق.')
fr('Le choix du modèle temporel repose sur AP selection, pas sur le F1 test, le Brier test ou un résultat de dernière minute. Le score choisi est le BCE cinq jours à AP validation 0.446720, F1 validation 0.486836.')

chapter(5,'المقارنة النهائية على test','Bilan hors sélection sur les données réservées')
rows=[]
for r in test:
    m=r['calibrated'];rows.append([r['name'].replace('_d1_none','').replace('convlstm_d5_bce','ConvLSTM 5j BCE').replace('unet_d1_bce','U-Net 1j'),f'{m["ap"]:.6f}',f'{m["f1"]:.6f}',f'{m["precision"]:.4f}',f'{m["recall"]:.4f}'])
table(['Modèle','AP quantifiée','F1','Precision','Recall'],rows,[2.2,1.4,1.2,1.1,1.1])
doc.add_picture(str(base/'test_comparison.png'),width=Inches(7))
ar('على نفس 226485248 بكسل test، منهم 728700 إيجابيين، الموديل المختار يتفوّق على persistence وLR في AP وF1. هذا يلبّي المقارنة العددية المطلوبة داخل fold 0 وseed 42. ما يعنيش أن Role C الكلّ قُبل رسميًا أو أن كل استعمال ميداني صالح.')
fr('Le gain sur U-Net est modeste : environ +0.00734 AP et +0.00441 F1. U-Net conserve un recall et un Brier légèrement meilleurs à son seuil. Aucune répétition multi-seed ni intervalle par événement ne permet ici de déclarer une différence statistiquement établie.')

chapter(6,'المعايرة ومعنى الاحتمالات','Calibration et lecture correcte des métriques')
selected=next(r for r in test if r['name']=='convlstm_d5_bce')
table(['État ConvLSTM','Brier','ECE'],[
    ['Avant calibration',f'{selected["raw"]["brier"]:.8f}',f'{selected["raw"]["ece"]:.8f}'],
    ['Après calibration',f'{selected["calibrated"]["brier"]:.8f}',f'{selected["calibrated"]["ece"]:.8f}']],[3,2,2])
ar('Platt اتعلّمت من calibration events متاع 2020. المعامل 1.0943433751710896 والـintercept −0.022194969433637825، والـthreshold المختارة على selection هي 0.2569427490234375. ما عدّلناش threshold باستعمال test.')
doc.add_picture(str(base/'test_reliability.png'),width=Inches(4.5))
fr('AP/Brier/ECE sont quantifiées avec 65 536 niveaux ; ECE regroupe quinze intervalles. Le faible nombre de positifs exige de regarder les effectifs par bin, pas seulement la moyenne ECE. Le dernier point de probabilité élevée repose sur peu de pixels et ne prouve pas une calibration stable.')
ar('F1 تجمع precision وrecall عند threshold، أما AP تلخّص ترتيب الاحتمالات. لا AP ولا F1 معناهم accuracy. مقارنة F1 raw عند 0.5 مع F1 calibrated عند threshold مختارة تغيّر عاملين؛ ما نفسّروش الفرق كأنه أثر calibration وحدها.')

chapter(7,'الحدود وتونس وM5','Ce que ce benchmark ne valide pas')
ar('Fold واحدة وseed واحدة: ما عناش moyenne 12 folds ولا intervalle ثقة. Labels هي رصد نشاط ناري من القمر الصناعي، موش حدود مساحة محروقة مؤكدة. القراءة بالتقطيع والتطبيع والـarchitecture خاصة بالمشروع؛ ما ادّعيناش إعادة إنتاج كل أرقام الورقة الأصلية.')
table(['Piste','Preuve disponible','Limite et suite'],[
    ['Tunisie','Cube 2019–2025 et replay calibrée','0.25° ; labels présumés ; incidents/Sentinel-2 à documenter'],
    ['M5 géométrie','Simulation, HPWREN, rayons et DEM','Pas de repères indépendants acceptés ; ≤2° non établi'],
    ['M5 localisation','Intersections terrain et sensibilité hauteur','Pas de vérité feu GPS ; pas de région de confiance calibrée'],
    ['M6 explications','Anciennes permutations et étude jours/losses','Canaux/saliency/erreurs du modèle WFTS final à compléter'],
    ['Plateforme','COG et schéma proposés','Accord Role B et intégration commune à réaliser']],[1.2,2.4,3.4])
fr('Le ConvLSTM WFTS n’est pas branché automatiquement à la carte Tunisie. WFTS exige 23 bandes brutes transformées en 43 canaux et cinq jours ; la carte utilise un autre modèle à 20 variables et trois jours. Substituer les poids sans compatibilité de données serait invalide.')
ar('تفسير نتائج تونس لازم يبقى مستقلًا عن هذا الجدول. عنا بنية وداتا وتحليل محلي مفيدين، لكن دراسة حالة نوعية مع حدث معروف وصور قبل وبعد مازالت غير مكتملة. في M5، محاكاة صحيحة أو قمة مرشّحة ما يثبتوش دقّة ميدانية.')

chapter(8,'شنوّة نسلّموا لغفران','Paquet de revue et interface d inférence')
ar('حضّرنا package محلية فيها أفضل أوزان WFTS والـnormalisation والـcalibration والـthreshold وأسماء وترتيب القنوات. وزادة فيها مثال COG تونس ومقترح contract ونتائج ورسوم وchecksums. هذا تسليم قابل للمراجعة، ما بعثناش message أو ملفات لغفران من غير طلب صريح.')
table(['Livrable','Chemin dans le paquet'],[
    ['Modèle WFTS','bundle/best.pt et manifest.json'],
    ['Stats et calibration','bundle/config.json et calibration.json'],
    ['Commande inférence','scripts/predict_wfts_bundle.py'],
    ['Exemple logiciel','synthetic_input.npz — non scientifique'],
    ['COG Tunisie historique','artifacts/forecast_delivery/probability.tif'],
    ['Contrat proposé','docs/contracts/forecast.schema.json'],
    ['Preuves et intégrité','artifacts/wfts_final et checksums.json']],[2.5,4.5])
fr('Le helper charge les poids sans réentraînement et vérifie le bundle. Il exige cinq dates consécutives et un tableau brut 5×23×H×W. Il produit des arrays probability/alert. Pour les placer sur une carte, Role B doit fournir le CRS et l’affine de la scène source ; aucune géolocalisation n’est inventée.')
ar('الـCOG الجاهزة تخص replay تونس 16 أوت 2025، وليس forecast live من WFTS. NoData −9999 تتخفى، وما تتحسبش صفر. country_grid مع fire_event_id null امتداد مقترح يلزم الموافقة قبل اعتماد contract مشتركة.')
fr('L’exemple synthétique vérifie uniquement le chargement et le passage d’inférence. Il ne faut ni le présenter comme incendie réel ni lui attribuer les métriques du test. Les tests locaux vérifient aussi les formes, les dates, les seuils et l’intégrité des fichiers.')

chapter(9,'الباقي وخطة التسليم والمصادر','Prochaines preuves et traçabilité')
fr('Priorité 1 : revue du paquet avec Role B, validation du schéma et affichage du COG. Priorité 2 : compléments explicatifs du modèle final sur validation, avec groupes et effectifs. Priorité 3 : événements tunisiens documentés avec preuves satellite indépendantes. Priorité 4 : références M5 indépendantes, erreurs angulaires et métriques médiane/p90 de position. Enfin, assembler les chapitres Role C dans le D6 collectif et préparer la démo.')
ar('البرنامج يكشف الأخطاء البرمجية بالحسابات والاختبارات، أما ما ينجمش يخلق مراجع ميدانية مفقودة. ما نستبدلوش الحقيقة المرجعية بموقع حسبه نفس الموديل. وقرار قبول contract مشتركة يحتاج مراجعة الفريق، موش تغيير label في وثيقة.')
fr('Sources locales : archive finale Kaggle conservée, audit.json, config/splits, dix validation.json, test_results.json et status.json. Les nombres des tableaux sont lus depuis ces JSON ; les figures viennent des mêmes valeurs. Le statut completed est contrôlé pour quatre modèles test et dix expériences distinctes.')
fr('Sources publiques de provenance : WildfireSpreadTS — github.com/SebastianGer/WildfireSpreadTS ; Zenodo 8006177 — zenodo.org/records/8006177. Le dataset est attribué à Gerard et al. (2023), licence CC-BY-4.0. Le commit amont revu et les SHA256 du code sont conservés dans le paquet.')
fr('Documents de cadrage : cahier des charges fourni, PDF Team Roles et Sprint Tracker. Ce rapport est un chapitre scientifique et un bilan Role C, pas le D6 collectif de 30–45 pages ni une preuve de déploiement matériel. Mesogeos reste Enhancement dans la répartition adaptée.')
ar('النتيجة العملية: ما يلزمش notebook تدريب أخرى لإنهاء هذه العشر تجارب. الآن نستعملوا النتائج والأوزان المحفوظة، نكملوا الأدلة والتحليل والربط، ونحافظوا على النتائج السلبية والحدود واضحة في المناقشة.')
fr('Archive source SHA256',bold=True)
fr(audit['sha256'])
fr('Documents courants : M6_WFTS_MODEL_CARD.md ; WFTS_FINAL_RESULTS.md ; ROLE_B_DELIVERY_README.md ; ROLE_C_DELIVERY_STATUS.md. Le guide détaillé antérieur reste une référence pédagogique datée, pas le tableau de résultats actuel.')

out.parent.mkdir(parents=True,exist_ok=True);doc.save(out)
print(json.dumps(dict(document=str(out),bytes=out.stat().st_size,tables=len(doc.tables))))
