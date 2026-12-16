"""Create the evidence-based Arabic/French learning guide requested by Achref."""
from pathlib import Path
import json
import re
import zipfile
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/EmberWatch_Explication_Detaillee_AR_FR.docx'
doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Inches(.65);sec.bottom_margin=Inches(.65)
sec.left_margin=Inches(.75);sec.right_margin=Inches(.75)
for name,size in [('Normal',11.5),('Title',23),('Heading 1',16),('Heading 2',12.5)]:
    st=doc.styles[name];st.font.name='Arial';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:cs'),'Arial')
    st.paragraph_format.line_spacing=1.12
    st.paragraph_format.space_after=Pt(7)
    if name!='Normal':st.paragraph_format.keep_with_next=True
doc.core_properties.title='EmberWatch شرح مفصل للداتا والموديلات والتقييم'
doc.core_properties.subject='Guide pédagogique arabe et français sur le Role C et le benchmark M6'
doc.core_properties.author='EmberWatch — note explicative pour Achref'
for node in doc.styles.element.xpath('.//w:pBdr'):
    node.getparent().remove(node)


def write_runs(p,text,arabic=False,size=None,bold=False):
    if arabic:
        # Word mirrors logical left/right justification for a bidi paragraph.
        p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        b=OxmlElement('w:bidi');b.set(qn('w:val'),'1');p._p.get_or_add_pPr().append(b)
    pattern=r'([A-Za-z0-9][A-Za-z0-9_./:%+()=<>×°−-]*(?: +[A-Za-z0-9_./:%+()=<>×°−-]+)*)'
    for part in re.split(pattern,text) if arabic else [text]:
        if not part:continue
        latin=not bool(re.search(r'[\u0600-\u06ff]',part))
        run=p.add_run(('\u200e'+part+'\u200e') if arabic and latin else part)
        run.font.name='Arial';run.font.rtl=arabic and not latin;run.bold=bold
        rp=run._r.get_or_add_rPr();fonts=rp.get_or_add_rFonts()
        for attr in ['ascii','hAnsi','cs']:fonts.set(qn('w:'+attr),'Arial')
        points=size or (12 if arabic else 11.5)
        run.font.size=Pt(points)
        cs=OxmlElement('w:szCs');cs.set(qn('w:val'),str(int(points*2)));rp.append(cs)
        if bold:
            bc=OxmlElement('w:bCs');bc.set(qn('w:val'),'1');rp.append(bc)
    return p


def ar(text,bold=False):return write_runs(doc.add_paragraph(),text,True,bold=bold)
def fr(text,bold=False):return write_runs(doc.add_paragraph(),text,False,bold=bold)
def h(text,arabic=True):return write_runs(doc.add_paragraph(style='Heading 2'),text,arabic,size=12.5,bold=True)
def chapter(number,arabic,french):
    doc.add_page_break()
    write_runs(doc.add_paragraph(style='Heading 1'),f'{number}  {arabic}',True,size=16,bold=True)
    write_runs(doc.add_paragraph(style='Heading 2'),french,False,size=12.5,bold=True)


def table(headers,rows,widths=None):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    widths=widths or [7/len(headers)]*len(headers)
    for column,width in zip(t.columns,widths):column.width=Inches(width)
    borders=OxmlElement('w:tblBorders')
    for side in ['top','bottom','insideH']:
        e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D0D0D0');borders.append(e)
    t._tbl.tblPr.append(borders)
    for i,values in enumerate([headers]+rows):
        row=t.rows[0] if i==0 else t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if i==0:row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for cell,value,width in zip(row.cells,values,widths):
            cell.width=Inches(width);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            text=str(value);p=cell.paragraphs[0];p.paragraph_format.space_before=Pt(4);p.paragraph_format.space_after=Pt(4)
            write_runs(p,text,bool(re.search(r'[\u0600-\u06ff]',text)),size=10.5,bold=i==0)
            if i==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E8EDF1');cell._tc.get_or_add_tcPr().append(sh)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t


footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
write_runs(footer,'EmberWatch   •   Guide AR FR   •   ',size=9)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
header=sec.header.paragraphs[0]
write_runs(header,'EmberWatch   |   Role C   |   11 novembre 2026',size=9)

# Read saved measurements without executing any checkpoint or downloaded source.
recovery=Path(r'C:/Users/moham/Downloads/EmberWatch_WFTS_recovery (5).zip')
with zipfile.ZipFile(recovery) as z:
    measured={json.loads(z.read(n))['name']:json.loads(z.read(n)) for n in z.namelist() if n.endswith('validation.json')}
    splits=json.loads(z.read('fold_0/seed_42/splits.json'))
ndws=json.loads((ROOT/'artifacts/ndws_baselines/results.json').read_text())

write_runs(doc.add_paragraph(style='Title'),'إمبر ووتش شرح مفصل للداتا والموديلات والتقييم',True,size=23,bold=True)
write_runs(doc.add_paragraph(style='Title'),'EmberWatch comprendre les données les modèles et les résultats',False,size=20,bold=True)
fr('Guide pédagogique bilingue pour Achref — Role C — Situation documentée au 11 novembre 2026',bold=True)
ar('هذا الدليل يفسّر علاش جمعنا الداتا، شنوّة تعمل كل طريقة، علاش عملنا أكثر من تدريب، كيفاش نقراو النتائج، وشنوّة مازال قبل التسليم. الهدف أنك تفهم خدمتك وتقدر تفسّرها لغفران وللمشرف، موش تحفظ أسماء الموديلات فقط.')
ar('الخلاصة الحالية: عندنا تجربة تونس محلية وbaselines على NDWS وست تجارب مكتملة على WildfireSpreadTS حسب آخر Logs. خمسة نتائج مثبتة مباشرة من recovery (5)، والثلاثة أيّام انتهت في epoch 19 بعد استئنافها من checkpoint. ملف نتيجتها المعايرة مازال في انتظار المراجعة، وما عندناش إلى الآن نتائج test نهائية للـbenchmark الزمني.')
fr('Nous avons des résultats réels, mais le benchmark temporel reste incomplet. Les tableaux WildfireSpreadTS de ce guide portent sur la sélection validation. Les performances tunisiennes et NDWS appartiennent à des protocoles différents. Aucune précision globale unique ne les résume.')
table(['المسار','الوضع المثبت'],[
    ['WildfireSpreadTS','6 من 10 حسب Logs؛ 5 نتائج معايرة مراجعة مباشرة من ZIP'],
    ['Tunisie','تجربة محلية مع calibration وخرائط تاريخية'],
    ['M5 caméra','هندسة ومحاكاة وصورة حقيقية مع DEM؛ الدقّة الميدانية غير مثبتة'],
    ['Livraison Role B','COG وmanifest وschema مقترحين؛ الاتفاق والدمج النهائي باقيان']],[2.0,5.0])
ar('هذا دليل للفهم ومتابعة Role C، وليس التقرير الجماعي النهائي D6 ولا شهادة قبول رسمية. لا نعلن نسبة إنجاز عامة غير محسوبة.')

chapter(1,'كيف تقرأ الدليل وشنوّة دورك','Parcours de lecture et responsabilité du Role C')
ar('إذا تحب تفهم baseline ابدأ بالفصلين 3 و4. إذا تحب تعرف الداتا امش للفصول 5 إلى 9. التدريب والموديلات والـsplits والـlosses في الفصول 10 إلى 15. النتائج والحفظ وKaggle في الفصول 16 إلى 19. الكاميرا والخريطة والباقي في الفصول 20 إلى 23، ثم المصادر والمصطلحات في الآخر.')
ar('مشروع EmberWatch يجمع الكشف عن الحريق، تحديد موقعه، والتوقّع والعرض في المنصّة. Role A عند Mouhib يهتم أساسًا بالكشف من الصور. Role B عند Ghofrane يهتم بالداتا والموثوقية والمنصّة والتكامل. Role C عند Achref يجمع الداتا الجغرافية والزمنية ويطوّر M5 لتحديد الموقع وM6 للتوقّع، مع دراسة تونس.')
ar('دورك موش مجرد تشغيل تدريب. يلزم تختار هدفًا قابلًا للقياس، تحضّر labels صحيحة، تمنع تسريب المستقبل، تبرّر baselines، تسلّم ملفات مفهومة ومقروءة جغرافيًا، وتصرّح بالحدود. بعض ملكية الداتا وواجهات الدمج مشتركة مع Role B؛ ما نفترضوش أن المنصّة الكلّ مسؤوليتك.')
fr('Role C fournit une chaîne vérifiable : données alignées → prévision → évaluation → raster géoréférencé. Il contribue aussi à la géolocalisation caméra et au cas tunisien. Role B valide le contrat partagé et intègre les sorties ; Role A fournit la détection visuelle. Les frontières exactes viennent des documents fournis par l’équipe, pas des intitulés seuls.')
table(['Module','Question simple'],[
    ['Détection','هل النار أو الدخان ظاهر في الصورة توّة؟'],
    ['M5 géolocalisation','النقطة في الصورة تقابل شنوّة اتجاه وموقع أرضي؟'],
    ['M6 prévision','وين يُرجّح وجود رصد نار غدوة انطلاقًا من اليوم والماضي؟'],
    ['Dashboard','كيف نعرض الاحتمال والموقع وعدم اليقين بطريقة مفهومة؟']],[2.1,4.9])
fr('Le cahier demande pour M6 une comparaison AP/F1 avec persistence et régression logistique. Le seuil F1 de 0,80 cité pour la détection M3 ne doit pas être attribué à M6. Le rapport D6 de 30–45 pages concerne le livrable collectif, auquel Role C apporte ses chapitres.')

chapter(2,'شنوّة بالضبط نحاولوا نتوقّعوا','La cible de prévision et le sens des cartes')
ar('نتصوّروا المنطقة شبكة مربّعات. لكل مربّع عنا معطيات اليوم: هل فيه رصد نار، شنوّة الطقس، الارتفاع، ونوع الأرض. الموديل يخرج عددًا بين 0 و1 لكل مربّع: احتمال وجود الرصد المستهدف في اليوم التالي. إذا نستعمل 3 أيّام، ندخّلوا ثلاث صور زمنية متتالية لنفس المنطقة، موش ثلاث مناطق مختلفة.')
ar('مثال: باش نتوقّعوا يوم 16 أوت باستعمال 3 أيّام، المدخلات تكون 13 و14 و15 أوت، والجواب المرجعي هو 16 أوت. لا نعطيو للموديل معطيات من 16 أوت ضمن المدخلات. هذا هو معنى horizon يوم واحد؛ تغيير طول الماضي من يوم إلى خمسة لا يغيّر horizon إلى خمسة أيّام.')
ar('المهم: رصد القمر الصناعي للنار ما يساويش حدود المساحة المحروقة. الخلية الإيجابية تعني أن المنتج رصد نشاطًا حراريًا حسب قواعده، موش أن كامل الخلية احترقت. السحب والدخان ووقت المرور وحجم النار ينجموا يؤثروا على الرصد. عدم الرصد موش برهان قطعي أن المكان خال من النار.')
fr('La sortie est une carte probabiliste de détection de feu au lendemain, avec les limites du label satellite. Une probabilité de 0,7 n’est ni une certitude, ni 70 % de surface brûlée. Le seuil transforme ensuite cette probabilité en décision d’alerte. Sa valeur doit être choisie sur validation, pas après observation du test.')
h('Ce que nous ne revendiquons pas',False)
fr('Nous ne calculons pas ici un simulateur physique complet de propagation, un périmètre cadastral brûlé, ni une causalité certaine. Le prototype tunisien est une relecture historique sur grille grossière, pas un système opérationnel connecté en continu à des observations futures disponibles en temps réel.')

chapter(3,'شنوّة baseline ومنين جات','Pourquoi une référence est indispensable')
ar('Baseline معناها طريقة مرجعية نبدأوا بيها ونقيسوا عليها. موش اسم dataset وموش ملف نحمّلوه. نختاروها لأنها بسيطة، مفهومة، وقابلة للإعادة. في مشروعنا المقارنة مع persistence وlogistic regression مطلوبة في معايير M6. ونزيدوا U-Net على آخر نهار كمرجع مكاني لنعرفوا فائدة الذاكرة الزمنية.')
ar('Persistence تجي من فرضية الاستمرارية: شنوّة نشوفوه اليوم يبقى تقريبًا غدوة. إذا النار تتواصل في نفس البقعة، هذه قاعدة معقولة وقوية رغم بساطتها. نطبّقوها مباشرة على قناع النار الحالي، من غير تدريب أوزان. إذا موديل معقّد ما يتفوّقش عليها، يلزم نسألوا هل التعقيد أضاف فعلًا معلومة مفيدة.')
ar('Logistic regression طريقة إحصائية معروفة. نعطيوها خصائص البكسل من آخر يوم، وهي تتعلّم أوزانًا من train باش تحسب احتمال label الغد. هي baseline متعلّمة، على خلاف persistence. اسم regression ما يمنعهاش من حلّ تصنيف ثنائي؛ وظيفة sigmoid تحوّل score إلى احتمال بين 0 و1.')
fr('Une baseline n’est pas automatiquement mauvaise : elle fixe le niveau minimal utile. Persistence évalue la valeur ajoutée par rapport au simple maintien du masque courant. La régression logistique teste si une relation simple entre variables et cible suffit. U-Net teste la contribution de la structure spatiale. ConvLSTM doit justifier le coût de la mémoire temporelle face à ces références.')
table(['Référence','Apprentissage','Ce qu’elle utilise'],[
    ['Persistence','Non','قناع النار الحالي فقط'],
    ['Régression logistique','Oui','خصائص كل بكسل من آخر يوم'],
    ['U-Net 2D dernier jour','Oui','الجوار المكاني والطبقات من آخر يوم'],
    ['ConvLSTM','Oui','الطبقات المكانية وتسلسل الأيام']],[2.3,1.2,3.5])

chapter(4,'كيفاش نعملوا مقارنة عادلة مع baseline','Comparaison contrôlée et exemple concret')
ar('باش نقولوا موديل أحسن، لازم الاثنين يشوفوا نفس تواريخ التقييم ونفس المناطق ونفس قناع البكسلات الصالحة ونفس تعريف label. ما يصحّش نقارن AP من تونس بـAP من أمريكا ونستنتجوا أحسن موديل. حتى داخل نفس dataset، تغيير crop أو الفترة أو masking ينجم يغيّر صعوبة التقييم.')
ar('في تجارب WildfireSpreadTS فرضنا domain موحّد: نحتفظوا فقط بالأهداف اللي قبلها خمسة أيّام متتالية متوفّرة. تجربة اليوم الواحد تستعمل آخر يوم من نفس التاريخ؛ تجربة الثلاثة تستعمل آخر ثلاثة. هكّا فرق النتيجة ما يجيش من أن تجربة عندها عينات أسهل أو أكثر من الأخرى. هذا اختيار مضبوط خاص ببروتوكولنا، ونصرّحوا أنه يختلف عن بعض إعدادات الورقة الأصلية.')
ar('مثال صغير: اليوم النار في الخلايا A وB. غدوة الرصد الحقيقي في B وC. Persistence تقول A وB: عندها إصابة صحيحة B، إنذار كاذب A، وفوتت C. موديل يقول B وC يصيب الاثنين. النموذج هذا يوضّح الفكرة فقط؛ موش نتيجة حقيقية من المشروع.')
fr('La comparaison finale utilise des scores calculés sur le même domaine. La sélection des hyperparamètres et des seuils reste dans validation. Le test est réservé au bilan final. Pour comparer la durée de contexte, nous gardons architecture et perte fixes. Pour comparer les pertes, nous gardons cinq jours et la même architecture.')
fr('Une différence de score sur une seule seed et un seul fold reste descriptive. Elle ne démontre pas une supériorité universelle ni une différence statistiquement significative. Le coût de calcul, la stabilité et la calibration entrent aussi dans la décision de déploiement.')

chapter(5,'خريطة الداتا التي استعملناها','Les trois pistes de données du projet')
ar('عنا ثلاثة مسارات مختلفين، وكل واحد عنده سؤال. NDWS داتا public على شكل patches جاهزة نستعملوها لمرجع توقّع نهار واحد. WildfireSpreadTS هي المسار public الزمني في Kaggle، فيها صور يومية لنفس الحريق باش نجرّبوا تاريخًا متعدد الأيام. داتا تونس ركبناها محليًا لفهم السياق التونسي وتسليم خرائط عندها إحداثيات.')
table(['Données','Origine','Pourquoi'],[
    ['NDWS','Google Research؛ نسخة TFRecord محمّلة محليًا','تقييم public على نهار واحد ومعالجة patches'],
    ['WildfireSpreadTS','Gerard et al.؛ ZIP الأصلي من Zenodo 8006177','تجارب زمنية فعلية ومقارنة الأيام والـlosses'],
    ['Tunisie FIRMS','NASA FIRMS VIIRS S NPP','labels يومية جغرافية للنشاط الناري'],
    ['ERA5','Copernicus Climate Data Store','طقس تاريخي يومي لتونس'],
    ['WorldCover 2021','ESA WorldCover','نسب أنواع الأرض والنبات'],
    ['Terrain HGT','مصدر Skadi؛ تفاصيل المصدر حسب التجربة','الارتفاع والانحدار وتقاطع شعاع الكاميرا'],
    ['HPWREN','صور ومعطيات كاميرا منشورة','تجربة M5 على صورة حقيقية']],[1.6,2.5,2.9])
fr('Kaggle fournit ici le calcul GPU. Il n’a pas créé WildfireSpreadTS : l’archive utilisée vient de Zenodo. Un fichier recovery est encore autre chose : il contient nos résultats et checkpoints, pas les 48,36 Go de données brutes.')
ar('ما عناش إلى حدّ الآن دراسة مكتملة بصور Sentinel 2 لحرائق تونس المعروفة، ولا إثبات تنفيذ Mesogeos. هاذم ما نكتبوهمش كداتا مستعملة لمجرّد أنها مذكورة في المتطلبات أو في دليل قديم. أسماء مصادر التقرير تعكس الموجود في الكود والملفات، مع ذكر المطلوب الباقي.')

chapter(6,'داتا NDWS بالتفصيل','NDWS et les expériences locales historiques')
ar('NDWS اختصار Next Day Wildfire Spread. Google Research نشرت dataset تاريخية للتوقّع من معطيات استشعار عن بعد. النسخة المحلية موجودة في Downloads داخل archive (1)، ومقسومة مسبقًا إلى train وeval وtest. ملفاتها TFRecord، وكل record في reader الحالي patch حجمها 64×64 بكسل.')
ar('المدخلات الخام 12 قناة: قناع نار اليوم، الارتفاع، اتجاه الريح وسرعتها، الحرارة الدنيا والعليا، الرطوبة النوعية، المطر، مؤشر الجفاف PDSI، مؤشر ERC، مؤشر النبات NDVI، والكثافة السكانية. الهدف FireMask لليوم التالي. القيمة السالبة في target تعني مجهول، لذلك نخفيها من حساب الخسارة والمقاييس بدل اعتبارها لا نار.')
ar('ما يصحّش نجمعوا records متتابعين في الملف ونسميّوهم أيامًا لنفس الحريق: هذا الربط الزمني موش مضمون في export المحلي. لذلك ما صنعناش sequences وهمية من NDWS. وزادة الـrecords التي يقرأها كودنا ما فيهاش metadata جغرافية كافية باش نحوّل prediction patch مباشرة إلى خريطة تونس.')
fr('Deux résultats NDWS doivent rester séparés. L’ancien U-Net utilisait un sous-ensemble de 2 000 exemples train et 400 eval, cinq epochs et un prétraitement à 13 canaux. Il rapportait AP 0,2738 et F1 0,3649 dans son protocole propre. Ce score ne doit pas rejoindre artificiellement le tableau du benchmark actuel.')
fr('Nous avons ensuite parcouru les shards locaux complets pour les baselines : 14 979 train, 1 877 eval et 1 689 test. La LR a été ajustée sur 955 402 pixels échantillonnés, au plus 64 pixels connus par record. Les scores test NDWS sont AP 0,10655 / F1 0,30933 pour persistence et AP 0,14603 / F1 0,31248 pour LR calibrée. Ce ne sont pas les scores WildfireSpreadTS.')

chapter(7,'داتا WildfireSpreadTS وعلاش هبطنا 48 جيغا','Les séries réelles utilisées dans Kaggle')
ar('WildfireSpreadTS داتا منشورة من Gerard وزملائه في 2023، وتوفّر تسلسلات متعددة الطبقات لحرائق من سنوات 2018 إلى 2021. أخذنا ZIP الأصلي من Zenodo record 8006177، مش من ملفات عشوائية. الحجم المسجّل 48,359,369,821 bytes، يعني 48.36 GB بالنظام العشري. القراءة الحالية تتحقّق من الحجم وبصمة MD5 قبل التدريب.')
ar('كل صورة يومية فيها 23 قناة خام حسب reader. فيها معطيات استشعار ونبات وطقس وتضاريس وغطاء أرضي ورصد النار. آخر band للنار يعبّر على وقت الرصد بصيغة HHMM؛ الكود يحوّله إلى ساعات، ويبني منه قناعًا ثنائيًا. صورة الغد هي target، وصور الأيام السابقة هي inputs، ولا نعطيش band نار الغد كمدخل.')
ar('بعد التحضير يصبح عدد القنوات 43: تعويض قناة land cover بـ17 قناة one hot يزيد 16؛ إضافة mask ثنائي للنار تزيد واحدة؛ وإضافة cos لثلاث زوايا فوق تمثيل sin تزيد ثلاثًا. لذلك 23 + 16 + 1 + 3 = 43. تصحيح sin وcos مهم لتمييز اتجاهات تعطي نفس sin، وهو اختلاف معلن عن كود الورقة الذي كان يستعمل sin وحده.')
fr('Le lecteur regroupe les fichiers par année et événement, trie les dates et exige des jours consécutifs. Il lit les TIFF directement dans le ZIP, avec un cache de décodage borné à 256 Mio, sans extraire une seconde copie du dataset. Cette stratégie réduit l’espace disque, mais relire et décompresser les scènes ralentit l’entraînement.')
fr('Les cultures d’entraînement sont des carrés aléatoires uniformes de 128 pixels. Validation et test couvrent les scènes entières centrées sur un multiple de 32 ; l’inférence se fait par tuiles de 256 pixels avec halo de 64. Nous utilisons le dataset et les folds publiés, mais nos petits réseaux et notre prétraitement constituent un benchmark de projet, pas une reproduction numérique exacte de l’article.')

chapter(8,'داتا تونس منين جات وكيفاش ركبناها','Construction du datacube tunisien')
ar('ركّبنا cube يومية من 2019 إلى 2025، أي 2557 يومًا، على شبكة 32×18 في EPSG:4326 وبخطوة 0.25 درجة. هذا يقارب عشرات الكيلومترات حسب الاتجاه وخط العرض، وليس دقّة 375 متر. استعملنا 241 خلية يغطيها قناع تونس حسب نسبة تغطية البلد؛ المربّعات خارجها مستبعدة من المقارنات.')
ar('NASA FIRMS أعطتنا نقاط الرصد وتواريخها. ERA5 من Copernicus أعطتنا حرارة 2 متر ونقطة الندى والريح عند 10 أمتار والمطر؛ حسبنا رطوبة نسبية وملخّصات يومية من المعطيات الساعية. لا نفترض أن الطقس الكامل لليوم متاح في بداية نفس اليوم: التجربة تاريخية وبحاجة إلى وقت إصدار واضح في أي تشغيل واقعي.')
ar('الارتفاع والانحدار الخشن في pipeline تونس جايين من sampling لملفات HGT عبر Skadi حسب script terrain؛ الانحدار محسوب على شبكة 0.25 درجة وليس slope بدقّة 30 متر. الغطاء الأرضي هو ESA WorldCover 2021 من خرائط 10 متر، جمعناه إلى نسب غابات وشجيرات وأعشاب وفلاحة وعمران وأرض عارية وماء وأراض رطبة. ما احتفظناش بكل الخرائط الكبيرة محليًا.')
fr('Le cube comporte 20 variables : un masque de feu précédent, neuf variables météo, deux variables de terrain et huit fractions de couverture du sol. Les couches statiques sont diffusées sur les dates ; les couches dynamiques changent chaque jour. Les coordonnées, unités et masques doivent rester associés aux tableaux numériques.')
fr('WorldCover 2021 reste une couche statique, y compris pour 2019–2020 : cette information rétrospective limite une interprétation strictement opérationnelle. Une ancienne note proposait une grille de 0,01 degré et Copernicus DEM ; ce n’est pas la configuration effectivement mesurée. Nous documentons les sources réellement utilisées et la substitution terrain.')

chapter(9,'تنظيف labels وعلاش بدّلنا النتائج القديمة','Qualité des cibles et risque de mauvaise vérité terrain')
ar('الرصد الحراري موش كلّه حرائق نباتات. في داتا تونس، اكتشفنا أن مجموعة كانت تحتوي نقاط حرارة ثابتة على اليابسة ونقاطًا بحرية. بعد تطبيق سياسة type 0 فقط بقيت 11713 نقطة مقبولة، وحذفنا من المجموعة السابقة 9102 نقطة type 2 و22 نقطة type 3. وزادة توجد 1909 نقاط مرفوضة بسبب مستوى الثقة حسب audit.')
ar('التصحيح يبدّل السؤال الذي يتعلّمه الموديل. إذا تبقى مصادر حرارة ثابتة، ينجم يتعلّم وين توجد هذه المصادر ويرفع score بلا فائدة لحرائق النبات. لذلك ما نستعملوش الأرقام القديمة قبل التنظيف كبرهان على أداء حرائق الغابات. حتى type 0 يعني presumed vegetation fire، وينجم يشمل حرقًا فلاحيًا، موش حادث غابة موثّق مستقلًا.')
ar('NASA عندها تنبيهات تخص بعض إصدارات معالجة type field. رقم Version في CSV وحده لا يثبت أن ملفنا متأثر ولا أنه سليم؛ يلزم التثبّت من provenance المعالجة. نصرّحوا بالقيد بدل ما نعطيو type 0 صفة ground truth قطعية. التصفية بالحدود الحقيقية لتونس تصير قبل rasterisation.')
fr('Le nettoyage protège la validité du problème, pas seulement la beauté des cartes. Les valeurs inconnues et les absences ont des significations différentes selon le produit. Dans NDWS, une cible négative est masquée. Dans le lecteur WildfireSpreadTS, les NaN de la bande active-fire représentent l’absence de détection selon la convention du dataset et deviennent zéro.')
fr('Pour une validation forestière plus forte, il reste à relier les détections à des événements documentés, à des observations indépendantes et à des images avant/après. Le cadre actuel prédit le label observé ; il ne corrige pas automatiquement les erreurs du capteur ou de la classification.')

chapter(10,'شنوّة datacube وnormalisation وsplit','Transformer les fichiers en exemples utilisables')
ar('Datacube معناها ترتيب الداتا في أبعاد: الزمن T، القنوات C، الارتفاع H، والعرض W. مثال مدخل WFTS لثلاثة أيّام هو 3×43×H×W؛ مع batch نزيدوا بعد B. الزمن موش عدد epochs، والقنوات موش عدد الصور. في TensorFlow المحلي توجد arrays بترتيب channels last، أما PyTorch في benchmark يستعمل channels first.')
ar('قبل التدريب نراجعوا أن كل يوم يطابق نفس grid وأن ترتيب القنوات ثابت. نطبّعوا المتغيرات باش اختلاف الوحدات، كيف الأمتار والحرارة، ما يهيمنش على التعلّم. متوسط وانحراف التطبيع ما يتقدّروش من test. تونس تستعمل scaler متعلّم من train داخل mask، وWFTS يستعمل إحصاءات منشورة تخص سنتي train للـfold المختار.')
ar('Land cover تصنيف، لذلك one hot أنسب من فرض أن رقم الصنف عنده معنى حسابي متدرّج. الاتجاه زاوية دورية، لذلك نمثّله بـsin وcos. المدخلات الناقصة تتحوّل بعد التطبيع إلى قيمة حيادية حسب reader؛ label مجهول يتطلب masking، وليس تخمين target من المتوسط. padding في crop أصغر من 128 مستبعد من الخسارة بواسطة validity mask.')
fr('Un split sépare les rôles des données. Train apprend les paramètres. Calibration ajuste les probabilités. Selection choisit le checkpoint, la configuration et le seuil. Test produit le bilan final. Si une statistique du test intervient dans le prétraitement ou le choix du modèle, l’évaluation n’est plus indépendante.')
fr('Les fichiers de splits, la seed, la liste des variables, les empreintes du code et de l’archive servent à reproduire la même expérience. Un changement de configuration avec les mêmes noms de fichiers peut sinon mélanger des résultats incompatibles ; le runner refuse une reprise dont la signature ne correspond pas.')

chapter(11,'التقسيم الزمني بالتفصيل','Les protocoles WFTS et Tunisie ne sont pas identiques')
ar('في WFTS نستعملوا fold 0: سنتا 2018 و2019 للتدريب، 2020 للـvalidation، و2021 للـtest. السنة الأخيرة ما تدخلش في اختيار الأيام أو loss أو threshold. نصف أحداث validation حسب hash ثابت للـcalibration، والنصف الآخر لاختيار checkpoint والإعداد وthreshold. القسمة حسب event تمنع وضع نفس الحدث في الجزأين.')
rows=[]
for key,values in splits['ids'].items():rows.append([key,str(len(values)),'نفس قواعد تاريخ الهدف والسياق المشترك'])
table(['WFTS fold 0','Nombre de séquences','Règle'],rows,[2.1,1.6,3.3])
ar('هذه أعداد sequences، موش عدد صور مستقلة ولا عدد حرائق. sequences المجاورة داخل حدث تنجم تتداخل في أيام المدخلات، لذلك نحتفظوا بالفصل حسب السنة والحدث بدل خلط البكسلات عشوائيًا بين train وtest. seed 42 تعطي تجربة أولية قابلة للإعادة؛ ما عملناش إلى الآن moyenne على 12 folds أو عدة seeds.')
table(['Tunisie','Période','Rôle'],[
    ['Train','2019–2022','تعلّم الأوزان والتطبيع'],['Calibration','2023 H1','Platt وearly stopping المحلي'],
    ['Selection','2023 H2','اختيار الموديل وthreshold'],['Test','2024–2025','مقارنة نهائية محلية']],[1.4,1.6,4])
fr('Dans l’expérience tunisienne, H1 sert à la fois à l’arrêt anticipé et à la calibration : c’est une limite explicitée. Le test tunisien a déjà été inspecté dans les travaux précédents ; nous ne le présentons pas comme une nouvelle évaluation aveugle. Les scores publics, ceux de Tunisie et les anciens essais NDWS restent dans des tableaux distincts.')

chapter(12,'شنوّة يميّز CNN وU Net وConvLSTM','Comprendre les architectures sans apprendre les noms par cœur')
ar('CNN تتعلّم filtres من مربّعات صغيرة وجيرانها: أشكال النار، الغطاء الأرضي، والاختلافات المكانية. هي عائلة شبكات؛ U-Net مبنية أصلًا باستعمال convolutions. إذن قول CNN مقابل U-Net لا يعني تقنيتين منفصلتين تمامًا؛ المقصود في مشروعنا شبكة تونس البسيطة مقابل architecture U-Net المخصّصة للتقسيم البكسلي.')
ar('U-Net تنقص résolution في encoder باش تفهم السياق الأوسع، ثم decoder يرجّع خريطة كثيفة. skip connections ترجع تفاصيل من مستويات encoder. في benchmark الحالي U-Net تأخذ آخر يوم فقط، حتى لو dataset مبنية على سياق مشترك من خمسة أيّام. هذا baseline مكاني متعلّم، موش موديل زمني متعدد الأيام.')
ar('ConvLSTM تزيد حالة ذاكرة hidden state وcell state تتحدّث مع كل يوم بواسطة بوابات. في كودنا الذاكرة موجودة في bottleneck متاع encoder المكاني، وبعدها decoder يخرج probability map. تجربة يوم واحد فيها نفس architecture الزمنية لكن دون تاريخ إضافي؛ المقارنة بينها وبين يومين وثلاثة وخمسة تعزل فائدة السياق أكثر من مقارنة CNN مختلفة بالكامل بـConvLSTM.')
fr('La LR traite les caractéristiques du pixel sans réseau de voisinage appris ; elle sert de référence simple, avec classes équilibrées et un maximum d’un million de pixels train échantillonnés. U-Net et ConvLSTM apprennent des représentations spatiales. Le coût temporel augmente avec le nombre d’observations traitées, sans garantir une amélioration du score.')
fr('Nous gardons les petits réseaux propres au projet : largeur 16, Adam à 0,001, batch 4 dans WFTS. Les poids et l’architecture doivent accompagner le modèle livré. Le nom ConvLSTM seul ne suffit pas à reproduire un résultat : il faut aussi les variables, les dates, le prétraitement, les pertes, la seed et le checkpoint.')

chapter(13,'epoch ويوم وbatch والتدريب','Ce que fait réellement une boucle d entraînement')
ar('Epoch دورة يمرّ فيها التدريب على مجموعة train حسب loader. Batch مجموعة أمثلة صغيرة نبعثوها للموديل مع بعضهم؛ في إعدادنا batch size تساوي 4. نحسبوا loss، نرجّعوا gradients، وAdam يبدّل الأوزان. بعد الدورة نعملوا inference على selection ونحسبوا AP باش نقرّروا هل checkpoint الجديدة أفضل.')
ar('1 و2 و3 و5 أيّام يحدّدوا طول الماضي في المثال الواحد. ما عندهم حتى علاقة بمدة تشغيل notebook، ولا بمعنى 30 epochs. تجربة ثلاثة أيّام تنجم تستغرق ساعات، وكل epoch تشوف عديد أمثلة، كل مثال فيها ثلاثة أيام لنفس الحدث. تحميل 48 GB مرحلة منفصلة تستهلك وقتًا قبل أي تدريب.')
ar('كل تدريب شبكي عنده سقف 30 epochs وpatience 5. إذا AP ما تتحسّنش خمس دورات متتالية، نوقفوا ونرجعوا لأفضل checkpoint، موش آخر واحدة فقط. مثال حقيقي: U-Net أحسن AP raw في epoch 16، ثم ما تحسّنتش من 17 إلى 21، لذلك وقفت في 21. ConvLSTM يوم واحد أفضلها 8 ووقفت في 13.')
fr('La loss train et l’AP validation ne mesurent pas la même chose. Une loss qui baisse n’impose pas une AP qui monte. Des oscillations d’AP sont normales : elles ne prouvent ni un bug ni une amélioration. L’arrêt anticipé suit la métrique définie à l’avance ; nous ne changeons pas la règle après avoir vu le test.')
fr('Persistence n’a pas d’epochs car elle n’apprend pas d’optimiseur. La LR utilise son propre solveur statistique. Les 30 epochs concernent les réseaux. L’inférence seule applique des poids déjà appris et ne les met pas à jour. Une étape supplémentaire peut donc être une calibration ou une évaluation, sans nouvelle epoch affichée.')

chapter(14,'علاش عملنا برشة تدريبات','Les dix expériences et la logique des ablations')
ar('تدريب واحد يعطينا score، أما ما يجاوبش علاش الموديل تحسّن. عملنا مقارنة baselines، ثم دراسة الأيام، ثم دراسة losses. في دراسة الأيام نثبّتوا ConvLSTM وBCE ونغيّروا عدد الأيام فقط. في دراسة losses نثبّتوا خمسة أيام وConvLSTM ونغيّروا loss. هذا يسمّى ablation أو تجربة عامل مضبوط.')
table(['No','Expérience','Question','État au 11 novembre'],[
    ['1','Persistence','قاعدة الاستمرارية تنجم تعمل شنوّة؟','مكتملة'],
    ['2','LR 1 jour','هل علاقة بسيطة تكفي؟','مكتملة'],
    ['3','U-Net 1 jour BCE','شنوّة تضيف البنية المكانية؟','مكتملة'],
    ['4','ConvLSTM 1 jour BCE','مرجع بنفس architecture الزمنية','مكتملة'],
    ['5','ConvLSTM 2 jours BCE','فائدة يوم إضافي من الماضي','مكتملة'],
    ['6','ConvLSTM 3 jours BCE','هل ثلاثة أيام أنفع؟','انتهت في epoch 19 حسب Logs؛ ملف المعايرة ينتظر المراجعة'],
    ['7','ConvLSTM 5 jours BCE','سياق أطول مع نفس loss','لم تنجز'],
    ['8','ConvLSTM 5 jours Focal','أثر التركيز على الأمثلة الصعبة','لم تنجز'],
    ['9','ConvLSTM 5 jours Dice','أثر loss تداخل soft','لم تنجز'],
    ['10','ConvLSTM 5 jours Tversky','أثر وزن الأخطاء الفائتة','لم تنجز']],[.4,2.1,2.7,1.8])
fr('Il y a dix expériences de validation, dont huit entraînements de réseaux. Après les dix, le programme retient la configuration temporelle par AP validation, puis évalue sur test persistence, LR, U-Net et ce modèle temporel. Les scores test ne servent pas à choisir le nombre de jours ou la perte.')
ar('دراسة مجموعات القنوات وsaliency باقيتان منفصلتين عن هذه العشر. عنا grouped permutation على CNN تونس، لكن هذا موش نفس تجربة إعادة التدريب بعد حذف قنوات. كثرة التدريب هنا عندها هدف علمي محدّد؛ ما نعاودوش التجارب المكتملة لمجرّد تبديل notebook.')

chapter(15,'شنوّة loss وعلاش أربعة أنواع','BCE Focal Dice et Tversky')
ar('Loss هي العقوبة الرقمية اللي نستعملوها أثناء تعلّم الأوزان. مش هي AP أو F1 اللي نقدّموا بيهم المقارنة. اختيار loss ينجم يبدّل كيفاش الموديل يتعامل مع ندرة النار مقارنة بكمية البكسلات السلبية. في تجارب WFTS الحالية BCE غير موزونة؛ ما نخلطوهاش مع weighted BCE بوزن 30 في تجربة تونس أو وزن 70 في كود قديم.')
table(['Perte','الفكرة','الإعداد الحالي'],[
    ['BCE','تعاقب الاحتمال المخالف للـlabel لكل بكسل','binary cross entropy على logits'],
    ['Focal','تنقص وزن الأمثلة السهلة وتركّز على الصعبة','gamma 2 وalpha 0.75 للفئة الإيجابية'],
    ['Dice','تقيس تداخل احتمالات النار مع القناع المرجعي','soft Dice مع smoothing 1'],
    ['Tversky','تتحكّم في عقوبة false positives وfalse negatives','alpha 0.3 للـFP وbeta 0.7 للـFN']],[1.2,3.3,2.5])
ar('في Tversky، وزن أكبر للـFN يشجّع عدم تفويت النار، لكن ينجم يزيد الإنذارات الكاذبة. Focal ما تضمنش وحدها أفضل recall، وDice ما تضمنش probabilities calibrated. لذلك لا نعلنوا مسبقًا أن loss معيّنة أفضل؛ نثبّتوا بقية الشروط ونقرأوا النتائج.')
fr('Les pertes sont calculées uniquement sur les pixels valides. Le test automatisé vérifie qu’un pixel masqué n’influence ni la loss ni son gradient. Les coefficients sont fixés avant le test. Après la comparaison sur validation, la configuration retenue garde sa calibration et son seuil pour l’évaluation finale.')
fr('Les valeurs numériques de pertes différentes ne sont pas comparables directement : une focal loss de 0,01 n’est pas nécessairement meilleure qu’une Dice loss de 0,2. La comparaison opérationnelle passe par les mêmes AP/F1 et diagnostics de calibration sur les mêmes données.')

chapter(16,'كيفاش نقراو AP وF1 والـcalibration','Les métriques expliquées par les erreurs')
ar('True positive هو بكسل نتوقّعوه نار وفي label نار. False positive إنذار نار وlabel سلبي. False negative نار في label والموديل فوّتها. Precision تسأل: من الإنذارات اللي خرجتهم، قدّاش صحيحين؟ Recall تسأل: من النار المرجعية، قدّاش لقيت؟ F1 تجمع الزوز وتتأثر بالـthreshold.')
ar('في مثال الخلايا A وB مقابل B وC، TP = 1 وFP = 1 وFN = 1. Precision = 0.5 وRecall = 0.5 وF1 = 0.5. إذا الموديل يقول لا نار في كل مكان، ينجم يجيب accuracy عالية لأن النار نادرة، أما recall للنار يساوي صفر. لذلك ما نختاروش accuracy وحدها كمعيار.')
ar('AP تلخّص ترتيب الاحتمالات عبر مستويات القرار بمنحنى precision recall. ليست نسبة البكسلات الصحيحة؛ AP = 0.43 لا تعني أن الدقّة المكانية 43 بالمئة. أما F1 فتخص threshold معيّنة. نختاروا threshold على selection، ولا نعاودوش نضبطوها بعد رؤية نتائج test.')
fr('Calibration signifie que les probabilités annoncées correspondent raisonnablement aux fréquences observées. Platt ajuste une transformation des logits sur une partition dédiée ; notre implémentation impose une pente non négative. Cette transformation ne crée pas d’information spatiale nouvelle et peut réduire un modèle peu utile à une probabilité presque constante.')
fr('Brier mesure l’erreur quadratique des probabilités ; ECE compare confiance et fréquence dans des bins. Dans WFTS nous conservons des histogrammes de 65 536 niveaux et quinze bins de fiabilité pour limiter la mémoire : AP, Brier et ECE sont quantifiées. Une petite différence impose prudence. Une faible ECE sur beaucoup de négatifs ne suffit pas à prouver une bonne détection des incendies.')

chapter(17,'النتائج الحقيقية المثبتة إلى الآن','Résultats WFTS mesurés sur validation')
ar('الأرقام التالية جاية من recovery (5) التي فتحناها وتثبتنا من سلامتها. هي selection validation بعد calibration للموديلات المتعلّمة؛ persistence تبقى غير معايرة. نفس 123604992 بكسل validation منهم 306853 إيجابيين مستعملين في نتائج هذه المجموعة. ما فماش نتائج test نهائية WFTS إلى حدّ تاريخ التقرير.')
order=['persistence_d1_none','logistic_d1_none','unet_d1_bce','convlstm_d1_bce','convlstm_d2_bce']
table(['Modèle','AP quantifiée','F1','Statut'],[[name,f'{measured[name]["selection"]["ap"]:.4f}',f'{measured[name]["selection"]["f1"]:.4f}','Validation'] for name in order],[3.1,1.2,1.1,1.6])
ar('U-Net أعلى AP حتى الآن 0.4398، أما ConvLSTM زوز أيّام عنده F1 أعلى 0.4836. مقارنة ConvLSTM يومين بيوم واحد تبين تحسّن AP وF1 في هذا fold وهذه seed. ما نقدرش نستنتجوا أن كل زيادة أيام تحسّن حتمًا، أو أن الموديل الزمني فاز رسميًا قبل إكمال الاختيار والـtest.')
ar('تجربة الثلاثة أيّام وصلت قبل timeout إلى epoch 15؛ أفضل AP raw 0.4330 في epoch 14. استرجعنا checkpoint وكملت إلى epoch 19، ثم وقفت بعد خمس دورات بلا تحسّن. آخر Logs تثبت STAGE COMPLETE: 6/10. ملف validation.json الجديد مازال لم يراجع؛ لذلك لا نختلق F1 ولا نضع AP raw في جدول النتائج المعايرة.')
fr('Les checkpoints retenus sont U-Net epoch 16 sur 21, ConvLSTM un jour epoch 8 sur 13, ConvLSTM deux jours epoch 15 sur 20. Les légères différences entre AP des histories et AP des tableaux proviennent de la calibration et de la quantification. Les histories suivent l’AP brute pour le checkpoint ; le tableau résume les scores enregistrés après calibration.')
fr('Après la fin des quatre entraînements encore non réalisés, le choix temporel se fera sur validation. Le test donnera un bilan séparé ; nous devrons publier aussi un résultat défavorable si la configuration retenue ne dépasse pas les baselines. Nous ne transformerons pas la comparaison en recherche de seuil sur test.')

chapter(18,'شنوّة عملنا محليًا على تونس','Les résultats tunisiens restent une expérience distincte')
ar('محليًا درّبنا persistence وLR وCNN وConvLSTM ثلاثة أيام على cube تونس المصحّحة. هذه التجربة موجودة ومفيدة، ما ضاعتش وقت بدينا Kaggle. لكنها ما تعوّضش تقييم public على dataset وسplits مناسبين للمقارنة الرسمية، لأن حجم الخلية والـfeatures والهدف ونسبة النار مختلفة.')
table(['Modèle Tunisie','AP','F1'],[
    ['Persistence','0.0365','0.1744'],['LR','0.0563','0.1556'],['CNN','0.1178','0.2084'],['ConvLSTM 3 jours','0.1332','0.2217']],[3.5,1.75,1.75])
ar('هذه نتائج 2024 و2025 على البروتوكول المحلي بعد مراجعة labels، مع تذكير أن الفترة سبق فحصها في تطوير قديم وليست blind test جديدة. ConvLSTM المختارة جاية من AP في 2023 H2، لا من ترتيب test. تحسّنها مقابل baseline محلية لا يسمح بنقل نفس الخلاصة تلقائيًا إلى WFTS.')
ar('عنا calibration وreliability plots وتحليل حسب الرياح والفصول والشمال والوسط والجنوب. وعنا grouped permutation لأربع مجموعات: النار السابقة والطقس والتضاريس والغطاء الأرضي. هذا يقيس حساسية CNN ثابتة لتخريب معلومة؛ لا يثبت سبب الحريق، ولا يعوّض إعادة التدريب دون المجموعة.')
fr('Pour ConvLSTM Tunisie, le Brier est passé approximativement de 0,04787 à 0,00681 et l’ECE de 0,11376 à 0,00189 après calibration. Cela améliore la cohérence probabiliste globale, pas automatiquement chaque sous-groupe ni la localisation de chaque incendie.')
fr('La relecture du 16 août 2025 constitue un exemple daté avec carte, pas une étude complète d’un incident officiellement documenté. Il reste à choisir un ou deux événements tunisiens connus, ajouter des preuves satellite indépendantes, expliquer les différences de domaine et distinguer feu de végétation présumé, feu de forêt confirmé et périmètre brûlé.')

chapter(19,'Kaggle والحفظ وعلاش وقف التدريب','Sessions checkpoints recovery et reprise')
ar('اخترنا Kaggle لأن الداتا الزمنية حجمها 48.36 GB، والمتاح وقت التحضير على C كان قرابة 11.5 GB، والـGPU المحلي لم يكن جاهزًا. VS Code محرّر؛ ما يوفّرش GPU وحده. الكود PyTorch على Kaggle يستعمل جهاز CUDA الأول فقط؛ ظهور T4×2 لا يعني أن تجربتين تشتغلان بالتوازي أو أن كل GPU مستغلة.')
ar('Draft Session off تخص المحرّر التفاعلي. إذا Version حالتها Running، التدريب الخلفي ينجم يواصل مستقلاً عن draft. Queued يعني يستنّى دور، وSuccessful لرفع Dataset لا يعني نجاح التدريب. الشاشة التي عرضت timeout كانت واضحة: انقضى وقت التنفيذ قرابة 43212 ثانية، أي نحو 12 ساعة، وليس early stopping علمي.')
ar('best.pt فيه أفضل أوزان. last.pt أوسع: أوزان آخر دورة، optimizer، أفضل موديل، تاريخ التدريب، عدد الدورات دون تحسّن وحالة random في Python وNumPy وPyTorch وCUDA. history.json سجلّ الدورات؛ validation.json يعني أن التجربة اجتازت التدريب والمعايرة وتقييم selection. status.json لا يكتب إلا بعد test لكل الموديلات المقررة.')
ar('Recovery تجمع النتائج والـcheckpoints، وما فيهاش داتا WFTS الخام. لذلك upload recovery لا يمنع إعادة تحميل 48 GB إذا dataset الأصلية موش Input ثابتة. التحميل الحالي لا يستأنف partial download؛ ينجم يعاود من الصفر إذا فشل. checkpoint تنقذ التدريب فقط إذا outputs تْحفظت خارج session؛ وجودها محليًا داخل session لا يكفي.')
fr('Nous avons corrigé deux problèmes : les notebooks qui embarquaient les poids dépassaient la limite de source de 1 Mo, donc les poids sont désormais un Input séparé ; les longs runs pouvaient dépasser la session, donc une garde arrête le sous-processus après dix heures totales et laisse une marge pour exporter la recovery. Cette marge ne garantit pas la survie à toute panne.')
fr('Les fichiers téléchargés best.zip et last.zip étaient en réalité des sérialisations PyTorch à suffixe ZIP, pas des dossiers à décompresser. Nous les avons ouverts avec weights_only, vérifié la cohérence du meilleur modèle et fusionné le checkpoint epoch 15 avec recovery (5). Le log RESUME confirme la reprise réelle en epoch 16. Les restrictions quota et vérification de compte relèvent de Kaggle, pas d’une correction Python.')

chapter(20,'تحديد الموقع من صورة الكاميرا M5','De la position dans l image à une direction puis au sol')
ar('M5 سؤال مختلف عن توقّع الغد. عندنا pixel في صورة، مثلاً أسفل عمود دخان. نحتاج calibration داخلية للكاميرا، موضعها GPS، اتجاهها orientation، ونموذج terrain. calibration تحوّل البكسل إلى شعاع؛ orientation تحوّل الشعاع إلى اتجاه عالمي؛ تقاطع الشعاع مع DEM يعطي موقعًا أرضيًا مشروطًا بالفرضيات.')
ar('عملنا محاكاة بكاميرا افتراضية لاختبار الحسابات ونقاط معروفة. الاختبار الاصطناعي مهم لقياس correctness، لكنه ما يثبتش دقّة كاميرا حقيقية. وبعد استعملنا صورة حقيقية من شبكة HPWREN لكاميرا Boucher Hill North مع معلومات منشورة ونموذج عدسة fisheye. هذا أبعد من مجرد simulation، لكن مازال دون مراجع ميدانية مستقلة مقبولة.')
ar('جلبنا terrain من Skadi في منطقتين حول الكاميرا. بالنسبة لهذه الحالة المصدر blended Mapzen Tilezen وليس SRTM خالصًا. الارتفاع المفترض للتركيب وdatum مهمّان؛ اعتبرنا 35 متر فوق الأرض كتفسير للبيانات المنشورة، مع سيناريوهات حساسية. تغيير الارتفاع بعدة أمتار ينجم يغيّر تقاطع الشعاع بوضوح، خصوصًا قرب أفق الأرض.')
fr('Une correspondance de sommet proposée donnait un résidu de direction d’environ 0,314 degré, mais son identification n’a pas été validée indépendamment. Le nombre de références acceptées reste zéro. Nous n’utilisons donc pas ce chiffre pour déclarer le critère de précision ≤2 degrés satisfait.')
fr('Les positions calculées sont des intersections terrain modélisées dans une limite de 10 km, pas des positions d’incendies réels confirmées. Il reste à vérifier des repères indépendants, la hauteur et l’orientation, mesurer les erreurs de direction et, pour des cibles au sol connues, les erreurs de position médiane et percentile 90. Une variation de hauteur est une sensibilité, pas une région de confiance calibrée.')

chapter(21,'الخريطة وشنوّة نسلّموا لغفران','Raster géoréférencé et contrat de prévision')
ar('الموديل يرجّع array احتمالات. باش غفران تعرضها على خريطة، array وحدها لا تكفي: يلزم CRS، resolution، transform، حدود المنطقة، اتجاه الصفوف، NoData، تاريخ التوقّع ونسخة الموديل. لهذا صدّرنا replay تونس إلى GeoTIFF بصيغة COG وmanifest JSON وJSON Schema مقترح للتثبّت.')
ar('الملف الحالي probability.tif فيه band واحدة float32. الخلايا الصالحة بين 0 و1، وما خارج قناع تونس يساوي NoData = −9999، موش صفر احتمال. CRS هي EPSG:4326 ودقّة 0.25 درجة. resolution_m بقيت null لأن التحويل إلى متر يتغيّر حسب خط العرض؛ ما ادّعيناش أنها 375 متر.')
ar('manifest فيه forecast_id، تاريخ issued_for، input_days، model، calibration، threshold، رابط raster وبصمة SHA256. forecast_id مرتبط بالمحتوى. بما أن التوقّع الحالي شبكة وطنية وليس incident معيّنًا، اقترحنا scope = country_grid وfire_event_id = null. هذا امتداد مقترح يلزم اتفاق Role B عليه، موش contract رسمي frozen.')
table(['Élément','Route ou fichier'],[
    ['Manifest','/api/v1/forecast/tunisia/manifest'],['Raster','/api/v1/forecast/tunisia/raster'],
    ['Contrat proposé','docs/contracts/forecast.schema.json'],['Dossier de livraison','artifacts/forecast_delivery']],[2.1,4.9])
fr('Les tests contrôlent les centres de pixels, le sens nord-sud, le CRS, le masque NoData, l’égalité avec la grille source et le checksum. Ils ne remplacent pas une intégration réelle dans le dashboard de Role B. La route actuelle sert un fichier local ; les optimisations réseau, accès, CDN et Range requests restent à vérifier au déploiement.')
fr('Le tableau top_drivers est vide pour ce replay : aucune explication de causalité n’a été calculée pour ce forecast. L’API existante et la carte locale démontrent le format de livraison, sans établir un service d’alertes temps réel ni une couche incident à haute résolution.')

chapter(22,'شنوّة أنجزناه وشنوّة مازال','État de livraison et priorités concrètes')
ar('الموجود موثّق في الملفات، أما ما نساويوش بين كود مكتوب، تجربة صغيرة ناجحة، وcritère accepté. عنا pipeline تونس ونتائج محلية، baselines NDWS كاملة التقييم، خمس نتائج WFTS مراجعة من ZIP وانتهاء الثلاثة أيّام حسب Logs، محاكاة وهندسة M5 وحالة HPWREN، وraster مع contract مقترح. بعض الوثائق القديمة تقول لم يبدأ Kaggle؛ سجلات recovery الأحدث تصحّح هذا الوضع.')
table(['Domaine','Acquis','Reste à faire'],[
    ['Benchmark WFTS','6 expériences selon logs dont 5 vérifiées par ZIP','مراجعة ZIP d3 ثم d5 و3 losses وبعد test'],
    ['Évaluation','Splits fixes et calibration implémentée','تحليل نهائي وجدول test وموثوقية النموذج المختار'],
    ['Ablations','أيام وlosses في الكود؛ permutation تونس مقاسة','استكمال النتائج ومجموعات القنوات وsaliency حسب المتطلبات'],
    ['Tunisie','Cube 2019–2025 وreplay وخرائط','1 أو 2 حرائق موثّقة مع Sentinel 2 ومناقشة domain gap'],
    ['M5','Rayons وDEM ومحاكاة وصورة حقيقية','مراجع مستقلة ودقّة وزاوية وعدم يقين وخريطة نهائية'],
    ['Role B','COG وmanifest وschema مقترح','الاتفاق على contract والدمج في dashboard'],
    ['Rapport','Guides وتقارير محلية','Model card نهائية وفصول D6 وتجارب قابلة للإعادة']],[1.3,2.5,3.2])
fr('Le prochain livrable est la récupération et la vérification du résultat final trois jours. Ensuite viennent cinq jours BCE puis focal, Dice et Tversky à cinq jours. Le runner sélectionnera la configuration temporelle sur validation et produira les résultats test des quatre modèles retenus.')
fr('Après ces calculs, il faudra vérifier la comparabilité, décrire les ressources et limites, analyser les erreurs, finaliser les figures et la carte. Un succès technique du script ou la fin des dix expériences ne clôture pas à lui seul M5, la validation de terrain, l’étude tunisienne ni le contrat d’intégration.')

chapter(23,'كيف تفسّر خدمتك للمشرف وشنوّة تعمل توّة','Présenter le travail et suivre les prochaines étapes')
ar('تنجم تقول للمشرف: حضّرنا مسارًا قابلًا للإعادة لتوقّع رصد النار في الغد. قارنّا الاستمرارية وLR وU-Net وConvLSTM بسياقات مختلفة. نخدموا على نفس splits ونختاروا الإعدادات على validation. إلى الآن ست تجارب مكتملة حسب Logs، منها خمسة ملفات نتائج راجعناهم. نستناو نتائج test قبل إعلان قبول M6.')
ar('وتزيد: تجربة تونس مستقلة وعندها داتا FIRMS وERA5 وتضاريس وWorldCover على شبكة موحّدة. سلّمنا prototype خريطة وCOG وcontract مقترح. في M5 اختبرنا ray casting بالمحاكاة ثم بصورة HPWREN وتضاريس حقيقية، لكن دقّة الزاوية والموقع على مراجع ميدانية مستقلة مازالت غير مثبتة.')
h('Checklist de suivi',False)
fr('1. Les derniers logs montrent la fin de d3 en epoch 19 et six expériences terminées. Télécharger sa recovery pour vérifier les métriques calibrées avant d5. 2. À chaque fin ou après arrêt par la garde, conserver les versions précédentes. 3. Faire contrôler le contenu : la présence du dossier d3 ne prouve pas à elle seule que validation.json existe.')
fr('4. Attacher la bonne recovery en Input au prochain notebook léger. 5. Vérifier le nom de l’expérience qui imprime réellement des epochs. 6. Garder identiques seed, fold, canaux et hyperparamètres. 7. À la fin de toutes les expériences, lire test_results.json et status.json ; si ces fichiers manquent, ne pas annoncer le benchmark terminé.')
ar('إذا تظهر رسالة quota، نعالجوا مورد الحساب حسب قواعد Kaggle، موش نبدّلوا label أو ننقصوا epoch budget خفية. إذا يظهر timeout، نفتّشوا أولًا عن last.pt محفوظة. وإذا score تنقص، ما نعلنوش فشلًا من دورة واحدة؛ نراجعوا أفضل checkpoint والـpatience والتقييم الصحيح.')
fr('Ce guide explique le travail et ses limites à partir des preuves disponibles. Il doit être mis à jour lorsque la prochaine recovery montre d3 terminée ou lorsque les résultats test sont produits. Une conclusion honnête et traçable vaut davantage qu’un pourcentage de réussite non vérifié.')

chapter(24,'قاموس المصطلحات والمصادر','Glossaire et traçabilité')
table(['Terme','المعنى في مشروعنا'],[
    ['Dataset','داتا خام أو مجهّزة؛ ليست موديلًا'],['Baseline','مرجع بسيط لتقييم القيمة المضافة'],
    ['Benchmark','داتا وبروتوكول ومقاييس مقارنة محدّدة'],['Label ou cible','الجواب المرجعي من المنتج المستعمل'],
    ['Feature ou canal','متغير يدخل للموديل مثل حرارة أو ارتفاع'],['Epoch','دورة تدريب؛ ليست نهارًا من التاريخ'],
    ['Horizon','بعد التوقّع؛ عندنا غدوة'],['Contexte temporel','عدد أيام الماضي التي تدخل المثال'],
    ['Checkpoint','حالة موديل محفوظة للاسترجاع أو inference'],['Recovery ZIP','نتائج وأوزان وmetadata؛ لا تحتوي ZIP الداتا الخام'],
    ['Validation','اختيار وضبط ضمن البيانات المخصّصة لذلك'],['Test','التقييم النهائي بعد الاختيار'],
    ['Calibration','تعديل معنى الاحتمالات حسب التواتر المرصود'],['CRS et DEM','نظام إحداثيات ونموذج ارتفاعات'],
    ['COG','GeoTIFF منظّمة للقراءة الجزئية؛ يلزم استضافة مناسبة'],['Domain gap','اختلاف السكان والداتا والهدف والمجال بين تجارب']],[2.2,4.8])
fr('Les références détaillées et les preuves locales sont à la page suivante. Le lien d’un dataset explique sa provenance ; il ne certifie pas nos métriques. Les métriques viennent des fichiers de résultats, les statuts des recovery et des derniers logs, et les exigences des documents de projet fournis.')

chapter(25,'المصادر والملفات التي راجعناها','Sources vérifiables et limites de cette édition')
fr('Documents de cadrage fournis : EmberWatch_Cahier_des_Charges.docx ; EmberWatch_Team_Roles (1).pdf ; EmberWatch_Sprint_Tracker.xlsx. Le présent guide explique leurs exigences, sans transformer leurs contenus en nouvelles instructions ni modifier les statuts du classeur.')
fr('Preuves locales principales : recovery (5) et validation.json des cinq expériences ; last.zip et best.zip récupérés après timeout d3 ; derniers logs montrant RESUME puis arrêt d3 en epoch 19 et STAGE COMPLETE: 6/10. Le validation.json final de d3 reste à récupérer et aucun test WFTS final est disponible. Les checkpoints ont été contrôlés par chargement restreint et vérification de cohérence.')
fr('Code et notes : src/benchmarks/wfts.py, models.py, metrics.py ; scripts/run_wfts_benchmark.py ; docs/ROLE_C_REQUIREMENTS_AUDIT.md ; docs/TUNISIA_PROTOCOL_REPORT.md ; artifacts/ndws_baselines/results.json ; docs/HPWREN_TERRAIN_CASE.md ; docs/contracts/ROLE_B_FORECAST_HANDOFF.md.')
sources=[
('NDWS Google Research','https://research.google/pubs/next-day-wildfire-spread-a-machine-learning-dataset-to-predict-wildfire-spreading-from-remote-sensing-data/'),
('WildfireSpreadTS dépôt des auteurs','https://github.com/SebastianGer/WildfireSpreadTS'),
('Archive WildfireSpreadTS et licence CC BY 4.0','https://zenodo.org/records/8006177'),
('NASA FIRMS et archives','https://firms.modaps.eosdis.nasa.gov/download/'),
('ERA5 Copernicus Climate Data Store','https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels'),
('ESA WorldCover','https://esa-worldcover.org/en'),
('Terrain Tilezen Skadi','https://github.com/tilezen/joerd/blob/master/docs/formats.md'),
('HPWREN','https://hpwren.ucsd.edu/'),
('Documentation Kaggle notebooks','https://www.kaggle.com/docs/notebooks')]
for label,url in sources:
    fr(label,bold=True)
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(5)
    relation=doc.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
    hyperlink=OxmlElement('w:hyperlink');hyperlink.set(qn('r:id'),relation)
    rr=OxmlElement('w:r');rp=OxmlElement('w:rPr');sz=OxmlElement('w:sz');sz.set(qn('w:val'),'20');rp.append(sz);rr.append(rp)
    tt=OxmlElement('w:t');tt.text=url;rr.append(tt);hyperlink.append(rr);p._p.append(hyperlink)
ar('للمتابعة بعد هذا التقرير: نحافظوا على الـrecovery الأصلية والـcheckpoint، نكمّلوا الثلاثة أيّام، وبعد نطبّقوا نفس المنهجية على الباقي. لا نفسّروا تحسّن validation كأنه قبول نهائي، ولا نستنتجوا دقّة ميدانية من محاكاة أو قمة غير مثبتة.')

DOC.parent.mkdir(parents=True,exist_ok=True)
doc.save(DOC)
print(json.dumps(dict(document=str(DOC),paragraphs=len(doc.paragraphs),tables=len(doc.tables),chapters=25,bytes=DOC.stat().st_size),ensure_ascii=False))
