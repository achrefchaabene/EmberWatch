from pathlib import Path
import re
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
doc=Document();section=doc.sections[0];section.page_width=Cm(21);section.page_height=Cm(29.7)
section.top_margin=Cm(1.8);section.bottom_margin=Cm(1.8);section.left_margin=Cm(2);section.right_margin=Cm(2)
for name,size in [('Normal',12),('Title',23),('Heading 1',16),('Heading 2',13)]:
 style=doc.styles[name];style.font.name='Arial';style.font.size=Pt(size);style.font.color.rgb=RGBColor(0,0,0)
 style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:cs'),'Arial')
 style.paragraph_format.space_after=Pt(7);style.paragraph_format.line_spacing=1.15
 if name in ['Title','Heading 1','Heading 2']:style.paragraph_format.keep_with_next=True

def rtl(p):
 text=p.text;p.clear()
 p.alignment=WD_ALIGN_PARAGRAPH.LEFT
 prop=p._p.get_or_add_pPr();b=OxmlElement('w:bidi');b.set(qn('w:val'),'1');prop.append(b)
 pattern=r'([A-Za-z][A-Za-z0-9]*(?:[ .|×/-]+[A-Za-z0-9]+)*|[0-9]+(?:[.,][0-9]+)*)'
 for part in re.split(pattern,text):
  if not part:continue
  latin=bool(re.fullmatch(pattern,part))
  r=p.add_run(('\u200e'+part+'\u200e') if latin else part)
  r.font.rtl=not latin
  rp=r._r.get_or_add_rPr();f=rp.get_or_add_rFonts()
  for kind in ['cs','ascii','hAnsi']:f.set(qn('w:'+kind),'Arial')
  size=OxmlElement('w:szCs');size.set(qn('w:val'),str(int((p.style.font.size.pt if p.style.font.size else 12)*2)));rp.append(size)
  lang=OxmlElement('w:lang');lang.set(qn('w:bidi'),'ar-TN');rp.append(lang)
 return p

def para(text,style=None):return rtl(doc.add_paragraph(text,style))
def heading(text):para(text,'Heading 1')
def bullet(text):
 p=para('•  '+text);p.paragraph_format.right_indent=Cm(.25);p.paragraph_format.space_after=Pt(5)

def page(title):doc.add_page_break();heading(title)

def table(rows,widths):
 t=doc.add_table(rows=1,cols=len(rows[0]));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 prop=t._tbl.tblPr;bidi=OxmlElement('w:bidiVisual');prop.append(bidi)
 borders=OxmlElement('w:tblBorders')
 for name in ['top','left','bottom','right','insideH','insideV']:
  b=OxmlElement('w:'+name);b.set(qn('w:val'),'single');b.set(qn('w:sz'),'5');b.set(qn('w:color'),'D9D9D9');borders.append(b)
 prop.append(borders)
 for i,values in enumerate(rows):
  cells=t.rows[0].cells if i==0 else t.add_row().cells
  for j,text in enumerate(values):
   cells[j].width=Cm(widths[j]);cells[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   cells[j].text=text;p=cells[j].paragraphs[0];rtl(p)
   if j:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
   p.paragraph_format.space_before=Pt(5);p.paragraph_format.space_after=Pt(5)
   cellprop=cells[j]._tc.get_or_add_tcPr();shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'21394F' if i==0 else ('F2F5F7' if i%2 else 'FFFFFF'));cellprop.append(shade)
   margins=OxmlElement('w:tcMar')
   for side in ['top','bottom','left','right']:
    e=OxmlElement('w:'+side);e.set(qn('w:w'),'100');e.set(qn('w:type'),'dxa');margins.append(e)
   cellprop.append(margins)
   for r in p.runs:
    r.font.size=Pt(11);r.bold=i==0
    if i==0:r.font.color.rgb=RGBColor(255,255,255)
  if i==0:t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
 return t

para('تقرير تقدم الدور الجغرافي والتوقّعات','Title')
para('مشروع إمبر ووتش والدور الجغرافي والتوقّعات')
para('تاريخ التقرير السادس من نوفمبر سنة 2026')
para('هذا التقرير يفسّر بالعربي ما أنجزناه في تجهيز الداتا وتوقّع الحرائق وتحديد الموقع من صور الكاميرات. النموذج الأولي يعمل تقنيًّا، لكن نتائجه مازالت محدودة ودقّته الميدانية لم تُثبت بعد. الهدف هو فهم الموجود حاليًّا وما يلزم قبل التسليم النهائي.')
heading('دورك في المشروع')
para('دورك هو جمع داتا الحرائق والطقس والتضاريس، توحيدها جغرافيًّا وزمنيًّا، ثم تدريب موديل يتوقّع وجود رصد للنار في اليوم التالي. وتشمل خدمتك كذلك تحديد موقع أرضي انطلاقًا من نقطة داخل صورة كاميرا، وتسليم النتائج لجزء المنصّة والخريطة.')
heading('الداتا التي حضّرناها')
para('حضّرنا داتا تونس من 2019 إلى 2025، أي 2557 يومًا. جمعنا نقاط NASA FIRMS والطقس من ERA5، مع الارتفاع والانحدار والغطاء الأرضي مثل الغابات والأعشاب والفلاحة والعمران والماء. وُضعت الطبقات على شبكة واحدة، وتستعمل المقارنات نفس 241 خلية داخل قناع تونس.')
para('اكتشفنا أن الداتا تحتوي نقاط حرارة ثابتة ورصدًا فوق الماء. حذفنا 9124 نقطة من هذه الأنواع، وبقيت 11713 نقطة مصنّفة كحرائق نباتات مفترضة. هذا التصنيف قد يشمل الحرق الفلاحي؛ لذلك لا نعتبر كل نقطة حريق غابة مؤكّدًا. النتائج القديمة قبل التصحيح لا تصلح لإثبات أداء حرائق النباتات.')
heading('الموديلات والنتائج المعتمدة')
para('قارنّا الموديلات بطريقة الاستمرار البسيطة التي تفترض أن نار اليوم تبقى في نفس الخلايا غدًا. موديل ConvLSTM يستعمل ثلاثة أيام متتالية، واختير بالاعتماد على نتائج سنة 2023.')
table([['الموديل','AP','F1'],['Persistence','0.0365','0.1744'],['Logistic Regression','0.0563','0.1556'],['CNN','0.1178','0.2084'],['ConvLSTM','0.1332','0.2217']],[8,4,4])
para('كل النتائج أعلاه محسوبة على نفس تواريخ الاختبار ونفس قناع تونس، بعد تصحيح أنواع الرصد في الداتا.')

page('فهم النتائج وطريقة عرض التوقّعات')
heading('ماذا تعني الأرقام')
para('مقياس AP يبيّن قدرة الموديل على ترتيب الخلايا الإيجابية قبل السلبية عبر عتبات مختلفة. ومقياس F1 يوازن بين اكتشاف النار وصحّة الإنذارات. القيم الأعلى أفضل، لكن أي مقياس منفرد لا يكفي للحكم على جاهزية النظام.')
para('الـConvLSTM تحسّن على طريقة الاستمرار في هذه المقارنة. لكن الاسترجاع، أي نسبة الخلايا الإيجابية التي اكتشفها، يبلغ نحو 22 بالمائة فقط. هذا يعني أنه مازال يفوّت أغلب الحالات. ونسبة صحة الإنذارات في الاختبار نحو 22.3 بالمائة، لذلك مازالت الإنذارات الغالطة كثيرة.')
heading('كيف ثبّتنا التقييم')
bullet('التدريب من 2019 إلى 2022، ومعايرة الاحتمالات في النصف الأول من 2023، واختيار العتبة والموديل في النصف الثاني من 2023.')
bullet('الاختبار على 2024 و2025. استبعدنا الأمثلة التي يدخل هدفها الخاص باليوم التالي في الفترة الزمنية الموالية، وحسبنا التطبيع من داتا التدريب فقط.')
bullet('فترة 2024 و2025 سبق الاطّلاع على نتائجها أثناء التطوير. لذلك هذه مقارنة تطوير وليست اختبارًا أعمى جديدًا. يلزم لاحقًا مصدر مستقل أو فترة لم تُستعمل من قبل.')
heading('معايرة الاحتمالات وتحليل الأخطاء')
para('عدّلنا الاحتمالات لتكون أقرب إلى تكرار الرصد الفعلي. تحسّن مقياس Brier للـConvLSTM من 0.0479 إلى 0.0068، والقيمة الأصغر أفضل. هذا لا يعني أن مشكلة الحالات المفقودة اختفت، ولا يضمن معايرة صحيحة في كل منطقة وموسم.')
para('حلّلنا الأخطاء حسب الريح والموسم والمنطقة وعدد خلايا النار الحالية. واختبرنا حساسية الـCNN لمجموعات المدخلات، مثل النار السابقة والطقس والتضاريس والغطاء الأرضي. هذه الحساسية لا تثبت علاقة سببية.')
heading('ما الذي تعرضه الخريطة')
para('الخريطة تعرض توقّعًا تاريخيًّا بإحداثيات واضحة، مع الاحتمالات والخلايا التي تتجاوز العتبة المختارة. توجد ملفات JSON وGeoJSON وواجهة API لتحضير الربط مع الجزء B.')
para('حجم الخلية يقارب 25 كيلومترًا. التوقّع يخص وجود رصد داخل منطقة كبيرة في اليوم التالي، ولا يعطي حدود انتشار حريق بالمتر. والنظام الحالي غير مربوط بتدفّق داتا حيّ لإصدار توقّعات تشغيلية لغدٍ.')

page('تحديد الموقع من الكاميرا والمنجز المتبقي')
heading('من الكاميرا الافتراضية إلى صورة حقيقية')
para('بدأنا بمحاكاة تحتوي 23 هدفًا أرضيًّا معروفًا. الحسابات المثالية رجّعت مواقعها بخطأ عددي شبه صفر. ومع أخطاء مفترضة في البكسل واتجاه الكاميرا وارتفاعها، بلغ متوسط خطأ الموقع نحو 58.6 مترًا. هذه تجربة افتراضية وليست إثباتًا للدقّة في الواقع.')
para('بعد ذلك أخذنا صورة حقيقية من كاميرا Boucher Hill North التابعة لـHPWREN في California. الصورة أصلية بدقّة 3072 في 2048 بكسل، ومؤرّخة في 5 أكتوبر 2026، الساعة 13 و30 دقيقة بالتوقيت المحلي PDT. استعملنا معطيات الموقع وتصحيح العدسة المنشورين؛ صلاحية المعايرة التاريخية لهذه اللقطة مازالت تستحق التثبّت.')
heading('كيف نحسب الموقع الأرضي')
para('عند اختيار نقطة في الصورة، نحسب اتجاهها الأفقي وزاوية ارتفاعها. نمدّ شعاعًا من الكاميرا ونبحث عن تقاطعه مع تضاريس حقيقية مخزّنة في نموذج ارتفاعات DEM. إذا وجدنا تقاطعًا داخل 10 كيلومترات، نخرج إحداثيات أرضية محسوبة. وإذا لم نجد، نرجع نتيجة واضحة دون اختراع موقع.')
para('ربطنا زوز ملفات تضاريس محلية، بارتفاعات مرجعها EGM96. الارتفاع المفترض للكاميرا هو ارتفاع الأرض في الـDEM مع إضافة 35 مترًا حسب تفسير ارتفاع التركيب المنشور. هذه الفرضية غير مثبتة بقياس مستقل. مثال من الصورة أعطى تقاطعًا على مسافة 1.88 كيلومتر، لكنه ليس موقع حريق معروفًا أثبتنا صحّته.')
heading('ما الذي لم نثبته بعد')
para('علّمنا مرشّحًا لقمة San Jacinto، لكن تطابقه مع نقطة الصورة مازال غير مؤكّد ولم يدخل في نتيجة الدقّة المعتمدة. عدد المراجع المقبولة حاليًّا هو صفر، ولا نعلن تحقيق خطأ اتجاه أقل من درجتين.')
para('حساسية الارتفاع مهمّة: في أحد الأمثلة، تغيّرت مسافة التقاطع من قرابة 392 مترًا إلى 1007 أمتار عند تغيير الارتفاع المفترض من ناقص 5 أمتار إلى زائد 5 أمتار. هذه سيناريوهات حساسية وليست مجال ثقة إحصائيًّا، والصفحة تعرض تنبيهًا عند التغيّر الكبير.')
heading('ما يلزم قبل التسليم النهائي')
bullet('تأكيد معالم واضحة في الصورة ومواقعها المرجعية، مع فصل نقاط ضبط الكاميرا عن نقاط اختبارها.')
bullet('تثبيت ارتفاع التركيب وصلاحية المعايرة، ثم قياس خطأ الاتجاه والموقع على نقاط حقيقية مستقلة.')
bullet('تجربة حريق مؤرّخ له موقع مرجعي، وتحسين أداء التوقّع، وتثبيت الربط مع لوحة العرض للجزء B.')
para('نجح 22 اختبارًا آليًّا مع اختبارات سلوك الصفحات والتصدير. هذا يثبت سلوك الكود في الحالات المختبرة، ولا يعوّض التحقّق الميداني. يمكن تقديم العمل كنموذج أولي متكامل تقنيًّا مع حدود واضحة، وليس نظامًا مثبت الدقّة لتحديد الحرائق في الواقع.')

footer=section.footer.paragraphs[0];rtl(footer);footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=footer.add_run('EmberWatch  |  ');r.font.size=Pt(9)
f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');footer._p.append(f)
for st in doc.styles:
 for border in list(st.element.iter(qn('w:pBdr'))):border.getparent().remove(border)

doc.core_properties.title='تقرير تقدم الدور الجغرافي والتوقعات في مشروع EmberWatch'
doc.core_properties.author='Achref';doc.core_properties.subject='شرح عربي للمنجز والنتائج والحدود والخطوات المتبقية'
output=ROOT/'docs/EmberWatch_Role_C_Report_AR.docx';doc.save(output);print(output)
