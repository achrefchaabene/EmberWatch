"""Prepare truthful demo chapters, local presentation and synthetic narration."""
import argparse,asyncio,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/demo_20261215'
CHAPTERS=[
 ('Role C : demarrer sans entrainer',
  'مرحبا. هاذي ديمو محلية لخدمتي في إمبرواتش. دوري هو التوقّع الزمني للنشاط الناري، معايرة الاحتمالات، دراسة حالة تونس، وهندسة الكاميرا في جزء إم خمسة. باش نستعملوا الأوزان والنتائج المحفوظة، من غير ما نعاودوا التدريب. الفيديو يجمع تسجيلات حقيقية للواجهة مع شرح بصوت اصطناعي.'),
 ('Carte Tunisie : tester le filtre',
  'نبدأوا بالخريطة. المصدر هو نهار خمسة عشر أوت ألفين وخمسة وعشرين، والتوقّع يخص ستة عشر أوت. هاذي إعادة تشغيل تاريخية، موش إنذار مباشر. موديل تونس يستعمل ثلاثة أيام وعشرين متغيّر، على شبكة صفر فاصلة خمسة وعشرين درجة. نبدّلوا فلتر الخلايا فوق العتبة ونرجعوا للخلايا الكل. التفاعل يثبت خدمة الواجهة، موش دقّة التوقّع على الواقع.'),
 ('M5 : detection vers position conditionnelle',
  'توّة نختبروا المسار من الديتكسيون إلى الحساب الهندسي. نلصقوا مثال جايسون، فيه هوية الكاميرا، حجم الصورة الأصلي، الوقت، البوكس ونقطة قاعدة الدخان. المثال هذا اصطناعي ومكتوب عليه اختبار برمجي فقط. نضغطوا حساب، وتظهر منطقة حساسية تحت فرضيات الارتفاع والاتجاه والتضاريس. هاذي موش منطقة ثقة إحصائية، ودقّة الميدان مازالت غير مثبتة.'),
 ('WFTS : benchmark et baselines',
  'في التجارب العمومية، كمّلنا عشر تجارب تحقق وقارنّا أربعة موديلات على الاختبار. قارنا بيرسيستانس، ريجريسيون لوجستيك، يو نات، وكونف إل إس تي إم. الاختيار حسب التحقّق هو خمسة أيّام وبي سي إي. في الاختبار، إي بي صفر فاصلة خمسة ثمانية واحد ثمانية، وإف واحد صفر فاصلة خمسة سبعة ثمانية ثلاثة. التحسّن على يو نات صغير، والنتائج تخص فولد واحدة وبذرة واحدة.'),
 ('Expliquer le modele final',
  'تحليل التفسير تكمّل على أربعة وعشرين مشهد من بيانات الاختيار لسنة ألفين وعشرين. خلطنا مجموعات المتغيّرات ثلاث مرّات وقسنا تأثيرها على ترتيب التوقّعات. أكثر اعتماد ظهر على تاريخ النار النشطة، وبعده النبات والمعطيات الطيفية. هذا وصف لسلوك الموديل على العيّنة، موش تفسير سببي للحريق. أرقام العيّنة ما تعوّضش أرقام الاختبار النهائي.'),
 ('Tunisie : satellite avant et apres',
  'هنا صور سانتينال اثنين، قبل وبعد: اثناش وسبعة وعشرين جويلية ألفين وثلاثة وعشرين. نفس المنطقة ونفس الشبكة، مع مراجعة السحب والبحر. يظهر تغيّر في الغطاء الأرضي قرب طبرقة. أمّا مساحة محروقة متراكمة موش نفس هدف رصد نار نشطة في نهار معيّن. الحالة تاريخية ونوعية، وتنتمي لفترة الاختيار. ما نقدّموهاش كاختبار مستقل جديد لدقّة الموديل.'),
 ('M5 : references officielles et annotation',
  'باش نختبروا اتجاه الكاميرا، جِبنا إحداثيات رسمية من يو إس جي إس لثلاث قمم. عندنا نقطة مرشّحة واحدة على سان جاسينتو، أما هويتها والبكسل مازالوا يحتاجوا مراجعة مستقلة. القمتين القريبتين ما علّمناهمش بالتخمين. موهيب عنده حزمة يختار فيها نقاطه قبل ما يشوف اقتراحنا. البرامج ترفض ملفات البرايون المؤقتة كتقييم رسمي، وشرط درجتين مازال غير مثبت.'),
 ('Verification et prochaines etapes',
  'قبل التصوير، جرّبنا اثناش مسار في واجهة البرمجة: عرض الخريطة، المثال الاصطناعي ورفض المدخلات الغالطة. آخر تشغيل للاختبارات البرمجية نجح فيه واحد وسبعين اختبار. وزادة جرّبنا تحميل موديل التوقّع على بيانات اصطناعية من غير تدريب. الباقي هو مراجعة المعالم من موهيب، تدقيق ودمج غفران، ومراجع ميدانية مستقلة. دليل التشغيل فيه الأوامر والخطوات باش تنجموا تعاودوا الديمو.'),
]

def prepare():
    OUT.mkdir(exist_ok=True)
    chapters=[{'chapter':i+1,'title':title,'narration':speech} for i,(title,speech) in enumerate(CHAPTERS)]
    (OUT/'chapters.json').write_text(json.dumps(chapters,ensure_ascii=False,indent=2),encoding='utf-8')
    checks=json.loads((OUT/'api_checks.json').read_text())
    test=json.loads((ROOT/'artifacts/m5_reference_review/verification.json').read_text())
    html='''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>EmberWatch Role C Demo</title>
<style>*{box-sizing:border-box}body{margin:0;font:18px system-ui;background:#0c191a;color:#edf5ef}header{padding:15px 24px;background:#173234}h1{font-size:26px;margin:0;color:#f1c65b}.tag{font-size:15px}nav{display:flex;flex-wrap:wrap;gap:6px;padding:8px 20px;background:#102629}button{font:16px system-ui;padding:8px 13px;background:#284644;color:#fff;border:1px solid #69847b;cursor:pointer}button[aria-selected=true]{background:#f1c65b;color:#102423}main{padding:15px 26px}section{display:none}section.active{display:block}h2{font-size:24px;margin:5px 0 12px}p{line-height:1.45;margin:12px 0}.panel{background:#183336;padding:18px;border-radius:8px}.notice{color:#f1c65b}iframe{width:100%;height:69vh;border:1px solid #496267;background:white}figure{margin:8px 0}figure img{display:block;max-width:100%;max-height:59vh;object-fit:contain;background:white;margin:auto}figcaption{font-size:17px;margin-top:12px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:20px}li{margin:15px 0}.large{font-size:24px}.small{font-size:15px}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #728c80}code{color:#f1c65b}</style>
<header><h1>EmberWatch — démonstration Role C</h1><span class="tag">15 décembre 2026 · prototype de recherche · données et poids conservés</span></header>
<nav id="nav"></nav><main>
<section id="s0" class="active"><h2>Démarrer et comprendre le rôle</h2><div class="columns"><div class="panel"><p class="large">Prévision M6 et géométrie M5</p><ul><li>Modèles temporels, baselines et calibration</li><li>Explications et étude tunisienne</li><li>Direction caméra et intersection terrain conditionnelle</li><li>Contrats et tests pour l’intégration d’équipe</li></ul></div><div class="panel"><p class="notice">Démo sans réentraînement</p><p>API locale : <code>127.0.0.1:8002</code></p><p>Guide : <code>docs/ROLE_C_RUNBOOK_AR_FR.md</code></p><p>Pas besoin du ZIP WFTS de 48,36 GB pour ouvrir cette démonstration.</p><p>Les validations terrain et le parcours d’intégration réel restent ouverts.</p></div></div><p class="small">Parcours réel de l’application et figures mesurées. La vidéo utilise une narration synthétique, des coupes entre chapitres et, si nécessaire, des arrêts sur image.</p></section>
<section id="s1"><h2>Carte Tunisie — replay historique</h2><iframe title="Carte Tunisie réelle" src="http://127.0.0.1:8002/"></iframe></section>
<section id="s2"><h2>Détection → M5 — exemple synthétique explicite</h2><iframe title="Formulaire M5 réel" src="http://127.0.0.1:8002/m5-alert"></iframe></section>
<section id="s3"><h2>Benchmark WFTS — test 2021, fold 0 / seed 42</h2><figure><img src="../wfts_final/test_comparison.png" alt="Comparaison de quatre modèles sur test WFTS"><figcaption>ConvLSTM 5 jours BCE : AP 0,581827 ; F1 0,578250. Sélection par validation ; gain modeste sur U-Net ; une seule fold/seed.</figcaption></figure></section>
<section id="s4"><h2>Explications — 24 scènes selection 2020, 3 répétitions</h2><figure><img src="../wfts_explanations_final/group_permutation.png" alt="Dépendance par permutation de groupes"><figcaption>Dépendance descriptive au groupe de variables. Les valeurs négatives ne prouvent pas l’inutilité d’une variable ; aucune attribution causale.</figcaption></figure></section>
<section id="s5"><h2>Cas tunisien — avant/après Sentinel-2</h2><figure><img src="../tunisia_case_2023/sentinel2/before_after.png" alt="Sentinel-2 du 12 et du 27 juillet 2023"><figcaption>Fenêtres appariées, contrôle SCL et radiométrie documentés. Feu actif et surface brûlée cumulée sont deux cibles différentes ; étude qualitative en période de sélection.</figcaption></figure></section>
<section id="s6"><h2>Références officielles — annotation provisoire</h2><iframe title="Comparaison USGS et annotation provisoire" src="../m5_usgs_review/comparison_annotated_DRAFT.html"></iframe><p class="notice">Zéro repère accepté pour l’exactitude terrain. ≤2° non établi.</p></section>
<section id="s7"><h2>Vérification et limites restantes</h2><div class="columns"><div class="panel"><table><tr><th>Contrôle logiciel</th><th>Résultat</th></tr><tr><td>API TestClient, fixture et rejets</td><td>CHECKCOUNT réussis</td></tr><tr><td>Dernière suite Python</td><td>TESTCOUNT réussis</td></tr><tr><td>Inférence WFTS CPU synthétique</td><td>Poids chargés, arrays produits</td></tr></table><p class="small">Les petites fixtures sont des tests logiciels ; elles ne constituent pas des résultats sur des incendies réels.</p></div><div class="panel"><ul><li>Mouhib : revue des repères et sortie réelle compatible</li><li>Ghofrane : audit contrats puis API/dashboard</li><li>Références indépendantes et incertitudes M5</li><li>Recette collective et rapport final</li></ul></div></div><p class="notice">Fonctionnement logiciel ≠ précision terrain. Aucun score scientifique nouveau n’est créé par cette démo.</p></section>
</main><script>const labels=['1. Rôle','2. Carte','3. M5','4. Benchmark','5. Expliquer','6. Tunisie','7. USGS','8. Tests'];labels.forEach((name,i)=>{const b=document.createElement('button');b.textContent=name;b.dataset.chapter=i+1;b.setAttribute('aria-selected',String(i===0));b.onclick=()=>{document.querySelectorAll('section').forEach((s,j)=>s.classList.toggle('active',j===i));document.querySelectorAll('nav button').forEach((x,j)=>x.setAttribute('aria-selected',String(j===i)))};document.querySelector('#nav').appendChild(b)})</script></html>'''
    html=html.replace('CHECKCOUNT',str(checks['checks_passed'])).replace('TESTCOUNT',str(test['python_unittest_discover']['passed']))
    (OUT/'start.html').write_text(html,encoding='utf-8')
    print('Demo portal and eight narration chapters prepared')

async def voices():
    import edge_tts
    sem=asyncio.Semaphore(2)
    async def voice(i,speech):
        async with sem:
            target=OUT/f'voice-{i:02}.mp3'
            if not target.exists() or target.stat().st_size==0:
                await asyncio.wait_for(edge_tts.Communicate(speech,'ar-TN-ReemNeural',rate='-3%').save(str(target)),90)
            print(f'Voice {i}/8 ready',flush=True)
    await asyncio.gather(*(voice(i,speech) for i,(_,speech) in enumerate(CHAPTERS,1)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--voices',action='store_true');a=p.parse_args()
    prepare()
    if a.voices:asyncio.run(voices())
