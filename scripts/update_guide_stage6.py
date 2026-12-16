"""Refresh the guide with the user's latest stage-completion log."""
from pathlib import Path
p=Path(__file__).with_name('create_detailed_role_c_guide.py')
replacements={
"ar('الخلاصة الحالية:":"ar('الخلاصة الحالية: عندنا تجربة تونس محلية وbaselines على NDWS وست تجارب مكتملة على WildfireSpreadTS حسب آخر Logs. خمسة نتائج مثبتة مباشرة من recovery (5)، والثلاثة أيّام انتهت في epoch 19 بعد استئنافها من checkpoint. ملف نتيجتها المعايرة مازال في انتظار المراجعة، وما عندناش إلى الآن نتائج test نهائية للـbenchmark الزمني.')",
"    ['WildfireSpreadTS',":"    ['WildfireSpreadTS','6 من 10 حسب Logs؛ 5 نتائج معايرة مراجعة مباشرة من ZIP'],",
"    ['6','ConvLSTM 3 jours BCE',":"    ['6','ConvLSTM 3 jours BCE','هل ثلاثة أيام أنفع؟','انتهت في epoch 19 حسب Logs؛ ملف المعايرة ينتظر المراجعة'],",
"ar('تجربة الثلاثة أيّام وصلت":"ar('تجربة الثلاثة أيّام وصلت قبل timeout إلى epoch 15؛ أفضل AP raw 0.4330 في epoch 14. استرجعنا checkpoint وكملت إلى epoch 19، ثم وقفت بعد خمس دورات بلا تحسّن. آخر Logs تثبت STAGE COMPLETE: 6/10. ملف validation.json الجديد مازال لم يراجع؛ لذلك لا نختلق F1 ولا نضع AP raw في جدول النتائج المعايرة.')",
"    ['Benchmark WFTS',":"    ['Benchmark WFTS','6 expériences selon logs dont 5 vérifiées par ZIP','مراجعة ZIP d3 ثم d5 و3 losses وبعد test'],",
"fr('Le prochain livrable scientifique":"fr('Le prochain livrable est la récupération et la vérification du résultat final trois jours. Ensuite viennent cinq jours BCE puis focal, Dice et Tversky à cinq jours. Le runner sélectionnera la configuration temporelle sur validation et produira les résultats test des quatre modèles retenus.')",
"ar('تنجم تقول للمشرف:":"ar('تنجم تقول للمشرف: حضّرنا مسارًا قابلًا للإعادة لتوقّع رصد النار في الغد. قارنّا الاستمرارية وLR وU-Net وConvLSTM بسياقات مختلفة. نخدموا على نفس splits ونختاروا الإعدادات على validation. إلى الآن ست تجارب مكتملة حسب Logs، منها خمسة ملفات نتائج راجعناهم. نستناو نتائج test قبل إعلان قبول M6.')",
"fr('1. Dans les logs actuels,":"fr('1. Les derniers logs montrent la fin de d3 en epoch 19 et six expériences terminées. Télécharger sa recovery pour vérifier les métriques calibrées avant d5. 2. À chaque fin ou après arrêt par la garde, conserver les versions précédentes. 3. Faire contrôler le contenu : la présence du dossier d3 ne prouve pas à elle seule que validation.json existe.')",
"fr('Preuves locales principales:":None,
"fr('Preuves locales principales :":"fr('Preuves locales principales : recovery (5) et validation.json des cinq expériences ; last.zip et best.zip récupérés après timeout d3 ; derniers logs montrant RESUME puis arrêt d3 en epoch 19 et STAGE COMPLETE: 6/10. Le validation.json final de d3 reste à récupérer et aucun test WFTS final est disponible. Les checkpoints ont été contrôlés par chargement restreint et vérification de cohérence.')",
}
lines=p.read_text(encoding='utf-8').splitlines()
for i,line in enumerate(lines):
    for prefix,value in replacements.items():
        if value and line.startswith(prefix):lines[i]=value;break
text='\n'.join(lines)+'\n'
text=text.replace('خمس تجارب WFTS محفوظة، استئناف الثلاثة أيّام','خمس نتائج WFTS مراجعة من ZIP وانتهاء الثلاثة أيّام حسب Logs')
text=text.replace('عندنا خمسة تجارب','عندنا ست تجارب')
p.write_text(text,encoding='utf-8')
print('Guide source updated to stage 6')
