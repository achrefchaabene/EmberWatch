# WFTS — revue figée des erreurs par scène et événement

16 décembre 2026. Analyse complémentaire des **résultats existants** : aucun entraînement, aucune inférence ni modification de seuil/calibration. Entrée figée : `artifacts/wfts_explanations_final/analysis.json`, SHA-256 `9c8ca79a7d594639f92e443d24caae8bfb3d8f170e599a3185bd5d4eeebf9d21`.

## Population et agrégation

24 scènes selection 2020 correspondent à **21 identifiants d’événement**. Le total reste 2 658 TP, 2 150 FP, 2 030 FN, soit F1 pooled 0,559815. Le F1 moyen des 13 événements où il est défini vaut 0,317922 ; 8 événements sans TP/FP/FN ont un F1 indéfini, conservé comme tel. Ce macro descriptif ne remplace pas le test 2021 et ne représente pas les événements complets.

حلّلنا نفس التوقّعات المحفوظة حسب المشهد ومعرّف الحدث. اختلاف macro عن pooled يبيّن أثر التجميع، ولا يثبت أن الموديل تراجع. بعض الأحداث بلا عينات موجبة أو أخطاء في العيّنة؛ لا نعطيها F1 كاملًا آليًا.

| Activité de scène cible | Scènes | Positifs | TP | FP | FN | F1 pooled |
|---|---:|---:|---:|---:|---:|---:|
| 0 pixel positif | 10 | 0 | 0 | 14 | 0 | 0,0000 |
| 1–10 | 3 | 12 | 3 | 9 | 9 | 0,2500 |
| 11–100 | 2 | 108 | 45 | 177 | 63 | 0,2727 |
| >100 | 9 | 4568 | 2610 | 1950 | 1958 | 0,5719 |

Ces groupes sont un **proxy d’activité par scène**, pas des classes de superficie d’incendie. Un pixel observé plusieurs jours ne doit pas être additionné comme nouvelle surface brûlée. Aucun hectare n’est déduit sans labels indépendants et géométrie complète.

## Erreurs prioritaires à revoir

Quatre scènes positives n’ont aucun vrai positif : fire_24103561/2020-06-11, fire_24103590/2020-06-16, fire_24332880/2020-09-01 et fire_24333259/2020-09-11. Parmi les plus grands comptes FN : fire_24462819/2020-10-03 (467), fire_24461623/2020-09-17 (398) et fire_24103571/2020-06-16 (366). Les effectifs de scène/crop et l’hétérogénéité spatiale interdisent d’inférer la cause de ces erreurs à partir des comptes seuls.

الأولوية هي مراجعة هذه المشاهد إن توفرت الصور، وليس اختراع سبب مثل الرياح أو المسافة. لا نعدّل العتبة على هذه العيّنة ولا نقدّمها كاختبار جديد.

## Ce qui reste non mesurable

Le critère « erreurs par taille réelle de feu » reste partiel : aucun périmètre/identifiant externe indépendant n’est relié sans ambiguïté aux événements échantillonnés. Un rattachement par proximité de nom ou de point seul serait insuffisant. Il faut une table event_id ↔ source de périmètre, dates compatibles, superficie indépendante et incertitude, puis évaluer les mêmes prédictions dans les classes prévues avant mesure.

النقص المتبقّي ليس سكربتًا فقط؛ هو مرجع مستقل يربط كل حريق بمساحته الصحيحة. العمل المتاح من جهتنا مكتمل على العيّنة، والشرط الفيزيائي لا يتحوّل إلى مثبت بتغيير اسم proxy.

Pièces : `frozen_error_review.json` et `sampled_event_errors.csv` dans `artifacts/role_c_closure_20261216`. La stratification vent de l’analyse initiale est conservée avec ses effectifs ; aucune nouvelle causalité n’est revendiquée.
