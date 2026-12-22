# M5 — Audit des références disponibles / مراجعة مراجع الاختبار

Audit du 15 décembre 2026. Caméra `bh-n-mobo-c`, image originale 3072 × 2048,
capture du 5 octobre 2026 à 20:30:04 UTC. Image, dimensions, identité caméra et
date de calibration vérifiées contre les fichiers préservés. Les snapshots
sources présents ont les SHA-256 attendus. Une égalité de date ne vérifie pas
à elle seule la pose historique ni une modification du montage pendant la journée.

## Conclusion

Zéro référence angulaire acceptée, zéro cible terrain indépendante fournie.
Le critère ≤2° reste non établi. Les coordonnées calculées avec le DEM sont
des prédictions conditionnelles ; elles ne sont pas de la vérité terrain.

عنا صورة وكاميرا ومعايرة وحسابات تخدم. ما عناش توّة نقاط اختبار مستقلّة مؤكّدة
باش نثبتوا الدقّة على الواقع. نجاح الاختبارات البرمجية موش قياس ميداني.

## Seul candidat existant

San Jacinto Peak : pixel [2190, 978], résidu central hypothétique 0.3136°. En faisant varier le pixel de ±20 px sur une grille de 1681 positions, la variation d’azimut relative au centre va de -0.6957° à 0.6998° ; le résidu candidat va de 0.0002° à 1.0093°. Aucun de ces nombres ne constitue une mesure d’exactitude acceptée.

Le pic San Jacinto est à environ 58 km : il peut servir de candidat d’azimut,
mais dépasse le domaine de 10 km du solveur de position terrain. Les landmarks
HPWREN ne sont pas automatiquement des références indépendantes de la calibration.
Le [guide HPWREN](https://www.hpwren.ucsd.edu/cameras/help.html) décrit un alignement
basé sur les étoiles ; il ne fournit pas notre score indépendant ≤2°.

## Ce qui est prêt

Deux CSV vides séparent références angulaires et positions terrain. Conserver
les coordonnées pixels dans l’image originale, le timestamp exact, la provenance,
l’incertitude, le statut de revue et l’usage éventuel pour ajuster la pose.
Ne jamais injecter automatiquement le candidat dans les CSV d’évaluation.

## Procédure indépendante

1. Un relecteur confirme des repères visibles et leurs coordonnées depuis une
   source indépendante ; il annote les pixels sans utiliser la projection du
   modèle pour les choisir. Documenter aussi l’incertitude de position caméra.
2. Séparer les repères de réglage et de test. Garder les références test hors
   de tout ajustement yaw/pitch/roll/lentille ; figer calibration et seuil avant mesure.
3. Vérifier la date de validité de la pose, la hauteur du montage et les unités.
   L’AGL=35 actuellement interprétée en mètres reste une hypothèse non confirmée.
4. Calculer l’azimut de référence depuis les coordonnées indépendantes, en indiquant
   la méthode géodésique. Le résidu candidat de cet audit emploie une sphère et
   ne doit pas être confondu avec une mesure géodésique certifiée.
5. Avant exécution, revoir les sources et déclarations. Le statut requis est
   `reviewed_independent`, avec `used_for_pose_fitting=false`, relecteur, preuve
   d'applicabilité de pose et incertitudes renseignés. Pour les azimuts, préciser
   `bearing_frame=true_north` et la méthode. Pour le terrain, coordonnées EPSG:4326,
   contact au sol confirmé et source de hauteur caméra sont requis. Les scripts
   vérifient les déclarations ; ils ne certifient pas leur vérité et ne propagent
   pas automatiquement ces incertitudes dans un critère de certification.
6. Évaluer les azimuts via `scripts/evaluate_hpwren_bearings.py` et les positions
   via `scripts/evaluate_m5_ground.py`. Conserver erreurs par point, maximum,
   proportion ≤2°, médiane/p90 en mètres et échecs d’intersection. Les scripts
   actuels ne modélisent pas automatiquement l’incertitude des références.

Exemple après revue et remplissage, depuis la racine du projet :

```powershell
python scripts/evaluate_hpwren_bearings.py --references artifacts/m5_reference_review/angular_references_template.csv --output artifacts/m5_reference_review/angular_evaluation.json
python scripts/evaluate_m5_ground.py --references artifacts/m5_reference_review/ground_references_template.csv --output artifacts/m5_reference_review/ground_evaluation.json
```

Les CSV livrés sont vides : ces commandes doivent refuser de produire un score
avant réception des références. Ce refus est attendu, pas une évaluation ratée.

## Compatibilité avec la détection de Mouhib

Une box seule ne ferme pas le test M5 : caméra, calibration applicable, taille
originale, timestamp et base de fumée explicitement revue sont nécessaires.
Une image D-Fire sans pose/GPS ne peut pas réutiliser la pose HPWREN. Une sortie
réelle compatible permet de tester la chaîne ; la vérité terrain reste une preuve séparée.
