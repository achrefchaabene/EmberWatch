# M5 — état consolidé du 15 décembre 2026

## Retour reçu le 16 décembre 2026

Mouhib a fourni deux annotations supplémentaires, San Jacinto (2206,977) et
Gordon Point (1500,1003), avec corroboration assistée par Claude/PeakFinder,
explicitement sans revue humaine indépendante. Morgan Hill reste sans pixel.
Les statuts restent pending_independent_review ; le CSV et ses lacunes sont
conservés inchangés. Le CLI formel refuse ces brouillons sans produire de score.
Les références indépendantes acceptées restent zéro, sans validation ≤2°.
Voir `M5_ANNOTATION_RECEIPT_AR_FR.md` pour la fiche, les incertitudes déclarées,
les différences de point de vue et la séparation photo 2026/Fairview 2022.

La comparaison photo/cartes USGS et les références officielles sont disponibles.
Une annotation visuelle reste provisoire, et les scripts de métriques refusent
désormais les brouillons et les repères utilisés pour ajuster la pose.

## Preuves disponibles

- Caméra HPWREN `bh-n-mobo-c`, capture originale 3072 × 2048 du 5 octobre 2026
  à 20:30:04 UTC ; hashes de l'image et des sources préservées vérifiés.
- Trois sommets GNIS officiels, coordonnées sources NAD83 conservées avec IDs,
  cartes USGS et URLs ; correspondances photo non validées automatiquement.
- Un candidat San Jacinto Peak, pixel (2202, 974), exporté avant calcul du
  résidu diagnostique de 0,220197°. L'assistant a vu le candidat antérieur ;
  aucune indépendance de cette annotation n'est revendiquée.
- Morgan Hill et Gordon Point restent sans annotation : identification et
  occultation non résolues. San Jacinto dépasse le domaine terrain de 10 km.
- Interface d'annotation testée : limites des superpositions cartographiques,
  coordonnées pixels originales, CSV de brouillon, effacement, desktop/mobile.

بالتونسي: الحسابات والمقارنة والملفّات جاهزين. ما نعتبروش النقطة المؤقّتة
حقيقة مرجعية مؤكّدة، وما نقولوش إن شرط ≤2° تثبّت بسبب الفرق الصغير وحده.

## Conditions requises avant calcul de métriques sur références revues

Les CSV de brouillon gardent `review_status=pending_independent_review` et
`used_for_pose_fitting=unknown`. Les programmes les rejettent sans produire de
nouveau fichier de score. Ne pas simplement modifier ces statuts pour contourner
le contrôle : ils doivent décrire une revue effectivement réalisée.

Après revue, les deux scripts exigent :

- `review_status=reviewed_independent` et `used_for_pose_fitting=false` ;
- identifiant unique, caméra et timestamp exact avec fuseau ;
- source, nom du relecteur indépendant et preuve d'applicabilité de calibration ;
- pixel dans l'image originale et incertitude pixel finie et non négative.

Pour les azimuts : direction dans [0,360), `bearing_frame=true_north`, méthode
et incertitude angulaire documentées. Pour le terrain : coordonnées EPSG:4326
réellement transformées/revues, contact au sol confirmé, source de hauteur caméra
et incertitude de référence en mètres. Les coordonnées GNIS NAD83 ne doivent
pas être simplement réétiquetées EPSG:4326.

Les scripts contrôlent la présence/cohérence des déclarations ; ils ne certifient
pas leur véracité. Les métriques sont nominales, sans propagation automatique des
incertitudes. `field_validated` reste false. Le taux nominal ≤2° décrit uniquement
l'ensemble fourni et ne constitue pas une certification de précision terrain.

## Utilisation

Ouvrir `artifacts/m5_usgs_review/comparison_annotated_DRAFT.html` pour revoir le
candidat ; CSV figé : `assistant_visual_annotation_DRAFT.csv`. Les modèles de
CSV complets se trouvent dans `artifacts/m5_reference_review`. Ils restent vides
tant qu'aucun repère n'a réellement passé la revue.

```powershell
python scripts/evaluate_hpwren_bearings.py --references references_angulaires_revues.csv --output evaluation_angulaire_nominale.json
python scripts/evaluate_m5_ground.py --references references_terrain_revues.csv --output evaluation_terrain_nominale.json
```

Ne pas employer les brouillons comme entrées formelles. Les tests unitaires
utilisent des fixtures synthétiques explicitement étiquetées, pas des références
géographiques. Les échecs d'intersection restent comptés dans le rapport terrain.

## Ce qui reste ouvert

Zéro repère angulaire accepté et zéro référence terrain indépendante fournie.
Restent une revue indépendante de l'identité/pixel, les incertitudes et datums,
la validité historique de pose et la hauteur de montage. Une box D-Fire sans
caméra/pose compatible ne peut pas employer la calibration HPWREN.
La vraie chaîne Role A → M5 → Role B et sa validation restent à exécuter avec le
retour des collègues. Aucun entraînement WFTS supplémentaire n'est nécessaire.
