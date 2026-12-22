# WFTS — Revue des explications finales / تفسير النتائج

Analyse reçue et vérifiée le 14 décembre 2026. Le fichier utilisateur est `EmberWatch_WFTS_explanations.zip`; son CRC est valide et ses huit fichiers sont conservés dans `artifacts/wfts_explanations_final`.

## Périmètre et intégrité

Le calcul cloud sur CPU a terminé (`status: completed`). Il utilise le ConvLSTM à cinq jours avec BCE déjà sélectionné, sans nouvel entraînement, ajustement de calibration ou changement de seuil. L’empreinte SHA-256 du checkpoint correspond aux poids finaux locaux :

`cd1baab0bd62674f5abc8415067e78f5ed07d84e1abd07ecbf8a7c4e16db3d00`

24 scènes sur 1682 éligibles du sous-ensemble de sélection 2020, avec trois répétitions par permutation. Il ne s’agit ni des données test 2021, ni d’une nouvelle sélection du meilleur modèle.

بالتونسي: حلّلنا كيفاش الموديل المدرَّب يستعمل المعلومات. ما عاودناش التدريب وما بدّلناش الموديل حسب النتائج هاذي.

## Performance de référence de cette analyse

Le mot « baseline » dans `analysis.json` désigne les prédictions du modèle avant perturbation, et non le baseline persistence utilisé dans le benchmark.

AP = 0.552682 ; F1 = 0.559815 ; précision = 0.552829 ; rappel = 0.566980. Seuil figé : 0.256942749023438. Support : 1627136 pixels, dont 4688 positifs. Ces scores sur 24 scènes ne remplacent pas AP 0.581827 et F1 0.578250 du test 2021.

## Dépendance aux groupes de variables

La permutation spatiale perturbe un groupe en conservant son couplage entre canaux et jours. Une baisse positive d’AP indique une dépendance du modèle à cette information dans cet échantillon.

| Groupe | Baisse moyenne d’AP |
|---|---:|
| spectral | 0.013088 |
| vegetation_landcover | 0.019202 |
| terrain | -0.008812 |
| weather_drought | -0.007815 |
| active_fire | 0.369286 |

L’historique des détections de feu actif domine la dépendance mesurée. La végétation et les bandes spectrales ont une contribution plus modeste. Les valeurs négatives pour terrain et météo/sécheresse indiquent une légère amélioration après perturbation dans cet échantillon ; elles ne prouvent pas que ces variables sont inutiles. Aucune attribution causale ou significativité statistique n’est établie.

بالتونسي: أكثر معلومة يعتمد عليها الموديل هنا هي النار الموجودة في الأيام السابقة. هذا ما يعنيش اللي الطقس والتضاريس ما عندهم حتى دور في انتشار الحريق الحقيقي.

![Permutation par groupe](../artifacts/wfts_explanations_final/group_permutation.png)

## Vent et erreurs

| Vent décodé | AP | F1 | Pixels positifs |
|---|---:|---:|---:|
| under_2_mps | 0.640101 | 0.613139 | 123 |
| 2_to_5_mps | 0.607474 | 0.597641 | 3568 |
| over_5_mps | 0.351685 | 0.369347 | 997 |

Sur les scènes échantillonnées : 2658 vrais positifs, 2150 faux positifs et 2030 faux négatifs. 4 scènes ont des positifs mais aucun vrai positif détecté. Les différences entre strates de vent sont descriptives : supports et événements diffèrent.

## Cartes de sensibilité

Trois crops centraux sont analysés par gradient × entrée du logit moyen. Ils décrivent une sensibilité locale, pas une localisation causale du feu ni une validation exhaustive de chaque scène.

![Sensibilité locale 1](../artifacts/wfts_explanations_final/saliency_0.png)

![Sensibilité locale 2](../artifacts/wfts_explanations_final/saliency_1.png)

![Sensibilité locale 3](../artifacts/wfts_explanations_final/saliency_2.png)

## Limites et suite

L’échantillon couvre environ 1,4 % des scènes éligibles. Les événements peuvent être incomplets. Le nombre de pixels positifs est un proxy d’activité de scène, pas une superficie brûlée indépendante. Les valeurs de vent imputées ne sont pas vérifiées indépendamment. Pas d’intervalle de confiance, de conclusion causale, ni de modification des poids.

Cette étape de description du modèle est terminée dans ce périmètre. La paire Sentinel-2 avant/après est maintenant préservée et la revue des erreurs par scène/événement a été complétée le 16 décembre (`WFTS_ERROR_REVIEW_AR_FR.md`). Restent les références indépendantes M5, les tailles physiques indépendantes d’événement, l’intégration réelle Role A/Role B, l’accord du contrat et la recette collective. Les anciens rapports Word restent des instantanés historiques ; consulter le bilan daté 20261216.
