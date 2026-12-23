# EmberWatch — Bilan M2 : détecteur de fumée image par image

**Auteur :** Abd Elmouhib Souri (rôle A, vision par ordinateur) · **Date :** 14 décembre 2026 (mis à jour le 16 décembre 2026 : Phase 1, version embarquée, M3 v1)
**Branche :** `m2-detection` (Pull Request #1) · **Encadrant :** M. Salah Sammari (Tradrly)

---

## 1. Résumé

Le détecteur M2 (YOLOv8s + découpage SAHI) atteint un **mAP@0,5 de 0,844** sur 4 403 images de test jamais vues. C'est au-dessus de l'objectif MVP du cahier des charges (0,55) et de l'objectif ambitieux (0,65). Sur les caméras de tours HPWREN, le domaine cible, il atteint **0,973**.

| Critère du cahier des charges (M2) | Objectif | Résultat | Statut |
|---|---|---|---|
| mAP@0,5 fumée sur le test | ≥ 0,55 (stretch ≥ 0,65) | **0,844** | ✅ Atteint |
| Domaine cible (tours HPWREN) | ≥ 0,55 | **0,973** (97 images) | ✅ Atteint |
| Précision et rappel image par image sur FIgLib | rapportés | SAHI @0,38 : P 0,70 / R 0,76 ; image entière @0,38 : P 0,94 / R 0,40 (12 321 images 2024–2026) | ✅ Rapporté |
| Latence de décision | ≤ 10 s par image | ≈ 0,62 s avec SAHI sur 3072 × 2048 (GPU T4) | ✅ Atteint |

Trois éléments renforcent la confiance dans ces chiffres :
- **Test ≈ validation :** 0,844 en test contre 0,843 en validation. Une réévaluation complète, avec les données reconstruites de zéro, redonne les mêmes valeurs au dix-millième.
- **Diagnostic de fuite :** en retirant les images de test dont l'empreinte visuelle (dHash) correspond à une image d'entraînement ou de validation, le score reste à **0,840** (3 262 images).
- **Erreurs corrigées avant publication :** trois erreurs du code d'évaluation ont été trouvées et corrigées avant de publier les résultats, et un coéquipier a relu et durci le pipeline.

**Limite principale :** sur FIgLib 2024–2026, où les images avant l'ignition sont de vrais négatifs, SAHI détecte 97 % des feux en 2 min médianes mais déclenche une fausse alerte dans **65 % des séquences** : M2 a besoin du filtrage de M3/M4 et de négatifs de tours.

**Mise à jour du 15 décembre (Phase 1, section 13.9) :** le point de fonctionnement a été choisi sur une validation FIgLib 2022–2023 (59 séquences). Le réglage retenu est l'**image entière, au seuil 0,38, avec une confirmation sur 2 images sur 3**. Mesuré une seule fois sur le test 2024–2026 (152 séquences), il donne **6,6 % de séquences en fausse alerte, 75 % de feux détectés, un délai médian de 11 min, et 118 ms par image**. SAHI 640 est abandonné comme réglage par défaut. Il reste à gagner en détection et en précocité : c'est l'objet de M2 v2 (Phase 2).

**Mise à jour du 16 décembre (sections 13.10 et 13.11).** La **version embarquée** est un ONNX FP32 qui reproduit exactement le modèle GPU. Elle tourne à 327 ms par image sur un CPU à 4 cœurs, ce qui permet de suivre environ 180 caméras à 1 image par minute. L'INT8 statique est écarté : il est 18 % plus rapide, mais détecte 17 points de moins. Le modèle spatio-temporel **M3 v1** (tuiles, EfficientNet-B0 gelé, GRU et transformer) sur-apprend dès la première époque et ne bat pas M2 + persistance sur le test (F1 0,730 contre 0,826). Son ablation montre en revanche que **les différences d'images divisent par 2 les fausses alertes** (9,9 % contre 19,1 %). **M2 v2** (fine-tuning avec 2 368 images de tours sans fumée, section 13.14) divise par 4 les fausses détections par image, mais aussi une partie des vraies. Au niveau des séquences, il ne fait pas mieux que v1, et v1 est conservé. Le système livré reste M2 en image entière, au seuil 0,38, avec une persistance de 2 images sur 3. On y ajoute une **hystérésis** (section 13.12) : l'alerte ne s'éteint qu'après 10 min sous 0,30. Les alertes des vrais feux ne clignotent plus (0,9 % des feux, contre 38 %), et le nombre d'épisodes de fausse alerte est divisé par 2.

---

## 2. Contexte et rôles

EmberWatch est une plateforme d'alerte précoce des feux de forêt, développée en 10 semaines par trois étudiants ESPRIM sur un sujet de Tradrly. Elle détecte la fumée sur des caméras de tours, la géolocalise et prévoit la propagation du feu le lendemain.

| Rôle | Personne | Modules |
|---|---|---|
| A — Vision par ordinateur | Abd Elmouhib Souri | M2 détecteur image par image, M3 détection spatio-temporelle, version embarquée (ONNX/INT8) |
| B — Données, fiabilité, plateforme | Ghofrana Maaoui | M1 caméras et FIgLib, M4 fausses alertes, M7 tableau de bord |
| C — Géospatial et prévision | Achref Chabene | M1 datacubes, M5 géolocalisation, M6 propagation, étude de cas tunisienne |

**Chaîne de détection :** image de caméra → **M2** (boîtes de fumée) → M3 (confirmation sur plusieurs images) → M4 (filtrage des fausses alertes) → alerte « en attente de confirmation » pour l'opérateur.

**Outils :** Kaggle (GPU T4 ×2) pour l'entraînement et l'évaluation, GitHub pour le code, PowerShell et un environnement local `.venv` pour les tests.

---

## 3. Données et étude exploratoire (EDA)

**Sources :**
- **D-Fire** : 21 527 images, fumée et feu, au format YOLO ;
- **boîtes HPWREN d'AI For Mankind** : 737 images de tours, via Roboflow.

**L'étude exploratoire** porte sur un échantillon uniforme de 5 000 images par source.

| Mesure | D-Fire | HPWREN | Décision |
|---|---|---|---|
| Petites boîtes (< 32 px) | 19 % | 16 % | `imgsz=640` ; SAHI gardé à l'inférence |
| Côté long médian | 1 088 px | 640 px | Pas de redimensionnement hors ligne |
| Niveaux de gris | 5 % | 12 % | `ToGray` p = 0,12 (domaine cible) |
| Images sombres | 20 % | 0 % | Luminosité ±20 %, `hsv_v=0.4` ; nuit = mode d'échec documenté |
| Images floues | 12 % | 0 % | Flou léger (p = 0,05, noyau 3) |
| Images sans fumée | 46 % | **0 %** | Priorité aux négatifs FIgLib avant ignition (M4) |
| Lignes invalides | 3 | 0 | Écartées par `prepare_dataset` |
| Quasi-doublons entre splits | 163 groupes | 65 groupes | Découpage par scène |

**Décisions et remarques :**
- **La classe fumée est vérifiée deux fois.** Elle est déduite du comptage (10 525 images de fumée et 5 822 de feu, d'après le README), puis recoupée avec `data.yaml`. Un désaccord arrêterait la construction du jeu.
- **Audit visuel des annotations.** Les boîtes HPWREN sont serrées, celles de D-Fire hétérogènes (journaux télévisés, nuages vus d'avion, étiquettes douteuses).
- **Risque d'apprentissage par raccourci.** HPWREN est 100 % positif et porte des artefacts récurrents (fisheye, horodatage, zones pixelisées). Seuls des négatifs du même domaine peuvent écarter ce risque.
- **Augmentations refusées :**
  - pas de retournement vertical ni de rotation : la fumée monte et les caméras sont à niveau ;
  - pas de mixup : une image fondue ressemble à de la fumée ;
  - pas de copy-paste : sans effet sans masques de segmentation.

---

## 4. Découpage sans fuite

| Split | Images | Boîtes | Sans fumée | D-Fire | HPWREN |
|---|---|---|---|---|---|
| Entraînement | 14 663 | 8 329 | 7 228 | 14 122 | 541 |
| Validation | 3 198 | 1 854 | 1 549 | 3 099 | 99 |
| Test | 4 403 | 2 408 | 2 225 | 4 306 | 97 |

Il n'y a **aucune copie** entre les splits (contrôle MD5), et le rapport indique `leakage_free: true`.

**HPWREN : un regroupement par ressemblance visuelle.**
- **Le problème :** les noms Roboflow sont aléatoires (`ck0k…_jpeg.rf.<hash>.jpg`), donc impossible de savoir de quel feu vient une image.
- **La solution :** une empreinte dHash de 64 bits, puis un regroupement union-find. Ce sont les groupes entiers qui sont répartis entre les splits.
- **Le seuil est choisi sur les données** : c'est le plus large dont le plus gros groupe reste ≤ 30 % de HPWREN.

| Hamming max. | Groupes | Plus gros groupe |
|---|---|---|
| 0 | 362 | 17 (2 %) |
| 2 | 81 | 101 (14 %) |
| 4 | 30 | 102 (14 %) |
| **6 (retenu)** | **21** | **102 (14 %)** |
| 8 | 9 | 468 (64 %) |

**Remarques :**
- **Un premier essai au seuil 8** a produit un groupe géant, par effet de chaîne : A ressemble à B, qui ressemble à C. HPWREN se répartissait alors en 237 / 468 / 32 images, ce qui était inutilisable.
- **Le découpage vise désormais un pourcentage d'images**, et non de groupes.
- **D-Fire :** le contrôle de contenu trouve 977 groupes de quasi-doublons entre splits, des caméras fixes « AoF » à des dates différentes. On garde le test officiel pour rester comparable aux articles, et on mesure à part l'effet de ces scènes communes (§6).

---

## 5. Entraînement

**Résultat :** arrêt anticipé à l'epoch 84, avec une meilleure epoch à 64, après 4 h 16 sur un GPU T4.

**Validation :** mAP@0,5 = **0,843**, mAP@0,5:0,95 = 0,535, P = 0,843, R = 0,790, **F1 = 0,815**.

| Choix | Valeur | Raison |
|---|---|---|
| Modèle | YOLOv8s (11,1 M paramètres), une classe | Compromis précision / vitesse, export ONNX possible |
| Entrée | 640 px | Peu de petites boîtes ; SAHI à l'inférence |
| Optimiseur | SGD, lr 0,01 → 0,0001 (cosinus), momentum 0,937 | Fixé explicitement pour la reproductibilité |
| Epochs, patience | 100 max, arrêt après 20 epochs sans progrès | Pas de GPU brûlé après le plafond |
| Lot | 32, AMP | Tient dans les 15 Go du T4 |
| Graine | 42, déterministe | Reproductibilité |
| Augmentations YOLO | mosaic 1,0 (coupée les 10 dernières epochs), scale 0,5, translate 0,1, flip horizontal 0,5 | Géométrie réaliste pour des caméras fixes |
| Albumentations | ToGray 0,12 · luminosité/contraste 0,2 · JPEG 0,2 · bruit 0,05 · flou 0,05 | Issues de l'EDA |

> *Source reproductible :* [m2_training_curves.csv](../artifacts/m2_training_curves.csv) et cellule 8c de [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb).

*Figure 1 — Courbes d'entraînement et de validation sur 84 epochs (cellule 8c).*

- **Ce qu'on voit.** Pertes d'entraînement en baisse jusqu'à l'epoch 84 ; pertes de validation minimales vers 50–60 puis légère remontée ; P, R et mAP plafonnent dès l'epoch ~60 ; pic de `val/cls_loss` (~10) au début.
- **Interprétation.** L'écart croissant entre train et validation marque le début du sur-apprentissage ; le pic initial correspond au warmup.
- **Raisonnement.** Continuer ferait baisser la perte d'entraînement sans améliorer la validation : la patience de 20 epochs a arrêté au bon moment en gardant l'epoch 64.
- **Décision.** On garde `best.pt` (epoch 64), pas d'entraînement plus long ; le prochain gain viendra de données du domaine des tours (négatifs FIgLib, Pyro-SDIS).

**Lecture des courbes :**
- les pertes d'entraînement baissent encore à l'epoch 84 ;
- les pertes de validation sont minimales vers les epochs 50–60, puis remontent : c'est le **début du sur-apprentissage** ;
- le mAP plafonne entre les epochs 60 et 84.

**→ L'arrêt anticipé était justifié.** Un gain futur viendra de **données du domaine cible**, pas d'epochs supplémentaires.

> *Source reproductible :* sortie Ultralytics `confusion_matrix_normalized.png` générée par [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb) (`src/detection/train.py`, `plots=True`).

*Figure 4 — Matrice de confusion normalisée (classe unique renommée « item »).*

- **Ce qu'on voit.** 0,96 des vraies fumées prédites fumée, 0,04 manquées ; colonne « background » = 1,00.
- **Interprétation.** Rappel de 96 % au seuil propre à la matrice (différent du point P/R, R = 0,79). Avec une seule classe, la colonne background ne contient que des fausses alertes : normalisée, elle vaut toujours 1 et ne dit rien de leur nombre.
- **Raisonnement.** Lire 1,00 comme « 100 % de fausses alertes » serait une erreur ; il faut des images sans fumée du même domaine, comptées une par une.
- **Décision.** Fausses alertes mesurées sur FIgLib (avant ignition), par image et par séquence. Renommage « item » noté : il est à l'origine du correctif 0008.

**Matrice de confusion :** 96 % des fumées de validation sont détectées. La colonne « background » vaut toujours 1 avec une seule classe, donc elle n'apporte pas d'information. La classe s'appelle « item » parce qu'Ultralytics renomme la classe unique quand `single_cls=True`.

> *Source reproductible :* sortie Ultralytics `F1_curve.png` générée par [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb) (`plots=True`).

*Figure 2 — Courbe F1 selon le seuil de confiance.*

- **Ce qu'on voit.** F1 maximal 0,82 au seuil 0,379 ; ≥ 0,80 entre ~0,25 et ~0,55 ; chute au-delà de 0,7.
- **Interprétation.** Le modèle est peu sensible au seuil exact dans cette plage : ses scores séparent bien la fumée du reste.
- **Raisonnement.** Le F1 pèse autant fausses alertes et fumées ratées ; pour un feu, rater coûte plus cher, et M3/M4 élimineront une partie des fausses alertes.
- **Décision.** Seuil par défaut image par image 0,38 (et non 0,25 par défaut d'Ultralytics) ; seuil final choisi sur la courbe fausses alertes / délai après FIgLib (règle P2).

**Seuil de confiance :** le F1 maximal vaut **0,82 au seuil 0,379**, sur un plateau large (F1 ≥ 0,80 entre environ 0,25 et 0,55). Le point de fonctionnement final sera choisi avec M3 et M4 (règle P2 du cahier des charges).

> *Source reproductible :* sortie Ultralytics `PR_curve.png` générée par [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb) (`plots=True`).

*Figure 3 — Courbe précision / rappel (aire = mAP@0,5 de 0,843).*

- **Ce qu'on voit.** Précision ~0,97 jusqu'à 50 % de rappel, > 0,9 jusqu'à ~75 %, puis chute ; rappel maximal ~0,96.
- **Interprétation.** Les détections confiantes sont presque toujours justes ; ~4 % des fumées ne sont jamais trouvées, quel que soit le seuil.
- **Raisonnement.** Ces fumées manquées sont probablement petites, lointaines ou mal annotées : les cas visés par SAHI et par M3.
- **Décision.** SAHI gardé ; analyse des fumées ratées sur FIgLib par distance, couleur et fond (CDC § 11.1).

**Courbe précision / rappel :** la précision reste ≥ 0,95 jusqu'à 50 % de rappel, et le rappel maximal est d'environ 0,96.

---

## 6. Évaluation sur le test

| Sous-ensemble | Images | mAP@0,5 | mAP@0,5:0,95 | Précision | Rappel |
|---|---|---|---|---|---|
| Tout le test | 4 403 | **0,844** | 0,527 | 0,828 | 0,806 |
| D-Fire | 4 306 | 0,839 | 0,527 | 0,825 | 0,801 |
| HPWREN (tours) | 97 | **0,973** | 0,553 | 0,943 | 0,907 |
| D-Fire sans empreinte commune avec train + val (`dfire_dhash_disjoint`) | 3 262 | 0,840 | 0,536 | 0,830 | 0,796 |
| *(version initiale : train seulement)* | *3 340* | *0,839* | *0,535* | *0,835* | *0,791* |

> *Source reproductible :* [m2_metrics.json](../artifacts/m2_metrics.json) généré par `python -m src.detection.evaluate` (cellule 9 de [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb)).

*Figure 5 — Sortie de l'évaluation corrigée sur le test (cellule 9).*

- **Ce qu'on voit.** Chemins scannés sous `/kaggle/working/m2_smoke/labels/test` ; all 0,844, D-Fire 0,839, HPWREN 0,973, scènes non vues 0,839.
- **Interprétation.** Les annotations traitées sont enfin lues ; test ≈ validation (0,843) : résultat crédible.
- **Raisonnement.** L'écart avec l'évaluation erronée (0,39) s'explique entièrement par les boîtes de feu brutes ; le 0,973 HPWREN reste prudent (97 images, toutes positives).
- **Décision.** Résultats officiels de M2 publiés dans `artifacts/m2_metrics.json` avec leurs réserves ; confirmés à l'identique par la réévaluation.

**Lecture :**
- **Test ≈ validation**, donc il n'y a pas de sur-apprentissage de la validation.
- **Le diagnostic dHash** retire 1 044 images ayant une empreinte identique à une image de train ou de validation, et **le score ne bouge pas**. Une réserve : ce diagnostic ne prouve pas que les caméras sont nouvelles.
- **Le mAP@0,5:0,95 est plus bas** parce que les contours de la fumée sont flous et que les annotations sont imprécises.
- **Ces scores sont mesurés par Ultralytics sur l'image entière, sans SAHI.** SAHI n'a été mesuré ici qu'en vitesse.

**Vitesse sur T4 :**

| Mode | Images de test (petites) | Images de tours FIgLib (3072 × 2048) |
|---|---|---|
| Sans découpage | 17,3–18,0 ms | — (mesure en cours) |
| Avec SAHI | 104,6–109,8 ms | ≈ 620 ms (24 tuiles + 1 passe globale) |

**→ Ce que ça donne face aux exigences :**
- la latence de 10 s est largement respectée ;
- 10 caméras à 1 image par minute, c'est possible (≈ 6 s de calcul par minute) ;
- **le vrai défi est la version CPU embarquée** : au moins une image toutes les 10 s.

**Reproductibilité et traçabilité :**
- **Une réévaluation complète** (sans réentraînement) redonne exactement 0,8441 / 0,8393 / 0,9728.
- **L'empreinte SHA-256 des poids** est enregistrée dans les métriques : `219ff762abbb764df85ccb33439055a0b7c1a58e6dea2af33ef267e669e99ec3`.
- **L'export vérifié** `m2_delivery.zip` contient 6 fichiers avec leurs empreintes, sans aucun fichier manquant.
- **La copie locale des poids** a la même empreinte (`True` à la comparaison complète).

---

## 7. Contrôle visuel et analyse d'erreurs

Le contrôle porte sur 15 images, avec le code de production (`SmokeDetector`, YOLO + SAHI) : **aucune fumée ratée et aucune fausse alerte**.

![Prédictions sur des images de test](../artifacts/m2_test_predictions.png)

*Figure 6 — Prédictions de `SmokeDetector` (YOLO + SAHI) sur 6 images de test (cellule 10).*

- **Ce qu'on voit.** 3 tours HPWREN avec boîte (0,87 / 0,79 / 0,66), dont une à contre-jour ; 3 caméras fixes D-Fire sans boîte ; une boîte large englobe la brume.
- **Interprétation.** Le chemin de production fonctionne ; la boîte trop large illustre l'écart mAP@0,5 / mAP@0,5:0,95.
- **Raisonnement.** Six images sont un exemple, pas une statistique : elles valident le code, les chiffres fiables restent ceux des 4 403 images.
- **Décision.** Le contrôle visuel avec le code de l'API fait partie de chaque évaluation.

![Analyse d'erreurs : vérité en vert, prédiction en orange](../artifacts/m2_error_analysis.png)

*Figure 7 — Analyse d'erreurs, 9 images à graine fixe : vérité en vert, prédiction en orange (cellule 10b).*

- **Ce qu'on voit.** 3 petites fumées de tours trouvées ; 4 fumées D-Fire sur 4 (WEB11713 : l'annotation encadre un coucher de soleil) ; cumulus, nuages de nuit, ciel strié : aucune alerte.
- **Interprétation.** Le modèle ne confond pas « blanc et cotonneux » avec de la fumée ; l'erreur visible vient de l'annotation.
- **Raisonnement.** Le tirage aléatoire évite les cas choisis ; la graine fixe permet de revoir les mêmes images.
- **Décision.** Échantillon de référence pour comparer seuils et modèles ; annotations D-Fire douteuses déclarées comme limite ; annotations nettoyées (type Pyro-SDIS) envisagées pour M2 v2.

| Échantillon | Images | Verdict | Observation |
|---|---|---|---|
| Tours HPWREN (cellule 10) | 3 | 3 vrais positifs (0,87 / 0,79 / 0,66) | Panache bas à contre-jour détecté ; une boîte englobe la brume |
| Caméras fixes AoF (cellule 10) | 3 | 3 vrais négatifs | Pas d'alerte sur un petit nuage bas ; annotation vide confirmée |
| Tours HPWREN, tirage aléatoire (10b) | 3 | 3 vrais positifs (≈ 0,6–0,7) | Panaches minuscules à l'horizon, dont un face au soleil |
| D-Fire avec fumée (10b) | 3 | 4 fumées sur 4 | WEB11713 : l'annotation encadre un coucher de soleil |
| D-Fire sans fumée (10b) | 3 | 3 vrais négatifs | Cumulus, nuages de nuit éclairés par la lune, ciel strié |

> *Source reproductible :* vérification des labels AoF dans [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb) et test de non-régression `tests/test_prepare_dataset.py`.

*Figure 8 — Annotations des trois images AoF sans boîte.*

- **Ce qu'on voit.** Les trois fichiers sont vides (`EMPTY (no smoke)`).
- **Interprétation.** Trois vrais négatifs : la tache blanche près de l'antenne est un nuage bas.
- **Raisonnement.** À l'œil, fumée lointaine et nuage bas se ressemblent ; seule l'annotation tranche, et c'est l'évolution dans le temps qui les distingue vraiment.
- **Décision.** Règle : aucune conclusion sur une erreur sans vérité terrain. Cas qui justifie M3.

**Remarques :**
- **On ne conclut pas sans la vérité terrain.** À l'œil, une tache blanche près d'une antenne ressemblait à de la fumée ; l'annotation a montré que c'était un négatif.
- **L'échantillon 10b est tiré avec une graine fixe**, ce qui permet de le comparer entre seuils et entre modèles.

---

## 8. Erreurs d'évaluation trouvées et corrigées

| Correctif | Symptôme | Cause | Correction |
|---|---|---|---|
| **0006** | L'évaluation plante : `best.pt` introuvable | Ultralytics ≥ 8.4 range un projet à chemin relatif sous `runs/detect/` | Dossier du run absolu ; cellule 8b qui retrouve les poids d'une version attachée |
| **0007** | D-Fire à 0,39 au test contre 0,84 en validation ; 5 283 boîtes au lieu de 2 408 | Les images traitées sont des liens symboliques ; `Path.resolve()` menait aux annotations **brutes** (fumée + feu) | Chemins gardés sans suivre le lien ; arrêt si une image sort du jeu traité ; test de non-régression |
| **0008** | Aucune boîte affichée malgré un mAP de 0,84 | Filtre sur le nom « smoke », alors que la classe unique s'appelle « item » : l'API n'aurait jamais émis d'alerte | `is_smoke()` garde toutes les boîtes d'un modèle à une classe ; tests |

> *Archive diagnostic :* correctif 0007 (commit `da3a2d2`), vérifié par `tests/test_evaluate_subsets.py`.

*Figure 9 — Avant le correctif 0007 : l'évaluation lit les annotations brutes.*

- **Ce qu'on voit.** Scan de `/kaggle/input/…/smoke-fire-detection-yolo/data/test/labels` ; 5 283 instances au lieu de 2 408 ; D-Fire à 0,389, rappel 0,37.
- **Interprétation.** Les annotations brutes contiennent fumée **et** feu : le modèle est noté comme s'il ratait toutes les boîtes de feu ; la précision reste correcte (0,78).
- **Raisonnement.** Un test deux fois plus bas que la validation n'est pas crédible : bug avant tout. Preuve : 5 283 ≠ 2 408. Cause : liens vers les fichiers bruts suivis par `Path.resolve()`.
- **Décision.** Correctif 0007 (chemins sans suivre les liens, garde-fou, test de non-régression) ; ces chiffres sont invalidés.

> *Archive diagnostic :* correctif 0008 (commit `43610c6`), vérifié par `tests/test_detector_filter.py`.

*Figure 10 — Avant le correctif 0008 : aucune boîte malgré une fumée visible.*

- **Ce qu'on voit.** Panaches nets, aucune boîte renvoyée par `SmokeDetector`.
- **Interprétation.** Le mAP de 0,84 prouve que le modèle détecte : le problème est dans le code qui l'utilise.
- **Raisonnement.** L'évaluation appelle Ultralytics directement ; l'API passe par `SmokeDetector`, qui filtrait la classe « smoke » alors qu'elle s'appelle « item » : aucune alerte ne serait jamais partie.
- **Décision.** Correctif 0008 (`is_smoke()`, deux tests). Leçon : tester le chemin réellement utilisé en production.

> *Illustration après correctif :* voir [m2_test_predictions.png](../artifacts/m2_test_predictions.png) (cellule 10 de [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb)).

*Figure 11 — Après le correctif 0008 : mêmes images, boîtes et scores.*

- **Ce qu'on voit.** Boîtes 0,87 / 0,79 / 0,66 sur les mêmes images, après redémarrage du noyau.
- **Interprétation.** Le filtre de classe était la seule cause : rien d'autre n'a changé.
- **Raisonnement.** Comparer les mêmes images avant et après isole l'effet du correctif.
- **Décision.** Correctif 0008 validé et poussé ; l'API peut émettre des alertes.

**Les leçons :**
1. Un écart « impossible » (un test deux fois plus bas que la validation) signale d'abord un **bug**, pas un mauvais modèle.
2. Un bon mAP ne prouve pas que **le code de production** fonctionne. Le contrôle visuel avec le code de l'API fait partie de l'évaluation.
3. Il faut afficher un résultat **dès qu'il est produit** : un plantage tardif avait caché les courbes de la Version 1.
4. Un notebook exécuté en « commit » doit tourner **de haut en bas** : les cellules de diagnostic jetables sont retirées avant.

**La revue de la PR #1 par Achref Chabene** (commit `e6f5e7b`, intégré à son nom après lecture et 45 tests passés) :
- `RUN_TRAINING = False` par défaut, pour qu'aucun entraînement de 4 h ne parte par erreur ;
- un seul jeu de poids sélectionné, sinon arrêt ;
- l'empreinte SHA-256 des poids, et un export qui refuse des métriques périmées ;
- des métriques sauvegardées avant la mesure de vitesse ;
- un diagnostic dHash étendu à la validation, renommé `dfire_dhash_disjoint` ;
- un mAP étiqueté « image entière, sans SAHI ».

---

## 9. FIgLib : inventaire et évaluation image par image

**L'inventaire** a été fait sur CPU, sans télécharger d'images :

| Mesure | Valeur |
|---|---|
| Archives | 529 (38 Go), toutes lues |
| Événements (1 jour = 1 événement) | 267 jours, dont 118 avec plusieurs caméras (jusqu'à 9) |
| Sites de caméras | 43 |
| Années | 2016–2026 (dont 2022–2023 : 59 séquences) |
| Fichiers de boîtes | 9 seulement |
| Archive vide | `20250123_GilmanFire_tdllns-mobo-c` (150 octets), exclue |

**Constats sur les noms de fichiers :**
- **Deux formats coexistent** : `AAAAMMJJ_feu_caméra` et `AAAAMMJJ-feu-caméra`, parfois `AAAAMMJJ.HHMMSS-…`, et les noms de feux peuvent contenir des tirets. Une première lecture en avait ignoré 71, c'est-à-dire **toutes les années 2022–2023**.
- **Le nom ne suffit pas à identifier un feu** : « FIRE » est générique (environ 200 séquences), et `Jimfire-0921` et `Jimfire-1101` désignent le même feu. **Décision :** un événement = un jour, pour un découpage sans fuite.
- **La structure d'une séquence** : 80 images de 3072 × 2048, 40 avant et 40 après l'apparition du panache (−40 à +40 min), plus une vidéo MP4 ignorée.

**Le sous-ensemble de test pour M2 : 2024–2026.**
- **Pourquoi ces années :** les boîtes HPWREN d'entraînement ont été publiées en 2020, donc la fuite est impossible sur 2024–2026.
- **152 séquences, 96 jours, 12 402 images** (5,6 Go sans les vidéos), téléchargées sans échec et sauvegardées comme sortie de version Kaggle.

**La méthode** (`src/detection/figlib_eval.py`, notebook 03) :
- **L'étiquette vient du nom du fichier** : décalage < 0 → pas de fumée ; décalage ≥ 0 → fumée.
- **Un seul passage du détecteur**, avec un plancher de 0,05 : le meilleur score de chaque image est enregistré, et **chaque seuil s'évalue ensuite sans GPU**.
- **Par seuil**, on calcule la précision, le rappel et le F1 image par image, le taux de fausses alertes avant l'ignition, la part de séquences détectées, le délai médian de détection et la part de séquences avec au moins une fausse alerte.
- **Deux passes** : avec SAHI, et sans SAHI.
- **12 321 images notées :** 81 images sans décalage dans leur nom sont écartées ; les 152 séquences sont toutes évaluées.

> *Source reproductible :* [m2_figlib_sahi.json](../artifacts/m2_figlib_sahi.json) et [m2_figlib_full_frame.json](../artifacts/m2_figlib_full_frame.json) générés par [03_m2_figlib_eval_kaggle.ipynb](../notebooks/03_m2_figlib_eval_kaggle.ipynb) (`python -m src.detection.figlib_eval`).

*Figure 12 — Journal de l'évaluation FIgLib en cours (GPU T4).*

- **Ce qu'on voit.** 12 321 images à noter ; vitesse stable de 568 à 621 ms par image (contre ~110 ms sur le test).
- **Interprétation.** Images 3072 × 2048 : 24 tuiles + 1 passe globale = 25 inférences par image. Vitesse stable = pas de fuite mémoire ; le GPU est utilisé. Les 81 images manquantes n'ont pas de décalage dans leur nom ; les 152 séquences restent évaluées.
- **Raisonnement.** 0,62 s respecte la latence de 10 s et permet 10 caméras à 1 image/min ; la version CPU embarquée (≥ 1 image / 10 s) sera le vrai défi.
- **Décision.** Calcul laissé jusqu'au bout (~2 h 40) ; pour l'embarqué : ONNX + INT8, tuiles plus grandes ou moins de chevauchement, tuiles par lots ; calcul terminé (4 h 20, SAHI puis image entière à 108 ms/image).

**Résultats** (12 321 images : 6 241 avec fumée, 6 080 avant l'ignition) :

| Mode, seuil | Précision | Rappel | Faux positifs avant ignition | Feux détectés | Délai médian | Séquences avec fausse alerte |
|---|---|---|---|---|---|---|
| SAHI, 0,25 | 0,65 | 0,84 | 46 % | 99 % | 1 min | 83 % |
| SAHI, 0,38 | 0,70 | 0,76 | 33 % | 97 % | 2 min | 65 % |
| SAHI, 0,50 | 0,74 | 0,67 | 24 % | 95 % | 3,3 min | 54 % |
| Image entière, 0,25 | 0,92 | 0,49 | 4 % | 82 % | 7 min | 9 % |
| Image entière, 0,38 | 0,94 | 0,40 | 2,5 % | 78 % | 10 min | 8 % |

**Ce que l'analyse des scores par image ajoute :**
- **Le rappel croît avec le temps depuis l'ignition** (SAHI, 0,38) : 34 % la 1re minute, 55 % de 1 à 5 min, 72 % de 5 à 10 min, 82 % après 20 min (image entière : 4 %, 10 %, 30 %, 49 %).
- **Les fausses alertes SAHI ne sont pas du bruit d'étiquette** : leur taux reste de 32–35 % de −40 min à 0.
- **Elles persistent par caméra** : 28 séquences ont ≥ 80 % de leurs images avant ignition signalées (médiane 10 %) ; le site sdsc l'est à 100 %.

**Règles temporelles simulées à partir des scores enregistrés (exploratoire) :**

| Règle | Séquences avec fausse alerte | Feux détectés | Délai médian |
|---|---|---|---|
| SAHI 0,38, image seule | 65 % | 97 % | 2 min |
| SAHI 0,38, 3 images sur 5 | 48 % | 93 % | 4 min |
| SAHI 0,38 + hausse du score ≥ 0,3 vs 10 images précédentes | 25 % | 67 % | 4,5 min |
| Image entière 0,38 | 8 % | 78 % | 10 min |

⚠️ Ces règles ont été explorées **sur le test** : elles indiquent une direction pour M3/M4, pas un résultat. Elles seront réglées sur une validation FIgLib 2022–2023, puis mesurées une seule fois sur 2024–2026.

![Courbes FIgLib : précision/rappel, séquences en fausse alerte, compromis délai / fausses alertes](../artifacts/m2_figlib_curves.png)

*Figure 13 — Évaluation FIgLib 2024–2026, avec SAHI (bleu) et sur l'image entière (orange).*

- **Ce qu'on voit.** L'image entière garde une précision de 0,89–0,98 mais un rappel de 0,58–0,12 ; SAHI inverse le profil. Avec SAHI, 97 % des séquences ont une fausse alerte au seuil 0,1, et encore 35 % au seuil 0,7 (image entière : 23 % puis 3 %). Sur le compromis, les deux courbes ne se recouvrent pas : SAHI détecte en 0–6 min avec 35–97 % de séquences en fausse alerte, l'image entière en 6–17 min avec 3–23 %.
- **Interprétation.** SAHI rend visibles les petites fumées lointaines (détection rapide), mais montre aussi au modèle des détails du paysage à pleine résolution qu'il n'a jamais appris à rejeter. Ces fausses alertes sont stables et propres à certaines caméras : ce sont des éléments fixes du décor.
- **Raisonnement.** La règle P2 impose de choisir sur ce compromis. Aucun point d'une seule courbe n'est acceptable (65 % de fausses alertes, ou 10 min de délai et 22 % de feux ratés). Comme les fausses alertes persistent, une simple règle de persistance ne suffit pas : il faut détecter un **changement** et apprendre au modèle à rejeter ces décors.
- **Décision.** Le critère M2 est rapporté ; M2 seul avec SAHI n'est pas déployable. Ensuite : négatifs durs FIgLib 2016–2021 dans M2 v2, position des boîtes enregistrée, règle de changement spatio-temporel dans M3/M4, réglée sur validation et mesurée une seule fois sur le test.

---

## 10. Analyse des résultats FIgLib et leviers d'amélioration

### Notre situation en une phrase

Sur **D-Fire** (son propre domaine), le modèle est **bon** : mAP50 0,844. Sur **FIgLib** (vraies caméras de tour 3072×2048, jamais vues en entraînement), il se comporte comme **une recrue qui n'a jamais vu de paysage de tour sans feu**. Elle repère vite la fumée, mais elle prend aussi des nuages, de la brume ou des reliefs pour de la fumée, **et toujours aux mêmes endroits**.

L'idée principale de cette section : **ce n'est pas un problème d'hyperparamètres, c'est un problème de données** (décalage de domaine). Régler le dropout ou le learning rate sur D-Fire ne fera presque rien contre des fausses alertes qui viennent de décors que le modèle n'a jamais appris à rejeter.

### 1. Les résultats expliqués avec la matrice de confusion

Matrice recalculée depuis les CSV (seuil 0,38, 12 321 images) :

| | SAHI | Image entière |
|---|---|---|
| ✅ Fumée détectée (TP) | 4 725 | 2 516 |
| ❌ Fumée ratée (FN) | 1 516 | 3 725 |
| ❌ Fausse alerte (FP) | **2 035** | 153 |
| ✅ Calme bien reconnu (TN) | 4 045 | 5 927 |

- **SAHI** découpe l'image en 24 tuiles de 640 px à pleine résolution. Le modèle voit donc les petites fumées lointaines : il les rate rarement et les détecte vite (2 min). Mais il voit aussi chaque détail du paysage en grand, d'où **2 035 fausses alertes**.
- **L'image entière** est réduite de 3072 à 640 px, soit 4,8 fois plus petite. Une fumée naissante n'y fait plus que quelques pixels et le modèle la rate (3 725 FN). En contrepartie, il ne voit presque pas les détails trompeurs (153 FP).
- **Au niveau séquence**, ce qui compte pour un opérateur, avec SAHI : 97 % des feux sont détectés, mais **65 % des séquences** ont eu une fausse alerte avant le feu. Sur une vraie tour, l'opérateur serait dérangé presque chaque jour : c'est inacceptable.

### 2. Les métriques sont-elles dans le notebook et le .zip ?

| Métrique | Notebook | .zip | Commentaire |
|---|---|---|---|
| Précision, rappel, F1, taux de FP par seuil (0,1 → 0,7) | ✅ cellules 4, 5, 6 | ✅ `m2_figlib_*.json` | les deux modes |
| Feux détectés, délai médian, séquences en fausse alerte | ✅ | ✅ JSON | métriques « opérateur » |
| Courbes (P/R, FA, compromis délai/FA) | ✅ cellule 6 | ✅ `m2_figlib_curves.png` | figure 13 du rapport |
| Score de chaque image | ❌ (pas affiché) | ✅ `figlib_frames_*.csv` | c'est ce qui permet toute l'analyse sans GPU |
| Matrice de confusion | ❌ | ❌ (calculable depuis le CSV) | chiffres ci-dessus |
| Rappel selon le temps depuis l'ignition, fausses alertes par caméra, règles temporelles | ❌ | ❌ | analyse faite hors notebook, en section 9 |
| **mAP50** | ❌ | ❌ | **normal** : FIgLib n'a pas de boîtes, seulement « fumée / pas fumée » par image |
| **Position des boîtes** | ❌ | ❌ | **manque réel** : on ne sait pas *où* sont les fausses alertes |

Les métriques **d'entraînement** (mAP, courbes de loss, F1, matrice de confusion D-Fire) sont dans le notebook d'entraînement (cellules 8c, 9, 10b) et dans `artifacts/` (le dépôt).

**À ajouter dans l'évaluation :** la matrice de confusion et, surtout, la position des boîtes. Sans elles, on ne peut pas construire de masque par caméra ni de filtre « même boîte immobile ».

### 3. Ce qu'on a déjà fait (et pourquoi)

| Catégorie | Réglage utilisé | Raison |
|---|---|---|
| **Modèle** | YOLOv8s, pré-entraîné COCO, `single_cls` | compromis vitesse / précision pour l'edge (Stage 2) ; une seule classe : fumée |
| **Résolution** | `imgsz 640` | standard ; GPU T4 |
| **Durée** | `epochs 100`, `patience 20` | arrêt à l'époque 84 ; meilleure à 64 |
| **Checkpoint** | `best.pt` (meilleure « fitness » en validation : 0,1·mAP50 + 0,9·mAP50-95), `save_period 5`, SHA-256 tracé | on garde le meilleur, pas le dernier |
| **Optimiseur** | SGD, `lr0 0.01`, `lrf 0.01`, cosinus, `momentum 0.937`, warmup 3 | réglages éprouvés d'Ultralytics |
| **Régularisation** | `weight_decay 5e-4`, EMA des poids (actif par défaut), augmentations | contre le surapprentissage |
| **Augmentations** | mosaic 1.0 (désactivé les 10 dernières époques), scale 0.5, translate 0.1, fliplr 0.5, HSV (h 0.01, s 0.5, v 0.4), ToGray 12 %, luminosité/contraste, compression JPEG, bruit, flou | caméras variées, IR/nuit, compression des tours |
| **Pas de retournement vertical ni de rotation** | `flipud 0`, `degrees 0` | la fumée monte et l'horizon est horizontal |
| **Données** | splits sans fuite (dHash + union-find), sous-ensemble `dfire_dhash_disjoint` | un score honnête |
| **Seuil** | 0,379 = F1 max sur la validation D-Fire | ⚠️ choisi sur D-Fire, pas sur des tours |
| **Inférence** | SAHI, tuiles 640, recouvrement 20 %, plus une passe globale | voir les petites fumées sur 3072×2048 |
| **Reproductibilité** | `seed 42`, `deterministic`, AMP | même résultat à chaque relance |

### 4. Ce qu'on peut ajuster, classé par impact attendu

#### A. Les données (le levier le plus fort, priorité M2 v2)

| Méthode | Ce que ça corrige | Coût |
|---|---|---|
| **Négatifs durs de tours** : images avant ignition FIgLib **2016–2021** (2022–2023 réservées à la validation, jamais 2024–2026), ajoutées comme images « fond » sans boîte, environ 10 à 20 % du jeu | apprend au modèle que nuages, brume et reliefs ≠ fumée. **Vise directement nos 2 035 FP** | moyen (préparer les images, réentraîner environ 3 h) |
| **Hard negative mining ciblé** : faire tourner le modèle sur 2016–2021 et ne garder que les images où il se trompe | plus efficace que des négatifs aléatoires | faible une fois l'éval en place |
| **Positifs de tours** : boîtes HPWREN / Pyro-SDIS, en attente de validation par M. Sammari | aujourd'hui, seulement 737 images de tour au total (dont 97 au test), toutes positives | dépend de la licence |
| **Entraîner sur des tuiles** de tour (découpe 640 de 3072×2048) | **supprime l'écart entraînement / inférence** : le modèle s'entraîne sur des images réduites mais tourne sur des tuiles pleine résolution | moyen |

#### B. L'inférence (sans réentraîner, presque gratuit)

| Paramètre | Actuel | À tester | Effet attendu |
|---|---|---|---|
| Seuil de confiance | 0,38 | choisi sur une **validation FIgLib** (règle P2) | le bon point de fonctionnement |
| Taille des tuiles SAHI | 640 | 960 ou 1024 | moins de tuiles, moins de détails trompeurs, petites fumées encore visibles |
| Recouvrement | 20 % | 10–15 % | moins de doublons, plus rapide (620 ms → environ 400 ms) |
| Masque par caméra (ciel, zones fixes) | aucun | ignorer les zones qui sonnent toujours | élimine les FP « sdsc 100 % » |
| Taille minimale de boîte, IoU de fusion | par défaut | à régler | supprime les petits artefacts |

⚠️ Il faut relancer le GPU (environ 30 min par configuration), et **enregistrer les boîtes** pour le masque.

#### C. La logique temporelle (M3 / M4, notre vraie réponse au problème)

| Méthode | Simulation sur nos scores (exploratoire) |
|---|---|
| Image seule | 65 % de séquences en FA, 2 min |
| 3 images sur 5 (persistance) | 48 % en FA : **insuffisant**, car les FP persistent aussi |
| **Hausse du score** par rapport aux 10 images précédentes | **25 % en FA**, 67 % détectés, 4,5 min |
| Boîte immobile pendant N images → suppression (nécessite les positions) | non mesuré encore |
| Modèle spatio-temporel M3 (pile de frames, différence d'images) | module M3 (rôle A) |

La fumée **apparaît et grandit** ; un rocher ou une brume fixe **reste**. Détecter un **changement** plutôt qu'une présence, c'est exactement ce que demande M3.

#### D. Les hyperparamètres d'entraînement (gains plus faibles, après A — détail en section 11)

| Paramètre | Actuel | Option | Pourquoi / pourquoi pas |
|---|---|---|---|
| `imgsz` | 640 | 960 ou 1280 | aide les petites fumées. Coût : environ 2–4× le temps GPU |
| Taille du modèle | v8s | v8m ou YOLO11s | plus de capacité. Coût : plus lent sur l'edge (Stage 2) |
| `mixup` | 0 | 0,1 | robustesse aux fonds variés |
| `copy_paste` | 0 | inutile ici | il faut des masques de segmentation, qu'on n'a pas |
| `hsv_v`, flou, brouillard | 0.4 | ajouter un **brouillard / brume** simulé | les FP ressemblent à de la brume |
| `cls` (poids de la loss de classification) | 0.5 | 0,7–1,0 | pénalise plus les fausses détections |
| `freeze` | 0 | 10 (geler le backbone) pour un fine-tuning sur tours | évite d'oublier D-Fire avec peu de données de tour |
| `lr0` / epochs | 0.01 / 100 | inchangés | la convergence était correcte (meilleure époque 64, arrêt propre) : pas de problème ici |
| `model.tune()` (recherche génétique) | non | ❌ pas maintenant | des dizaines de runs, alors qu'on a 30 h de GPU par semaine ; et il optimise D-Fire, pas FIgLib |

#### Sur le dropout et le checkpoint

- **Dropout** : dans Ultralytics, le paramètre `dropout` ne s'applique **qu'aux modèles de classification**, pas à la détection YOLOv8. Et surtout, notre problème n'est pas le surapprentissage. Les mAP val (0,843) et test (0,844) sont presque identiques : le modèle généralise bien **sur D-Fire**. La régularisation est déjà assurée par le weight decay, l'EMA et les augmentations.
- **Checkpoint** : on utilise déjà `best.pt`, mais il est choisi sur la **validation D-Fire**. L'amélioration utile : choisir l'époque, puis le seuil, sur une **validation FIgLib** (fausses alertes par séquence et délai), car c'est ce qui compte en production.

Le plan détaillé, avec son raisonnement, est en section 13.

---

## 11. Le rôle de chaque hyperparamètre d'entraînement

Pour chaque paramètre, même structure : **rôle → mécanisme → effet si on l'augmente ou l'ajoute → risque → notre verdict**.

---

### 1. `imgsz` : la résolution d'entraînement (actuel : 640)

**Rôle.** La taille, en pixels, à laquelle chaque image est redimensionnée avant d'entrer dans le réseau.

**Mécanisme.** YOLO réduit l'image à travers des couches successives et produit des grilles de prédiction aux pas 8, 16 et 32. À 640 px, la grille la plus fine fait 80×80 cases. Une fumée qui occupe 10 px dans l'image tient dans à peine une case, donc le réseau n'a presque aucun pixel pour la reconnaître.

**Si on passe à 960 ou 1280.**
- ✅ Les petits objets occupent plus de pixels, ce qui améliore le rappel des fumées lointaines.
- ❌ Le calcul croît avec le **carré** de la taille : 960 coûte environ 2,25× et 1280 environ 4× en temps GPU et en mémoire. Il faut réduire le `batch` (32 → 16 ou 8).
- ❌ Sur l'edge (Stage 2), l'inférence devient elle aussi 2 à 4× plus lente.

**Piège important.** Augmenter `imgsz` n'apporte rien si les images sources sont **plus petites** que la cible. Agrandir une image de 640 px à 1280 n'ajoute aucune information, seulement des pixels interpolés. Pour nos tours en 3072×2048, la vraie solution est **d'entraîner sur des tuiles** à pleine résolution (levier A), qui imitent exactement ce que voit SAHI.

**Verdict.** Utile seulement avec des images de tour haute résolution, sinon c'est du GPU gaspillé.

---

### 2. La taille du modèle : v8s → v8m ou YOLO11s

**Rôle.** La « capacité » du réseau, c'est-à-dire le nombre de paramètres qu'il peut ajuster pour apprendre.

| Modèle | Paramètres | Calcul (GFLOPs) | mAP COCO |
|---|---|---|---|
| YOLOv8s (actuel) | 11,2 M | 28,6 | 44,9 |
| YOLOv8m | 25,9 M | 78,9 | 50,2 |
| YOLO11s | 9,4 M | 21,5 | 47,0 |

**Mécanisme.** Plus de couches et de filtres permettent d'apprendre des distinctions plus fines, par exemple entre la texture d'une fumée et celle d'une brume.

**Si on prend v8m.**
- ✅ Il apprend mieux les cas difficiles, **à condition d'avoir des exemples difficiles** : un modèle plus gros n'invente pas les négatifs de tour qui nous manquent.
- ❌ Environ 3× plus lent, et il surapprend plus facilement avec peu de données.

**Si on prend YOLO11s.** Il est plus récent, **plus léger et meilleur** sur COCO. C'est l'option la plus intéressante pour l'edge, car il change d'architecture sans coût supplémentaire.

**Verdict.** On ne change pas maintenant. Si on change plus tard, YOLO11s plutôt que v8m, et seulement après avoir corrigé les données, pour savoir ce qui a réellement amélioré le score.

---

### 3. `mixup` : le mélange de deux images (actuel : 0)

**Rôle.** Une augmentation qui superpose deux images d'entraînement.

**Mécanisme.** `image = λ·A + (1−λ)·B`, avec un λ autour de 0,5. Les boîtes des deux images sont conservées. Le réseau voit alors des scènes semi-transparentes et irréalistes, ce qui l'empêche de se fier à un seul indice simple.

**Si on met 0,1** (mixup appliqué à 10 % des images) :
- ✅ Le modèle généralise mieux face à des fonds variés.
- ⚠️ **Risque spécifique à la fumée** : la fumée est elle-même semi-transparente. Un mixup produit des « voiles » partout dans l'image, et on pourrait apprendre au modèle que *tout voile = fumée*. Or c'est exactement notre problème avec la brume.

**Verdict.** À tester avec prudence (0,05–0,1) et à mesurer sur la validation FIgLib. Ce n'est pas un gain garanti.

---

### 4. `copy_paste` : copier-coller d'objets (actuel : 0)

**Rôle.** Découper un objet d'une image et le coller dans une autre, pour multiplier les positions et les fonds.

**Mécanisme.** Il faut le **contour exact** de l'objet (un masque de segmentation) pour le découper proprement. Avec une simple boîte, on collerait aussi un rectangle de paysage.

**Verdict.** **Inutile pour nous** : D-Fire et HPWREN n'ont que des boîtes. Dans Ultralytics, `copy_paste` n'a d'effet qu'avec des étiquettes de segmentation.

---

### 5. `hsv_v`, flou et brouillard : les augmentations photométriques

**Rôle.** Modifier l'apparence des pixels (lumière, couleur, netteté) sans changer la géométrie.

| Paramètre | Actuel | Ce qu'il fait |
|---|---|---|
| `hsv_h` | 0,01 | change légèrement la teinte (très peu : la fumée grise ne doit pas devenir verte) |
| `hsv_s` | 0,5 | fait varier la saturation de ±50 % (couleurs ternes ou vives) |
| `hsv_v` | 0,4 | fait varier la luminosité de ±40 % (aube, plein soleil, contre-jour) |
| `Blur` | 5 % | rend l'image floue (mise au point, compression) |
| `ImageCompression` | 20 % | ajoute des artefacts JPEG comme ceux des tours |
| `ToGray` | 12 % | passe l'image en gris (caméras IR la nuit) |

**Ajouter du brouillard simulé** (`RandomFog` d'Albumentations) :
- ✅ **Sur les images sans fumée**, le modèle apprend qu'un voile uniforme n'est pas de la fumée. Cela vise nos fausses alertes.
- ❌ **Sur les images avec fumée**, un brouillard trop fort peut **cacher** la fumée alors que la boîte reste : on fabrique des étiquettes fausses et le modèle apprend du bruit.

**Si on augmente `hsv_v`** (par exemple 0,6), on gagne en robustesse aux éclairages extrêmes. Mais des images trop sombres ou trop claires peuvent rendre la fumée invisible : même risque d'étiquette fausse.

**Verdict.** Un brouillard léger (p ≈ 0,1, intensité faible). Les vrais négatifs de tour (levier A) restent bien plus efficaces qu'une brume simulée.

---

### 6. `cls` : le poids de la loss de classification (actuel : 0,5)

**Rôle.** La loss totale de YOLO est une **somme pondérée de trois erreurs** :

```
loss = box × (erreur de position) + cls × (erreur « fumée ou pas ») + dfl × (précision des bords)
          7.5                          0.5                              1.5
```

**Mécanisme.** Chaque poids dit au réseau quelle erreur compte le plus. Avec `cls` à 0,5 contre `box` à 7,5, le réseau est surtout poussé à bien **placer** ses boîtes, et moins à bien **décider** s'il y a de la fumée.

**Si on monte `cls` à 0,7–1,0.**
- ✅ Une détection sur un fond sans fumée coûte plus cher pendant l'entraînement. Les scores deviennent plus prudents et mieux séparés, ce qui peut réduire les FP.
- ❌ Les boîtes peuvent devenir un peu moins précises (mAP50-95 en baisse).
- ⚠️ **Limite importante** : la loss ne pénalise que les erreurs sur les images **vues** à l'entraînement. Sans images de tour négatives, monter `cls` ne fait pas apprendre au modèle à rejeter la brume des tours. Ce réglage amplifie les négatifs durs, il ne les remplace pas.

**Verdict.** À tester **avec** les négatifs durs (M2 v2), pas seul.

---

### 7. `freeze` : geler des couches (actuel : 0)

**Rôle.** Empêcher les premières couches du réseau de changer pendant l'entraînement.

**Mécanisme.** Un détecteur a trois parties :
1. le **backbone** (couches 0–9 de YOLOv8s) extrait des motifs génériques : bords, textures, formes ;
2. le **neck** combine ces motifs à plusieurs échelles ;
3. la **head** décide « fumée ici ».

`freeze=10` fige le backbone : seuls le neck et la head apprennent.

**Quand l'utiliser.** Pour un **fine-tuning** : on part de notre `best.pt` (qui connaît déjà D-Fire) et on l'adapte avec **peu** d'images de tour.
- ✅ Le modèle évite **l'oubli catastrophique**, c'est-à-dire perdre ce qu'il savait de D-Fire en apprenant les tours. On a moins de paramètres à ajuster, donc moins de surapprentissage, et l'entraînement va environ 30–40 % plus vite.
- ❌ Si les textures des tours sont vraiment nouvelles, un backbone gelé ne peut pas les apprendre.

**Verdict.** Une bonne option pour un fine-tuning rapide sur tours. On peut comparer `freeze=10` à `freeze=0` sur la même validation FIgLib.

---

### 8. `lr0` et `epochs` : la vitesse et la durée d'apprentissage

**Rôle de `lr0` (0,01).** La taille des pas que fait l'optimiseur pour corriger les poids.
- S'il est trop grand, l'entraînement oscille ou diverge (la loss explose).
- S'il est trop petit, l'apprentissage est très lent, ou bloqué dans un mauvais minimum.

Les paramètres qui l'accompagnent :

| Paramètre | Valeur | Rôle |
|---|---|---|
| `warmup_epochs` | 3 | démarre avec un lr faible pour ne pas casser les poids pré-entraînés |
| `cos_lr` + `lrf` | 0,01 | fait descendre le lr en cosinus jusqu'à 0,01 × 0,01 = 0,0001 à la fin, pour des pas fins et une convergence précise |
| `momentum` | 0,937 | garde l'élan des pas précédents, ce qui lisse les oscillations |
| `weight_decay` | 0,0005 | pousse les poids vers zéro : c'est la régularisation contre le surapprentissage |

**Rôle de `epochs` (100) et `patience` (20).** Le nombre maximal de passages sur tout le jeu de données, et l'arrêt anticipé si la validation ne progresse plus pendant 20 époques.

**Pourquoi ne pas y toucher.** Les courbes de l'entraînement montrent une convergence saine :
- la meilleure époque est la 64 ;
- l'arrêt automatique s'est fait à la 84 ;
- les mAP val (0,843) et test (0,844) sont presque égaux, donc il n'y a ni surapprentissage ni sous-apprentissage.

Changer le lr ou le nombre d'époques ne gagnerait au mieux que quelques millièmes **sur D-Fire**, sans effet sur les fausses alertes des tours.

**Exception.** Pour un fine-tuning sur tours à partir de `best.pt`, on **baisse** `lr0` (environ 0,001) et on fait moins d'époques (environ 30). Le modèle est déjà bon : on veut l'ajuster, pas le réapprendre.

---

### 9. `model.tune()` : la recherche automatique d'hyperparamètres

**Rôle.** Laisser un algorithme chercher la meilleure combinaison d'hyperparamètres.

**Mécanisme (algorithme génétique).**
1. On entraîne avec une configuration.
2. On « mute » quelques valeurs au hasard (lr, augmentations, poids des loss…).
3. On réentraîne et on garde la configuration si la fitness de validation s'améliore.
4. On recommence, typiquement 30 à 300 fois.

**Pourquoi pas maintenant.**
- ❌ **Coût** : même à 30 époques par essai, 50 essais représentent des dizaines d'heures, alors qu'on a 30 h de GPU par semaine.
- ❌ **Mauvaise cible** : il optimise la fitness sur la **validation D-Fire**, où on est déjà bons. Il ne verrait jamais nos fausses alertes FIgLib, donc il pourrait même les aggraver.

**Verdict.** À envisager en toute fin de projet seulement, avec une validation FIgLib comme cible.

---

### En résumé

| Paramètre | Ce qu'il contrôle | Notre problème (FP sur tours) | Priorité |
|---|---|---|---|
| **Données de tour** (négatifs, tuiles) | ce que le modèle a vu | ✅ **cause directe** | 1 |
| `cls` | importance de « fumée ou pas » | amplifie les négatifs | 2 (avec 1) |
| `freeze` + `lr0` bas | fine-tuning sans oubli | adapte aux tours | 2 (avec 1) |
| Brouillard léger | robustesse à la brume | aide un peu | 3 |
| `imgsz` | taille des petits objets | rappel, pas FP | 3 (avec tuiles) |
| `mixup` | généralisation | incertain (voiles) | 4 |
| Taille du modèle | capacité | seulement avec de bonnes données | 4 |
| `lr0`, `epochs` | convergence | déjà correcte | — |
| `copy_paste` | — | impossible sans masques | — |
| `tune()` | recherche auto | trop cher, mauvaise cible | — |

**Analogie.** Les hyperparamètres règlent **la façon d'étudier** : le rythme, la durée, l'importance de chaque exercice. Les données décident **de ce qu'on étudie**. Notre modèle échoue sur des questions (la brume des tours) qui n'étaient pas dans le cours, et aucune méthode d'étude ne compense un chapitre absent.

Exemple du futur entraînement M2 v2, en fine-tuning sur tours (à ne lancer qu'après la préparation des négatifs) :

```python
model = YOLO(BEST)               # part de notre best.pt (connaît déjà D-Fire)
model.train(
    data=DATA_V2,                # D-Fire + tuiles de tour + négatifs FIgLib 2016–2021
    imgsz=640,                   # tuiles déjà à pleine résolution : pas besoin d'agrandir
    epochs=30, patience=10,      # fine-tuning court
    lr0=0.001,                   # pas 10x plus petits : on ajuste, on ne réapprend pas
    freeze=10,                   # backbone gelé : évite d'oublier D-Fire
    cls=0.8,                     # une fausse détection coûte plus cher
    single_cls=True, seed=42, deterministic=True,
)
```

---

## 12. Glossaire : GFLOPs, mAP COCO et FIgLib

### GFLOPs : le coût de calcul d'un passage

- **Définition.** FLOPs = *FLoating-point OPerations*, le nombre d'opérations sur des nombres à virgule (multiplications, additions) qu'il faut pour traiter **une** image. G = giga = un milliard. YOLOv8s à 640 px : **28,6 GFLOPs**, soit 28,6 milliards d'opérations par image.
- **À ne pas confondre** avec FLOPS (S majuscule) = opérations **par seconde**, qui mesure la puissance d'une machine (un GPU T4 ≈ 65 000 GFLOPS en FP16).
- **Pourquoi c'est utile.** C'est une mesure du coût indépendante de la machine : à matériel égal, temps d'inférence, consommation et chaleur sont à peu près proportionnels aux GFLOPs. C'est le critère décisif pour l'edge (Stage 2).
- **Application à notre cas.** Avec SAHI, chaque image de tour demande **25 passages** (24 tuiles + 1 passe globale), soit environ 25 × 28,6 ≈ **715 GFLOPs par image**, contre 28,6 sur l'image entière. Cela explique les **620 ms contre 108 ms** mesurés. L'écart réel (environ ×6) est plus petit que ×25 parce que le GPU traite les tuiles en parallèle et qu'une partie du temps est fixe (lecture et décodage de l'image 3072×2048).
- **Conséquence.** Passer de YOLOv8s (28,6) à v8m (78,9) multiplierait aussi le coût de SAHI par environ 2,8. Des tuiles de 1024 au lieu de 640 réduisent le nombre de passages (12 au lieu de 24, avec le même recouvrement de 20 %).

### mAP COCO : le score de référence des détecteurs

- **COCO** (*Common Objects in Context*, Microsoft) : le jeu de référence mondial de la détection d'objets, avec 80 classes (personnes, voitures, chiens…). Les scores sont mesurés sur ses 5 000 images de validation (*val2017*).
- **IoU** (*Intersection over Union*) : le recouvrement entre la boîte prédite et la vraie boîte, de 0 (aucun) à 1 (parfait).
- **AP** (*Average Precision*) : pour une classe, l'aire sous la courbe précision / rappel. Elle résume la qualité de détection à tous les seuils de confiance.
- **mAP** : la moyenne des AP sur toutes les classes.
- **mAP50** : on compte une détection comme correcte si IoU ≥ 0,5 (notre 0,844). **mAP50-95** : la moyenne des mAP pour une IoU de 0,50 à 0,95 par pas de 0,05, donc beaucoup plus exigeante sur la précision des contours (notre 0,527). Le « mAP COCO » publié par Ultralytics (44,9 pour YOLOv8s) est un **mAP50-95**.
- **Comment le lire.** Ce chiffre compare la **capacité générale** des architectures sur le même jeu. Il ne prédit pas directement le score sur la fumée et ne se compare pas à nos chiffres (autres classes, autres images, autre métrique). Il sert à choisir un modèle : à GFLOPs proches, YOLO11s (47,0) apprend en général mieux que YOLOv8s (44,9).

### FIgLib : notre jeu de test « terrain »

- **FIgLib** (*Fire Ignition images Library*) a été construit par HPWREN, le réseau de caméras de l'Université de Californie à San Diego. Selon ses auteurs, c'est un jeu public de près de 25 000 images étiquetées de fumée de feux de forêt, prises par des caméras fixes en Californie du Sud.
- **Structure.** Chaque archive est une séquence d'une caméra autour d'une ignition, environ une image par minute, de −40 min à +40 min. Le nom de chaque image porte le temps relatif à l'ignition : négatif = avant le feu (pas de fumée), positif = après (fumée). L'étiquette porte sur **l'image entière**, sans boîte.
- **Notre usage.** C'est le seul jeu qui montre le scénario réel : des tours haute résolution (3072×2048), des paysages réels **sans** fumée avant l'ignition, et une fumée naissante minuscule. On a inventorié 529 archives (267 jours de feu). On teste sur **2024–2026** (152 séquences, 12 321 images), années postérieures à la publication des boîtes HPWREN d'entraînement (2020), donc sans fuite possible.
- **Le modèle de référence.** Les auteurs ont aussi proposé SmokeyNet, un modèle qui exploite l'information spatio-temporelle (plusieurs images successives) ; entraîné sur FIgLib, il dépasse les méthodes comparables et rivalise avec des opérateurs humains (Dewangan et al., *FIgLib & SmokeyNet*, Remote Sensing 14(4), 2022 — https://arxiv.org/abs/2112.08598). Cela confirme notre conclusion : sur ces caméras, l'information temporelle (M3) est décisive.

---

## 13. Plan d'amélioration proposé (à valider ensemble)

### 13.1 Le diagnostic : quatre causes, chacune appuyée par une observation

| # | Cause | Preuve dans nos résultats | Ce qui la corrige |
|---|---|---|---|
| 1 | **Aucun négatif de tour à l'entraînement** : les 737 images HPWREN sont **toutes** positives | fausses alertes stables de −40 min à 0 et concentrées par caméra (28 séquences ≥ 80 %, sdsc 100 %) | négatifs durs FIgLib |
| 2 | **Apprentissage par raccourci** : à l'entraînement, « image de tour » (fisheye, horodatage, style HPWREN) = toujours de la fumée | risque noté dès l'EDA (section 3) ; cohérent avec un taux de FP élevé sur **toutes** les tours | les mêmes négatifs : ils cassent la corrélation « tour = fumée » |
| 3 | **Écart d'échelle entraînement / inférence** : entraîné sur des scènes entières réduites à 640, utilisé sur des tuiles pleine résolution | mêmes poids : 2 035 FP avec SAHI contre 153 sur l'image entière | entraîner aussi sur des **tuiles** de tour |
| 4 | **Une image seule ne suffit pas** : brume fixe et fumée naissante se ressemblent sur une photo | la règle « hausse du score » fait passer les séquences en fausse alerte de 65 % à 25 % | logique temporelle M3 / M4 |

Le seuil (0,38), choisi sur D-Fire, aggrave le tout, mais il n'en est pas la cause.

**Raisonnement.** Ces quatre causes portent sur **ce que le modèle voit** (données, échelle, contexte temporel), pas sur **comment il apprend**. C'est pourquoi le plan commence par les données et l'évaluation, et laisse les hyperparamètres en second rang.

### 13.2 Les règles de méthode, non négociables

1. **Le test 2024–2026 est gelé.** On ne le regarde plus avant la mesure finale. Toutes les décisions (seuil, règles, époque, réglages) se prennent sur une **validation FIgLib**. Sinon nos chiffres seraient optimistes, et un jury le verrait.
2. **Un seul changement par expérience** (ablation). Si on change trois choses à la fois et que le score monte, on ne sait pas laquelle a servi, ni si une autre a nui.
3. **On juge sur les métriques opérateur** : la part de séquences en fausse alerte, la part de feux détectés et le délai médian. Le mAP D-Fire ne sert que de **garde-fou** contre l'oubli.
4. **Tout est tracé** : configuration, SHA des poids, JSON de résultats et commit, comme pour M2 v1.

### 13.3 Le découpage FIgLib proposé

| Ensemble | Années | Rôle | Pourquoi |
|---|---|---|---|
| **Réservoir d'entraînement** | 2016–2021 | négatifs durs (images avant ignition) | les plus anciennes ; peuvent recouper les boîtes HPWREN (2020), ce qui est sans risque pour un ensemble d'entraînement |
| **Validation** | 2022–2023 | réglages et sélection | postérieure aux boîtes HPWREN : aucune fuite ; proche du test dans le temps |
| **Test** | 2024–2026 | une seule mesure finale | déjà défini, gelé |

**Découpage par jour de feu**, jamais par image : deux caméras qui filment le même feu restent dans le même ensemble. C'est cohérent avec la règle « événement = jour » proposée à Ghofrane, dont le chargeur `role-b` (527 séquences, 40 554 images) peut fournir les données. Il faudra caler ce découpage avec elle.

**Point à vérifier :** une caméra du test peut aussi apparaître dans le réservoir (même tour, autre année). C'est réaliste, car un système déployé connaît ses caméras. Mais on rapportera aussi le score sur les **caméras jamais vues**, car le cas tunisien d'Achref, lui, n'aura que des caméras nouvelles.

### 13.4 Les objectifs proposés

| Métrique (validation FIgLib) | v1 SAHI @0,38 | Cible M2 v2 seul | Cible système M2 + M3/M4 |
|---|---|---|---|
| Séquences avec fausse alerte | 65 % | ≤ 30 % | **≤ 10 %** |
| Feux détectés | 97 % | ≥ 95 % | ≥ 90 % |
| Délai médian | 2 min | ≤ 3 min | ≤ 5 min |
| mAP50 test D-Fire (garde-fou) | 0,844 | ≥ 0,82 | — |

*Note du 15 décembre : la colonne « v1 SAHI @0,38 » reprend les chiffres du test. Mesurée sur la vraie validation 2022–2023, la référence est de 56 % de séquences en fausse alerte, 95 % de feux détectés et 3 min (section 13.9).*

**Raisonnement.** M2 seul ne peut pas tout faire : une image isolée reste ambiguë (cause 4). On lui demande de **réduire de moitié** les fausses alertes sans perdre de feux, puis M3/M4 doivent atteindre le niveau d'un système utilisable. Ces chiffres sont à discuter avec l'encadrant (règle P2 du cahier des charges).

### 13.5 Les phases

#### Phase 0 — Préparer l'évaluation (sans GPU, environ 1 jour)

| Tâche | Pourquoi |
|---|---|
| `figlib_eval` enregistre les **boîtes** (position, score) de chaque image, en JSONL | indispensable pour le masque par caméra, le filtre « boîte immobile » et le minage des négatifs durs |
| Ajouter la matrice de confusion et les statistiques par caméra au JSON | lecture directe, sans calcul hors notebook |
| Options `--tile-size`, `--overlap`, `--no-global` | tester l'inférence sans modifier le code |
| Liste des séquences de validation 2022–2023 (avec Ghofrane) | base de toutes les décisions |
| Tests unitaires pour chaque ajout | même discipline que les correctifs 0007/0008 |

#### Phase 1 — Mesurer le plafond sans réentraîner (environ 2 h de GPU)

1. v1 sur la validation, avec SAHI et sur l'image entière : c'est la **référence**.
2. Une grille d'inférence : tuiles 640 / 1024, avec ou sans passe globale, seuils de 0,1 à 0,7.
3. **Hors ligne, sans GPU**, à partir des boîtes enregistrées : un filtre « boîte au même endroit depuis N images → ignorée », et la règle « hausse du score ».

**Raisonnement.** Ces réglages ne coûtent presque rien. Ils disent combien on gagne **sans** toucher au modèle, ce qui permet ensuite d'attribuer honnêtement le gain de M2 v2 au réentraînement.

#### Phase 2 — M2 v2 : un fine-tuning sur des données de tour (environ 6 à 8 h de GPU)

**Construction du jeu de données**
- **Négatifs** : des tuiles 640 découpées dans les images **avant ignition** du réservoir 2016–2021, avec une **marge** : seulement les offsets ≤ −2 min, pour exclure les images ambiguës juste avant le feu.
  - 70 % de **négatifs durs** : les tuiles où v1 se trompe (score ≥ 0,1) ;
  - 30 % de tuiles **aléatoires** : pour ne pas apprendre seulement les pièges, mais aussi le paysage ordinaire.
- **Plafond par séquence** (environ 20 tuiles), pour qu'aucune caméra ne domine le jeu.
- **Pas d'images après ignition** comme négatifs : elles contiennent de la fumée, ce serait des étiquettes fausses. Elles ne peuvent pas non plus servir de positifs, car elles n'ont pas de boîtes.
- **Positifs** : D-Fire et HPWREN tels quels, plus des tuiles HPWREN si la résolution d'origine le permet (à vérifier).
- **Proportion** : environ 15 % d'images de fond (négatives) au départ. Ultralytics conseille 0 à 10 %, mais notre problème principal est justement le fond ; c'est un paramètre à ajuster si le rappel baisse.

**Expériences (un seul changement à la fois)**
Toutes partent de `best.pt`, avec 30 époques, `lr0 = 0.001` et le même `seed`.

| Expérience | Changement | Question posée |
|---|---|---|
| **E1** | + négatifs de tour | les négatifs suffisent-ils ? |
| **E2** | E1 + `freeze=10` | geler le backbone protège-t-il D-Fire sans perdre le gain ? |
| **E3** | meilleure de E1/E2 + `cls=0.8` | pénaliser plus la classification réduit-il encore les FP ? |
| **E4** (optionnelle) | meilleure + tuiles positives ou brouillard léger | gain supplémentaire sur les petites fumées ? |

**Sélection** : sur la validation FIgLib, on garde le modèle qui a **le moins de séquences en fausse alerte, à rappel ≥ v1**, et dont le mAP D-Fire ne baisse pas de plus de 0,02. On compare aussi quelques époques intermédiaires (`save_period`), car le `best.pt` d'Ultralytics est choisi sur D-Fire, pas sur les tours.

#### Phase 3 — M3 / M4 : la logique temporelle (surtout du CPU)

1. **Règles** réglées sur la validation : hausse du score par rapport aux images précédentes, suppression des boîtes immobiles, confirmation k images sur n.
2. **Si le temps le permet**, un modèle temporel appris : par exemple une petite tête qui reçoit la pile des recadrages d'une même zone sur plusieurs minutes, ou la différence entre images. C'est l'idée de SmokeyNet, à une échelle adaptée à 10 semaines.

**Raisonnement.** La fumée **apparaît et grandit** ; un décor trompeur **reste**. C'est la seule information qui sépare durablement les deux. C'est aussi ce qui a donné le plus gros gain dans nos simulations.

#### Phase 4 — Mesure finale et livraison

- Une seule mesure de M2 v2 + M3 sur le test 2024–2026, rapportée sans retouche.
- Export ONNX / INT8 (Stage 2), puis **re-mesure** sur la validation, car la quantification peut déplacer les scores et donc les fausses alertes.

### 13.6 Ce qu'on ne fait pas, et pourquoi

| Option écartée | Raison |
|---|---|
| Dropout | n'existe pas pour la détection YOLOv8 ; aucun surapprentissage (val 0,843 ≈ test 0,844) |
| Plus d'époques, autre `lr0` pour l'entraînement de base | convergence déjà saine (meilleure époque 64, arrêt à 84) |
| `model.tune()` | des dizaines de runs, et il optimise D-Fire au lieu de FIgLib |
| YOLOv8m | ×2,8 de calcul pour SAHI et l'edge, sans corriger le manque de données |
| Pseudo-étiquettes sur les images après ignition | boîtes générées par un modèle qui se trompe déjà : risque d'apprendre ses propres erreurs |

### 13.7 Le budget GPU

| Phase | GPU estimé |
|---|---|
| 1 — Référence et grille d'inférence | ≈ 2 h |
| 2 — E1 à E3 (+ E4), entraînement et évaluation | ≈ 6–8 h |
| 3 — Modèle temporel (optionnel) | ≈ 2–4 h |
| 4 — Mesure finale et export | ≈ 1 h |
| **Total** | **≈ 11–15 h**, soit environ la moitié d'une semaine de quota Kaggle (30 h) |

### 13.8 Les décisions à valider ensemble

1. Le découpage FIgLib **2016–2021 / 2022–2023 / 2024–2026** par jour de feu, en accord avec Ghofrane.
2. Les **objectifs** de la section 13.4 (à confirmer avec M. Sammari).
3. L'ordre **Phase 0 → 1 → 2 → 3**, avec la Phase 0 sans GPU en premier.
4. Les **expériences E1 à E3**, un seul changement à la fois, en fine-tuning depuis `best.pt`.
5. Le critère de sélection : **le moins de séquences en fausse alerte à rappel ≥ v1**, avec le garde-fou D-Fire.
6. Les options **écartées** de la section 13.6.

### 13.9 Résultats de la Phase 1 (15 décembre 2026)

**Ce qui a été fait.** Le modèle v1 a été évalué sur la validation FIgLib 2022–2023 : 59 séquences, 30 jours de feu, 4 689 images. Une image vide (0 octet) a été écartée, `Border36Fire-om-w-mobo-c/1699646403_+02226.jpg`. Trois réglages d'inférence ont été testés, et toutes les boîtes ont été enregistrées. Les règles temporelles du module `figlib_rules` ont ensuite été appliquées hors GPU. Notebook Kaggle `emberwatch-m2-figlib-val-eval`, commit `9ba80f4`.

**1. Les trois réglages d'inférence** (alerte dès qu'une image dépasse le seuil de 0,38)

| Réglage | Séquences avec fausse alerte | Feux détectés | Délai médian | Temps par image (T4) |
|---|---|---|---|---|
| SAHI 640 (v1) | **56 %** | 95 % | 3 min | 697 ms |
| SAHI 1024 | 34 % | 80 % | 4 min | 409 ms |
| Image entière | **5 %** | 64 % | 8,5 min | **118 ms** |

- **Ce qu'on voit.** Les tuiles de 640 px rendent le modèle très sensible, mais il prend la brume et les nuages pour de la fumée. Les tuiles de 1024 px divisent ces erreurs par 1,6. L'image entière les élimine presque toutes, mais détecte plus tard.

**2. Les règles temporelles** (meilleurs points, au niveau séquence)

| Réglage + règle | Fausse alerte | Détectés | Délai médian |
|---|---|---|---|
| Image entière, 0,38, persistance 2/3 | **0 %** | 63 % | 11 min |
| Image entière, 0,20, persistance 3/5 | 5 % | 66 % | 10 min |
| Image entière, 0,25, image seule | 14 % | 70 % | 7 min |
| SAHI 1024, 0,38, persistance 3/5 | 15 % | 73 % | 6 min |
| SAHI 640, 0,50, persistance 3/5 (meilleur SAHI 640) | 32 % | 78 % | 8 min |

- **Ce qu'on voit.** La confirmation sur k images parmi n est la règle la plus utile. Les règles « hausse du score » et « boîte immobile », prometteuses sur le test en section 9, apportent peu sur la validation : les fausses alertes de SAHI changent d'une image à l'autre (brume, nuages, lumière), elles ne sont donc pas seulement des décors fixes. Aucune règle ne ramène SAHI 640 sous 32 %.
- **Le prix de la fiabilité est la précocité.** Sous 5 min, SAHI 1024 détecte 49 % des séquences, contre 20 % pour l'image entière au seuil 0,25. Et 12 séquences sur 59 (20 %) ne sont détectées par aucun réglage : c'est une limite du modèle, pas de l'inférence.

**3. La décision.** Le point de fonctionnement retenu est l'**image entière, au seuil 0,38, avec une persistance de 2 images sur 3**. C'est le seul réglage qui ne donne aucune fausse alerte sur la validation, et il est 6 fois plus rapide que SAHI 640. Avec 59 séquences, une séquence pèse 1,7 point : un écart de moins de 5 points entre deux réglages n'est pas significatif.

**4. La mesure unique sur le test 2024–2026** (152 séquences, 12 321 images)

| Jeu | Séquences avec fausse alerte | Feux détectés | Délai médian | Détectés à 5 / 10 / 20 min |
|---|---|---|---|---|
| Validation 2022–2023 | 0 % (0 sur 59) | 63 % | 11 min | — |
| **Test 2024–2026** | **6,6 % (10 sur 152)** | **75 %** | **11 min** | 13 % / 37 % / 62 % |

- **Ce qu'on voit.** Le réglage tient sur des données jamais utilisées pour le choisir : le délai est identique et la détection est même meilleure. Les fausses alertes se concentrent sur quelques caméras, avec des leurres persistants : `lp-e-mobo-c` (37 images sur 40), `cp-w-mobo-c` (36 sur 40, déjà problématique en validation), `sm-w-mobo-c`, `stgo-s`. *Corrigé par l'analyse visuelle (section 13.16) :* le cas `hp-e-mobo-c` (1,5 min avant l'ignition) est un rideau de pluie, et ce sont `ws-w`, `sm-w` et `mlo-s` qui montrent de vraies fumées avant l'heure déclarée.
- **Transparence.** Les scores de l'image entière sur le test figuraient déjà dans la section 9, au niveau de l'image seule. La combinaison choisie (persistance 2/3) n'avait jamais été mesurée sur le test avant cette mesure unique. Le test ne sert plus désormais à aucun réglage.

**5. Par rapport aux objectifs de la section 13.4.** L'objectif de fausses alertes du système (≤ 10 %) est atteint dès maintenant, sans réentraînement. Ceux de détection (≥ 90 %) et de délai (≤ 5 min) ne le sont pas : c'est ce que M2 v2 (Phase 2) doit améliorer, en remontant la détection **sans** remonter les fausses alertes. La sélection des expériences E1 à E3 se fera donc sur ce réglage : le moins de séquences en fausse alerte, à détection ≥ 63 % sur la validation.

**Fichiers :** `figlib_frames_*.csv`, `figlib_boxes_*.jsonl`, `figlib_sequences_*.csv`, `m2_figlib_*.json` et `m2_figlib_val_curves.png` (archive `m2_figlib_val_results.zip`), ainsi que la grille des règles `m2_figlib_val_rules_grid.csv`.

### 13.10 Version embarquée : export ONNX FP32 et INT8 (16 décembre 2026)

**Ce qui a été fait.** Notebook Kaggle `emberwatch-m2-edge`, exécuté sur CPU seul (4 cœurs Intel Xeon à 2,2 GHz, sans GPU), sans aucun réentraînement :
1. Export de `best.pt` en **ONNX FP32**, opset 17, entrée fixe 640 × 640.
2. Quantification **INT8 statique** (format QDQ, poids par canal, calibration MinMax).
   - Les 200 images de calibration viennent **uniquement du pool 2016–2021** : au plus 2 par séquence, 173 séquences, 52 % avec fumée.
   - La tête de détection (`model.22`, 66 nœuds) reste en float, car elle décode les boîtes et les scores.
3. Mesure de la latence sur les mêmes 300 images de validation. La latence comprend la lecture du JPEG, le prétraitement, l'inférence et le NMS.
4. Nouvelle mesure de la **validation 2022–2023** avec le réglage retenu (image entière, seuil 0,38, persistance 2/3). Le test n'est pas touché.

![Export edge : latence, métriques de validation et dispersion des scores INT8 contre FP32](figures/m2_edge_fp32_int8.png)

| Modèle | Taille | Latence par image | Caméras suivies à 1 image / 10 s | Séquences en fausse alerte | Feux détectés | Délai médian | F1 séquence |
|---|---|---|---|---|---|---|---|
| PyTorch (CPU) | 21,5 Mo | 353 ms | 28 | — | — | — | — |
| **ONNX FP32** | 44,7 Mo | **327 ms** | **31** | **0 %** | **62,7 %** | **11,0 min** | **0,771** |
| ONNX INT8 | 18,0 Mo | 267 ms | 38 | 5,1 % | 45,8 % | 17,0 min | 0,607 |

- **Ce qu'on voit.**
  - **ONNX FP32 reproduit exactement le modèle GPU.** L'écart moyen des scores par image avec le run GPU de la Phase 1 est de 0,003 (95e centile 0,012), et les métriques de validation sont identiques (0 %, 62,7 %, 11 min).
  - **L'INT8 est plus rapide de 18 % et 2,5 fois plus léger, mais il abîme les scores.**
    - La médiane du rapport INT8/FP32 vaut 0,51 sur les images où FP32 ≥ 0,3, et la corrélation n'est que de 0,75. Sur le nuage de points (à droite), les points s'écrasent sous la diagonale.
    - Le modèle rate donc 17 points de détection et alerte 6 min plus tard.
- **Ce n'est pas qu'un décalage de seuil.** En cherchant à nouveau le seuil (0,15 à 0,60) et la règle (1/1, 2/3, 3/5) sur la validation, le meilleur INT8 avec au plus 5 % de fausses alertes plafonne à F1 0,644 et 49 % de feux détectés, contre 0,784 pour FP32. La quantification a déformé le classement des images, pas seulement leur échelle.
- **Causes probables.**
  - La calibration MinMax sur 200 images est très sensible aux valeurs extrêmes des activations SiLU de YOLOv8.
  - Le CPU de Kaggle n'a pas d'instructions INT8 dédiées (VNNI/AMX), d'où le faible gain de vitesse.
- **Interprétation pour le déploiement.** FIgLib envoie 1 image par minute et par caméra. À 327 ms par image, un CPU à 4 cœurs suit environ **180 caméras** avec le modèle FP32. L'objectif du cahier des charges (au moins 1 image toutes les 10 s sur CPU) est atteint largement sans INT8.

**Décision.** Le modèle embarqué livré est **ONNX FP32** (`m2_fp32.onnx`, 44,7 Mo). L'INT8 statique est **écarté** et documenté comme un essai négatif : il dégrade la détection de 17 points pour gagner 60 ms. Les pistes, si un gain de vitesse devenait nécessaire :
- calibration par entropie ou percentile, sur 500 images ou plus ;
- quantification partielle (backbone seulement) ;
- OpenVINO sur un CPU Intel récent.

**Fichiers :** `m2_edge_benchmark.json`, `figlib_val_scores_cpu.csv` (scores FP32 et INT8 par image), `m2_fp32.onnx`, `m2_int8.onnx` (archive `m2_edge_results.zip`), ainsi que la grille des seuils `m2_edge_val_threshold_grid.csv`.

### 13.11 M3 v1 : un détecteur spatio-temporel par tuiles (16 décembre 2026)

**Objectif.** Une seule image ne sépare pas bien une jeune fumée de la brume. Le temps, lui, peut le faire : une fumée apparaît, monte et grandit, alors qu'un leurre reste immobile ou change au hasard. M3 doit apprendre ce mouvement, au lieu de la règle « k images sur n » appliquée à M2.

**Architecture** (inspirée de SmokeyNet, Dewangan et al. 2022, version allégée pour un T4). Notebook Kaggle `emberwatch-m3-temporal`, GPU T4, 35 min.
1. Chaque image passe en 1536 × 1024 et est découpée en une grille de **6 × 4 = 24 tuiles de 256 px**.
2. Un réseau **EfficientNet-B0** pré-entraîné sur ImageNet et **gelé** transforme chaque tuile en un vecteur de 1 280 valeurs. Ces vecteurs sont calculés une seule fois et **mis en cache**, en environ 23 ms par image.
3. Pour chaque tuile, on prend les **T dernières images**, de façon strictement causale : l'image t ne voit que les images d'avant. On y ajoute les **différences entre images consécutives**. Une projection linéaire puis un **GRU** résument l'évolution dans le temps.
4. Un **transformer** à 2 couches compare les 24 tuiles entre elles, avec un jeton CLS. Il sort un score pour l'image et un score par tuile. Le score final est la moyenne de σ(image) et de σ(tuile la plus suspecte).
5. **Données.** L'entraînement se fait sur le pool 2016–2021 : 24 722 images, 316 séquences, 140 jours. 15 % des jours servent de validation interne pour choisir l'époque. Le seuil et la règle sont choisis sur la **validation 2022–2023**, avec le meilleur F1 séquence à au plus 10 % de fausses alertes. Il y a **une seule mesure** sur le test 2024–2026. Un contrôle vérifie qu'aucun jour de feu n'est partagé entre les jeux.
6. **Ablations** exigées par le cahier des charges : T = 5 avec et sans différences, T = 3, et T = 1 (image seule, même architecture).

![Courbes de perte de M3 v1 : la perte d'entraînement baisse, la perte de validation interne monte dès l'époque 2](figures/m3_v1_courbes_perte.png)

**1. L'apprentissage.** Dans les quatre configurations, la perte d'entraînement tombe d'environ 1,03 à 0,09, alors que la perte de validation interne **monte** dès l'époque 2 (de 1,05 à 2,52 pour T = 5 avec différences). L'état retenu est donc toujours celui de l'**époque 1**. C'est un **sur-apprentissage** net, qui a deux causes :
- il y a beaucoup d'images (24 722) mais peu de scènes indépendantes (316 séquences), et le modèle retient les paysages ;
- le label « fumée dès la minute 0 » est bruité, car les premières minutes la fumée est souvent invisible, ce qui pousse le modèle à mémoriser.

![Test 2024–2026 : M2 avec persistance contre les quatre configurations de M3 v1](figures/m3_v1_vs_m2_test.png)

**2. Les résultats**

| Configuration | Seuil, règle (choisis sur val) | Val F1 | Val fausse alerte | Test F1 | Test fausse alerte | Test détectés | Test délai médian |
|---|---|---|---|---|---|---|---|
| M3 T = 5 + différences (principal) | 0,75, 1/1 | 0,558 | 5,1 % | 0,730 | **9,9 %** | 63,2 % | 14,0 min |
| M3 T = 5 sans différences | 0,55, 1/1 | 0,552 | 6,8 % | 0,707 | 19,1 % | 65,1 % | 12,0 min |
| M3 T = 3 + différences | 0,70, 1/1 | 0,607 | 5,1 % | 0,749 | 16,4 % | 69,7 % | 13,0 min |
| M3 T = 1 (image seule) | 0,70, 1/1 | 0,630 | 6,8 % | 0,732 | 18,4 % | 68,4 % | 12,0 min |
| **M2 image entière, 0,38, 2/3 (retenu)** | — | **0,771** | **0 %** | **0,826** | **6,6 %** | **75,0 %** | **11,0 min** |

- **Ce qu'on voit.**
  - **M3 v1 ne bat pas M2 + persistance**, et ce sur tous les axes du test.
  - **L'ablation des différences est le résultat utile.** À T = 5, les différences entre images **divisent par 2 les fausses alertes** sur le test (9,9 % contre 19,1 %), pour une détection proche. C'est cohérent avec la physique : une vraie fumée change d'une minute à l'autre, la plupart des leurres non.
  - **Le nombre d'images compte peu.** T = 1, 3 et 5 restent dans le même ordre de grandeur. La mémoire du GRU, seule, n'ajoute pas de détection dans ce régime de données.
  - **Les caméras absentes du pool** donnent un F1 de 0,792, contre 0,688 pour les caméras vues. Avec ces effectifs, cela ne montre aucune dépendance aux caméras d'entraînement.
- **La fusion M2 + M3 a été testée**, choisie sur la validation et mesurée une fois sur le test (`fusion_results.json`).
  - Le filtre « M2 **et** M3 » choisit un seuil M3 de 0,30, ce qui revient à ne rien filtrer.
  - La moyenne pondérée n'améliore pas la validation.
  - Il n'y a donc pas de fusion.
- **Remarque.** Pour information, M2 seul à 0,34–0,36 avec 2/3 donne un F1 test de 0,835–0,839, un écart non significatif par rapport à l'option A.
- **Qualité des données.** La séquence de test `20250823_Clubfire_starr-n-mobo-c` contient 89 couples (séquence, offset) en double. Les jointures se font sur le rang d'apparition pour ne pas créer de lignes fantômes.

**Décision.**
- Le système livré reste **M2 en image entière, seuil 0,38, persistance 2/3, exporté en ONNX FP32**.
- M3 v1 est présenté comme une **expérience documentée** : protocole sans fuite, ablations faites, résultat négatif expliqué. Ce que l'on retient : les différences d'images réduisent les fausses alertes, mais un apprentissage image par image sur 316 séquences sur-apprend.
- **M3 v2**, si le budget GPU le permet après M2 v2 :
  - modèle plus petit (d = 128), dropout 0,3, weight decay 0,05, bruit sur les features ;
  - 3 époques, avec le choix de l'époque par le F1 séquence et non par la perte ;
  - features conservées en sortie pour itérer sans les recalculer.

**Fichiers :** `m3_results.json`, `m3_main.pt`, `m3_val_scores_*.csv`, `m3_test_scores_*.csv` (archive `m3_results.zip`), `fusion_results.json` et `fusion_val_grid.csv`.

### 13.12 Règle d'alerte avec hystérésis (16 décembre 2026)

**Le problème.** La règle « 2 images sur 3 au-dessus de 0,38 » décide image par image. Quand le score d'un vrai feu oscille autour du seuil, l'alerte **clignote** : elle s'éteint puis se rallume. Sur le test, 38 % des feux détectés ont au moins une ré-activation, et l'alerte n'est active que 75 % du temps après la première détection. Pour un opérateur, une alerte qui s'éteint pendant qu'un feu grandit est une erreur grave.

**La règle** (calcul sur CPU, à partir des scores déjà enregistrés, sans réentraînement) :
- **Entrée** : l'alerte s'allume quand **2 des 3 dernières images ont un score ≥ 0,38**. C'est la règle existante, inchangée.
- **Sortie** : une fois allumée, l'alerte ne s'éteint qu'après **10 images consécutives (10 min) avec un score < 0,30**.
- Avoir deux seuils (0,38 pour entrer, 0,30 pour sortir) et une durée minimale est le principe de l'hystérésis, celui d'un thermostat : de petites oscillations autour d'un seuil unique ne font plus basculer l'état.

**Le choix, sur la validation 2022–2023 seulement.** Grille : seuil de sortie ∈ {0,10 ; 0,20 ; 0,30 ; 0,38} × durée ∈ {3, 5, 10, 15} min (`hyst_val_grid.csv`). Critère : **aucune ré-activation** sur la validation, avec la mémoire la plus courte (la durée la plus petite) puis la sortie la plus rapide (le seuil le plus haut). Résultat : **0,30 et 10 min**. Avec 15 min ou un seuil de 0,10, l'alerte resterait collée plus longtemps sans aucun gain mesuré.
- **La détection n'est pas modifiée par construction.** Une détection compte seulement si la condition d'entrée est remplie après l'ignition. L'hystérésis ne peut donc pas « créer » une détection en prolongeant une fausse alerte d'avant l'ignition.

![Exemple du test : sans hystérésis, l'alerte d'un vrai feu s'éteint 3 fois ; avec hystérésis, elle reste continue](figures/alerte_hysteresis_exemple.png)

**Mesure unique sur le test 2024–2026** (152 séquences, réglage M2 retenu)

| Règle | Séquences en fausse alerte | Détectés | Délai médian | F1 séquence | Feux avec ré-activation | Alerte active après détection | Épisodes de fausse alerte par caméra-jour | Minutes de fausse alerte par caméra-jour |
|---|---|---|---|---|---|---|---|---|
| 2/3 seule | 6,6 % | 75,0 % | 11 min | 0,826 | 37,7 % | 74,9 % | 4,7 | 36 |
| **2/3 + hystérésis (0,30, 10 min)** | 6,6 % | 75,0 % | 11 min | 0,826 | **0,9 %** | **95,6 %** | **2,4** | 55 |

- **Ce qu'on voit.**
  - **L'alerte d'un vrai feu ne clignote presque plus** : 1 feu sur 114 a une ré-activation, contre 43. Une fois détecté, un feu reste en alerte 96 % du temps.
  - **Le nombre d'épisodes de fausse alerte est divisé par 2** (de 4,7 à 2,4 par caméra-jour). Plusieurs alertes brèves sur un même leurre fusionnent en une seule, ce qui fait moins de notifications pour l'opérateur.
  - **Le prix** : chaque fausse alerte dure plus longtemps, ce qui donne 55 min de fausse alerte par caméra-jour, contre 36. C'est un compromis assumé : un opérateur acquitte **une** notification, il ne subit pas une durée.
  - Le F1, la détection et le délai ne changent pas, comme prévu.

**Décision.** La règle d'alerte livrée est : **entrée = 2 images sur 3 ≥ 0,38 ; sortie = 10 min consécutives < 0,30**. Elle s'applique telle quelle à la sortie ONNX FP32 de la version embarquée.

**Qualité des données.** Deux séquences de test (`20250823_Clubfire_starr-n-mobo-c` et `-m`) contiennent des couples (séquence, offset) en double. Les calculs ordonnent par offset puis par rang d'apparition.

**Fichiers :** `hyst_val_grid.csv`, `hyst_results.json` et la figure `alerte_hysteresis_exemple.png`.

### 13.13 Model cards et cas d'échec (16 décembre 2026)

Les model cards de M2, de la version embarquée et de M3 sont dans [M2_M3_MODEL_CARDS.md](M2_M3_MODEL_CARDS.md). Pour chaque modèle, elles donnent l'usage prévu, ce qui est hors usage, les données, les métriques, les limites, les licences et la manière de reproduire. Les cas d'échec ont été chiffrés en ventilant la **mesure unique** du test FIgLib 2024–2026, sans refaire aucun réglage :

| Condition (heure locale de Californie) | Séquences | Détectés | Fausse alerte | Délai médian |
|---|---|---|---|---|
| Jour, 10 h–16 h | 102 | **85 %** | 7 % | 10 min |
| Matin, 7 h–9 h (soleil bas) | 18 | 67 % | 11 % | 12 min |
| Soir, 17 h–19 h (soleil bas) | 16 | 75 % | 6 % | 17 min |
| **Nuit, 20 h–6 h** | 16 | **19 %** | 0 % | ≈ 25 min |
| Caméras monochromes | 9 | 56 % | 11 % | 19 min |
| Été / autres mois | 84 / 68 | 76 % / 74 % | **10 %** / 3 % | — |

- **Ce qu'on voit.**
  - Le détecteur est fiable de jour.
  - La nuit est le principal angle mort (3 feux sur 16), car une fumée non éclairée est invisible pour une caméra visible.
  - Le soleil bas retarde la détection.
  - L'été double les fausses alertes. L'analyse visuelle (section 13.16) montre surtout des orages d'été (rideaux de pluie) et de vraies fumées avant l'heure déclarée.
- **Décision.** La model card précise que M2 **ne couvre pas la nuit** : un opérateur ou un capteur thermique doit prendre le relais. Les leurres d'été et des caméras à risque sont la cible des négatifs durs de M2 v2.

### 13.14 M2 v2 (E1) : fine-tuning avec des négatifs durs de tours (16 décembre 2026)

**Hypothèse testée.** v1 se trompe surtout sur des paysages de tours qu'il n'a jamais vus en entraînement : brume, nuages bas, reliefs. En lui montrant des images de tours **sans fumée**, il devrait baisser ses fausses alertes. On pourrait alors baisser le seuil, et donc détecter plus tôt.

**Ce qui a été fait.** Notebook Kaggle `emberwatch-m2v2-e1`, GPU T4, 2 h 40.
1. **Même jeu que v1.** D-Fire + HPWREN ont été reconstruits avec le même code et les mêmes réglages. Le split est vérifié dans le code : 14 663 / 3 198 / 4 403.
2. **Négatifs.** Ils viennent **uniquement du pool 2016–2021**, d'images à au moins 2 min avant l'ignition. Les 11 913 candidats ont été notés par v1 en image entière : 7 % ont un score ≥ 0,10, et 3 % ≥ 0,38.
   - **2 368 négatifs retenus** (≈ 14 % du nouveau jeu d'entraînement) : 478 « durs » (score ≥ 0,10, au plus 14 par séquence) et 1 890 aléatoires (au plus 6 par séquence).
   - Ils couvrent 316 séquences et 99 caméras, avec un label vide.
   - Il n'y avait que 478 négatifs durs disponibles, contre 1 664 visés : v1 se trompe rarement en image entière.
3. **Entraînement.** Fine-tuning à partir de `best.pt` v1, avec **le même code et les mêmes hyperparamètres** (Albumentations incluses), sauf lr0 = 0,001, 30 époques au plus, patience 10.
   - Arrêt anticipé à l'époque 11. Le meilleur checkpoint selon la validation D-Fire est celui de l'époque 1.
4. **Garde-fou.** Sur le test D-Fire + HPWREN, le mAP@0,5 passe de 0,844 à **0,837** (−0,008, sous la limite fixée de −0,02). Le mAP@0,5:0,95 passe de 0,527 à 0,519.
5. **Choix sur la validation FIgLib 2022–2023**, puis **une seule mesure** sur le test 2024–2026, avec v1 mesuré sur **les mêmes images**.

![M2 v2 contre v1 : moins de fausses détections par image, mais aussi moins de vraies ; même compromis par séquence](figures/m2v2_e1_vs_v1.png)

**Résultats**

| Modèle, réglage | Val fausse alerte | Val détectés | Test fausse alerte | Test détectés | Test délai médian | Test F1 séquence |
|---|---|---|---|---|---|---|
| **v1, 0,38, 2/3 (retenu)** | 0 % | **62,7 %** | 5,3 % | **75,0 %** | 11,0 min | **0,832** |
| v2, 0,38, 2/3 (même réglage) | 0 % | 49,2 % | **3,3 %** | 67,1 % | 11,0 min | 0,788 |
| v2, 0,30, 1/1 (choix du notebook) | 0 % | 57,6 % | 6,6 % | 74,3 % | **9,1 min** | 0,822 |
| v2, 0,26, 1/1 (meilleur F1 val à 0 % de fausse alerte, grille fine) | 0 % | 61,0 % | 7,2 % | 75,7 % | 9,1 min | 0,827 |

*Remarque.* v1 donne ici 5,3 % de fausse alerte et un F1 de 0,832 sur le test, contre 6,6 % et 0,826 en section 13.9. Cette mesure-ci utilise des images de test réduites à 1536 px de large, comme le pool. L'écart correspond à 2 séquences sur 152. La comparaison v1 / v2 se fait sur les mêmes images.

- **Ce qu'on voit.**
  - **Les négatifs ont surtout « refroidi » le modèle.** Sur le test, la part des images avant ignition qui dépassent 0,38 est **divisée par 4** (2,6 % → 0,6 %). Mais la part des images avec fumée au-dessus du seuil baisse aussi (40 % → 33 %). Le modèle est devenu plus prudent partout, sans mieux séparer la fumée des leurres.
  - Au même réglage, v2 a moins de fausses alertes (3,3 % contre 5,3 %), mais rate 8 % de feux en plus.
  - En baissant le seuil pour retrouver la détection de v1, on retombe sur le **même compromis** : environ 75 % de détection et 7 % de fausse alerte. Le délai est 2 min plus court (9 contre 11 min), mais avec une ou deux séquences en fausse alerte de plus.
  - Sur la validation, la courbe détection / fausse alerte de v2 reste sous celle de v1 (figure, à droite).
- **La règle fixée à l'avance n'est pas remplie.** Il fallait au moins autant de feux détectés que v1 sur la validation (62,7 %), avec moins de fausses alertes. Aucun checkpoint de v2 n'y arrive : le meilleur atteint 61,0 %.
- **Pourquoi.**
  1. Il y avait peu de vrais négatifs durs (478), car v1 se trompe déjà rarement en image entière. Les 1 890 négatifs aléatoires apprennent surtout au modèle à baisser ses scores.
  2. Le checkpoint est choisi sur la validation D-Fire, qui ne contient pas de tours sans fumée. Le critère ne voit donc pas l'effet recherché.
  3. Les leurres qui restent sont persistants et propres à certaines caméras (`lp-e`, `cp-w`, `sm-w`, `stgo-s`), alors que les négatifs du pool viennent d'autres caméras ou d'autres jours.

**Décision.** **On garde v1.** Le système livré ne change pas : image entière, 0,38, persistance 2/3, hystérésis, ONNX FP32. E1 est documenté comme un résultat négatif honnête : le protocole a été fixé avant de voir le test, et le test n'a servi qu'une fois. Pour aller plus loin :
- choisir le checkpoint sur la validation FIgLib, pas sur D-Fire ;
- utiliser plus de négatifs durs et moins d'aléatoires ;
- ajouter des fumées de tours positives (Pyro-SDIS), pour que le modèle apprenne aussi « ça, c'est de la fumée » sur ce domaine.

**Fichiers :** `m2v2_e1_results.json`, `results.csv` (courbes), `m2v2_negatives.csv`, `m2v2_val_grid.csv`, `val_scores.csv` et `test_scores.csv` (archive `m2v2_results.zip`), ainsi que `val_fine_grid.csv` et `test_compare.json`.

### 13.15 Comparaison RT-DETR / YOLOv8s (17 décembre 2026)

**Pourquoi.** Le cahier des charges (M2) demande de comparer YOLO à un détecteur de type transformer. RT-DETR est le transformer temps réel de référence dans Ultralytics. Il est souvent présenté comme plus précis que YOLO à vitesse égale sur COCO.

**Ce qui a été fait.** Notebook Kaggle `emberwatch-m2-rtdetr`, GPU T4, 7 h 16.
1. **Même jeu que v1.** D-Fire + HPWREN reconstruits avec le même code ; le split 14 663 / 3 198 / 4 403 est vérifié dans le code.
2. **RT-DETR-L** pré-entraîné COCO. Taille 640, mêmes augmentations que v1 (mosaïque, échelle, miroir, HSV, nos Albumentations), même graine.
   - Seul l'optimiseur change : AdamW, lr 1e-4, batch 8. Un transformer diverge avec le SGD 0,01 de YOLO, et prend environ 4 fois plus de mémoire.
   - Budget fixé à 6,5 h, soit **26 époques** (v1 : 84). Le mAP de validation plafonne sur les 4 dernières époques (0,804–0,808) : un entraînement plus long gagnerait peu.
3. **Règle de décision fixée avant le run.** RT-DETR remplace YOLOv8s seulement si, sur la validation FIgLib 2022–2023, il fait au plus autant de fausses alertes que v1 (0,38, 2/3) à détection au moins égale, et tourne en moins de 10 s par image sur CPU. Le test 2024–2026 n'est mesuré que dans ce cas.

![RT-DETR-L contre YOLOv8s v1 : courbe d'apprentissage et compromis détection / fausse alerte sur la validation FIgLib](figures/m2_rtdetr_vs_yolo.png)

**Résultats**

| | YOLOv8s v1 (retenu) | RT-DETR-L |
|---|---|---|
| Paramètres / poids | **11,1 M / 22,5 Mo** | 32,8 M / 66,2 Mo |
| Calcul (GFLOPs, 640) | **28,4** | 105,3 |
| Test D-Fire + HPWREN : mAP@0,5 | **0,844** | 0,805 |
| Test D-Fire + HPWREN : mAP@0,5:0,95 | **0,527** | 0,470 |
| Précision / rappel (test D-Fire) | 0,828 / **0,806** | **0,849** / 0,747 |
| Inférence GPU T4 (modèle seul, lot de 16) | **6,2 ms** | 38,8 ms |
| CPU 4 cœurs, image FIgLib complète (lecture comprise) | **175 ms** | 804 ms |
| Validation FIgLib, réglage à détection égale (62,7 %) | **0 % de fausse alerte** (0,38, 2/3) | 8,5 % (0,55, 2/3) |
| Validation FIgLib, détection à 0 % de fausse alerte | **62,7 %** | 33,9 % (0,75, 2/3) |
| Validation FIgLib, meilleur F1 séquence | **0,781** (0,20, 2/3) | 0,764 (0,45, 1/1, 15 % de fausse alerte) |

- **Ce qu'on voit.**
  - **RT-DETR est moins bon partout**, sauf pour la précision par boîte sur D-Fire (0,849 contre 0,828). Il est un peu plus prudent sur les boîtes, mais il manque plus de fumée.
  - Sur les tours FIgLib, il fait **beaucoup plus de détections avant l'ignition** : 2,6 % des images sans fumée dépassent son seuil, contre 0,13 % pour v1 à 0,38. Pour détecter autant de feux que v1, il faut accepter 8,5 % de séquences en fausse alerte, contre 0 %.
  - Il détecte plus tôt à seuil bas (délai médian 5 min à 0,20), mais au prix de 30 à 40 % de séquences en fausse alerte : inutilisable sur des tours.
  - Il est **4,6 fois plus lent sur CPU** et 6 fois plus lent sur GPU, pour 3 fois plus de paramètres. Il reste sous le budget du cahier des charges (une image toutes les 10 s par caméra), mais une même machine suivrait 4 à 5 fois moins de caméras.
- **La règle fixée à l'avance n'est pas remplie.** Le test 2024–2026 n'a donc **pas** été utilisé pour cette expérience.
- **Pourquoi, probablement.**
  1. **Moins de données qu'il n'en faut à un transformer.** 14 663 images, c'est peu pour RT-DETR, qui apprend ses requêtes d'objets sans a priori local. YOLO, convolutif, généralise mieux sur un petit jeu.
  2. **La fumée est une cible diffuse, sans bord net.** L'appariement un-à-un de DETR (algorithme hongrois) récompense des boîtes bien délimitées ; les panaches fins ou étalés s'y prêtent mal.
  3. **Moins d'époques** (26 contre 84). C'est une limite de la comparaison, mais la courbe plafonne : ce n'est pas l'explication principale.

**Décision.** **On garde YOLOv8s v1.** Il est plus précis sur D-Fire, bien meilleur sur les tours à fausse alerte égale, 4,6 fois plus rapide sur CPU et 3 fois plus léger. RT-DETR est documenté comme une comparaison faite selon le cahier des charges, avec un protocole fixé avant le run et un test non consommé.

**Fichiers :** `rtdetr_results.json`, `results.csv` (courbes), `rtdetr_val_grid.csv`, `val_scores.csv`, `args.yaml` (projet `m2-rtdetr/`), poids `m2_rtdetr_l_best.pt` dans `rtdetr_results.zip`.

### 13.16 Analyse d'erreurs par catégorie (17 décembre 2026)

**Pourquoi.** Le cahier des charges demande une analyse des erreurs : feux manqués et fausses alertes, classés par catégorie. On l'a faite sur le test FIgLib 2024–2026, avec le réglage livré (image entière, 0,38, 2 images sur 3). Rien n'a été réglé à nouveau : on regarde seulement les erreurs.

**Méthode.**
1. **Classement à partir des scores** (`test_error_catalogue.csv`) : moment de la première alerte, durée de l'alerte, caméra, heure, score maximal après l'ignition.
2. **Classement visuel.** Le notebook Kaggle `emberwatch-m2-error-analysis-sheets` (CPU, 2 min) dessine une planche par erreur, soit 48 planches :
   - pour les fausses alertes, l'image sans fumée au score le plus haut, avec la boîte et un zoom ;
   - pour les feux manqués, les images à +5, +15 et +30 min, et l'image au meilleur score.
   
   Chaque planche a été regardée et rangée dans une seule cause.

![Exemples d'erreurs de M2 sur le test FIgLib 2024–2026](figures/m2_erreurs_exemples.png)

**Les 10 séquences en fausse alerte**

| Cause visuelle | Séquences | Caméras | Ce qu'on en tire |
|---|---|---|---|
| **Vraie fumée avant l'heure d'ignition déclarée** | 3 | ws-w (−26 min), sm-w (−38 min), mlo-s (−40 min) | Le modèle a raison : c'est l'**étiquette** FIgLib (offset 0) qui est en retard, ou un autre feu visible. |
| Rideau de pluie sous un orage | 3 | hp-e, stgo-s (couleur et mono, même vue) | Un leurre gris et vertical, très proche d'une fumée. Il est absent de D-Fire. |
| Boîtier de la caméra dans le champ | 2 | cp-w (2025 et 2026) | Un leurre fixe, propre à une caméra : un **masque de zone** par caméra le supprime. |
| Reflet d'un lac | 1 | lp-e | Leurre fixe : même remède. |
| Objectif sale (tache floue) | 1 | bm-e | Problème de maintenance : à signaler par une alerte « caméra », pas « feu ». |

- **Fausses alertes réelles : 7 sur 152 séquences (4,6 %), au lieu de 10 (6,6 %),** si on retire les 3 vraies fumées. On garde le chiffre officiel de 6,6 % dans le rapport, car le label FIgLib est la référence fixée à l'avance. Mais on signale le biais : l'heure déclarée arrive parfois après la première fumée visible.
- Les vrais leurres sont soit **fixes** (boîtier, lac, tache), soit **météo** (pluie d'orage). Les leurres fixes se règlent par un masque par caméra, sans réentraîner. La pluie demande des exemples négatifs d'orages.

**Les 38 feux manqués**

| Cause visuelle | Séquences | Lecture |
|---|---|---|
| Aucune fumée visible à cette résolution | 11 | Hors champ, derrière le relief, ou plus petite que quelques pixels. Aucun détecteur d'image ne peut la voir : il faudrait une autre caméra ou une meilleure résolution. |
| Nuit | 10 | On ne voit que des flammes ou des lumières de ville. M2 est un détecteur de **fumée** de jour : il faudrait une caméra thermique ou un détecteur de flammes. |
| Fumée lointaine et fine dans la brume | 7 | Le panache fait quelques pixels après réduction à 640 px. SAHI 1024 en verrait une partie, au prix de fausses alertes (section 13.9). |
| Aube ou crépuscule, faible lumière | 4 | Peu de contraste et ciel saturé. |
| Fumée visible mais atypique : panache noir ou contre-jour | 4 | **Les erreurs les plus gênantes.** La fumée est nette à l'œil (86Fire, fumée noire du 28/01/2026, Getty, Henderson). Le modèle monte à 0,33–0,54 sans tenir 2 images sur 3. D-Fire a surtout des fumées claires sur fond de ciel. |
| Caméra mono : ciel surexposé ou orage | 2 | Une image presque blanche, ou un orage qui cache la fumée. |

- **21 manqués sur 38 sont hors de portée d'un détecteur de fumée sur une image visible** : rien de visible (11) ou nuit (10). Sur les 17 autres, la fumée est visible mais lointaine, sombre, à contre-jour ou en faible lumière : ce sont les cas à cibler.
- Par l'image seule, la limite atteignable est donc d'environ **(114 + 17) / 152 = 86 % de détection** sur ce test, et non 100 %.

**Ce qui en découle (perspectives, non faites ici) :**
1. Des **masques de zone par caméra** pour les leurres fixes (boîtier, lac). C'est le remède le moins cher, et il ne demande pas de réentraînement.
2. Ajouter des **négatifs d'orages** (rideaux de pluie) et des **positifs de fumées sombres ou à contre-jour**, par exemple Pyro-SDIS ou les images de tours FIgLib 2016–2021 avec boîtes.
3. Une **détection de flammes ou une caméra thermique la nuit** : hors du périmètre de M2.
4. **Revoir les étiquettes** des 3 séquences où la fumée précède l'heure déclarée, en accord avec Ghofrane (M1) pour la taxonomie commune.

**Fichiers :** `m2-error-analysis/test_error_catalogue.csv` (une ligne par séquence, avec les catégories par score et visuelle), `analyse_erreurs_test.md`, `notebooks/emberwatch-m2-error-sheets.ipynb`, la figure `m2_erreurs_exemples.png`, et les 48 planches (`error_sheets.zip`).

---

### 13.17 Persistance « au même endroit » (17 décembre 2026)

**Pourquoi.** Le cahier des charges décrit la baseline M3 comme « k détections sur les n dernières images, **au même endroit** ». Notre règle compte les images de la caméra qui ont une boîte, sans vérifier que les boîtes se recouvrent.

**Méthode.** Hors ligne, à partir des boîtes M2 v1 déjà enregistrées : une image déclenche si l'une de ses boîtes ≥ seuil recouvre (IoU ≥ 0,1 ou 0,3) une boîte ≥ seuil dans au moins k−1 des n−1 images précédentes. Grille de seuils 0,20–0,38 et de règles 2/3, 3/5, 2/2, 3/3. Choix sur la validation (59 séquences), contrôle sur le pool 2016–2021 (316 séquences). Le test n'est pas touché.

| Jeu | Règle 2/3 ≥ 0,38 | Fausses alertes | Détectés | Délai médian | F1 séq. |
|---|---|---|---|---|---|
| Validation | par caméra (retenue) | 0 % | 62,7 % | 11 min | 0,771 |
| Validation | même endroit | 0 % | 62,7 % | 11 min | 0,771 |
| Pool 2016–2021 | par caméra | 5,1 % | 58,5 % | 9 min | 0,716 |
| Pool 2016–2021 | même endroit | 5,1 % | 58,5 % | 9 min | 0,716 |

- **Ce qu'on voit.** Le test spatial ne supprime aucune fausse alerte, à aucun seuil, ni en validation ni sur le pool. À seuil bas, il fait perdre une séquence détectée.
- **Interprétation.** Les fausses alertes restantes sont des leurres fixes (boîtier de caméra, lac, nuage accroché au relief) : ils sont toujours au même endroit, donc le test les laisse passer. Un vrai panache qui grandit ou dérive peut, lui, sortir du recouvrement.
- **Décision.** On garde la règle par caméra. La variante du CDC est testée et documentée (fichiers `docs/results/samepos_*_grid.csv`, script `scripts/samepos_rule.py`). Contre les leurres fixes, la piste reste un masque par caméra.

### 13.18 M3 v2 régularisé et fusion avec M2 (17 décembre 2026)

**Pourquoi.** M3 v1 sur-apprenait dès l'époque 2 (section 13.11). M3 v2 vise chaque cause, avec un objectif : réduire le délai sans remonter les fausses alertes.

**Ce qui change par rapport à v1** (notebook `10_m3v2_temporal_kaggle.ipynb`, GPU T4, 62 min) :

| Cause en v1 | Changement en v2 |
|---|---|
| Trop de paramètres pour 316 séquences | d = 128 (256 en v1), 1 couche de transformer, dropout 0,3, weight decay 0,05 |
| Aucune augmentation | Caractéristiques du pool retournées horizontalement, pas temporel 1 ou 2, abandon de 10 % des tuiles, bruit gaussien, dropout d'entrée 0,2 |
| Étiquettes bruitées en début de feu | Images entre 0 et 2 min après l'ignition ignorées dans la perte, lissage 0,05 |
| Époque choisie sur la perte | Époque choisie sur le F1 séquence de l'inner-val |
| Une seule graine | Ensemble de 3 graines |
| Délai | Fusion : alerte si M2 (0,38, 2/3) **ou** M3 v2 très sûr (seuil choisi sur la validation) |

**Règle de décision fixée avant le run.** M3 v2, seul ou fusionné, remplace M2 option A seulement si, sur la validation, il a au plus 1 séquence sur 59 en fausse alerte, et un F1 séquence supérieur à 0,771 (ou égal avec un délai médian plus court). Le notebook recalcule M2 sur les mêmes images et retrouve l'option A (validation 0,771 / 0 % ; test 0,832 / 5,3 % sur cette copie du test).

![M3 v2 : F1 inner-val par époque, et fausses alertes validation / test](figures/m3v2_resultats.png)

| Configuration (point choisi sur la validation) | Val F1 | Val FA | Val détectés | Test F1 | Test FA | Test détectés | Test délai |
|---|---|---|---|---|---|---|---|
| M2 option A (référence) | **0,771** | **0 %** | 62,7 % | **0,832** | **5,3 %** | 75,0 % | 11 min |
| M3 v1 (T5 + différences) | 0,558 | 5,1 % | 40,7 % | 0,730 | 9,9 % | 63,2 % | 14 min |
| M3 v2 ensemble 3 graines (0,85, 1/1) | 0,694 | 8,5 % | 57,6 % | 0,787 | 30,9 % | 84,9 % | 8 min |
| M3 v2 graine 0 seule (0,40, 1/1) | 0,754 | 37,3 % | 83,1 % | 0,730 | 63,8 % | 94,1 % | 1 min |
| M3 v2 sans augmentation (0,65, 1/1) | 0,765 | 20,3 % | 74,6 % | 0,754 | 50,0 % | 90,8 % | 6 min |
| M3 v2 T3 (0,95, 1/1) | 0,660 | 6,8 % | 52,5 % | 0,809 | 25,0 % | 84,9 % | 9 min |
| Fusion M2 OU M3 v2 (0,96, 2/3) | 0,804 | 3,4 % (2/59) | 69,5 % | non mesuré | | | |

- **Ce qu'on voit.**
  - **Le sur-apprentissage est corrigé** : le F1 de l'inner-val monte jusqu'à l'époque 5, au lieu de se dégrader dès l'époque 2. Le F1 de validation passe de 0,558 à 0,69–0,77, et M3 v2 détecte plus tôt (8 min de délai médian sur le test, contre 11).
  - **Les fausses alertes ne descendent pas** : aucune configuration ne passe sous 6,8 % sur la validation, même au seuil 0,95. Dans les 5 séquences fautives de la validation, les fausses alertes commencent plus de 3 min avant l'ignition : ce ne sont pas des fumées précoces.
  - **Les scores ne se transfèrent pas entre périodes** : 15,9 % des images sans fumée du test dépassent 0,85, contre 4,8 % sur la validation (M2 à 0,38 : 2,6 %).
  - L'augmentation et l'ensemble réduisent bien les fausses alertes d'une graine seule (37 % → 8,5 % en validation), mais pas assez.
- **Interprétation.** Les caractéristiques EfficientNet-B0 ImageNet gelées, sur des tuiles de 256 px, ne séparent pas une fumée faible de la brume, des nuages ou des reflets. La tête temporelle, même régularisée, ne peut pas créer cette séparation : le goulot est la représentation, pas la tête.
- **La règle fixée à l'avance n'est pas remplie**, ni par M3 v2 seul ni par la fusion (2 séquences sur 59). Le test n'a pas été utilisé pour choisir quoi que ce soit, et la fusion n'y a pas été mesurée.

**Décision.** **M2 option A reste le détecteur livré.** M3 v2 est documenté comme résultat négatif. Piste suivante : un modèle temporel sur un backbone affiné sur la fumée (par exemple les caractéristiques du backbone de M2), et non ImageNet gelé.

**Fichiers :** `docs/results/m3v2_results.json` (résultats, historique d'entraînement, décision), `docs/results/m3v2_fusion_val_grid.csv`. Les scores par image et les poids des 3 graines sont dans la sortie Kaggle `m3v2_results.zip`.

## 14. Limites, décisions et prochaines étapes

**Limites :**
- **97 images de tours** dans le test, toutes avec fumée : le 0,973 est incertain de quelques points, et les fausses alertes ne sont pas mesurées sur ce domaine.
- **Les annotations D-Fire sont hétérogènes**, ce qui plafonne le mAP@0,5:0,95.
- **Le diagnostic dHash** écarte les doublons exacts, pas les caméras déjà vues.
- **Avec SAHI, M2 seul déclenche des fausses alertes** dans 65 % des séquences FIgLib (seuil 0,38) : non déployable sans M3/M4. Le réglage retenu en Phase 1 (image entière + 2/3) ramène ce taux à 6,6 % sur le test, mais il ne détecte que 75 % des feux, en 11 min médianes.
- **La validation FIgLib ne compte que 59 séquences** : une séquence vaut 1,7 point.
- **M3 v1 sur-apprend** : 316 séquences d'entraînement ne suffisent pas pour un modèle temporel appris image par image avec des labels bruités en début de feu. M3 v2 corrige le sur-apprentissage mais garde trop de fausses alertes : les caractéristiques ImageNet gelées sont le goulot (section 13.18).
- **L'INT8 n'a été mesuré que sur le CPU de Kaggle**, sans instructions INT8 dédiées. Le gain de vitesse pourrait être plus grand sur un CPU récent, mais la perte de précision resterait à corriger.
- **La nuit n'est pas couverte** : sur le test FIgLib, 19 % des feux nocturnes sont détectés (3 sur 16), contre 85 % le jour (section 13.13).
- **Les données viennent des États-Unis et du Brésil** : les résultats sur la Tunisie resteront qualitatifs (règle P5).
- **Ultralytics est sous licence AGPL-3.0**, ce qui sera à revoir en cas de réutilisation commerciale.

**Décisions :**

| Décision | Raison |
|---|---|
| Garder le test officiel D-Fire | Comparabilité avec les articles ; effet des scènes communes mesuré à part |
| Seuil HPWREN = 6 | Le plus prudent sans groupe géant |
| Évaluer M2 sur FIgLib 2024–2026 | Pas de fuite possible avec des boîtes publiées en 2020 |
| Un événement FIgLib = un jour | Les noms ne permettent pas d'identifier un incendie de façon sûre |
| Intégrer la revue d'Achref telle quelle, à son nom | Pipeline durci, résultats inchangés |
| Les modules M1 FIgLib de Ghofrana restent la référence | Pas de double travail |
| Inférence par défaut : image entière, seuil 0,38, persistance 2/3 (15 décembre) | Seul réglage à 0 % de fausse alerte sur la validation ; 6,6 % sur le test, 6 × plus rapide que SAHI 640 |
| SAHI 1024 gardé comme option, SAHI 640 abandonné | SAHI 640 reste à ≥ 32 % de séquences en fausse alerte, quelle que soit la règle |
| Modèle embarqué : ONNX FP32 ; INT8 statique écarté (16 décembre) | FP32 identique au GPU, 327 ms par image sur 4 cœurs ; INT8 : −17 points de détection pour −60 ms |
| M2 v2 (E1) non retenu ; v1 conservé (16 décembre) | Sur la validation, aucun checkpoint n'atteint la détection de v1 sans fausse alerte ; sur le test, F1 0,822–0,827 contre 0,832 |
| Règle d'alerte : entrée 2/3 ≥ 0,38, sortie après 10 min < 0,30 (16 décembre) | Aucune ré-activation sur la validation ; sur le test, alertes continues (96 %) et épisodes de fausse alerte divisés par 2 |
| M3 v1 non retenu, pas de fusion M2 + M3 (16 décembre) | Sur-apprentissage dès l'époque 1 ; F1 test 0,730 contre 0,826 ; la fusion n'apporte rien sur la validation |
| RT-DETR-L non retenu ; YOLOv8s v1 conservé (17 décembre) | mAP@0,5 D-Fire 0,805 contre 0,844 ; sur la validation FIgLib, 8,5 % de fausse alerte à détection égale contre 0 % ; 4,6 × plus lent sur CPU (section 13.15) |
| Erreurs du test classées par cause visuelle (17 décembre) | 3 des 10 fausses alertes sont de vraies fumées avant l'heure déclarée ; 21 des 38 manqués sont invisibles ou de nuit (section 13.16) |
| Persistance par caméra conservée, variante « même endroit » écartée (17 décembre) | Fausses alertes identiques à tous les seuils : les leurres restants sont fixes (section 13.17) |
| M3 v2 et fusion M2 OU M3 v2 non retenus (17 décembre) | Validation : ≥ 6,8 % de fausse alerte pour M3 v2, 3,4 % pour la fusion, au-dessus de la règle (≤ 1/59) ; M2 option A conservé (section 13.18) |

**Prochaines étapes :**
1. **M2 v2 (Phase 2)** : E1 a été fait (section 13.14), sans gain. Ce qui reste à faire : choisir le checkpoint sur FIgLib, utiliser plus de négatifs durs et moins d'aléatoires, ajouter des fumées de tours (Pyro-SDIS). Le plan initial était : négatifs durs des images avant ignition FIgLib 2016–2021 (jamais du test), en priorité sur les caméras à leurres persistants (`cp-w`, `bh-s`, `smer-tcs3`, `tp-w`, `bm-s`). But : remonter la détection et la précocité du réglage « image entière + 2/3 » sans remonter les fausses alertes, en sélectionnant sur la validation 2022–2023.
2. Faire valider par l'encadrant l'ajout de **Pyro-SDIS** (Pyronear : ≈ 33 600 images de tours en France, ≈ 28 100 avec fumée, Apache-2.0), pour un M2 v2 et un second test sur des tours.
3. **M3** : la règle « k détections sur n images » est en place, M3 v1 (section 13.11) et M3 v2 régularisé (section 13.18) sont mesurés, sans gain. La règle d'alerte avec hystérésis est faite (section 13.12). Suite : un modèle temporel sur un backbone affiné sur la fumée.
4. **Version embarquée** : faite (section 13.10), avec ONNX FP32. L'INT8 est à reprendre seulement si la vitesse devient nécessaire.
5. **Model cards** : faites (section 13.13 et [M2_M3_MODEL_CARDS.md](M2_M3_MODEL_CARDS.md)).
6. Fusionner la PR #1 dans `main`, et donner à Ghofrana les droits d'écriture pour `role-b`.

**En attente :** la proposition faite à Ghofrana d'un **test commun 2024–2026** pour M2, M3 et M4, avec un découpage par incendie sur 2016–2023.

---

## 15. Annexes

### Historique de la branche `m2-detection`

| Commit | Auteur | Contenu |
|---|---|---|
| `a3add05` | A. Souri | Règles temporelles hors GPU sur les boîtes FIgLib (`figlib_rules`) |
| `9ba80f4` | A. Souri | Images FIgLib illisibles écartées avant l'inférence |
| `67a050a` | A. Souri | Notebook Phase 1 sur la validation FIgLib 2022–2023 |
| `0deafb0` | A. Souri | Résultats FIgLib image par image, métriques de test réévaluées |
| `6f7fb90` | A. Souri | Boîtes, matrice de confusion et fausses alertes par caméra enregistrées |
| `bac6d28` | A. Souri | Évaluation image par image sur FIgLib 2024–2026 |
| `e6f5e7b` | A. Chabene | Revue : sélection du checkpoint, export vérifié, dHash strict |
| `0136f1b` | A. Souri | Documentation des résultats et des correctifs |
| `bc4a916` | A. Souri | Figures de prédictions et d'analyse d'erreurs |
| `abfbe96` | A. Souri | Métriques de test, rapport de découpage, courbes |
| `43610c6` | A. Souri | Correctif 0008 |
| `da3a2d2` | A. Souri | Correctif 0007 |
| `c0dbdc2` | A. Souri | Correctif 0006 |
| `6b94c39` | A. Souri | Découpage équilibré par images, seuil HPWREN choisi sur les données |
| `f233358` | A. Souri | Regroupement HPWREN par ressemblance visuelle |
| `830ff2a` | A. Souri | Nouveaux chemins Kaggle, cellule d'installation relançable |
| `166eef7` | A. Souri | Téléchargement, EDA, configuration expliquée |
| `949f272` | A. Souri | Détecteur YOLO + SAHI, construction du jeu, API |

**La suite de tests :** 67 tests passés, 1 ignoré, en local (15 décembre), dont ceux des règles temporelles.

### Fichiers produits
- **Dans le dépôt (`artifacts/`)** : `m2_metrics.json`, `m2_split_report.json`, `m2_training_curves.csv`, `m2_run_config.json`, `m2_test_predictions.png`, `m2_error_analysis.png`.
- **Hors du dépôt** : `m2_delivery.zip` (poids + métriques + empreintes), `figlib_inventory.csv`, `m2_edge_results.zip`, `m3_results.zip` et `m2v2_results.zip`.
- **Figures du rapport (`figures/`)** : `m2_edge_fp32_int8.png`, `m3_v1_courbes_perte.png`, `m3_v1_vs_m2_test.png` `alerte_hysteresis_exemple.png` et `m2v2_e1_vs_v1.png`.
- **Notebooks Kaggle** : `emberwatch-m2-yolo-smoke`, `emberwatch-m2-eval`, `emberwatch-figlib-explore`, `emberwatch-m2-figlib-eval`, `emberwatch-figlib-val` (validation 2022–2023), `emberwatch-m2-figlib-val-eval` (Phase 1), `emberwatch-figlib-pool` (pool 2016–2021), `emberwatch-m2-edge` (ONNX / INT8), `emberwatch-m3-temporal` (M3 v1), `emberwatch-m2v2-e1` (M2 v2).
- **Documentation** : `docs/M2_DETECTION.md` et `docs/M2_DONNEES_ET_ENTRAINEMENT.md`.

### Sources
- D-Fire : https://github.com/gaiasd/DFireDataset
- Wildfire Smoke Dataset, AI For Mankind (Roboflow, octobre 2020, CC BY-NC-SA 4.0) : https://public.roboflow.com/object-detection/wildfire-smoke
- HPWREN FIgLib : https://www.hpwren.ucsd.edu/FIgLib/
- Dewangan et al., *FIgLib & SmokeyNet*, Remote Sensing 2022 : https://arxiv.org/abs/2112.08598
- Pyro-SDIS (Pyronear) : https://huggingface.co/datasets/pyronear/pyro-sdis
