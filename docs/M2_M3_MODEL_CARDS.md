# EmberWatch — Model cards (M2, version embarquée, RT-DETR, M3 v1 & v2)

**Auteur :** Abd Elmouhib Souri (rôle A, vision par ordinateur) · **Date :** 17 décembre 2026 (mise à jour D2) · **Branche :** `m2-detection`
Format inspiré de Mitchell et al., *Model Cards for Model Reporting* (2019). Tous les chiffres viennent du rapport [M2_BILAN.md](M2_BILAN.md) (sections 5, 6, 13.9 à 13.18). Les protocoles sont sans fuite : découpage par jour de feu, réglages choisis sur la validation, une seule mesure sur le test.

---

## Conformité IA Responsable (Principes P1–P5 du CDC)

| Principe | Exigence du CDC | Mise en œuvre dans M2 / M3 |
|---|---|---|
| **P1 — Confirmation humaine** | Aucune action automatique sans opérateur | Toute alerte produite par `src/detection/contract.py` et `POST /api/v1/detect` porte `status: "PENDING_CONFIRMATION"` ; aucun déclenchement autonome de moyens ou d'évacuation. |
| **P2 — Point de fonctionnement explicite** | Seuil choisi sur courbes de validation, jamais sur le test | Seuil `0,38`, persistance `2/3` et hystérésis (`0,30`, `10 min`) fixés sur les courbes FIgLib validation 2022–2023 (59 séquences), puis mesurés une fois sur le test 2024–2026 (152 séquences). |
| **P3 — Confiance et incertitude** | Scores exposés, limites de calibration documentées | Chaque boîte et chaque alerte expose son score de confiance dans `[0, 1]`. L'écart de score GPU vs ONNX FP32 est mesuré (`0,003` en moyenne). Les scores ne sont pas calibrés en probabilités calibrées ; les dérives de score (INT8 statique, M3 v2 entre périodes) sont documentées et ces variantes écartées. |
| **P4 — Modes d'échec et mode dégradé** | Cas limites chiffrés et signalés à l'exécution | Modes d'échec ventilés sur le test (nuit 19 %, soleil bas, pluie d'orage, boîtier caméra, reflet, objectif sale, fumée lointaine). À l'exécution, `POST /api/v1/detect` et `Alert` signalent explicitement `degraded_mode` / `degraded_reasons` (`night_or_dark_frame` si luminance moyenne < 60, `exif_rotated`, `unexpected_aspect`, `frame_gap` si l'écart entre images dépasse 5 min) et rejettent les images corrompues (`HTTP 400`). |
| **P5 — Écart de domaine (Californie / Brésil vs Tunisie)** | Biais géographique déclaré avant tout déploiement local | Les données d'entraînement et de test proviennent des États-Unis (Californie) et du Brésil, aucune de Tunisie. Les différences de végétation, de relief, de brume sèche et de poussière saharienne imposent une validation qualitative locale et un recalibrage des masques/seuils avant usage opérationnel en Tunisie. |

---

## Carte 1 — M2 : détecteur de fumée image par image (système livré)

| Rubrique | Contenu |
|---|---|
| **Modèle** | YOLOv8s (Ultralytics 8.4), une classe « fumée », 11,1 M paramètres, 28,4 GFLOPs, entrée 640 px. Poids `best.pt` (epoch 64), SHA-256 `219ff762…99ec3`. |
| **Usage prévu** | Détecter une fumée naissante sur des images de caméras fixes de surveillance (tours), à environ 1 image par minute, pour **alerter un opérateur humain** qui vérifie (P1). |
| **Hors usage** | Décision automatique sans humain (évacuation, envoi de moyens) ; caméras mobiles ou drones ; images de nuit sans lumière (voir les limites) ; estimation de la taille ou de la distance du feu. |
| **Réglage livré** | Image entière (pas de SAHI), seuil 0,38. Alerte quand **2 des 3 dernières images ≥ 0,38** (avec expiration des hits si écart > 5 min), fin d'alerte après **10 min consécutives < 0,30** (hystérésis). Contrat d'alerte : `models: {"M2": "...", "M3": "persistence_2of3_hysteresis_10m"}`. |
| **Données d'entraînement** | D-Fire (Kaggle `sayedgamal99/smoke-fire-detection-yolo`) + HPWREN / AI For Mankind (Roboflow `wildfire-smoke` v1, CC BY-NC-SA 4.0). Split 14 663 / 3 198 / 4 403 images, groupes de quasi-doublons (dHash ≤ 6) jamais coupés entre les jeux. |
| **Données d'évaluation terrain** | FIgLib (HPWREN), séquences de tours à 1 image/min. Validation 2022–2023 (59 séquences, 30 jours) ; **test 2024–2026 (152 séquences, 96 jours, 12 321 images)**. Label : fumée si offset ≥ 0 (heure d'ignition déclarée). |
| **Métriques (test D-Fire + HPWREN)** | mAP@0,5 **0,844** (tours HPWREN : 0,973 sur 97 images ; `dfire_dhash_disjoint` : 0,840 sur 3 262 images) ; mAP@0,5:0,95 0,527 ; P 0,828 ; R 0,806. |
| **Métriques (test FIgLib, réglage livré)** | F1 séquence **0,826** · **Accuracy séquence 0,842** · **Précision séquence 0,919** · **Rappel / feux détectés 0,750** (114/152) · Séquences en fausse alerte **6,6 %** (10/152) · Délai médian **11,0 min** (moyen 12,9 min) · **2,37** épisodes de fausse alerte par caméra-jour (hystérésis, contre 4,74 sans) · Caméras jamais vues en validation : F1 **0,805** contre **0,855** (chute 5,0 pts). |
| **Vitesse** | GPU T4 : 118 ms par image 3072 × 2048. CPU 4 cœurs : 327 ms (ONNX FP32, carte 2). |
| **Objectifs du CDC** | mAP@0,5 ≥ 0,65 : ✅ (0,844) · F1 séquence ≥ 0,80 : ✅ (0,826) · fausses alertes −30 % : ✅ (−94 % par caméra-jour contre SAHI 640) · latence ≤ 10 s : ✅ · délai ≤ 5 min : ❌ (11,0 min médian). |

**Comparatif RT-DETR-L et variante persistance « même endroit » (17 décembre 2026) :**
- **RT-DETR-L** (même split D-Fire + HPWREN, 26 époques en 6,5 h, `docs/results/rtdetr_results.json`) : mAP@0,5 test **0,805** (contre 0,844), CPU **804 ms** (4,6 × plus lent que YOLOv8s à 175 ms), validation FIgLib **8,5 %** de fausses alertes à détection égale (`62,7 %`) contre **0 %** pour YOLOv8s. Ne remplit pas la règle pré-fixée : test non consommé, **YOLOv8s conservé**.
- **Persistance au même endroit (IoU ≥ 0,1 / 0,3)** (`scripts/samepos_rule.py`, `docs/results/samepos_*_grid.csv`) : à `2/3 ≥ 0,38`, taux de fausses alertes strictement identiques en validation (`0 %`) et sur le pool (`5,1 %`) car les leurres restants sont des décors fixes. Règle par caméra conservée.

**Cas d'échec mesurés** (test FIgLib 2024–2026, réglage livré ; ventilation de la mesure unique, sans aucun réglage refait) :

| Condition | Séquences | Détectés | Fausse alerte | Délai médian |
|---|---|---|---|---|
| Jour (10 h–16 h, heure locale de Californie) | 102 | **85 %** | 7 % | 10 min |
| Matin (7 h–9 h) — soleil bas | 18 | 67 % | 11 % | 12 min |
| Soir (17 h–19 h) — soleil bas | 16 | 75 % | 6 % | 17 min |
| **Nuit (20 h–6 h)** | 16 | **19 %** (3/16) | 0 % | 25 min |
| Caméras monochromes (`-mobo-m`) | 9 | 56 % | 11 % | 19 min |
| Été (juin–septembre) | 84 | 76 % | 10 % | — |
| Autres mois | 68 | 74 % | 3 % | — |

- **Nuit : le principal angle mort.** La fumée n'est visible que si elle est éclairée. Le modèle a été entraîné presque uniquement sur des images de jour. → L'API active `degraded_mode: true` (`night_or_dark_frame`) sous luminance moyenne 60 ; un humain ou un capteur infrarouge thermique doit prendre le relais la nuit.
- **Soleil bas, brume, contre-jour.** La détection baisse et le délai s'allonge. Des panaches pourtant nets, sombres ou à contre-jour, plafonnent à 0,33–0,54 sans tenir 2 images sur 3 (4 feux manqués sur le test, section 13.16 du bilan).
- **Leurres réels (vérifiés image par image sur le test).** Rideaux de pluie sous un orage (`hp-e`, `stgo-s`), boîtier de la caméra dans le champ (`cp-w`, à deux dates), reflet de lac (`lp-e`), objectif sale (`bm-e`). Ils durent souvent plus de 10 min : la persistance 2/3 ne les filtre pas. → Masques de zone par caméra pour les leurres fixes ; négatifs d'orages pour la pluie.
- **Fumée lointaine ou très fine.** 20 % des séquences de validation ne sont détectées par aucun réglage : panaches de quelques pixels à 3072 px, réduits à 640 px en image entière. SAHI les voit mieux, mais au prix de 34 à 56 % de séquences en fausse alerte.
- **Fumée avant l'heure déclarée.** Sur le test, 3 des 10 « fausses alertes » sont de vraies fumées visibles 26 à 40 min avant l'ignition officielle (`ws-w`, `sm-w`, `mlo-s`). Le label FIgLib est l'heure déclarée, pas l'heure visible : le taux réel de fausse alerte est plutôt de 4,6 % que de 6,6 %.

**Biais et portée.**
- Les données viennent des États-Unis (Californie) et du Brésil, aucune de Tunisie. Les résultats sur le terrain tunisien (végétation, lumière, poussière) restent **à vérifier qualitativement** (principe P5).
- Seulement 97 images de tours dans le test D-Fire, et la validation FIgLib compte 59 séquences : une séquence vaut 1,7 point.

**Licences.** Ultralytics AGPL-3.0, à revoir en cas d'usage commercial (l'inférence ONNX Runtime n'embarque pas Ultralytics). Wildfire Smoke (Roboflow) CC BY-NC-SA 4.0, usage non commercial. FIgLib : citer HPWREN et Dewangan et al. 2022.

---

## Carte 2 — M2 embarqué : export ONNX

| Rubrique | Contenu |
|---|---|
| **Modèle** | Les poids de M2 exportés en **ONNX FP32** (`m2_fp32.onnx`, 44,7 Mo, opset 17, entrée fixe 1 × 3 × 640 × 640, sortie 1 × 5 × 8400 avant NMS), servis par `OnnxSmokeDetector` (`src/detection/detector.py`) via `onnxruntime`. |
| **Usage prévu** | Inférence sur un PC ou un boîtier CPU près des caméras, sans GPU ni PyTorch (`onnxruntime`). Le réglage d'alerte de la carte 1 s'applique tel quel. |
| **Fidélité** | Scores identiques au modèle GPU : écart moyen 0,003 par image (95e centile 0,012). Mêmes métriques de validation (0 % de fausse alerte, 62,7 % détectés, 11 min, F1 0,771). |
| **Vitesse** | 327 ms par image (lecture JPEG + prétraitement + inférence + NMS) sur 4 cœurs Xeon à 2,2 GHz, soit ≈ 180 caméras à 1 image/min, ou 31 caméras à 1 image / 10 s. Objectif du CDC (≥ 1 image / 10 s) : ✅. |
| **Variante écartée** | ONNX **INT8 statique** (QDQ, MinMax, 200 images du pool 2016–2021, 66 nœuds de tête gardés en float) : 18 Mo, 267 ms, mais 45,8 % détectés et 5,1 % de fausse alerte en validation (F1 0,607 contre 0,771). Ses scores sont divisés par 2 en médiane, et un nouveau seuil ne suffit pas à récupérer. **Ne pas déployer.** |
| **Limites** | Mesuré sur un seul type de CPU (Kaggle, sans VNNI ni AMX) ; dégradation mAP@0,5 sur les boîtes D-Fire non re-mesurée en INT8 (la chute sur FIgLib validation suffit déjà à écarter INT8). Re-mesurer la latence sur le matériel cible avant dimensionnement. |

---

## Carte 3 — M3 (v1 & v2) : détecteur spatio-temporel par tuiles (expérimental, non livré)

| Rubrique | Contenu |
|---|---|
| **Modèle v1** (`src/temporal/m3.py`) | Images 1536 × 1024 → 24 tuiles de 256 px (grille alignée avec `box_to_tiles`) → EfficientNet-B0 (ImageNet, gelé, `timm`, embeddings mis en cache) → projection + différences entre images → GRU temporel unidirectionnel par tuile (T = 5 images, strictement causal) → transformer à 2 couches sur les tuiles (+ CLS) → score image + score par tuile. ~2 M paramètres entraînés ; 23 ms/image pour les features + 1,63 ms pour la tête (GPU T4). |
| **Modèle v2** (`notebooks/10_m3v2_temporal_kaggle.ipynb`) | Version régularisée : `d = 128`, 1 couche transformer, dropout 0,3, weight decay 0,05, flip horizontal du pool, stride 1/2, tile dropout 10 %, bruit gaussien, labels `[0, 120) s` ignorés + smoothing 0,05, sélection d'époque sur le F1 séquence d'inner-val, ensemble de 3 graines, fusion `M2 OU M3 v2`. |
| **Statut** | **Expériences documentées, non déployées.** Le système livré reste M2 + règle d'alerte (carte 1). |
| **Données** | Entraînement : pool FIgLib 2016–2021 (24 722 images, 316 séquences, 140 jours ; 15 % des jours en inner-val). Sélection du seuil : validation 2022–2023. Mesure finale : test 2024–2026. Aucun jour de feu partagé (vérifié dans le code). |
| **Résultats M3 v1 (test)** | T5 + différences : F1 0,730, FA **9,9 %**, détectés 63,2 %, 14,0 min (caméras non vues : F1 0,792 vs 0,688). Sans différences : F1 0,707, **19,1 %** FA. T = 3 : F1 0,749 / 16,4 % FA. T = 1 : F1 0,732 / 18,4 % FA. |
| **Résultats M3 v2 (test)** | Ensemble 3 graines (`0,85, 1/1`) : val F1 0,694 / FA 8,5 % ; test F1 **0,787** / FA 30,9 % / détectés 84,9 % / délai **8,0 min**. T3 (`0,95, 1/1`) : val F1 0,660 / FA 6,8 % ; test F1 0,809 / FA 25,0 % / délai 9,0 min. Fusion `M2 OU M3 v2` (`0,96, 2/3`) : val F1 0,804 / FA 3,4 % (2/59), au-dessus du seuil pré-fixé (≤ 1/59) → non mesurée sur le test. |
| **Ce qu'on en retient** | (1) Les **différences entre images divisent par 2 les fausses alertes** (9,9 % vs 19,1 %). (2) v2 corrige le sur-apprentissage de v1 (inner-val F1 progresse jusqu'à l'époque 5) et réduit le délai (8 min vs 11 min), mais le taux de FA reste élevé entre périodes (15,9 % d'images sans fumée > 0,85 sur le test vs 4,8 % en validation). Le goulot est la représentation ImageNet gelée, non affinée sur la fumée. |
| **Suite possible** | Extraire les caractéristiques temporelles depuis un backbone affiné sur la fumée (par ex. backbone de M2) plutôt qu'ImageNet gelé. |

---

## Reproduire

| Élément | Où |
|---|---|
| Entraînement & test boîtes M2 | [02_m2_train_yolo_kaggle.ipynb](../notebooks/02_m2_train_yolo_kaggle.ipynb), `src/detection/train.py`, `src/detection/evaluate.py`, `configs/m2_yolo.yaml` |
| Évaluation FIgLib (images & boîtes) | [04_m2_figlib_val_kaggle.ipynb](../notebooks/04_m2_figlib_val_kaggle.ipynb), [03_m2_figlib_eval_kaggle.ipynb](../notebooks/03_m2_figlib_eval_kaggle.ipynb), `src/detection/figlib_eval.py` (option `--manifest`), `src/detection/figlib_rules.py` |
| Export embarqué ONNX / INT8 | `src/detection/export_onnx.py`, `src/detection/detector.py` (`OnnxSmokeDetector`), [05_m2_edge_onnx_kaggle.ipynb](../notebooks/05_m2_edge_onnx_kaggle.ipynb) |
| Comparatif RT-DETR-L | [08_m2_rtdetr_kaggle.ipynb](../notebooks/08_m2_rtdetr_kaggle.ipynb), `docs/results/rtdetr_results.json` |
| M3 v1 & M3 v2 | `src/temporal/m3.py`, [06_m3_temporal_kaggle.ipynb](../notebooks/06_m3_temporal_kaggle.ipynb), [10_m3v2_temporal_kaggle.ipynb](../notebooks/10_m3v2_temporal_kaggle.ipynb), `docs/results/m3_results.json`, `docs/results/m3v2_results.json` |
| Règles temporelles, hystérésis, fusion, caméras non vues | `src/evaluation/metrics.py`, `scripts/evaluate_figlib_reports.py`, `scripts/samepos_rule.py`, `docs/results/hyst_results.json`, `docs/results/fusion_results.json`, `docs/results/test_compare.json` |
| Analyse visuelle des erreurs | [09_m2_error_sheets_kaggle.ipynb](../notebooks/09_m2_error_sheets_kaggle.ipynb), `docs/results/m2_test_error_catalogue.csv` |

## Compatibilité du contrat d'alerte v1 — repère de grille des tuiles (`tiles`)

- **Alertes générées depuis le contrat v1 aligné (`box_to_tiles` / `src/temporal/m3.py`)** : grille **6×4** de tuiles `256 px` sur repère normalisé `1536×1024`, avec des identifiants compris entre **`0` et `23`**.
- **Alertes historiques archivées (ex. preuve Fairview `artifacts/m5_mouhib_fairview_20261216/m2_alert_bh-n-mobo-c_fairview.json`)** : conservent les identifiants issus de l'ancienne grille **`224 px`** (notamment `62` et `63`). Ces identifiants historiques ne doivent **ni être réinterprétés** sur la grille `0–23`, **ni être modifiés rétroactivement** dans le JSON source afin de préserver son empreinte SHA-256 et sa provenance.
