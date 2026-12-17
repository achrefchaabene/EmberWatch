# EmberWatch — Model cards (M2, version embarquée, M3 v1)

**Auteur :** Abd Elmouhib Souri (rôle A, vision par ordinateur) · **Date :** 16 décembre 2026 · **Branche :** `m2-detection`
Format inspiré de Mitchell et al., *Model Cards for Model Reporting* (2019). Tous les chiffres viennent du rapport `EmberWatch_M2_Bilan.md` (sections 5, 6, 13.9 à 13.12). Les protocoles sont sans fuite : découpage par jour de feu, réglages choisis sur la validation, une seule mesure sur le test.

---

## Carte 1 — M2 : détecteur de fumée image par image (système livré)

| Rubrique | Contenu |
|---|---|
| **Modèle** | YOLOv8s (Ultralytics 8.4), une classe « fumée », 11,1 M paramètres, 28,4 GFLOPs, entrée 640 px. Poids `best.pt` (epoch 64), SHA-256 `219ff762…99ec3`. |
| **Usage prévu** | Détecter une fumée naissante sur des images de caméras fixes de surveillance (tours), à environ 1 image par minute, pour **alerter un opérateur humain** qui vérifie. |
| **Hors usage** | Décision automatique sans humain (évacuation, envoi de moyens) ; caméras mobiles ou drones ; images de nuit sans lumière (voir les limites) ; estimation de la taille ou de la distance du feu. |
| **Réglage livré** | Image entière (pas de SAHI), seuil 0,38. Alerte quand **2 des 3 dernières images ≥ 0,38**, fin d'alerte après **10 min consécutives < 0,30** (hystérésis). |
| **Données d'entraînement** | D-Fire (Kaggle `sayedgamal99/smoke-fire-detection-yolo`) + HPWREN / AI For Mankind (Roboflow `wildfire-smoke` v1, CC BY-NC-SA 4.0). Split 14 663 / 3 198 / 4 403 images, groupes de quasi-doublons (dHash ≤ 6) jamais coupés entre les jeux. |
| **Données d'évaluation terrain** | FIgLib (HPWREN), séquences de tours à 1 image/min. Validation 2022–2023 (59 séquences, 30 jours) ; **test 2024–2026 (152 séquences, 96 jours, 12 321 images)**. Label : fumée si offset ≥ 0 (heure d'ignition déclarée). |
| **Métriques (test D-Fire + HPWREN)** | mAP@0,5 **0,844** (tours HPWREN : 0,973 sur 97 images) ; mAP@0,5:0,95 0,527 ; P 0,828 ; R 0,806. |
| **Métriques (test FIgLib, réglage livré)** | Séquences en fausse alerte **6,6 %** (10/152) ; feux détectés **75 %** ; délai médian **11 min** (moyen 12,9) ; F1 séquence **0,826** ; 2,4 épisodes de fausse alerte par caméra-jour (hystérésis) ; caméras jamais vues en validation : F1 0,805 contre 0,855. |
| **Vitesse** | GPU T4 : 118 ms par image 3072 × 2048. CPU 4 cœurs : 327 ms (ONNX FP32, carte 2). |
| **Objectifs du CDC** | F1 ≥ 0,80 : ✅ (0,826) · fausses alertes −30 % : ✅ (−94 % par caméra-jour contre SAHI 640) · latence ≤ 10 s : ✅ · délai ≤ 5 min : ❌ (11 min). |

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

- **Nuit : le principal angle mort.** La fumée n'est visible que si elle est éclairée. Le modèle a été entraîné presque uniquement sur des images de jour. → Un humain ou un autre capteur (infrarouge thermique) doit prendre le relais la nuit.
- **Soleil bas, brume, contre-jour.** La détection baisse et le délai s'allonge. Des panaches pourtant nets, sombres ou à contre-jour, plafonnent à 0,33–0,54 sans tenir 2 images sur 3 (4 feux manqués sur le test, section 13.16 du bilan).
- **Leurres réels (vérifiés image par image sur le test).** Rideaux de pluie sous un orage (`hp-e`, `stgo-s`), boîtier de la caméra dans le champ (`cp-w`, à deux dates), reflet de lac (`lp-e`), objectif sale (`bm-e`). Ils durent souvent plus de 10 min : la persistance 2/3 ne les filtre pas. → Masques de zone par caméra pour les leurres fixes ; négatifs d'orages pour la pluie.
- **Fumée lointaine ou très fine.** 20 % des séquences de validation ne sont détectées par aucun réglage : panaches de quelques pixels à 3072 px, réduits à 640 px en image entière. SAHI les voit mieux, mais au prix de 34 à 56 % de séquences en fausse alerte.
- **Fumée avant l'heure déclarée.** Sur le test, 3 des 10 « fausses alertes » sont de vraies fumées visibles 26 à 40 min avant l'ignition officielle (`ws-w`, `sm-w`, `mlo-s`). Le label FIgLib est l'heure déclarée, pas l'heure visible : le taux réel de fausse alerte est plutôt de 4,6 % que de 6,6 %.

**Biais et portée.**
- Les données viennent des États-Unis (Californie) et du Brésil, aucune de Tunisie. Les résultats sur le terrain tunisien (végétation, lumière, poussière) restent **à vérifier qualitativement** (règle P5 du CDC).
- Seulement 97 images de tours dans le test D-Fire, et la validation FIgLib compte 59 séquences : une séquence vaut 1,7 point.

**Licences.** Ultralytics AGPL-3.0, à revoir en cas d'usage commercial. Wildfire Smoke (Roboflow) CC BY-NC-SA 4.0, usage non commercial. FIgLib : citer HPWREN et Dewangan et al. 2022.

---

## Carte 2 — M2 embarqué : export ONNX

| Rubrique | Contenu |
|---|---|
| **Modèle** | Les poids de M2 exportés en **ONNX FP32** (`m2_fp32.onnx`, 44,7 Mo, opset 17, entrée fixe 1 × 3 × 640 × 640, sortie 1 × 5 × 8400 avant NMS). |
| **Usage prévu** | Inférence sur un PC ou un boîtier CPU près des caméras, sans GPU ni PyTorch (onnxruntime). Le réglage d'alerte de la carte 1 s'applique tel quel. |
| **Fidélité** | Scores identiques au modèle GPU : écart moyen 0,003 par image (95e centile 0,012). Mêmes métriques de validation (0 % de fausse alerte, 62,7 % détectés, 11 min). |
| **Vitesse** | 327 ms par image (lecture JPEG + prétraitement + inférence + NMS) sur 4 cœurs Xeon à 2,2 GHz, soit ≈ 180 caméras à 1 image/min, ou 31 caméras à 1 image / 10 s. Objectif du CDC (≥ 1 image / 10 s) : ✅. |
| **Variante écartée** | ONNX **INT8 statique** (QDQ, MinMax, 200 images du pool) : 18 Mo, 267 ms, mais 45,8 % détectés et 5,1 % de fausse alerte en validation (contre 62,7 % et 0 %). Ses scores sont divisés par 2 en médiane, et un nouveau seuil ne suffit pas à récupérer. **Ne pas déployer.** |
| **Limites** | Mesuré sur un seul type de CPU (Kaggle, sans VNNI ni AMX). Il faut mesurer à nouveau la latence sur le matériel cible avant de dimensionner le nombre de caméras. Mêmes cas d'échec que la carte 1. |

---

## Carte 3 — M3 v1 : détecteur spatio-temporel par tuiles (expérimental, non livré)

| Rubrique | Contenu |
|---|---|
| **Modèle** | Images 1536 × 1024 → 24 tuiles de 256 px → EfficientNet-B0 (ImageNet, gelé, timm) → projection + différences entre images → GRU temporel par tuile (T = 5 images, causal) → transformer à 2 couches sur les tuiles → score image + score par tuile. Environ 2 M paramètres entraînés ; 23 ms par image pour les features (GPU T4). |
| **Statut** | **Expérience documentée, non déployée.** Le système livré reste M2 + règle d'alerte (carte 1). |
| **Données** | Entraînement : pool FIgLib 2016–2021 (24 722 images, 316 séquences, 140 jours ; 15 % des jours en validation interne). Choix du seuil : validation 2022–2023. Une seule mesure : test 2024–2026. Aucun jour de feu partagé (vérifié dans le code). |
| **Résultats (test)** | T5 + différences : F1 0,730, fausse alerte 9,9 %, 63 % détectés, 14 min. Sans différences : F1 0,707, **19,1 %** de fausse alerte. T = 3 : 0,749 / 16,4 %. T = 1 : 0,732 / 18,4 %. Fusion avec M2 : aucun gain sur la validation. |
| **Ce qu'on en retient** | Les **différences entre images divisent par 2 les fausses alertes** (ablation exigée par le CDC). Le modèle **sur-apprend dès l'époque 1** : la perte de validation interne passe de 1,05 à 2,52 pendant que celle d'entraînement tombe de 1,02 à 0,09. Avec 316 séquences, il mémorise les scènes. |
| **Limites** | Labels bruités en début de feu (fumée invisible les premières minutes) ; un seul run (seed 0) ; features ImageNet non adaptées à la fumée. |
| **Suite possible** | M3 v2 régularisé (d = 128, dropout 0,3, bruit sur les features, choix de l'époque par F1 séquence), ou M3 comme filtre des seules alertes de M2. |

---

## Reproduire

| Élément | Où |
|---|---|
| Entraînement M2 | Notebook Kaggle `emberwatch-m2-yolo-smoke`, `src/detection/train.py`, `configs/m2_yolo.yaml` |
| Évaluation FIgLib | `emberwatch-m2-figlib-val-eval` (validation), `emberwatch-m2-figlib-eval` (test), `src/detection/figlib_eval.py`, `src/detection/figlib_rules.py` |
| Export embarqué | `emberwatch-m2-edge` |
| M3 v1 | `emberwatch-m3-temporal` |
| Règle d'alerte et cas d'échec | analyses hors GPU sur les scores enregistrés (`hyst_results.json`, `test_seq_conditions.csv`) |
