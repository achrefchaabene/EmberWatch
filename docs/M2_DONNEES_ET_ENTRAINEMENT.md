# M2 — Données, filtres et hyperparamètres : le raisonnement

> Responsable : **Mouhib** (Rôle A) · Sprint 1 · Suit le CDC : M1 (données propres, sans fuite) → M2 (YOLO + SAHI) → §11 (métriques).
> Ce document explique **chaque choix**, **pourquoi**, et **pourquoi pas l'alternative**.

---

## 1. Le flux complet

```
configs/datasets.yaml ──► download.py ──► eda.py (étude) ──► décisions ──► prepare_dataset.py ──► eda.py (contrôle)
                                                                                   │
                       configs/m2_yolo.yaml ──► train.py (Kaggle GPU) ──► evaluate.py ──► best.pt + m2_metrics.json
```

Tout se lance depuis le notebook `notebooks/02_m2_train_yolo_kaggle.ipynb` (cellule par cellule, dans cet ordre).

---

## 2. Télécharger les datasets depuis leurs liens

Les liens sont écrits **une seule fois** dans `configs/datasets.yaml`. Le code lit ce fichier : pour ajouter un dataset, on ajoute 5 lignes de YAML, pas de Python.

| Source | Fonction | Ce qu'il faut | Exemple |
|---|---|---|---|
| Kaggle | `fetch_kaggle` | Sur Kaggle : rien (ou *Add data*). En local : `kaggle.json` | D-Fire (`sayedgamal99/smoke-fire-detection-yolo`, copie donnée par le README officiel) |
| Roboflow | `fetch_roboflow` | Clé `ROBOFLOW_API_KEY` | HPWREN smoke (`brad-dwyer/wildfire-smoke` v1) |
| HTTP | `fetch_http` | Rien | FIgLib (`.tgz` par séquence) |
| Google Drive | `fetch_gdrive` | Lien partagé « tous ceux qui ont le lien » | Données d'un membre de l'équipe |
| GitHub | `fetch_github` | Rien | Code + scripts de Mesogeos |
| OneDrive | `fetch_onedrive` | Lien de **fichier** | — |

**Choix et raisons :**

| Choix | Pourquoi | Pourquoi pas l'autre option |
|---|---|---|
| Liens dans un YAML | Un seul endroit à mettre à jour, lisible par toute l'équipe | Liens codés en dur dans le Python : dispersés, faciles à oublier |
| D-Fire via **Kaggle** | Déjà sur Kaggle → pas d'upload, pas de quota de téléchargement | OneDrive : les liens de **dossier** ne se téléchargent pas par script (limite de l'API OneDrive) |
| Clés via **Kaggle Secrets** / variable d'environnement | Le dépôt est sur GitHub : une clé écrite dans le code est publique pour toujours (même supprimée, elle reste dans l'historique git) | Clé dans le notebook : fuite garantie au premier partage |
| Téléchargement **idempotent** (marqueur `.complete`) | Relancer une cellule ne retélécharge pas 3 Go | Sans marqueur : chaque « Run all » gaspille temps et quota |
| Extraction **sécurisée** | Une archive piégée (`../../fichier`) ne peut pas écrire hors du dossier (attaque « zip slip ») | `extractall` brut : dangereux sur des archives venant d'Internet |
| `manifest.json` | Les étapes suivantes savent où sont les données, sans deviner | Chemins recopiés à la main : erreurs entre PC et Kaggle |

---

## 3. Étudier le contenu AVANT de choisir les filtres (EDA)

Règle d'expert : **on ne choisit pas un filtre parce qu'il « améliore l'image » à l'œil, on le choisit parce qu'une mesure du dataset le justifie**, et on le valide par une ablation (mAP avec / sans).

`src/detection/eda.py` mesure :

| Mesure | Ce qu'elle révèle | Décision qu'elle déclenche |
|---|---|---|
| Images corrompues, boîtes invalides | Fichiers cassés, annotations hors image ou de taille nulle | Écartées / corrigées par `prepare_dataset` |
| Taille des images (côté long) | Images très grandes = chargement lent | Redimensionnement **hors-ligne** seulement si médiane > 1600 px |
| Taille des boîtes en pixels (< 32 px = petite) | Fumée lointaine | SAHI à l'inférence ; ablation `imgsz` 960/1024 si ≥ 30 % de petites boîtes |
| Part d'images en niveaux de gris | Caméras mono / infrarouge | Probabilité de l'augmentation `ToGray` |
| Part d'images sombres | Aube, crépuscule, nuit | Amplitude de luminosité ; la nuit devient un mode d'échec documenté (P4) |
| Netteté (variance du Laplacien) | Images déjà floues (brume, mise au point) | Pas d'augmentation de flou si ≥ 20 % d'images floues |
| Part d'images sans fumée | Assez d'exemples « négatifs » ? | Ajout de négatifs difficiles (nuages, brouillard) au Sprint 2 (M4) |
| Quasi-doublons **entre** splits | Fuite de données → score de test gonflé | Fichiers listés dans `eda.json` → à retirer de val/test |
| Carte des centres de boîtes | Où apparaît la fumée (au-dessus de l'horizon) | Idées de découpage / tuiles pour le M3 |

La cellule 4 du notebook transforme ces mesures en réglages et **les affiche** : chaque choix est traçable dans le notebook et dans le rapport.

---

## 4. Les « filtres » : lesquels on applique, lesquels on refuse

Il y a deux familles très différentes :

- **Prétraitement hors-ligne** : on modifie les fichiers une fois pour toutes. Il faudra appliquer **exactement** le même traitement à chaque image en production (sinon le modèle voit des images différentes de celles de l'entraînement).
- **Augmentation à l'entraînement** : transformation **aléatoire** à chaque epoch, seulement pendant l'entraînement. Elle apprend la **robustesse**, sans rien changer en production.

Pour un CNN moderne comme YOLO, la règle est : **presque pas de prétraitement, des augmentations choisies**. Les premières couches du réseau apprennent déjà leurs propres filtres (bords, textures), mieux adaptés que des filtres faits à la main.

### 4.1 Prétraitement hors-ligne

| Filtre | Décision | Raisonnement |
|---|---|---|
| **Nettoyage** (images corrompues, boîtes invalides, doublons entre splits) | ✅ **Toujours** | Ce n'est pas un filtre d'image, c'est de la qualité de données. « Garbage in, garbage out ». |
| **Resize** | ⚠️ **Seulement si l'EDA le dit** (médiane > 1600 px → 1280) | YOLO redimensionne déjà à la volée (letterbox). Réduire hors-ligne fait perdre des détails. Utile seulement pour accélérer le chargement d'images énormes. Les originaux restent pour SAHI. |
| **Contours** (Canny, Sobel) | ❌ Non | La fumée a des bords **flous et diffus** : Canny ne trouve presque rien sur la fumée, mais beaucoup sur les crêtes, arbres et nuages. On perdrait la couleur et la texture, qui sont justement les indices utiles. |
| **Netteté / « focus »** (sharpen, unsharp mask) | ❌ Non | Amplifie le bruit du capteur et les artefacts JPEG → fausses alertes. La fumée est un signal **basse fréquence** : la netteté ne l'aide pas. |
| **Flou / débruitage** comme prétraitement | ❌ Non | Une fumée naissante est un signal **faible et peu contrasté** : le débruitage l'efface en premier. |
| **Retouche** manuelle | ❌ **Jamais** | Change la distribution des données et rend l'évaluation malhonnête (CDC : rigueur scientifique). |
| **Débrumage** (dehaze) | ❌ Non | Il enlève… la fumée. Fumée et brume ont la même physique (diffusion de la lumière). |
| **CLAHE / égalisation d'histogramme** | ⚠️ **Ablation seulement** | Augmente le contraste local de la fumée **mais aussi** des nuages et du bruit. En prétraitement, il faudrait aussi l'appliquer en production (latence en plus). On le teste d'abord en augmentation (`clahe` dans la config) et on garde ce qui améliore le mAP. |
| **Recadrer le ciel** | ❌ Pas au M2 | Les fumées naissent souvent **sous** la ligne d'horizon (sur la pente). On verra au M3 avec la carte des centres. |
| **Normalisation** (÷255, moyenne/écart-type) | ✅ Automatique | Faite par Ultralytics ; rien à coder. |

### 4.2 Augmentations à l'entraînement

| Augmentation | Valeur | Raisonnement | Refusée / réduite parce que… |
|---|---|---|---|
| Mosaic | 1.0, coupé les 10 dernières epochs | Plus de petits objets et de fonds variés par batch | Gardée jusqu'au bout, elle laisse un écart avec les vraies images entières |
| Scale | 0.5 | Fumée vue de près et de loin | — |
| Translate | 0.1 | Panache pas toujours au centre | — |
| Miroir gauche-droite | 0.5 | Un paysage miroir reste réaliste | — |
| Miroir haut-bas | **0** | — | La fumée **monte** ; un ciel en bas n'existe pas |
| Rotation, cisaillement, perspective | **0** | — | Caméras de tour **à l'horizontale** et fixes : une ligne d'horizon penchée n'arrive jamais |
| Mixup | **0** | — | Mélanger deux photos crée des formes **semi-transparentes** qui ressemblent exactement à de la fumée → bruit d'étiquettes |
| Copy-paste | **0** | — | Sans effet sur des **boîtes** : Ultralytics l'ignore s'il n'y a pas de masques de segmentation (vérifié dans le code source) |
| Teinte (hsv_h) | 0.01 (petit) | — | La fumée est grise/blanche/brune ; une forte rotation de teinte crée des ciels irréalistes |
| Saturation (hsv_s) | 0.5 | Brume et crépuscule réduisent les couleurs | — |
| Luminosité (hsv_v) | 0.4 | Matin, midi, soir | — |
| ToGray | 0.05–0.10 (**fixé par l'EDA**) | Caméras mono / IR ; force le modèle à ne pas dépendre que de la couleur | — |
| Luminosité/contraste | p = 0.2 (±20 %) | Conditions de lumière | — |
| Compression JPEG | p = 0.2 (qualité 60–100) | Les flux caméra sont compressés | — |
| Bruit gaussien | p = 0.05 (léger) | Bruit du capteur la nuit | Fort : efface la fumée fine |
| Flou | p = 0.05, noyau 3 (**0 si l'EDA trouve ≥ 20 % d'images floues**) | Légère mise au point / brume | Fort : efface la fumée fine |
| CLAHE | **0** (ablation) | Voir 4.1 | — |

**Pourquoi des probabilités faibles ?** Une augmentation doit apprendre la **robustesse** sans **effacer le signal**. Pour un objet aussi faible que de la fumée naissante, des augmentations trop fortes produisent des images où la boîte annonce de la fumée… invisible : le modèle apprend du bruit.

---

## 5. Hyperparamètres (fichier `configs/m2_yolo.yaml`)

| Paramètre | Valeur | Pourquoi | Pourquoi pas l'autre option |
|---|---|---|---|
| `model` | `yolov8s.pt` (pré-entraîné COCO) | Meilleur compromis vitesse/précision sur un GPU de 16 Go ; version la plus citée dans les articles fumée → comparable | `n` : trop faible pour la fumée fine. `m`/`l` : 2–4× plus lent pour quelques points. Version plus récente = **ablation** |
| `single_cls` | true | Une seule classe : pas de confusion entre classes | — |
| `imgsz` | 640 | Même taille que les tuiles SAHI → même échelle à l'entraînement et à l'inférence | 1024 : 2,5× plus lent ; à tester seulement si beaucoup de petites boîtes |
| `epochs` / `patience` | 100 / 20 | 100 = plafond ; l'arrêt anticipé s'arrête quand la validation ne progresse plus | Sans `patience` : heures de GPU gâchées |
| `time` | **non utilisé** | Dans Ultralytics, `time` **recalcule** le nombre d'epochs pour remplir le temps (vérifié dans le code) → ablations non comparables | — |
| `save_period` | 5 | Checkpoint toutes les 5 epochs → reprise après une coupure Kaggle (`--resume`) | — |
| `batch` | 32 | Tient sur un T4 avec yolov8s @640 + AMP | 16 si « CUDA out of memory » |
| `optimizer` | **SGD** (fixé) | `auto` choisit SGD **ou** AdamW selon le nombre d'itérations → deux ablations pourraient utiliser deux optimiseurs différents sans qu'on le voie | AdamW : converge vite sur de courts entraînements, mais généralise souvent un peu moins bien en détection |
| `lr0` / `lrf` | 0.01 / 0.01 | Valeurs standard du fine-tuning YOLO ; le LR descend jusqu'à 1 % | — |
| `cos_lr` | true | Fin d'entraînement plus douce que la décroissance linéaire | — |
| `warmup_epochs` | 3 | Petits pas au début pour ne pas détruire les poids pré-entraînés | — |
| `weight_decay` | 0.0005 | Régularisation légère standard | — |
| `cache` | false | D-Fire en RAM ≈ 20 Go : trop pour Kaggle ; cache disque = remplit `/kaggle/working` | — |
| `workers` | 4 | Kaggle donne 4 cœurs CPU | Plus : aucun gain, plus de RAM |
| `amp` | true | Précision mixte : ~2× plus rapide, moitié de mémoire, même précision | — |
| `seed` / `deterministic` | 42 / true | Reproductibilité (exigence non fonctionnelle du CDC) | — |

**Règle des ablations :** on change **une seule** valeur à la fois, on garde tout le reste fixe, et on compare le mAP@0.5 sur le **test**. Ablations prévues (Sprint 4) : `imgsz` 1024, CLAHE p = 0.1, mixup 0.1, version YOLO plus récente, RT-DETR.

---

## 6. Sur Kaggle, pas à pas

1. **Compte vérifié par téléphone** (sinon pas de GPU ni d'Internet).
2. **Secrets** : *Add-ons → Secrets → Add* `ROBOFLOW_API_KEY`, puis cocher « attach to notebook ».
3. Importer `notebooks/02_m2_train_yolo_kaggle.ipynb` (*File → Import notebook*), le laisser **Private**.
4. *Settings* : **GPU T4 x2**, **Internet On**. (Optionnel : *Add data* → `smoke-fire-detection-yolo`.)
5. Exécuter **cellule par cellule** la première fois, en lisant les sorties de l'EDA (cellules 3–6).
6. La cellule 7 (≈ 3 min) vérifie que tout marche **avant** de lancer l'entraînement long (cellule 8).
7. Après l'entraînement : **Save Version** (sinon `runs/` est perdu), puis télécharger depuis l'onglet *Output* :
   `m2_smoke_best.pt`, `m2_metrics.json`, `m2_run_config.json`, `m2_split_report.json`, `m2_eda.zip`.
8. Mettre `m2_smoke_best.pt` dans `artifacts/` sur le PC pour l'API ; écrire le mAP@0.5 dans `docs/M2_DETECTION.md` et dans le tracker.

---

## 7. Ce qui a été vérifié

- 26 tests automatiques (téléchargement via un vrai serveur HTTP local, extraction sécurisée, EDA, nettoyage, doublons, redimensionnement, config, API).
- Chaîne complète sur données synthétiques avec erreurs injectées : l'EDA a trouvé l'image corrompue, la boîte invalide et la copie train → test ; la préparation les a retirées.
- Entraînement court avec la config : Ultralytics confirme **nos** augmentations et l'optimiseur **SGD**.
- La cellule de décision du notebook a été exécutée sur de vrais rapports EDA.

**Pas encore vérifié** (nécessite Internet + GPU, donc Kaggle) : le téléchargement réel depuis Kaggle et Roboflow, et le mAP réel. Les identifiants Roboflow (`brad-dwyer/wildfire-smoke` v1) sont ceux de la page publique ; si Roboflow refuse, ouvre la page du dataset → *Download* → *Show download code* et recopie `workspace`, `project`, `version` dans `configs/datasets.yaml`.

---

## 8. Résultats de l'étude sur les vraies données (Kaggle, 8 novembre 2026)

Échantillon uniforme de 5 000 images par source (`src/detection/eda.py`).

| Mesure | D-Fire | HPWREN (Roboflow) | Décision |
|---|---|---|---|
| Petites boîtes (< 32 px) | 19 % | 16 % | < 30 % → `imgsz=640` ; SAHI gardé à l'inférence (vraies images de tours en 3072 px) |
| Côté long médian | 1088 px | 640 px | Pas de redimensionnement hors-ligne (HPWREN déjà réduit par Roboflow) |
| Niveaux de gris | 5 % | 12 % | `ToGray` p = 0,12 (domaine cible = caméras de tours) |
| Images sombres | 20 % | 0 % | Luminosité ±20 %, `hsv_v=0.4` ; nuit = mode d'échec à documenter côté tours |
| Images floues | 12 % | 0 % | Flou léger gardé (p = 0,05, noyau 3) |
| Sans fumée | 46 % | 0 % | HPWREN n'a **aucun** négatif : priorité M4 = négatifs FIgLib avant ignition |
| Lignes invalides | 3 | 0 | Écartées par `prepare_dataset` |
| Quasi-doublons entre splits | 163 groupes | 65 groupes | Voir ci-dessous |

**HPWREN — noms sans identifiant de feu.** Les fichiers Roboflow ont des identifiants aléatoires
(`ck0k99e6p79go0944lmxivkmv_jpeg.rf.<hash>.jpg`) : le découpage « par feu » à partir du nom devenait
un tirage au hasard, et des images de la même caméra à quelques minutes d'écart tombaient en train
et en test. **Correction :** quand chaque nom est unique, `prepare_dataset` regroupe les images par
**ressemblance visuelle** (empreinte dHash, ≤ 8 bits différents sur 64, union-find) et répartit les
groupes entiers. Le rapport `split_report.json → sources.hpwren.grouping` donne le nombre de groupes
et la taille du plus gros (s'il dépasse ~30 % des images, baisser `--similarity-hamming`).

**D-Fire — même caméra fixe, dates différentes.** Inspection visuelle des groupes signalés : même
point de vue (« Camera0001 »), mais jours différents (ex. 17 et 22 oct. 2019 ; 11, 12, 13 juil. 2020).
Ce ne sont pas des copies. **Décision : garder le test officiel D-Fire** (4 306 images) pour que le
mAP soit comparable aux articles, et écrire la limite dans le rapport : le modèle a vu ces arrière-plans,
donc le mAP D-Fire surestime un peu la généralisation à de nouvelles caméras. La généralisation est
mesurée ailleurs : HPWREN regroupé par scène, puis FIgLib sur caméras jamais vues (CDC §11).

**Premier essai de regroupement (seuil 8) : un groupe géant.** Résultat Kaggle : 9 groupes, dont un
de 468 images (63 % de HPWREN), par effet de chaîne (A ressemble à B, B à C → A, B, C ensemble).
Découpé « 10 % des groupes », cela donnait HPWREN : 237 train / 468 val / 32 test — trop peu de
domaine cible à l'entraînement et un test inutilisable. **Corrections :**
1. `group_split` vise un pourcentage d'**images** (pas de groupes) ; un groupe qui dépasserait
   l'objectif de val/test de plus de 50 % va en train.
2. Cellule 4b : le seuil est **choisi sur les données** — on garde le seuil le plus large
   (le plus prudent contre les fuites) dont le plus gros groupe reste ≤ 30 % de HPWREN.
   Un seuil trop bas coupe une même scène en plusieurs groupes (risque de fuite) : la cellule 6
   (quasi-doublons entre splits après préparation) sert de contrôle final.
3. `split_report.json → per_source_splits` montre combien d'images HPWREN chaque split contient.

## 9. Résultats du premier entraînement (Kaggle, 13–14 décembre 2026)

**Entraînement** (`configs/m2_yolo.yaml`, GPU T4) : arrêt anticipé à l'epoch 84, meilleure epoch 64
(~2,6 min par epoch). Validation : mAP50 0,843, mAP50-95 0,535, P 0,843, R 0,790, **F1 0,815**.

**Test enregistré du premier run** (4 403 images du split test, `artifacts/m2_metrics.json`) :

| Sous-ensemble | Images | mAP50 | mAP50-95 | Précision | Rappel |
|---|---|---|---|---|---|
| all | 4 403 | **0,844** | 0,527 | 0,828 | 0,806 |
| dfire | 4 306 | 0,839 | 0,527 | 0,825 | 0,801 |
| hpwren (caméras de tours) | 97 | **0,973** | 0,553 | 0,943 | 0,907 |
| dfire_unseen_scenes | 3 340 | 0,839 | 0,535 | 0,835 | 0,791 |

Objectifs CDC : MVP (≥ 0,55) ✅, stretch (≥ 0,65) ✅, domaine cible ✅.
Vitesse (T4) : 17,3 ms par image sans tuilage, 104,6 ms avec SAHI.

### 9.1 Lecture

- **Test ≈ validation** (0,844 contre 0,843) : scores proches, sans preuve à eux seuls
  d'absence de sur-apprentissage ou de fuite entre caméras.
- **Diagnostic dHash historique** (0,839) : après retrait de 966 images dont le dHash
  correspond au train, le score arrondi reste similaire. Des scènes proches peuvent
  encore avoir des hashes différents et des images distinctes peuvent partager un hash.
  Cela ne prouve pas la généralisation à des scènes ou caméras nouvelles.
  Le nouvel évaluateur nomme ce diagnostic `dfire_dhash_disjoint` et filtre aussi les
  correspondances avec la validation de sélection. Ce sous-ensemble modifié n'a pas
  encore été réévalué ; les chiffres et le nom historiques ci-dessus restent inchangés.
- **Courbes** (`artifacts/m2_training_curves.csv`) : les pertes de validation sont minimales vers
  l'epoch 50–60 puis remontent légèrement, pendant que les pertes d'entraînement baissent encore →
  début de sur-apprentissage, l'arrêt anticipé était justifié. Progresser demandera plus de données
  du domaine cible, pas plus d'epochs.
- **mAP50-95 ≈ 0,53** : la fumée est trouvée mais ses contours sont flous ; les boîtes ne collent
  pas exactement aux annotations (attendu pour la fumée).
- **Seuil de confiance** : la courbe F1 atteint 0,82 au seuil 0,379, avec un plateau large
  (F1 ≥ 0,80 entre ~0,25 et ~0,55). Le point de fonctionnement final sera choisi avec M3/M4
  sur la courbe rappel / fausses alertes par jour / délai de détection (CDC P2).
- **Matrice de confusion** : 96 % des fumées de validation détectées au seuil de la matrice. Avec une
  seule classe, la colonne « background » normalisée vaut toujours 1 et ne renseigne pas sur le
  nombre de fausses alertes. Ultralytics renomme la classe unique « item » (`single_cls=True`).

### 9.2 Contrôle visuel et analyse d'erreurs

`artifacts/m2_test_predictions.png` (cellule 10) et `artifacts/m2_error_analysis.png` (cellule 10b :
vérité en vert, prédiction en orange, échantillon tiré avec une graine fixe).

- Tours HPWREN : panaches minuscules à l'horizon, dont un à contre-jour, tous détectés (0,6–0,87).
- D-Fire avec fumée : 4 fumées sur 4 détectées.
- D-Fire sans fumée : nuages cumulus au-dessus d'une ville, nuages de nuit éclairés par la lune,
  ciel strié — aucune alerte. Même chose sur trois images de caméras fixes sans fumée (petit nuage bas
  près d'une antenne vérifié comme négatif dans l'annotation).
- Annotation douteuse : `WEB11713` encadre un coucher de soleil comme fumée ; le modèle reproduit
  l'annotation. Les annotations D-Fire sont hétérogènes, ce qui limite le mAP50-95.

### 9.3 Erreurs de code trouvées pendant l'évaluation (et corrigées)

1. **Chemin des poids** : Ultralytics ≥ 8.4 range un projet relatif sous `runs/detect/`. Le dossier du
   run est maintenant absolu (`train.py`) et la cellule 8b retrouve les poids d'une version attachée.
2. **Mauvaises annotations au test** : les images traitées sont des liens symboliques vers les données
   brutes ; `Path.resolve()` envoyait Ultralytics vers les annotations **brutes** de D-Fire
   (fumée **et** feu : 5 283 boîtes au lieu de 2 408). D-Fire semblait à 0,39. `evaluate.py` garde
   désormais le chemin du lien et refuse toute image hors du dataset traité.
3. **Aucune détection dans `SmokeDetector`** : le filtre gardait le nom de classe « smoke », or le
   modèle à une classe l'appelle « item ». Toutes les détections de l'API étaient jetées alors que le
   mAP était bon (l'évaluation appelle Ultralytics directement). `is_smoke()` garde toutes les boîtes
   d'un modèle à une classe.

Leçon : un bon mAP ne prouve pas que le chemin de production fonctionne ; le contrôle visuel
avec le code de l'API fait partie de l'évaluation.

### 9.4 Limites et suite

- HPWREN : 97 images seulement, toutes avec fumée → les fausses alertes sur des tours **sans** fumée
  ne sont pas mesurées.
- Les fausses alertes sur des tours sans fumée sont maintenant mesurées sur FIgLib (§9.5) : c'est la
  faiblesse principale de M2 avec SAHI.
- Proposition à valider avec l'encadrant (changement de données) : ajouter **Pyro-SDIS**
  (Pyronear, ~33 600 images de caméras de tours en France, ~28 100 avec fumée, format YOLO,
  Apache-2.0) pour un M2 v2 et un second test du domaine des tours, plus proche du climat
  méditerranéen que la Californie.

### 9.5 Évaluation image par image sur FIgLib 2024–2026 (critère CDC M2)

Test : 152 séquences de 2024 à 2026 (feux postérieurs à la publication des boîtes HPWREN d'entraînement,
2020), 12 321 images étiquetées par le signe du décalage dans leur nom (81 images sans décalage
écartées) : 6 241 avec fumée, 6 080 avant l'ignition. Détecteur passé une fois (plancher 0,05) ;
`artifacts/m2_figlib_sahi.json`, `m2_figlib_full_frame.json`, `m2_figlib_curves.png`.

| Mode, seuil | Précision | Rappel | Faux positifs avant ignition | Séquences détectées | Délai médian | Séquences avec fausse alerte |
|---|---|---|---|---|---|---|
| SAHI, 0,25 | 0,65 | 0,84 | 46 % | 99 % | 1 min | 83 % |
| SAHI, 0,38 | 0,70 | 0,76 | 33 % | 97 % | 2 min | 65 % |
| SAHI, 0,50 | 0,74 | 0,67 | 24 % | 95 % | 3,3 min | 54 % |
| Image entière, 0,25 | 0,92 | 0,49 | 4 % | 82 % | 7 min | 9 % |
| Image entière, 0,38 | 0,94 | 0,40 | 2,5 % | 78 % | 10 min | 8 % |

Vitesse sur T4 : environ 620 ms par image avec SAHI (25 inférences sur 3072 × 2048), 108 ms sans.

**Lecture.**
- SAHI détecte tôt (97 % des feux, délai médian 2 min) mais déclenche des fausses alertes dans
  65 % des séquences avant l'ignition ; l'image entière est fiable (8 %) mais lente (10 min) et
  manque 22 % des feux. Aucun des deux modes seul n'est un point de fonctionnement acceptable.
- Le rappel croît avec le temps écoulé depuis l'ignition (SAHI, seuil 0,38) : 34 % la première
  minute, 55 % entre 1 et 5 min, 72 % entre 5 et 10 min, 82 % au-delà de 20 min (image entière :
  4 %, 10 %, 30 %, 49 %).
- Les fausses alertes SAHI ne sont **pas** du bruit d'étiquette près de l'ignition : leur taux est
  stable de −40 min à 0 (32–35 %). Elles sont **persistantes par caméra** : 28 séquences ont au moins
  80 % de leurs images avant ignition signalées, la médiane est de 10 %. Ce sont des éléments fixes
  du paysage (brume, reliefs, nuages) que le modèle, entraîné surtout sur des images entières
  réduites à 640 px et sans négatif de tour, prend pour de la fumée une fois vus à pleine résolution.

**Règles temporelles simulées à partir des scores enregistrés (exploratoire).** Une règle « k images
sur n » réduit peu les fausses alertes (SAHI 0,38, 3/5 : 48 % de séquences), puisqu'elles persistent.
Exiger une hausse du score par rapport aux 10 images précédentes (SAHI 0,38, hausse ≥ 0,3) les ramène
à 25 % pour 67 % des feux détectés en 4,5 min. Ces règles ont été explorées sur le test : elles
indiquent une direction, pas un résultat. Elles seront réglées sur une validation FIgLib 2016–2023
puis mesurées une seule fois sur 2024–2026.

**Décisions.**
1. Critère CDC M2 « précision / rappel image par image sur FIgLib » : rapporté (tableau ci-dessus).
2. Mode par défaut de l'API : à décider avec M3/M4 ; seul, l'image entière est le plus sûr
   (peu de fausses alertes), SAHI le plus précoce.
3. M2 v2 : négatifs durs tirés des images avant ignition de FIgLib 2016–2023 (jamais du test) et
   négatifs de tours de Pyro-SDIS, si l'encadrant valide son ajout.
4. Évaluation : enregistrer aussi la position des boîtes, pour une règle de changement spatial (M3/M4)
   et une carte des fausses alertes par caméra.
