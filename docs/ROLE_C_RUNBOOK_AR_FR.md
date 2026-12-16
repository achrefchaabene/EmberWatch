# EmberWatch — دليل التشغيل وشرح الـdémo / Guide Role C

## Mise à jour de livraison, 16 décembre

Le point d'entrée actuel est `ROLE_C_START_HERE_AR_FR.md`. La page `/m5-alert`
charge maintenant la vraie détection Fairview avec son image et accepte son
JSON v1 directement. Les annotations reçues sont une corroboration IA, pas des
références validées. Derniers contrôles : 87 tests Python et 17 vérifications
API. `scripts/verify_role_c_ready.py` remplace le contrôle historique ci-dessous
pour la livraison actuelle. La vidéo du 15/12 reste un instantané antérieur.

Le paquet READY fournit les fichiers de replay, le COG, les deux tuiles Skadi,
les poids sélectionnés et les exemples. Il n'inclut pas `.venv`, le ZIP WFTS de
48 Go ou les jeux d'entraînement. Pour une installation API seule, les versions
de l'environnement local testé sont dans `requirements-demo.txt` ; utiliser
l'environnement projet existant si disponible. Une installation neuve sur une
autre machine n'a pas été prétendue testée. Les instructions détaillées suivantes
décrivent la démo historique et l'environnement complet.

Version du 15 décembre 2026. Les commandes utilisent le projet local existant
et ses poids/données conservés. Aucune nouvelle campagne d'entraînement n'est
nécessaire pour démontrer les résultats livrés.

## 1. Ouvrir le projet

Dans le terminal PowerShell de VS Code :

```powershell
Set-Location 'C:\Users\moham\OneDrive\Desktop\mvision\EmberWatch'
.\.venv\Scripts\python.exe --version
```

استعمل terminal من داخل مجلّد EmberWatch. المسارات الكلّ اللي بعد تخصّ المجلّد
هذا. ما يلزمش activation متاع .venv كي نستعملوا python.exe بالمسار الصريح.

L'environnement `.venv` existant est utilisé. Sur un autre PC seulement,
créer un environnement compatible avec les bibliothèques du projet, installer
`requirements-dev.txt`, puis fournir les poids et données référencés ci-dessous.
Le dépôt Git seul et les petits ZIP de mise à jour ne contiennent pas toutes
les données ni le DEM. Ne pas recopier `.venv` entre machines.

## 2. Vérifier les éléments déjà disponibles

| Fonction | Fichiers nécessaires |
|---|---|
| Carte Tunisie | artifacts/tunisia_forecast_latest.json et tunisia_forecast_alerts.geojson ; frontière dans data/raw/tunisia/boundaries |
| COG/manifest | artifacts/forecast_delivery/manifest.json et probability.tif |
| Caméra HPWREN | artifacts/hpwren/boucher_hill_north.jpg, image_manifest.json, boucher_hill_north_profile.json |
| Intersections M5 locales | data/raw/hpwren/terrain/N33W117.hgt.gz et N33W118.hgt.gz |
| Simulation | artifacts/m5_simulation/simulation.json |
| Résultats WFTS | artifacts/wfts_final/fold_0/seed_42 et graphiques dans artifacts/wfts_final |
| Explications reçues | artifacts/wfts_explanations_final/analysis.json et figures |
| Cas tunisien | artifacts/tunisia_case_2023, dont sentinel2/before_after.png et evidence.json |
| Annotation de repères | artifacts/m5_usgs_review/comparison_annotated_DRAFT.html |

Le nom de fichier de simulation est vérifié par la route `/api/v1/m5/simulation` ;
si des fichiers ont été déplacés, consulter la réponse et `src/api/main.py`.
L'archive WFTS originale de 48,36 GB n'est pas requise pour ouvrir le dashboard,
consulter les résultats reçus ou effectuer le test synthétique d'inférence.
Elle reste nécessaire pour recalculer l'analyse sur de vraies scènes WFTS.

## 3. Vérifications avant la démonstration

```powershell
.\.venv\Scripts\python.exe scripts/check_role_c_demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Résultat attendu du premier programme : 12 vérifications API réussies, avec
requête M5 synthétique acceptée et caméra inconnue/base absente rejetées.
Le JSON de contrôle est dans `artifacts/demo_20261215/api_checks.json`.
La suite complète comptait 71 tests réussis lors de la dernière vérification.
Les tests peuvent contenir de petites fixtures numériques ; ils ne relancent
pas les campagnes de benchmark ou d'entraînement de production.

الاختبارات تثبت اللي الكود يخدم ويرفض المدخلات الغالطة. ما تثبتش وحدها
دقّة تحديد حريق حقيقي ولا شرط الكاميرا ≤2°.

## 4. Démarrer l'application

```powershell
.\scripts\start_role_c_demo.ps1 -Port 8002
```

Alternative équivalente, si la politique PowerShell empêche l'exécution du script :

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8002
```

Garder ce terminal ouvert. Ouvrir :

- http://127.0.0.1:8002/ — carte Tunisie ;
- http://127.0.0.1:8002/m5-simulation — géométrie virtuelle ;
- http://127.0.0.1:8002/m5-hpwren — image réelle et directions calculées ;
- http://127.0.0.1:8002/m5-alert — passage détection vers localisation conditionnelle ;
- http://127.0.0.1:8002/docs — documentation API.

Le port 8002 évite de confondre cette instance avec une ancienne session 8000/8001.
S'il est occupé, choisir un autre port et remplacer 8002 dans les URLs. Arrêt :
Ctrl+C dans le terminal du serveur. Le serveur est lié à la machine locale.

## 5. Vérifier le serveur réel

Dans un second terminal, depuis la racine du projet :

```powershell
Invoke-RestMethod 'http://127.0.0.1:8002/health'
Invoke-RestMethod 'http://127.0.0.1:8002/api/v1/forecast/tunisia/latest' | Select-Object source_date,forecast_for,model_artifact
$demoBody=Get-Content -Raw -LiteralPath 'artifacts/role_c_completion/synthetic_detection.json'
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8002/api/v1/m5/geolocate' -ContentType 'application/json' -Body $demoBody
```

Attendre `status: ok` pour health. Le forecast est un replay historique, pas
une alerte en temps réel. Pour M5, vérifier le caractère conditionnel et
`field_validated: false`, ainsi que `uncertainty.confidence_level: null`.

## 6. Parcours de démonstration

1. **Carte Tunisie.** Lire les dates et le modèle. Actionner le filtre au-dessus
   du seuil puis revenir à toutes les cellules. Les valeurs viennent du modèle
   tunisien à trois jours/20 variables, sur grille 0,25°.
2. **M5 réel.** Cliquer un pixel de l'image HPWREN : la direction arrive d'abord,
   puis le calcul terrain. Un point dans le ciel peut ne pas couper le terrain.
   Les coordonnées d'intersection calculées ne sont pas une vérité feu.
3. **Détection vers M5.** Copier le contenu de
   `artifacts/role_c_completion/synthetic_detection.json` dans le champ JSON de
   `/m5-alert`, cliquer Calculer. Présenter explicitement l'exemple comme synthétique.
   Il teste le logiciel avec un DEM réel et une hauteur supposée.
4. **Benchmark WFTS.** Afficher `artifacts/wfts_final/test_comparison.png`.
   ConvLSTM 5 jours BCE : AP 0,581827 et F1 0,578250, fold 0/seed 42.
   Comparer aux références, en conservant le gain modeste sur U-Net.
5. **Explications.** Afficher la permutation des groupes et une saliency.
   L'analyse porte sur 24 scènes selection 2020, pas sur le test 2021.
6. **Tunisie avant/après.** Afficher la paire Sentinel-2 du 12/27 juillet 2023.
   Expliquer feu actif versus surface brûlée et la portée qualitative du cas.
7. **USGS.** Montrer l'annotation candidate, son statut provisoire et la revue
   demandée à Mouhib. Ne pas présenter le résidu candidat comme validation ≤2°.

## 7. Inférence WFTS sans réentraînement

Le bundle local existe dans `artifacts/role_c_delivery/bundle`. Le test ci-dessous
utilise un NPZ synthétique, qui vérifie uniquement le chargement et le contrat.

```powershell
.\.venv\Scripts\python.exe scripts/predict_wfts_bundle.py --bundle artifacts/role_c_delivery/bundle --input artifacts/role_c_delivery/synthetic_input.npz --output artifacts/demo_20261215/synthetic_prediction.npz --device cpu
```

Sorties : arrays probability/alert dans le NPZ et métadonnées JSON avec
`georeferenced: false`. Le modèle attend cinq dates consécutives et 23 bandes
brutes, encodées en 43 canaux ; pas le cube Tunisie à 20 variables.
Un CRS et une transformation affine de la scène source restent indispensables
pour placer une vraie sortie WFTS sur une carte. Ne pas les inventer.

## 8. Ouvrir les annotations hors ligne ou par HTTP

La comparaison est autonome : ouvrir directement le HTML dans Chrome/Edge.
Si le navigateur intégré refuse `file://`, utiliser un second terminal :

```powershell
.\.venv\Scripts\python.exe -m http.server 8766 --bind 127.0.0.1 --directory artifacts/m5_usgs_review
```

Puis http://127.0.0.1:8766/comparison_annotated_DRAFT.html . Ne pas confondre le
port statique 8766 et l'API 8002. Le paquet pour Mouhib contient une page vierge
et une proposition séparée à consulter seulement après son premier pointage.

## 9. Évaluation des références M5 après revue seulement

Les CSV provisoires sont bloqués. Lire `M5_FINAL_REVIEW_STATE.md` et utiliser
les templates de `artifacts/m5_reference_review` après collecte des preuves.
Le relecteur confirme l'identité/pixel, les sources et l'absence d'utilisation
dans le réglage de pose. Datum, incertitudes, calibration applicable et hauteur
du montage restent à documenter. Ne pas fabriquer les valeurs manquantes.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_hpwren_bearings.py --references references_angulaires_revues.csv --output evaluation_angulaire_nominale.json
.\.venv\Scripts\python.exe scripts/evaluate_m5_ground.py --references references_terrain_revues.csv --output evaluation_terrain_nominale.json
```

Ce sont des métriques nominales sur les références fournies ; le logiciel ne
certifie pas l'indépendance des déclarations et ne propage pas toutes leurs
incertitudes. Zéro référence terrain actuellement acceptée.

## 10. Dépannage et responsabilités

| Symptôme | Vérification / action |
|---|---|
| Connection refused | Serveur démarré, bon port, terminal toujours ouvert |
| Port déjà utilisé | Choisir un autre port ; ne pas fermer un processus inconnu |
| Forecast 404 | Les JSON exportés manquent ; restaurer les artefacts conservés, sans relancer l'entraînement |
| Image absente | Restaurer le JPEG et les métadonnées HPWREN correspondantes |
| bearing_only ou pas d'intersection | Contrôler le DEM et le rayon ; ne pas inventer une position |
| Caméra inconnue / format image rejeté | Revenir aux coordonnées originales et fournir une calibration compatible |
| CSV refusé | Revue/provenance manquante ou statut provisoire ; ne pas contourner le contrôle |
| Notebook Queued / GPU indisponible | Inutile pour ouvrir la démo locale ou consulter les résultats déjà calculés |

Achref maintient le modèle, les preuves et le calcul M5. Mouhib fournit la revue
d'annotations et une détection réelle compatible. Ghofrane audite puis intègre
les contrats API/dashboard. La validation terrain et la recette commune restent
séparées des tests logiciels. La vidéo associée doit conserver ces distinctions.
