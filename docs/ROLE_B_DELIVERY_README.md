# EmberWatch Role C delivery for Role B review

Ce paquet est préparé pour Ghofrane ; il n'a pas été envoyé automatiquement.
Les chemins suivants sont relatifs au dossier obtenu après extraction.

Mise à jour du 14 décembre 2026 : le paquet inclut le cas tunisien rétrospectif
documenté avec une source UNOSAT et la proposition de liaison M5. La vue `/m5-alert`
et le POST associé s'intègrent au dépôt projet avec ses fichiers HPWREN et son DEM ;
ils ne font pas partie du helper WFTS autonome. Le polygone M5 est une sensibilité
sous hypothèses, pas une zone de confiance validée. Les résultats réels des analyses
WFTS finales restent à calculer avec le ZIP original ; un notebook séparé est préparé.

## Deux sorties différentes

**WFTS benchmark:** `bundle/` contient les poids du ConvLSTM cinq jours BCE,
les statistiques, la calibration et le seuil. Le tableau test et les figures
sont sous `artifacts/wfts_final/`. AP test 0.581827, F1 test 0.578250 sur un
fold/seed. L'entrée est une série WFTS brute à 23 bandes, encodée en 43 canaux.

**Carte Tunisie existante:** `artifacts/forecast_delivery/` contient un COG et
un manifest de relecture historique du 16 août 2025. Cette sortie vient du
ConvLSTM Tunisie à trois jours et 20 variables, pas du modèle WFTS ci-dessus.
Elle reste une grille grossière 0.25° et ne représente pas un incident live.
Le paquet n'inclut pas les poids TensorFlow Tunisie ou les 48.36 Go WFTS.

## Vérification sans Kaggle et sans réentraînement

Installer les dépendances dans un environnement choisi par Role B :

```text
python -m pip install -r requirements.txt
python scripts/predict_wfts_bundle.py --bundle bundle --input synthetic_input.npz --output synthetic_prediction.npz
```

Le fichier d'exemple est **synthétique et sans labels** : le résultat vérifie
le chargement et l'inférence, pas la qualité d'une prévision. La sortie comprend
probability, alert et un JSON avec date/threshold/modèle. Elle n'est pas
géoréférencée. Les SHA256 de tous les fichiers livrés sont dans checksums.json.

## Inférence sur de vraies observations

Fournir un NPZ contenant `raw` (float32, 5×23×H×W) et `dates` (cinq dates ISO
journalières consécutives). L'ordre des bandes est dans bundle/manifest.json.
H/W doivent être ≥32 et divisibles par 32. Les valeurs et unités restent celles
des TIFF WFTS ; la dernière bande est HHMM. Ne pas fournir des données déjà
normalisées ou le cube Tunisie. La normalisation est automatiquement appliquée.

Pour afficher cette prévision sur une carte, fournir le CRS et l'affine de
la scène d'origine, corrigée de tout recadrage. Le helper n'invente pas ces
informations. L'ajout d'autres régions ou capteurs nécessite une étude de
compatibilité et d'évaluation ; le score américain ne valide pas la Tunisie.

## Carte et contrat à intégrer

La proposition de schéma est dans docs/contracts/forecast.schema.json ; le
manifest Tunisia donne NoData, CRS, transform, modèle, seuil et checksum COG.
NoData −9999 doit être masqué et non coloré comme probabilité zéro. Le modèle
de pays utilise scope=country_grid et fire_event_id=null : cette extension
doit être revue par Role B avant gel de version. Le COG et les métadonnées
sont directement inspectables sans lancer le modèle ni télécharger les données.

## Décisions attendues de l'équipe

- Accord sur scope/IDs, conventions CRS, stockage et URL/version des rasters.
- Confirmation du rendu NoData et de la légende probabilité/alerte.
- Intégration dans la plateforme commune ; les routes locales servent d'exemple.
- Jeu de repères/cibles indépendantes pour valider M5 et ses incertitudes.
- Validation qualitative de 1–2 événements tunisiens avec preuve Sentinel-2.

Les tâches et limites sont détaillées dans docs/ROLE_C_DELIVERY_STATUS.md.
L'ancien guide Word du 11 novembre reste une explication historique ; le bilan
final Word et la model card courante doivent accompagner la présentation.
