# Proposition de livraison M6 → Role B

**À revoir avec Ghofrane.** Ce document prépare un contrat testable ; il ne
constitue pas un accord de schéma ou un message envoyé à la collègue.
Le contrat commun reste sous la responsabilité Role B.

## Fichiers et API

| Livrable | Emplacement |
|---|---|
| JSON Schema draft 2020-12 | `docs/contracts/forecast.schema.json` |
| Exemple réel de replay | `artifacts/forecast_delivery/manifest.json` |
| Probabilités COG | `artifacts/forecast_delivery/probability.tif` |
| Manifest HTTP | `GET /api/v1/forecast/tunisia/manifest` |
| Raster HTTP | `GET /api/v1/forecast/tunisia/raster` (`image/tiff`) |

Reconstruction : `python scripts/export_forecast_delivery.py`, après export
du JSON historique calibré. Les routes existantes de la carte restent utilisables.
La route raster sert un fichier fixe, pas un chemin arbitraire donné par le client.
Elle fournit un téléchargement ; ne pas supposer un hébergement optimisé CDN
avec support des HTTP Range requests sans le vérifier lors du déploiement Role B.

## Sens des valeurs

Le raster courant est une **relecture historique** pour le 16 août 2025 à partir
du 15 août et des 3 observations du ConvLSTM Tunisie. Ses pixels expriment la
probabilité calibrée de détection de feu le lendemain sur la grille, pas une
probabilité de brûler chaque point du sol ni un périmètre d'incendie.

- Une bande `float32`, valeurs valides dans [0,1].
- CRS EPSG:4326, pixels 0.25° × 0.25°, 18 colonnes × 32 lignes.
- Coordonnées du transform affine : coin extérieur nord-ouest ; les anciennes
  listes latitude/longitude décrivent les **centres** des pixels.
- Lignes du nord au sud ; colonnes de l'ouest à l'est.
- NoData = -9999 hors des cellules éligibles Tunisie. Le dashboard doit masquer
  ces valeurs, pas les traiter comme une probabilité nulle.
- `resolution_m = null` : la taille en mètres dépend de la latitude. Aucune
  résolution métrique 375 m n'est affirmée.
- `threshold` vient de la sélection 2023 H2 ; la calibration vient de 2023 H1.
- Le UUID `forecast_id` est déterministe à partir du modèle, de la date, de
  l'empreinte du cube et des probabilités. Le SHA256 du raster détecte les
  modifications de fichier.
- `top_drivers: []` indique l'absence d'attributions calculées pour ce replay.
  Ne pas afficher une explication causale inventée à partir de cet exemple.

## Extension à discuter

Le cahier §8 donne un exemple lié à un `fire_event_id`. Notre produit actuel
est une grille nationale : la proposition ajoute `scope: country_grid` avec
`fire_event_id: null`. Il faut faire approuver cette extension, ou produire
un véritable forecast d'événement avant de prétendre suivre le contrat événement.
Le schéma exige un identifiant non vide si `scope: fire_event`.

La version proposée est `0.1.0-proposal`, avec `contract_status` explicite.
Après accord, figer la version et préciser côté Role B : convention des
identifiants d'incident, stockage/URL des COG, accès/CORS, unité/résolution
attendue, politique de versions et de données absentes. Le raster national
0.25° est une démonstration d'intégration, pas un produit incident haute résolution.

## Vérification disponible

`python -m unittest discover -s tests -p test_benchmark_pipeline.py -v`
vérifie notamment : centres de tous les pixels, orientation de grille,
masque NoData, égalité des probabilités avec le JSON source, CRS, tag COG,
SHA256 et validation du schéma. Un forecast événement sans ID est rejeté.
