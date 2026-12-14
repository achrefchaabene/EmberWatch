## EmberWatch M6 - Next-Day Wildfire Spread Forecasting

This project predicts a 64x64 next-day fire mask from weather, terrain,
vegetation, population, and previous-fire inputs.

### Test results

| Model | AP | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Persistence baseline | 0.0864 | 0.2677 | - | - |
| U-Net v2 | 0.2738 | 0.3649 | 0.2890 | 0.4947 |

The selected decision threshold is `0.57`.

### Export a demo prediction

From the project root:

```cmd
.venv\Scripts\python.exe scripts\predict_sample.py --split test --index 0
```

The script writes a four-panel image to `artifacts/prediction_sample.png`:
previous fire, true next-day fire, U-Net probability, and thresholded forecast.

To automatically choose a clear demo example with at least 100 true fire pixels:

```cmd
.venv\Scripts\python.exe scripts\predict_sample.py --split test --min-fire-pixels 100
```

### Create a report figure

```cmd
.venv\Scripts\python.exe scripts\create_metrics_figure.py
```

For the complete M6 technical summary, see [the model card](docs/M6_MODEL_CARD.md).

### Evaluate probability calibration

```cmd
.venv\Scripts\python.exe scripts\evaluate_calibration.py
```

### Measure channel importance

```cmd
.venv\Scripts\python.exe scripts\evaluate_ablation.py
```

### Analyze errors by wind and fire size

```cmd
.venv\Scripts\python.exe scripts\error_analysis.py
```

### Export a forecast for the dashboard

```cmd
.venv\Scripts\python.exe scripts\export_forecast_json.py --split test --min-fire-pixels 100
```

This writes `artifacts/forecast_sample.json`. The current source dataset has no map coordinates, so the grid is local patch pixels until M5 provides a georeferenced forecast layer.

### Serve the forecast to the dashboard

Install the two API packages once:

```cmd
.venv\Scripts\pip.exe install fastapi uvicorn
```

Then start the local API:

```cmd
.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload
```

The dashboard can call `http://127.0.0.1:8000/api/v1/forecast/latest` to receive the forecast JSON. Check `http://127.0.0.1:8000/health` to verify that the service is running.

Open `http://127.0.0.1:8000/` for the built-in visual forecast dashboard.

### Tunisia real-data pipeline

The Kaggle records have no geographic coordinates. The real Tunisia training
pipeline and the first data-acquisition command are in [the Tunisia pipeline guide](docs/TUNISIA_PIPELINE.md).

## Automated FIgLib Annotation Pipeline

The annotation pipeline automates official CSV discovery,
annotation parsing, provenance tracking, manifest enrichment
and protected CSV exports.

### Usage

From the repository root:

```bash
python -m src.data.figlib.annotation_pipeline
```

Custom input and output paths:

```bash
python -m src.data.figlib.annotation_pipeline --manifest data/processed/figlib/dataset_manifest.csv --output-dir data/processed/figlib
```

### Generated files

- `official_annotations_auto.csv`: one row per bounding box,
  with source URLs and local image availability.
- `dataset_manifest_annotated_auto.csv`: one row per image,
  with bounding box counts and annotation status.

Existing files are not overwritten. Use a new output
directory when regenerating the exports.

### Data validation

The pipeline checks:

- Official annotation URL structure.
- CSV format and bounding box geometry.
- Duplicate images and duplicate bounding boxes.
- Bounding box coordinates against local image dimensions.
- Preservation of the original manifest.
- Multiple bounding boxes per image.
- Unknown smoke labels without automatic assumptions.
- Atomic publication of individual CSV files.

### Real data validation results

| Metric | Result |
|---|---:|
| Official annotation sequences | 9 |
| Official bounding boxes | 309 |
| Local images | 162 |
| Annotated local images | 41 |
| Unannotated local images | 121 |
| Unknown smoke labels | 162 |
| New automated tests | 15/15 |
| Combined regression tests | 63/63 |

### Regression tests

```bash
python -m unittest tests.test_archive_downloader tests.test_download_report tests.test_batch_download tests.test_annotations tests.test_annotation_pipeline -v
```

### Current limitations

- Automated XML consistency validation is not implemented yet.
- The official class remains unknown in automated exports.
- Previous manual XML validation identified the class `fire`,
  which must not automatically be interpreted as `smoke`.
- Unannotated images are not confirmed negative samples.
- HTTP redirect validation requires additional hardening.
- Individual CSV exports are atomic, but the two files
  are not published as a single transaction.
- Atomic publication requires hard-link filesystem support.
- Fire event identification and final leakage-free splits
  remain pending.
- Full dataset acquisition remains blocked by insufficient
  system drive space on the current development machine.

The annotation pipeline does not download image archives.
Generated datasets remain excluded from Git.

### Validation automatique CSV/XML

Le pipeline FIgLib propose un mode de validation des
annotations officielles CSV et Pascal VOC XML.

Commande :

```bash
python -m src.data.figlib.annotation_pipeline --verify-xml --output-dir data/processed/figlib/xml_verified
```

#### Fonctionnalites

- Lecture et validation des annotations XML officielles.
- Comparaison exacte des bounding boxes CSV/XML.
- Verification des identifiants de sequence et des images.
- Extraction des classes officielles sans conversion.
- Verification des dimensions disponibles dans le manifest local.
- Calcul SHA-256 du contenu XML recu.
- Refus des redirections HTTP pour les fichiers XML.
- Limitation des documents XML a 1 Mio.
- Temporisation de 0,5 seconde entre les requetes XML.
- Protection des exports existants contre l'ecrasement.

#### Resultats de validation

| Indicateur | Resultat |
|---|---:|
| Sequences annotees | 9 |
| Bounding boxes verifiees | 309 |
| Images avec XML valide | 309 |
| Classe officielle fire | 309 |
| Images locales | 162 |
| Images locales annotees | 41 |
| Images locales non annotees | 121 |
| Dimensions locales comparees | 41 |
| Labels de fumee inconnus | 162 |
| Tests unitaires XML | 20/20 |
| Regression globale | 83/83 |

#### Fichiers generes

- data/processed/figlib/xml_verified/official_annotations_auto.csv
- data/processed/figlib/xml_verified/dataset_manifest_annotated_auto.csv

#### Limites

- La classe fire ne constitue pas automatiquement un label smoke.
- Une image non annotee ne constitue pas un exemple negatif.
- Les dimensions de 268 images absentes localement ne sont pas
  comparees aux fichiers JPEG.
- La validation porte sur les XML correspondant aux annotations CSV.
- La convention exacte des coordonnees reste a confirmer.
- Les empreintes SHA-256 assurent la tracabilite du contenu recu,
  mais ne constituent pas des signatures officielles.
- Le test specifique de la limite de taille pendant le streaming
  reste a ajouter.
- Le telechargement complet reste bloque par la securite disque.
- Les identifiants d'incendie et les splits definitifs restent a etablir.
