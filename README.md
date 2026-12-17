# EmberWatch Role C

## Role C update 14 December 2026

- Detection-to-location proposal: `POST /api/v1/m5/geolocate`, manual review at
  `/m5-alert`. Original image box and an explicit smoke-base pixel are required.
  The local polygon is a sampled sensitivity envelope, not a confidence region.
- [Independent Tunisia case evidence](docs/TUNISIA_CASE_2023.md): dated 27 July 2023
  replay with preserved UNOSAT satellite source; selection-period and target limits
  are explicit. The main August 2025 replay remains unchanged.
- `notebooks/EmberWatch_WFTS_FINAL_ANALYSIS.ipynb` and
  `artifacts/EmberWatch_WFTS_analysis_inputs.zip` prepare validation-only final-model
  explanations. Attach the small analysis-input ZIP; enable Kaggle Internet for
  direct raw-data download if the original WFTS ZIP is not already attached.
  The download verifies space, size and MD5 and resumes an existing partial file.
  No training is performed and no raw-data download to the PC is required.
  Attribution results have not been generated on real scenes yet.
- [Current remaining evidence](docs/ROLE_C_DELIVERY_STATUS.md) and
  [M5 integration contract](docs/contracts/M5_ALERT_HANDOFF.md).

## Completed public forecasting benchmark

Ten WildfireSpreadTS validation experiments and four test evaluations completed
for fold 0 / seed 42. Validation selected ConvLSTM five-day BCE: quantized test
AP **0.581827**, F1 **0.578250**, exceeding persistence and LR on the same domain.
This is not a 12-fold or field-accuracy claim.

- [Current model card](docs/M6_WFTS_MODEL_CARD.md)
- [Final results and figures](docs/WFTS_FINAL_RESULTS.md)
- [Role B handoff](docs/ROLE_B_DELIVERY_README.md)
- [Remaining Role C evidence](docs/ROLE_C_DELIVERY_STATUS.md)

Build the portable package with `python scripts/package_role_c_delivery.py`.
The WFTS benchmark and existing Tunisia map use different inputs and weights.

## Current Tunisia workflow — protocol v2

Run commands from the project root using `.venv/Scripts/python.exe` (or an activated environment).

```powershell
python -m unittest discover -s tests -v
python scripts/prepare_tunisia_firms_labels.py --input data/raw/tunisia/firms_viirs_tunisia_2019_2025.csv --min-confidence nominal
python scripts/build_tunisia_fire_weather_cube.py
python scripts/run_tunisia_protocol.py --epochs 25
python scripts/analyze_tunisia_ablation.py
python scripts/export_protocol_forecast.py --model cnn --date 2025-08-15
python scripts/plot_tunisia_results.py
python scripts/create_tunisia_case_study.py
python scripts/validate_protocol_artifacts.py
python scripts/write_tunisia_report.py
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

After training, use the network named in `artifacts/protocol_v2/selected_model.json` for `--model`. Selection uses 2023 H2 AP. Open http://127.0.0.1:8000 for the geographic Tunisia map. The API also exposes `/api/v1/forecast/tunisia/latest`, `/api/v1/forecast/tunisia/alerts`, and `/api/v1/tunisia/boundary`.

Labels now retain only FIRMS type 0 (11,713 presumed vegetation detections) inside the Tunisia polygon; 9,124 static/offshore detections were removed. The CSV Version column alone cannot establish whether NASA processing notices affect this export; archive provenance and independent label review remain acceptance checks.

The new protocol keeps source and target dates inside each split, compares persistence/logistic/CNN/three-day ConvLSTM on the same Tunisia mask, saves training-only scaling, and separates 2023 H1 calibration from H2 threshold selection. 2024–2025 has already been inspected; results are development evidence, not a fresh blind test. The forecast is a historical replay at approximately 25 km, not a live fire warning.

See [the measured Tunisia report](docs/TUNISIA_PROTOCOL_REPORT.md) and [M5 camera requirements and validation status](docs/M5_GEOLOCATION.md). The JavaScript map runtime check is `node tests/map_runtime.cjs`. Test dependencies: `pip install -r requirements-dev.txt`. Data and weight bundles remain local and must be supplied separately.

The material below documents the earlier public-data U-Net experiment and legacy scripts. It does not describe the current Tunisia protocol or homepage.

---

## Current team integration

For the persistent local review dashboard and the collective acceptance steps,
see [the collective acceptance guide](docs/RECETTE_COLLECTIVE_AR_FR.md).
The prepared service runs locally at port 8004; real detector weights remain
external. The shared acceptance CSV distinguishes technical tests from team sign-off.

Start with [the integration guide](docs/TEAM_INTEGRATION_20261216.md) for the
combined M1/M2/M4/M5/M6 review branch, external replay assets and remaining
acceptance work. Earlier experiment descriptions below are retained as history.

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

### M5 virtual-camera demonstration

Run `python scripts/simulate_m5.py`, then open http://127.0.0.1:8000/m5-simulation. The viewer compares ideal geometry, pixel noise, pose noise and combined perturbations. Results and assumptions: [M5 simulation report](docs/M5_SIMULATION_REPORT.md). Synthetic experiments do not establish field accuracy.

### M5 real HPWREN image

Open http://127.0.0.1:8000/m5-hpwren for the acquired Boucher Hill image and native fisheye pixel-to-direction tool. Export points, then supply independent reference bearings before running `scripts/evaluate_hpwren_bearings.py`. See [HPWREN case status](docs/HPWREN_M5_PLAN.md). No field accuracy or terrain-based fire location has yet been established.

The HPWREN viewer now returns conditional ground intersections from local Skadi terrain (10-km limit), exposes height sensitivity and marks provisional landmarks separately. Reproduction: `python scripts/acquire_hpwren_terrain.py`, then `python scripts/build_hpwren_terrain_case.py`. See [terrain assumptions and preliminary correspondence](docs/HPWREN_TERRAIN_CASE.md). No accepted field-accuracy score is available.

### Public forecasting benchmark on Kaggle GPU

Import [the self-contained notebook](notebooks/EmberWatch_WildfireSpreadTS_Kaggle.ipynb)
into Kaggle and follow [the execution guide](docs/KAGGLE_BENCHMARK.md).
It prepares persistence/LR/last-day U-Net/ConvLSTM comparisons on WildfireSpreadTS,
controlled 1/2/3/5-day and BCE/focal/Dice/Tversky studies, calibration and test output.
The configured GPU benchmark has completed and been audited. The default is
one published fold/seed, not a 12-fold result; see the final results above.

Local NDWS baseline results and shard hashes are in
`artifacts/ndws_baselines/results.json`; regenerate using
`python scripts/run_ndws_baselines.py`. They cover all available evaluation/test
records, with LR fitted on sampled train pixels. The older subset U-Net score
must not be mixed into this comparison as if it used the same protocol.

### Proposed probability-raster delivery to Role B

Run `python scripts/export_forecast_delivery.py` to create a masked EPSG:4326
probability COG and a schema-validated manifest from the existing Tunisia replay.
Routes: `/api/v1/forecast/tunisia/manifest` and `/api/v1/forecast/tunisia/raster`.
See [the proposed integration contract](docs/contracts/ROLE_B_FORECAST_HANDOFF.md).
The national 0.25° grid has no asserted incident identifier; this extension needs
Role B agreement. It is not a live or high-resolution incident forecast.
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

### FIgLib event grouping and provisional split (M1)

The event pipeline identifies candidate fire events, detects
potential relationships between sequences, builds conservative
leakage groups, and generates reproducible provisional splits.

#### Implemented modules

| Module | Responsibility |
|---|---|
| `fire_events.py` | Parse sequence identifiers and identify candidate events |
| `event_links.py` | Detect potential relationships between candidate events |
| `leakage_groups.py` | Build conservative groups using Union-Find |
| `provisional_split.py` | Generate global splits and project them onto local images |
| `event_pipeline.py` | Orchestrate the complete workflow and export reports |

All modules are located in `src/data/figlib/`.

#### Execution

Prerequisites:

- A generated FIgLib sequence inventory.
- A local image manifest enriched with official annotations.
- The FIgLib Python dependencies installed.

Run the complete pipeline from the repository root:

```bash
python -m src.data.figlib.event_pipeline
```

Default inputs:

- `data/processed/figlib/sequence_inventory.csv`
- `data/processed/figlib/xml_verified/dataset_manifest_annotated_auto.csv`

Custom execution:

```bash
python -m src.data.figlib.event_pipeline --output-dir data/processed/figlib/event_pipeline_v2 --generic-max-days 1 --train-ratio 0.70 --val-ratio 0.15 --seed 42
```

Use a new output directory if reports already exist.
The pipeline refuses to overwrite existing reports.

#### Event identification and leakage prevention

Candidate event identifiers are derived from the observation
date and normalized fire name.

Potential relationships are detected using:

- Identical non-generic names across different dates.
- Generic and named events observed on the same date.
- Temporal proximity between generic events.
- Possible aliases and normalized name variants.

Union-Find builds connected components from these potential
relationships. Each component is assigned to a single split.

The split algorithm uses image counts as weights, a fixed
random seed, and a greedy relative-deficit strategy.

The default target distribution is 70% training, 15%
validation, and 15% testing.

These groups are conservative heuristic groups, not verified
physical fire events.

#### Generated reports

The pipeline exports ten CSV files:

| Report | Description |
|---|---|
| `candidate_event_sequences.csv` | Parsed sequence metadata |
| `candidate_event_review.csv` | Candidate groups requiring review |
| `potential_event_links.csv` | Potential relationships and review status |
| `leakage_group_sequences.csv` | Sequence-to-group mapping |
| `leakage_group_summary.csv` | Group-level statistics |
| `dataset_manifest_grouped.csv` | Local manifest with event groups |
| `provisional_split_sequences.csv` | Global provisional assignments |
| `dataset_manifest_provisional_split.csv` | Local provisional assignments |
| `global_split_summary.csv` | Global split statistics |
| `local_split_summary.csv` | Local split statistics |

Each CSV is exported atomically without overwriting existing
files. The ten-file export is not a single atomic transaction.

#### Validated inventory results

| Metric | Value |
|---|---:|
| Valid sequences | 527 |
| Referenced images | 40554 |
| Candidate event groups | 312 |
| Potential event links | 70 |
| Conservative leakage groups | 249 |
| Confirmed fire identifiers | 0 |
| Detected links crossing splits | 0 |
| Random seed | 42 |

Global provisional distribution:

| Split | Groups | Candidates | Sequences | Images | Percentage |
|---|---:|---:|---:|---:|---:|
| Train | 175 | 220 | 370 | 28333 | 69.86% |
| Validation | 37 | 45 | 79 | 6111 | 15.07% |
| Test | 37 | 47 | 78 | 6110 | 15.07% |

Local provisional distribution:

| Split | Images | Sequences | Official bbox images |
|---|---:|---:|---:|
| Train | 81 | 1 | 0 |
| Validation | 0 | 0 | 0 |
| Test | 81 | 1 | 41 |

The ten generated reports were validated against experimental
references and expected statistics.

#### Automated tests

Run the event pipeline tests:

```bash
python -m unittest tests.test_event_pipeline -v
```

Run the complete regression suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Validated results:

- Event pipeline: 30/30 tests passed.
- Complete regression suite: 113/113 tests passed.
- Reference report validation: 10/10 reports passed.
- Input data and annotation preservation: passed.
- Split reproducibility: passed.
- Detected potential link isolation: passed.

#### Scientific limitations and remaining work

- Candidate events and leakage groups are provisional.
- Potential links may incorrectly merge distinct fires or miss
  relationships between observations of the same fire.
- Zero detected links crossing splits does not establish
  complete freedom from data leakage.
- The global image counts describe inventory references,
  not fully downloaded or verified image files.
- Only 162 images from two sequences are currently available
  locally.
- The local validation split is empty.
- Official bounding boxes are available for 41 local images.
- Smoke presence labels remain unknown.
- Official fire annotations must not automatically be
  interpreted as smoke labels.
- The split is not stratified by smoke presence.
- Full dataset acquisition remains blocked by local storage
  constraints.
- Event identity verification, dataset usage rights review,
  smoke labeling, and definitive split validation remain open.

The provisional local dataset is not yet suitable for reliable
training and evaluation of a smoke detection model.

## M1 - Common temporal split for M2/M3/M4

### Objective

The common temporal protocol aligns FIgLib data preparation
with smoke detection, temporal modeling and hard-negative mining.

The grouping unit is the observation day extracted from the
sequence identifier. It is not a confirmed wildfire identity.

### Temporal protocol

| Split | Period | Purpose |
|---|---|---|
| Train | 2016-2021 | Training reservoir and hard-negative mining |
| Validation | 2022-2023 | Model selection and threshold calibration |
| Test | 2024-2026 | Final evaluation without further tuning |

All sequences and images belonging to the same observation
day receive the same split.

The assignment is deterministic and independent of input order.

### Python interface

```python
from src.data.figlib.fire_split import split_by_event_day

temporal_manifest = split_by_event_day(manifest)
```

Use `split_by_event_day` for the common M2/M3/M4 protocol.

The historical `split_by_fire` function remains available for
backward compatibility but implements a different random
fire-based protocol.

The earlier provisional leakage-group split is exploratory
and must not be mixed with the common temporal protocol.

### Automated pipeline

From the repository root:

```bash
python -m src.data.figlib.temporal_pipeline
```

Default inputs:

- `data/processed/figlib/sequence_inventory.csv`
- `data/processed/figlib/xml_verified/dataset_manifest_annotated_auto.csv`

Default output directory:

`data/processed/figlib/temporal_split/`

For a new execution without overwriting existing reports:

```bash
python -m src.data.figlib.temporal_pipeline --output-dir data/processed/figlib/temporal_split_v2
```

Use a new output directory if the example directory already exists.

Custom inputs are supported:

```bash
python -m src.data.figlib.temporal_pipeline --inventory path/to/inventory.csv --manifest path/to/manifest.csv --output-dir path/to/new_reports
```

### Generated reports

| Report | Description |
|---|---|
| temporal_split_sequences.csv | Global sequence assignments |
| dataset_manifest_temporal.csv | Local image-level manifest |
| global_temporal_summary.csv | Global temporal statistics |
| local_temporal_summary.csv | Local images and annotation statistics |
| cross_period_links.csv | Potential links crossing temporal splits |

Reports are exported atomically on an individual file basis.
Existing reports are protected against overwriting.
The five exports do not constitute a single atomic transaction.

### Validated global distribution

| Split | Days | Candidate events | Sequences | Referenced images | Percentage |
|---|---:|---:|---:|---:|---:|
| Train | 141 | 170 | 317 | 24902 | 61.40% |
| Validation | 30 | 33 | 59 | 4690 | 11.56% |
| Test | 96 | 109 | 151 | 10962 | 27.03% |
| Total | 267 | 312 | 527 | 40554 | 100% |

Percentages are rounded independently.

Referenced images represent inventory entries, not fully
downloaded or independently validated image files.

### Validated local distribution

| Split | Days | Sequences | Images | Official bbox images |
|---|---:|---:|---:|---:|
| Train | 2 | 2 | 162 | 41 |
| Validation | 0 | 0 | 0 | 0 |
| Test | 0 | 0 | 0 | 0 |

Unknown smoke labels and fire identifiers are preserved.

Official bounding boxes are not automatically converted into
binary smoke labels. Unannotated images are not assumed negative.

### Leakage audit

- Potential event links: 70.
- Observation days crossing splits: 0.
- Potential links crossing temporal periods: 6.
- Confirmed wildfire identifiers: 0.

Cross-period links are exported for manual review.
They are not confirmed leakage cases.

Temporal isolation reduces leakage risk but does not guarantee
that observations of the same multi-day wildfire cannot appear
in different periods.

### Validation and tests

The five automatically generated reports were compared with
the reference exports. All five matched exactly after CSV
parsing and sorting, ignoring inferred dataframe dtypes.

```bash
python -m unittest tests.test_temporal_split tests.test_temporal_pipeline -v
```

- Temporal split unit tests: 22/22 passed.
- Temporal pipeline integration tests: 10/10 passed.
- Full M1 regression suite: 145/145 passed.

### Remaining limitations

- Full local FIgLib acquisition remains incomplete.
- Local validation and test sets are currently empty.
- Local smoke labels remain unknown.
- Six potential cross-period links require manual review.
- The global test inventory contains 151 sequences, compared
  with 152 reported by M2. Exact identifier reconciliation
  remains pending.
- Negative relative offsets do not independently prove smoke
  absence and require verification before negative labeling.
- Previous M2 evaluation on the test period must be documented.
  Test results must not guide further model or threshold tuning.

The temporal preparation pipeline is technically validated.
Full dataset acquisition, scientific label validation and
cross-team inventory reconciliation remain separate tasks.
## EmberWatch M2 - Smoke detection (YOLO, full frame + alert rule)

Frame-level smoke detector for tower-camera images, served by the same API:
`POST /api/v1/detect` (upload a frame) and `GET /api/v1/alerts`.
Retained setting (chosen on FIgLib validation 2022-2023): full frame, no SAHI tiling; an alert
opens when 2 of the last 3 frames of a camera score >= 0.38 and closes after 10 min below 0.30
(`src/detection/alert_rule.py`). Send the frames of one camera in time order.
Training runs on Kaggle with `notebooks/02_m2_train_yolo_kaggle.ipynb`.
Details, commands and design choices: [the M2 guide](docs/M2_DETECTION.md) · step-by-step explained guide in French: [M2_GUIDE_EXPLIQUE](docs/M2_GUIDE_EXPLIQUE.md).

Run the tests from the project root:

```cmd
.venv\Scripts\python.exe -m pytest tests -q
```

### Run the API with Docker (CPU)

Put the M2 weights (`best.pt`, SHA-256 in `artifacts/m2_metrics.json`) in `weights/m2_smoke_best.pt`, then:

```cmd
docker compose up --build
```

Open http://localhost:8000/docs. `weights/` is mounted read-only and is not versioned.
If `download.pytorch.org` is unreachable, build with `docker compose build --build-arg TORCH_INDEX=https://pypi.org/simple`
(larger image, same code).
