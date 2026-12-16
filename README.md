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
