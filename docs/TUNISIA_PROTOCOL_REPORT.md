# Tunisia forecasting: protocol v2 technical report

## Terrain provenance correction, 16 December 2026

The historical builder fetched HGT data from Mapzen/Tilezen **Skadi**, a blended
terrain product in EGM96, not an established pure SRTM product. SRTM labels below
and in historical file attributes are legacy descriptions. Future builder
descriptions/attributes are corrected; existing terrain arrays, cubes, trained
weights and their hashes are not rewritten. The slope is still a coarse 0.25°
gradient. See `ROLE_C_DEM_DECISION_AR_FR.md` for the independent Copernicus review.

## Scope and data

NASA FIRMS active-fire detections (11,713 accepted type-0 presumed vegetation fires) and daily ERA5 for 2019–2025 are aligned on a 32×18 EPSG:4326 grid at 0.25 degrees. Terrain is SRTM elevation and coarse slope; static ESA WorldCover 2021 fractions describe land cover. Training and all comparisons use the same 241 cells with >=50% Tunisia country coverage. This predicts next-day presumed vegetation-fire detection presence, not a physically resolved wildfire perimeter. Type 0 can include agricultural burning; forest-fire identity requires independent confirmation.

Label correction: removed 9,102 type-2 static-land detections and 22 type-3 offshore detections from the previous accepted set. Exact country-polygon filtering is applied before rasterisation. [NASA taxonomy](https://modaps.modaps.eosdis.nasa.gov/services/about/products/viirs-land-c2-nrt/vj214imgtdl_nrt.html). The local CSV Version column is 2, which alone does not establish whether this export is affected by NASA’s reported Type-field issue in some Collection-2 processing versions. Verify archive processing provenance and independently review inferred vegetation labels before a wildfire accuracy claim. [NASA product guide](https://ladsweb.modaps.eosdis.nasa.gov/archive/Document%20Archive/Science%20Data%20Product%20Documentation/VIIRS_C2_AF-375m_User_Guide_1.2.pdf). Old all-hotspot results are archived separately and are not vegetation-fire performance claims.

## Temporal protocol

Both source day and next-day target stay inside each period. Boundary-day sources that would cross periods are excluded. Normalisation uses only training cells inside the country mask. A common three-day eligibility constraint makes the baselines and both networks comparable. ConvLSTM may use preceding observed history; it never receives future inputs.

| Stage | Source start | Source end | Last target | Samples |
|---|---|---|---|---:|
| train | 2019-01-03 | 2022-12-30 | 2022-12-31 | 1458 |
| calibration | 2023-01-01 | 2023-06-29 | 2023-06-30 | 180 |
| selection | 2023-07-01 | 2023-12-30 | 2023-12-31 | 183 |
| test | 2024-01-01 | 2025-12-30 | 2025-12-31 | 730 |

Network early stopping uses 2023 H1 loss (patience 5, maximum 25 epochs); this same H1 period fits a Platt map on logit scores. 2023 H2 selects the operating threshold by F1. Reusing H1 for early stopping and calibration is a practical limitation; calibration is not fitted on test. All networks use seed 42, Adam 0.001 and weighted BCE with positive weight 30. Logistic regression uses balanced class weights. Persistence predicts today’s fire mask.

Deployment model: **convlstm**, selected by 2023 H2 AP among the two networks. Test metrics did not choose this model.

2024–2025 was already inspected in older runs. These are development comparison results, not a fresh blind evaluation. A future untouched period or external dataset is required for a new generalisation claim.

## Measured test results

| Model | AP | F1 | Precision | Recall | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| persistence | 0.0365 | 0.1744 | 0.1744 | 0.1744 | 0.0121 | 0.0121 |
| logistic | 0.0563 | 0.1556 | 0.1611 | 0.1504 | 0.0072 | 0.0021 |
| cnn | 0.1178 | 0.2084 | 0.2946 | 0.1612 | 0.0068 | 0.0011 |
| convlstm | 0.1332 | 0.2217 | 0.2233 | 0.2202 | 0.0068 | 0.0019 |

Network and logistic scores above use Platt calibration; persistence is unmodified. ECE uses ten equal-width bins. Raw metrics, calibrated metrics, reliability counts, and segment sample/positive counts are in `artifacts/protocol_v2/evaluation.json`. Rare-event ECE alone is insufficient; review Brier and reliability bins together.

![Model comparison](../artifacts/protocol_v2/model_comparison.png)

![Reliability and bin support](../artifacts/protocol_v2/reliability.png)

## Calibration effect

| Model | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE |
|---|---:|---:|---:|---:|
| logistic | 0.1335 | 0.0072 | 0.3189 | 0.0021 |
| cnn | 0.0469 | 0.0068 | 0.1083 | 0.0011 |
| convlstm | 0.0479 | 0.0068 | 0.1138 | 0.0019 |

## Public-to-Tunisia domain gap

The earlier public-data U-Net used 64×64 patches with 13 channels and reported AP 0.2738 / F1 0.3649. Tunisia uses a different grid, feature set, inferred detection target, prevalence, architecture and chronological split. These metrics cannot isolate a geographic domain gap or establish transfer performance. The Tunisia networks were trained locally rather than validated as direct transfers of the public U-Net. A matched target/resolution protocol and independent incident labels would be needed for a controlled domain-transfer study.

Platt scaling is monotonic and generally leaves ranking/AP unchanged. It does not guarantee that every test subgroup is calibrated.

## Error segments

The JSON includes low/medium/high wind (cut points learned on train), calendar seasons, north/centre/south latitude bands, and current-day fire-cell counts. Fire-cell counts describe coarse daily activity, not individual fire size. Low-positive segments must be interpreted with their counts.

| Selected model segment | Pixel-days | Positives | AP | F1 | Recall |
|---|---:|---:|---:|---:|---:|
| wind_low | 59563 | 606 | 0.1482 | 0.2442 | 0.2327 |
| wind_medium | 58825 | 385 | 0.1254 | 0.1870 | 0.1792 |
| wind_high | 57542 | 299 | 0.1329 | 0.2212 | 0.2475 |
| winter | 43380 | 143 | 0.1412 | 0.2526 | 0.2517 |
| spring | 44344 | 182 | 0.0351 | 0.0537 | 0.0440 |
| summer | 44344 | 461 | 0.1023 | 0.1942 | 0.2017 |
| autumn | 43862 | 504 | 0.2137 | 0.2880 | 0.2917 |
| north | 33580 | 615 | 0.1511 | 0.2332 | 0.2618 |
| centre | 60590 | 333 | 0.0212 | 0.0000 | 0.0000 |
| south | 81760 | 342 | 0.2221 | 0.2929 | 0.3596 |
| current_fire_cells_zero | 52538 | 231 | 0.0504 | 0.1268 | 0.1126 |
| current_fire_cells_1_to_3 | 95195 | 685 | 0.1336 | 0.2053 | 0.1971 |
| current_fire_cells_4_plus | 28197 | 374 | 0.1958 | 0.2939 | 0.3289 |

## CNN feature sensitivity

Grouped permutation uses 2023 H2 only, with three repetitions, shuffling exclusively within eligible Tunisia cells. It measures sensitivity of the fixed CNN, not causal importance or retrained feature removal. Correlated and static spatial covariates complicate interpretation.

| Group | Mean AP drop | SD |
|---|---:|---:|
| previous_fire | 0.0721 | 0.0009 |
| weather | 0.0505 | 0.0090 |
| terrain | 0.0519 | 0.0009 |
| landcover | 0.0832 | 0.0053 |

## Dated Tunisia replay

Source 2025-08-15, target 2025-08-16: 5 observed current-day cells, 5 observed next-day cells, and 4 alerts. True positives: 1; false positives: 3; missed positive cells: 4.

One preselected historical replay; not a representative performance estimate or burned-perimeter validation.

![Dated Tunisia replay](../artifacts/protocol_v2/case_study.png)

## Forecast delivery

Saved preprocessing and architecture/weight bundles reproduce inference without recomputing normalisation. The export includes calibrated probabilities, threshold, date, CRS, coordinates, eligible mask, alerts and model version. The local FastAPI homepage draws country boundaries and geographic cells without external map services. Its GeoJSON endpoint supports Role B integration. Current output is a historical replay; it does not ingest live weather/FIRMS. API integration, JavaScript map behaviour and model/calibration export round-trip were checked automatically. Browser visual inspection was unavailable because the browser runtime failed to initialise; the scientific figures were inspected directly.

## M5 and remaining acceptance work

M5 ray/DEM code and analytic tests are provided; see `M5_GEOLOCATION.md`. Actual camera intrinsics, pose and reference fire positions were not found. Field accuracy, including the <=2 degree bearing requirement, remains unverified. Other remaining work: independent future validation, real incident case studies with perimeter truth, forest-fire label review, finer-resolution vegetation/terrain when justified, uncertainty analysis, team dashboard integration and defence/demo.

## Reproduction

```powershell
python -m unittest discover -s tests -v
python scripts/run_tunisia_protocol.py --epochs 25
python scripts/analyze_tunisia_ablation.py
python scripts/export_protocol_forecast.py --model convlstm --date 2025-08-15
python scripts/plot_tunisia_results.py
python scripts/create_tunisia_case_study.py
python scripts/validate_protocol_artifacts.py
python scripts/write_tunisia_report.py
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Inference bundles store architecture JSON and NumPy weights (including batch-normalisation state); optimizer state is not included. Raw datasets and weight bundles are local, excluded from Git and must be transferred separately for reproduction. No Git commit or push was performed by this workflow.

## Runtime packages

- tensorflow: 2.22.0rc0
- numpy: 2.5.4
- scikit-learn: 1.9.1
- xarray: 2026.9.0
- netCDF4: 1.7.5
- rasterio: 1.5.2
- fastapi: 0.159.1
