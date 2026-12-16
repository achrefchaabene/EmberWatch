# EmberWatch — integrated review branch

This branch combines Role C commit `38bac65`, Role B `267c571`, and M2
`3c3fd17`. It targets `main` as a draft for team review.

PR: https://github.com/achrefchaabene/EmberWatch/pull/2

## Observed validation, 16 December 2026

The combined suite completed locally: **1113 passed, 10 skipped, 5 warnings**,
with 532 passing subtests, in 67.65 seconds. The 17 Role C API acceptance checks
also passed. These results use Windows/Python 3.14, the existing environment and
the external assets described below; they are not GitHub Actions or a fresh
environment installation result. The complete console summary is retained in
`artifacts/team_integration_20261216/pytest.log`. Skipped tests are not counted
as validated behavior. Docker build and final platform acceptance were not run.

## What is connected

- M1 FIgLib metadata, event splits and ingestion; M4 annotation/mining/export.
- M2 detection routes and alert rule, preserved in the shared FastAPI app.
- M5 v1 alert adapter, Fairview example and bearing-only presentation.
- M6 historical Tunisia forecast JSON, GeoJSON and raster routes.

The test `test_integrated_detection_m5.py` injects a **fake** M2 detector and
uses real HTTP routes. It checks the 2-of-3 alert, original-image dimensions,
the explicit pixel metadata adapter, preservation of human confirmation and
absence of an invented terrain position. It is a transport test, not a detector
accuracy evaluation. The received Fairview evidence is tested separately.

## Run locally

Use a Python environment with the project requirements and `requirements-dev.txt`.
Detection weights are external; set `EMBERWATCH_DETECTOR_WEIGHTS` to use actual
inference. With no weights the detector returns 503, while forecast and M5
review routes remain available. No GPU or retraining is needed for API tests.

```powershell
python -m pytest tests -q
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Full Role C tests also require the external READY delivery assets (terrain,
boundary, selected checkpoint and receipts). The source repository intentionally
does not contain raw datasets or model weights. Restore only `data/` and
`artifacts/` from `EmberWatch_Role_C_READY_20261216.zip` into this checkout,
preserving existing source files. The archive SHA-256 is
`7c8a3a39b66e3e8fd762a0cf9eb3a3e7c53c23437320b2546366e342477be140`.
No 48 GB WildfireSpreadTS download is needed for this replay.

Archive/bootstrap regression tests additionally use the original external
`artifacts/EmberWatch_WFTS_analysis_inputs.zip` and
`artifacts/EmberWatch_Role_C_handoff.zip`. These are separate test inputs, not
installed by the READY archive. Without these external fixtures, run the API
acceptance command `python scripts/verify_role_c_ready.py` after restoring READY;
do not interpret missing-asset failures as a training failure.

Open `/`, `/m5-alert`, `/m5-hpwren` and `/docs`. The Fairview incident (2022)
and Tunisia forecast replay (2025) are separate cases, not one forecast event.

## Integration fixes

The shared app retains the detector router and Role C routes; dependencies and
documentation from both branches are retained. Pytest searches the test fixture
module directory used by Role B. On Windows, ROI file identity uses birth time
instead of comparing inconsistent stat/fstat ctime values; inode/device, size,
mtime, source verification and content hashes remain checked. POSIX ctime is
unchanged. Dedicated regression tests cover both platforms' comparison rules.

## Still requires team acceptance

This is an integrated review branch, not a completed production deployment.
Role B's final API persistence/dashboard workflow and collective acceptance must
be reviewed with Ghofrane. The existing detector alert history is in memory.
M5 independent angular/ground accuracy remains unvalidated; the Fairview plume
base is occluded and its 2022 pose is not validated against 2026 calibration.
No operational fire location or <=2 degree claim is introduced by this merge.
The WFTS benchmark remains one fold/seed, and Tunisia remains historical replay.

Use `ROLE_C_CURRENT_DELIVERY_STATUS.md` for the scientific limitations and
`ROLE_C_START_HERE_AR_FR.md` for Role C's detailed replay guide.
