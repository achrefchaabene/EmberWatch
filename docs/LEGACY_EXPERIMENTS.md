# Legacy experiment status

The public-data U-Net (`unet_m6_v2.keras`) remains a separate 64×64 public-dataset experiment. Its target, grid, features and evaluation protocol differ from Tunisia; the metrics cannot be compared as direct geographic transfer results.

The earlier Tunisia CNN v1–v4 artifacts and `artifacts/protocol_v1` used all accepted FIRMS hotspot types. The accepted labels included 9,102 static-land and 22 offshore detections. Their metrics must not be presented as vegetation-fire forecasting accuracy. They are retained for provenance, not selected for the current forecast.

`artifacts/protocol_v1` contains a local snapshot of the old cube, CSV and report, alongside the original model bundles and metrics. It is excluded from Git. Its old manifest refers to the then-canonical cube path; the old cube is now `source_cube_all_hotspots.nc` in that archive.

The current workflow is `scripts/run_tunisia_protocol.py` and `scripts/export_protocol_forecast.py`, writing `artifacts/protocol_v2`. The legacy standalone Tunisia training/export CLIs exit with a migration message. The export helper `cell_polygon` remains importable for backward compatibility.

Current labels retain only NASA type 0, presumed vegetation fire. This does not independently establish forest-fire identity, and processing provenance/label review remain necessary.
