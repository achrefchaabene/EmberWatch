# M5 camera geolocation: implementation and validation status

The implementation projects an **undistorted smoke-base pixel** through pinhole intrinsics, rotates the ray into local east/north/up, and finds its first sampled intersection with terrain. It is independent from the 25-km forecast grid.

Run `python scripts/geolocate_camera.py --camera camera.json --dem terrain.tif --pixel 320 240 --output artifacts/camera_location.json` from the project root.

The camera JSON must contain `camera_id`, `image_width`, `image_height`, `latitude`, `longitude`, `elevation_m`, `height_datum`, matching `dem_height_datum`, `pixels_undistorted: true`, a 3x3 `intrinsic` matrix, and a 3x3 proper `camera_to_enu` rotation. Camera axes are x right, y down, z forward. Elevation must be absolute camera elevation, not height above ground. The DEM and camera must use the **same vertical datum** and metre height units; the caller must establish this. The DEM must include a horizontal CRS and valid coverage along the ray.

No camera calibration, pose, or labelled camera/fire correspondence was found in the local data, configs, or source. FIRMS coordinates and the SRTM terrain do not supply a camera pose. Therefore no real-camera result or <=2 degree bearing claim is reported.

Tests cover an analytically known ray intersection, circular bearing error, invalid rotations, missing DEM, camera below terrain, and no intersection. These establish algorithm behaviour, not field accuracy.

The CLI currently samples DEM pixels with nearest-neighbour lookup and marches in 10-m steps before bisection. A narrow ridge can be skipped; the local tangent approximation ignores curvature/refraction and rejects ranges beyond 10 km. Smoke plume tops generally do not lie on terrain; use a visible base/contact point. Lens undistortion is a prerequisite, not silently approximated here.

For field validation, obtain calibrated camera pose and image dimensions, the source images and undistorted base pixels, reference fire positions with acquisition times, and a suitable local DEM. Measure circular bearing error, position error in metres, success/failure rate and uncertainty under pose/pixel perturbations. Report the <=2 degree criterion only after this evaluation.

Bearing validation CLI (once real references exist):

```powershell
python scripts/evaluate_camera_bearings.py --camera camera.json --references references.csv --output artifacts/m5_bearing_metrics.json
```

CSV columns are `pixel_x,pixel_y,reference_bearing_degrees`. The script reports mean/median/p95/max circular error, fraction within 2 degrees, and whether all supplied references meet 2 degrees. It does not invent a pass/fail aggregate definition on behalf of the supervisor. Keep pose-calibration references separate from held-out evaluation references.

A reproducible virtual-camera demonstration is available in [M5_SIMULATION_REPORT.md](M5_SIMULATION_REPORT.md). Run `python scripts/simulate_m5.py` and open `/m5-simulation`. This validates synthetic geometry and assumed-noise sensitivity only; field acceptance remains unverified.
