# M5: first real-camera case using HPWREN

## What is verified locally

Selected camera: **Boucher Hill, on Palomar Mountain**, north color camera `bh-n-mobo-c`.

The public metadata snapshot contains latitude 33.33462, longitude -116.91938, site elevation field 1664, AGL field 35, nominal azimuth 0 degrees, and nominal horizontal FOV 90 degrees. The raw elevation values are retained without assuming their units/datum or calculating an absolute camera height. The published calibration is dated **2026-10-05** and contains roll, pitch, yaw, k_ratio, k1, k2, cx and cy. These are source parameters, not an OpenCV intrinsic matrix.

Snapshots and SHA256 provenance: `artifacts/hpwren/boucher_hill_north_profile.json`. Reproduce metadata inspection with `python scripts/inspect_hpwren.py`; existing snapshots are cached, not repeatedly fetched. Parsing reads JSON assignments without executing external JavaScript.

Sources:
- [HPWREN site metadata](https://www.hpwren.ucsd.edu/cameras/sites.js)
- [HPWREN calibration metadata](https://www.hpwren.ucsd.edu/cameras/calibration.js)
- [Official camera guide](https://www.hpwren.ucsd.edu/cameras/help.html)

## Steps to a valid real-camera evaluation

1. In the official camera interface, select **Boucher Hill / North fixed-FOV color**, not a PTZ. Save one full-resolution daytime image, its exact camera ID and acquisition timestamp. Use a capture near a documented applicable calibration date; do not assume current calibration is valid for old FIgLib fire images. The official interface currently describes direct image access within 90 days, with older material in deep archive.
2. Inspect the HPWREN pixel-to-ray/lens correction implementation. Establish the actual image dimensions, centre offsets, distortion coefficients, nominal heading plus orientation correction, rotation order and axis signs. Implement an explicit adapter to ENU. Do not put `k_ratio` into a guessed pinhole matrix. Published heading/FOV alone are not a precision calibration.
3. Confirm the site elevation and AGL units and vertical datum. Obtain a local California DEM in a compatible datum. The Tunisia DEM/cube is not suitable for this camera.
4. Annotate visible, unambiguous landmarks on the selected image with pixel coordinates and independently known landmark coordinates. Separate any landmarks used to adjust the camera from the held-out landmarks used to score it. Compute reference bearings from camera/landmark coordinates; a bearing returned by the same HPWREN lens model is a consistency check, not independent ground truth.
5. Export undistorted pixels and a verified pinhole/ENU configuration, or extend the M5 interface to accept the verified native lens rays. Only then run terrain intersection. Current `geolocate_camera.py` explicitly requires undistorted pixels and matching vertical datums.
6. Score the held-out references: bearing mean/median/p95/max, fraction within 2 degrees, position error and failed intersections. Do not claim <=2 degree field accuracy from metadata or synthetic tests alone.
7. After landmark validation, choose a real smoke event with dated camera imagery and independent reference fire location. Identify the smoke base rather than plume top. Satellite fire detections have their own spatial/temporal uncertainty and do not automatically identify the visible smoke origin.

Bearing-evaluation command once the verified configuration and references exist:

```powershell
python scripts/evaluate_camera_bearings.py --camera camera.json --references references.csv --output artifacts/hpwren/bearing_metrics.json
```

Reference CSV columns: `pixel_x,pixel_y,reference_bearing_degrees`. Pixels must already be undistorted for this existing CLI. Unknown pose values or missing reference points must not be filled with synthetic values.

## Current status

A full-resolution 3072×2048 image was acquired from the official archive for 2026-10-05 20:30:04 UTC (13:30:04 PDT, matching the visible timestamp). Provenance is in `artifacts/hpwren/image_manifest.json`. The published calibration date matches the calendar day; this alone does not independently establish historical pose applicability.

The native fisheye pixel-to-ENU adapter is implemented in `src/geospatial/hpwren.py` using the published radial polynomial, centre-offset scaling, yaw correction and roll/pitch frame construction. It does not fabricate an OpenCV pinhole matrix. Five numerical tests check the optical axis, orthonormal frame, 48 grid-point forward/inverse projections, resize invariance and invalid pixels. These establish consistency, not real-camera accuracy.

Open `/m5-hpwren` on the local API: click an image point to obtain modeled azimuth/elevation, then export CSV point measurements. `reference_bearing_degrees` is intentionally blank; predicted values have separate columns. Fill reference bearings only from independently identified landmarks. The existing `evaluate_camera_bearings.py` expects undistorted pinhole pixels; do not feed native fisheye pixels into it. A native-lens reference scorer is provided separately.

Local Skadi terrain is now acquired and native-ray ground intersection is connected to the viewer. Coordinates are conditional on DEM ground + assumed 35 m camera height; height sensitivity is exposed. A San Jacinto candidate is annotated but excluded from accepted accuracy evaluation. See [the terrain case report](HPWREN_TERRAIN_CASE.md). Still pending: confirmed independent landmark correspondences, mounting height/calibration validity, and a dated smoke event with independent position evidence. No actual fire position or <=2-degree field accuracy is claimed.

Native-lens scoring after filling independent reference bearings:

```powershell
python scripts/evaluate_hpwren_bearings.py --references hpwren_landmark_points.csv --output artifacts/hpwren/bearing_metrics.json
```
