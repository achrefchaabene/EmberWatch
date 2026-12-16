# M5 virtual-camera simulation

Synthetic experiment only. No real camera or measured field accuracy.

Synthetic planar terrain, ideal undistorted pinhole camera. Arbitrary Tunisia anchor is not a real installation. Noise is assumed Gaussian, not measured. Simulated <=2° results do not establish field accuracy.

23 visible known targets are projected into the virtual camera before reconstruction. The terrain is an analytic sloped plane, not a measured DEM. The camera origin is 80 m above its local terrain. Pose errors are shared per repeat; pixel noise is independent per target. Seed: 42.

| Scenario | Success / attempts | Mean position m | P95 position m | P95 bearing ° | Attempts within 2° |
|---|---:|---:|---:|---:|---:|
| Ideal geometry | 23/23 | 0.000 | 0.000 | 0.000 | 100.0% |
| Pixel noise: sigma 1 px | 460/460 | 6.514 | 25.008 | 0.115 | 100.0% |
| Pose noise: yaw 1°, pitch 0.5° | 460/460 | 46.180 | 167.816 | 1.804 | 99.8% |
| Combined + height sigma 2 m | 460/460 | 58.588 | 176.906 | 1.690 | 100.0% |

![Synthetic camera experiment](../artifacts/m5_simulation/simulation.png)

The ideal scenario checks numerical correctness against independently specified target coordinates. Noisy scenarios illustrate sensitivity under assumed perturbations; they are not calibration estimates or a real-world acceptance test. Height/pitch error can create large distance errors even when bearing error is small. Real terrain occlusion, lens distortion, smoke-base ambiguity, curvature and atmospheric refraction are not represented.

Reproduce: `python scripts/simulate_m5.py`. Open `/m5-simulation` on the local API for the interactive scenario viewer.
