# HPWREN real terrain case

## Data and assumptions

Two local Skadi HGT tiles, N33W117 and N33W118, are cached with SHA256 provenance in terrain_sources.json. These are blended Mapzen/Tilezen terrain tiles, approximately one arc-second sample spacing, not pure SRTM. [Product format and EGM96 metre heights](https://github.com/tilezen/joerd/blob/master/docs/formats.md). Geographic coordinates use EPSG:4326. Bilinear interpolation rejects voids and missing tile coverage.

The modeled camera height uses DEM ground at the published site coordinate plus AGL=35 interpreted as metres, consistent with the viewer elevation-offset usage. This mounting-height interpretation is not independently verified. The separate published site elevation is retained as a sensitivity scenario rather than treated as a verified compatible datum. Height variants ±5 m are sensitivity examples, not confidence bounds.

## Provisional landmark correspondence

San Jacinto Peak published coordinates: (33.8144, -116.6783). [Coordinate source](https://www.summitpost.org/san-jacinto-peak/150673). Provisional visible peak annotation: pixel (2190, 978), with ±20 px identification uncertainty. Spherical initial reference bearing: 22.650°. Native lens modeled bearing: 22.336°. Residual: 0.314°.

This is a candidate visual match, not an accepted held-out reference. The geographic source does not give survey uncertainty; the image identification has not been independently confirmed. No camera pose was fitted to this point. Accepted reference count remains **zero**, and no <=2° field-accuracy claim is made. HPWREN also lists Gordon Point and Morgan Hill nearby, but no unambiguous image correspondence is asserted for them.

## Modeled ground intersections

| Pixel | Result | Latitude | Longitude | Slant distance m |
|---|---|---|---|---:|
| 1536, 1300 | modeled_ground_intersection | 33.35126940177634 | -116.91929153199351 | 1875.3977347130422 |
| 1536, 1600 | modeled_ground_intersection | 33.33563641921138 | -116.91937634609377 | 119.73781841050368 |
| 2200, 1500 | modeled_ground_intersection | 33.34254013580297 | -116.91530759204367 | 996.3012856213027 |
| 2190, 978 | no_intersection | — | — | — |

One example (pixel 2200,1500) changes from approximately 392 m to 1007 m over the assumed height-minus/plus-5 m cases. This may reflect foreground terrain/occlusion sensitivity and sampling limitations, not a statistical confidence interval. The viewer warns when the scenario distance spread exceeds 100 m.

These coordinates are model-derived terrain intersections, not known fire positions. The local tangent algorithm is restricted to 10 km, marches at 10-m slant intervals and ignores curvature/refraction. Narrow terrain features can be missed. Elevated trees/structures and smoke do not satisfy the assumed ground-contact condition. San Jacinto is roughly 58 km away and is deliberately excluded from this local position solver.

## Next validation step

Independently confirm several landmark identities/pixels and geographic reference coordinates, retain some as held-out references, verify camera mounting height and calibration applicability, then score bearing errors. Ground position accuracy requires independently known ground targets. A real fire-location claim additionally requires a dated fire event and independent fire-position evidence.

Open `/m5-hpwren` for the image, provisional landmark annotation and conditional terrain intersection. Reproduce with `python scripts/build_hpwren_terrain_case.py`.
