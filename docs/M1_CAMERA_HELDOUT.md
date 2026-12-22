# M1 - Provisional station-held-out protocol

## Scope

Independent experimental protocol constructed exclusively
from the historical FIgLib TRAIN partition.

The original temporal split is preserved.

## Method

- 317 original TRAIN sequences.
- 99 camera identifiers and 81 camera bases.
- 28 provisional station groups.
- Grouping by camera prefix.
- Conservative grouping of lo and mlo.
- Metadata-only selection: 5000 configurations, seed 42.
- 124 valid configurations; selected trial 835.
- Event-day overlap removed with priority:
  CAMERA_HOLDOUT, CAMERA_DEV, CAMERA_FIT.

## Frozen distribution

| Partition | Sequences |
|---|---:|
| CAMERA_FIT | 184 |
| CAMERA_DEV | 35 |
| CAMERA_HOLDOUT | 32 |
| EXCLUDED | 66 |
| Total | 317 |

Retained: 251 sequences (79.18%).

Reserved station groups:

- DEV: cp, hp, rm, syp.
- HOLDOUT: 69bravo, sjh, smer, tp.

## Reproducibility

Implementation: src/data/figlib/camera_split.py

Unit tests: tests/test_camera_split.py

Result: 11 passed.

Source manifest SHA256:

cc96ee1e62029e3009508320374e5bd1d0563f9040f3e43135b6386ebd36da46

Frozen manifest SHA256:

ff5a6488aa524a37dd7074bc1864da1fc8bc12e6b821fa9be75900ebf3909552

Exact reproduction: PASS.

Station-group overlap: NONE.

Event-day overlap: NONE.

## Local image coverage

Historical M1 manifest:

- CAMERA_FIT: 81 images.
- CAMERA_DEV: 0 images.
- CAMERA_HOLDOUT: 0 images.
- EXCLUDED: 81 images.

This is manifest coverage, not an independently verified
inventory of all external M4 assets.

## Limitations

Station groups are provisional, not independently
verified physical camera identities.

Absence of event-day overlap does not establish
absence of physical fire-event leakage.

No model generalisation evaluation has been performed.

Additional images and scientifically reviewed labels
are required before model evaluation.

The original temporal partitions are unchanged.
No TEST predictions were accessed.
No model training was performed.

## Commands

Run targeted unit tests:

    python -m pytest tests/test_camera_split.py -v

Generate a new manifest from historical TRAIN metadata:

    python -m src.data.figlib.camera_split --input SOURCE.csv --output NEW.csv

The output must not already exist.
Existing datasets must not be overwritten.
