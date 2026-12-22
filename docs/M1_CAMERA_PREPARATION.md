# M1 - Reproducible camera-held-out preparation

## Purpose

Prepare historical TRAIN images for the existing M3 pipeline
using the frozen camera-pilot assignments.

## Components

- src/data/figlib/camera_split.py
- src/data/figlib/sequence_loader.py
- scripts/prepare_m1_camera_pilot.py
- tests/test_m1_camera_preparation.py

## Verified results

| Metric | Result |
|---|---:|
| Original TRAIN sequences | 317 |
| CAMERA_FIT sequences | 184 |
| CAMERA_DEV sequences | 35 |
| CAMERA_HOLDOUT sequences | 32 |
| Excluded sequences | 66 |
| Retained sequences | 251 |
| Acquired images | 48 |
| Acquired sequences | 8 |
| CAMERA_DEV images | 24 |
| CAMERA_HOLDOUT images | 24 |
| Verified tiles | 1152 |
| Exact reconstructions | 48 |
| Causal windows | 48 |
| Padded windows | 32 |
| Full windows | 16 |

## Preparation

- RGB frames resized to 1536 x 1024 using PIL bilinear.
- Grid of 24 non-overlapping tiles of 256 x 256 pixels.
- Row-major tile ordering.
- Five-frame causal windows.
- No future-frame or cross-sequence access.
- Original timestamps and image hashes preserved.

## Reproduction

Run from the repository root with Pillow, NumPy and PyTorch.

    python scripts/prepare_m1_camera_pilot.py --manifest PATH_TO_IMAGE_MANIFEST --images-root PATH_TO_IMAGES --camera-manifest PATH_TO_FROZEN_CAMERA_MANIFEST --m3-source PATH_TO_M3_SOURCE --output PATH_TO_NEW_REPORT

Replace the path placeholders with local file locations.

The output must not already exist.

The command exports a JSON preparation report with image identities,
tile counts and causal window indices. It does not export tensors
or neural features.

## Provenance

Frozen camera manifest SHA256:

ff5a6488aa524a37dd7074bc1864da1fc8bc12e6b821fa9be75900ebf3909552

Acquired image manifest SHA256:

ff11d9b0ba8da16b923a3bbca6e6f463fe621909df619d4942ca0709f6039b0d

M3 source SHA256:

5ab7a4d631295774a142c4c5b058cb1ae8ed8b02a716f95b29f15af6a4e42338

Source credit: HPWREN - https://hpwren.ucsd.edu/

Original images and external evidence remain outside Git.

## Tests

    python -m pytest tests/test_camera_split.py tests/test_figlib_sequence_loader.py tests/test_m1_camera_preparation.py -v

Observed targeted results:

- Camera split: 11 passed.
- Sequence loader: 12 passed.
- Preparation command: 7 passed.
- Total: 30 passed.

Command tests use synthetic images and a substitute M3 implementation.
Separate real-image recipes verified the existing M3 functions.

## Limitations

All 48 smoke labels remain unknown.

Station groups and fire-event identities are provisional.
Independent scientific validation remains outstanding.

CAMERA_HOLDOUT is a pilot partition of historical TRAIN data,
not the official TEST set.

Full M3 preprocessing equivalence is not established.

Results are technical preparation evidence, not model accuracy.

No model training, inference or TEST predictions accessed.
No original images or source manifests modified.
