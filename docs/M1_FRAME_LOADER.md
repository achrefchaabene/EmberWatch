# M1 - Validated TRAIN frame loader

## Implementation

src/data/figlib/sequence_loader.py

The loader provides:

- Explicit historical TRAIN selection.
- Immutable frame records.
- Chronological sequence ordering.
- UTC and relative-time alignment validation.
- Duplicate identity rejection.
- Relative path and original dimension validation.
- RGB CHW uint8 arrays.
- Optional explicit PIL bilinear resizing.
- Preservation of unknown labels as None.

Absence of an official box is not converted into
a negative smoke label.

## Tests

Run:

    python -m pytest tests/test_figlib_sequence_loader.py -v

Observed result: 12 passed.

## Real image recipe

Historical manifest: 162 TRAIN image records.

CAMERA_FIT subset:

- 81 frames verified.
- 1 sequence.
- 81 unknown smoke labels.
- 81 resized arrays with shape (3, 1024, 1536).
- No change to source image hashes.

Source image manifest SHA256:

caf0f3029dbd0c9c30eb1897a3201d1fdb569d0d356c478c540f0d3a5c71814e

Report:

M1_camera_heldout_pilot_20261222/frame_loader_recipe_report.json

## Integration with M3

The loader prepares frame arrays compatible in shape
with the input size described by M3.

M3 tiling, EfficientNet feature extraction and causal
windows remain owned by the existing M3 components.

Exact M3 preprocessing equivalence has not been verified.
No M3 model inference or supervised training was performed.

The loader does not generate scientific labels.

## Limitations

CAMERA_DEV and CAMERA_HOLDOUT have no images in the
historical local M1 manifest.

Additional data and independently reviewed labels are
required for model generalisation evaluation.

Original temporal and camera-held-out manifests remain
unchanged. No TEST predictions were accessed.
