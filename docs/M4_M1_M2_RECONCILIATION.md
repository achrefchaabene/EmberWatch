# EmberWatch - M1/M2 Dataset Reconciliation

## 1. Audit metadata

- Audit date: 2026-12-17
- Owner: Ghofrane - Role B
- Scope: M1 temporal inventory and M2 v1 delivery
- Purpose: prepare scientifically controlled M4 datasets
- Status: partial reconciliation completed
- TEST predictions accessed during this audit: no

## 2. Sequence inventory reconciliation

| Metric | Result |
|---|---:|
| M1 unique sequences | 527 |
| M2 raw archive identifiers | 529 |
| Common identifiers | 527 |
| M1-only identifiers | 0 |
| M2-only identifiers | 2 |
| M1 duplicate identifiers | 0 |
| M2 duplicate identifiers | 0 |
| M1 coverage by M2 | 100% |
| M2 coverage by M1 | 99.6219% |

M2-only archives:

- 20241108_ResortFire_rm-s-mobo-c
- 20250123_GilmanFire_tdllns-mobo-c

Both archives belong to the theoretical TEST period.
GilmanFire was reported as an empty or unusable archive.
Effective ResortFire inclusion remains to be confirmed.

## 3. Temporal split reconciliation

| Split | Period | M1 | M2 raw | M2 reported used |
|---|---|---:|---:|---:|
| TRAIN | 2016-2021 | 317 | 317 | 316 |
| VAL | 2022-2023 | 59 | 59 | 59 |
| TEST | 2024-2026 | 151 | 153 | 152 |

Observed metadata mismatches:

- Date: 0
- Camera: 0
- Event day: 0
- Expected split: 0
- Invalid M1 temporal assignments: 0

Unique observation days in the M1 and M2 raw inventories:

- TRAIN: 141
- VAL: 30
- TEST: 96

Cross-split observation-day overlaps:

- TRAIN/VAL: 0
- TRAIN/TEST: 0
- VAL/TEST: 0

The effective M2 TRAIN exclusion remains unidentified.

## 4. Validation image reconciliation

| Metric | Result |
|---|---:|
| Common VAL sequences | 59 |
| M1 VAL image count | 4690 |
| M2 VAL frame count | 4689 |
| Matching sequence counts | 58 |
| Divergent sequence counts | 1 |
| Absolute count difference | 1 |

Affected sequence:

20231110.112257-Border36Fire-om-w-mobo-c

Reported corrupted frame:

1699646403_+02226.jpg

M1 count: 79.
M2 count: 78.

The reported exclusion is consistent with the observed counts.
Physical corruption has not been independently verified.

## 5. M2 validation prediction identity audit

Source: figlib_boxes_full_frame.jsonl

- Prediction records: 4689
- Unique image identifiers: 4689
- Unique sequences: 59
- Duplicate sequence/filename keys: 0
- Duplicate sequence/offset keys: 0
- Sequence count mismatches: 0
- Excluded frame occurrences: 0

Status: PASS for prediction identity and count checks.

Bounding-box semantics and physical image correspondence
remain subject to subsequent verification.

## 6. Residual event-level risks

| Split | Candidate events | Sequences | Inventory images |
|---|---:|---:|---:|
| TRAIN | 4 | 13 | 906 |
| VAL | 3 | 5 | 401 |
| TEST | 4 | 4 | 240 |
| Total | 11 | 22 | 1547 |

- Cross-period candidate links: 6
- Missing candidate identifiers: 0
- TRAIN/VAL links: 2
- TRAIN/TEST links: 2
- VAL/TEST links: 2
- Minimum temporal distance: 714 days
- Maximum temporal distance: 1940 days
- Temporal distance mismatches: 0
- Confirmed same-event links: 0
- Pending reviews: 6
- Undecided links: 6
- Automatic exclusions: none

Temporal distance suggests distinct events but is not independent
event identity evidence.

Independent event validation remains pending.

## 7. M4 data usage policy

- Preserve original M1 and M2 source files.
- Use exact sequence and filename identifiers.
- Never tune M4 on TEST predictions.
- Use TRAIN for model fitting and VAL for model selection.
- Treat temporal smoke labels as proxies.
- Require human verification before supervised dataset export.
- Do not assume missing annotations are negative labels.
- Verify image dimensions before transforming bounding boxes.
- Do not apply a universal x2 coordinate conversion.
- Audit exact and perceptual image duplicates across splits.

## 8. Current limitations

- Effective M2 TRAIN inventory not yet reconciled.
- Effective TEST sequence membership not fully reconciled.
- Full TRAIN prediction delivery pending.
- M2 model weights not physically verified.
- Local M1 manifest contains only 162 images.
- Human-verified smoke dataset not yet available.
- Independent event references remain unavailable.
- Physical and perceptual image leakage audits remain pending.

The dataset must not be described as fully leakage-free.

## 9. Final audit status

| Check | Status |
|---|---|
| Sequence identifier reconciliation | PASS |
| Raw inventory temporal consistency | PASS |
| Observation-day overlap checks | PASS |
| VAL sequence reconciliation | PASS |
| VAL image count reconciliation | PASS |
| VAL prediction identity checks | PASS |
| Effective TRAIN reconciliation | PENDING |
| Independent event identity audit | PENDING |
| Exact image-content leakage audit | PENDING |
| Near-duplicate image audit | PENDING |
| Overall scientific dataset readiness | NOT ESTABLISHED |

## 10. Source SHA-256 fingerprints

The fingerprints below identify the local files at report
creation time. They do not establish external authenticity
or independently reproduce the audit results.

- **M1 sequence inventory**: `cc96ee1e62029e3009508320374e5bd1d0563f9040f3e43135b6386ebd36da46`
- **M1 local image manifest**: `caf0f3029dbd0c9c30eb1897a3201d1fdb569d0d356c478c540f0d3a5c71814e`
- **M1 cross-period event links**: `a39a27962abf97c240d461fd340fb921bf02745fc0784bc3094d7fe17f897ce0`
- **M2 raw archive inventory**: `20bd45e46fa541fe2dbadfefa6e988132ead9af02f9c78c3e09e2e83df5b1542`
- **M2 validation sequences**: `d811854f5d96823397403433f4e23a7c672a968a14d28fa830e353f6a3510c17`
- **M2 validation full-frame predictions**: `0b9555a9ea5cd193ddebcd9eca35ab92aa24c15bba4762e7c55a8e274c96758f`
- **M2 model information**: `5737d566570f6fae6f86fc94637159f3f3595f468543e184f87a330ac7821ce1`
- **M2 delivery documentation**: `df884a3d8e7d5fe56279562abd713db3f78ddd9257085b9a65c592f0658ad955`
