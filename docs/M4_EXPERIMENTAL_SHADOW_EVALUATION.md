# M4 - Experimental Shadow Evaluation

## 1. Project Information

- Project: EmberWatch
- Owner: Ghofrane - Role B
- Date: 2026-12-20
- Base commit: 14327e8
- Status: Experimental only
- Operational deployment: NOT APPROVED

## 2. Frozen Experimental Model

- Model: M4_EXPERIMENTAL_LOGISTIC_BASELINE_V1
- Algorithm: Logistic Regression
- TRAIN samples: 100
- Positive samples: 53
- Negative samples: 47
- Features: 256
- Regularization C: 0.1
- M2 threshold: 0.38
- M4 threshold: 0.50

The original feature extractor and TRAIN normalization
parameters were reused without modification.
No retraining or threshold tuning was performed.

## 3. Evaluation Protocol

- Split: VAL
- Selected M2 proposals: 14
- Primary evaluation: 13 ROI
- High confidence evaluation: 10 ROI
- Excluded uncertain ROI: ROI_011
- Annotation: AI-assisted visual review
- Human confirmation: YES
- Independent annotation: NO
- Strictly blinded annotation: NO
- TEST predictions accessed during pilot: NO

## 4. Primary Evaluation

| Metric | M2 | M2 + M4 |
|---|---:|---:|
| TP | 11 | 10 |
| TN | 0 | 0 |
| FP | 2 | 2 |
| FN | 0 | 1 |
| accuracy | 84.62% | 76.92% |
| precision | 84.62% | 83.33% |
| recall | 100.00% | 90.91% |
| specificity | 0.00% | 0.00% |
| f1 | 91.67% | 86.96% |

False positives removed: 0.
True positives lost: 1.
Lost true positive: ROI_003.
Remaining false positives: ROI_001 and ROI_002.

## 5. High Confidence Sensitivity Analysis

| Metric | M2 | M2 + M4 |
|---|---:|---:|
| TP | 8 | 7 |
| TN | 0 | 0 |
| FP | 2 | 2 |
| FN | 0 | 1 |
| accuracy | 80.00% | 70.00% |
| precision | 80.00% | 77.78% |
| recall | 100.00% | 87.50% |
| specificity | 0.00% | 0.00% |
| f1 | 88.89% | 82.35% |

No false-positive reduction was observed.
The sensitivity analysis confirms the primary conclusion.

## 6. Experimental Shadow Integration

Source files:

- src/false_alarms/data_science/m4_shadow_features.py
- src/false_alarms/data_science/m4_shadow.py
- tests/test_m4_shadow.py

M4 produces experimental probabilities and hypothetical
filtering decisions.

Operational action: PRESERVE_M2.

The module is isolated from the operational API and
does not suppress M2 detections.

The frozen model remains an external artifact.
Its filename is m4_experimental_model.npz.

## 7. Validation Results

- Original VAL predictions reproduced: 14/14
- Maximum numerical difference: 0.0
- M4 Shadow unit tests: 9/9 passed
- Global regression: 1280 passed
- Subtests: 730 passed
- Failed tests: 0
- Skipped tests: 1
- Pytest exit code: 0
- Test duration: 522.73 seconds

The skipped test concerns a missing Tkinter icons.tcl
resource in the local Python installation.

The first global regression attempt encountered 12
fixture import errors. Adding the repository and tests
directory to the temporary PYTHONPATH resolved them.
No tracked source file was modified.

## 8. SHA256 Artifact Integrity

| Artifact | SHA256 |
|---|---|
| Frozen model | 4e64cb04f45eb962ae2cb9fb8fa1b05d35ad1e2fde7dcc3b29b6b87e0d3096d2 |
| Feature extractor | c4760ad231f91595c789b4f15c1c2dcaca368cf95a2dbdbbd100e5546085ca9b |
| Annotations | 093a8dce7de28728298f634d2bf73ba11a03707edd6be6da2ff9531382eed1e0 |
| Predictions | e61fa30adabf744941416034575b7f264d9b8d20081ef7089eabd557e84addea |
| Evaluation report | b13753753f637dafd4245d5f380dc735ad749a4457bff8833f3edd711a275ef3 |
| Regression report | 3e38411a0133409f46778b76b3cd165bc41c39667e0483d2ffc68aec4683a244 |

## 9. Example Usage

    from src.false_alarms.data_science.m4_shadow import M4ShadowScorer

    scorer = M4ShadowScorer(model_path)
    result = scorer.score(roi_path, expected_roi_sha256)

    print(result.probability_smoke)
    print(result.hypothetical_keep)
    assert result.operational_action == "PRESERVE_M2"

The caller must provide the external model path,
the ROI path and its trusted expected SHA256.

## 10. Scientific Limitations

- Small selected VAL pilot.
- Only two confirmed negative ROI.
- Non-independent annotations.
- Non-blinded visual review.
- Evaluation restricted to selected M2-positive proposals.
- Residual cross-period event links require investigation.
- No confirmed generalization to independent TEST data.
- No operational benefit demonstrated.

## 11. Conclusion

The M4 experimental implementation is reproducible
and passes the executed software validation tests.

However, the selected VAL pilot showed no reduction
in false positives and one true-positive loss.

M4 must remain experimental, isolated and disabled
for operational filtering.

Further independent evaluation is required before
considering operational deployment.
