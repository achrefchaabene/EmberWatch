# WildfireSpreadTS final result for the configured fold and seed

All ten validation experiments and four held-out test evaluations completed. The selected temporal model is ConvLSTM with five input days and BCE, chosen by validation AP.

## Held-out test results

| Model | AP quantized | F1 | Precision | Recall | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| persistence_d1_none | 0.287397 | 0.534697 | 0.534467 | 0.534927 | 0.002995 | 0.002988 |
| logistic_d1_none | 0.361290 | 0.536181 | 0.542108 | 0.530382 | 0.002311 | 0.000704 |
| unet_d1_bce | 0.574486 | 0.573840 | 0.520237 | 0.639757 | 0.001913 | 0.000594 |
| convlstm_d5_bce | 0.581827 | 0.578250 | 0.529902 | 0.636307 | 0.001915 | 0.000490 |

The temporal model exceeds persistence and logistic regression in both AP and F1 on this test domain. Its improvement over U-Net is smaller and has no statistical uncertainty estimate.

The test comprises 226,485,248 known pixel labels with 728,700 positives. Training years: 2018–2019; validation: 2020, partitioned by event; held-out test: 2021. All model thresholds are the saved validation-selected thresholds, not retuned on test.

## Controlled validation studies

| Days at BCE | AP | F1 |
|---|---:|---:|
| 1 | 0.421311 | 0.474487 |
| 2 | 0.434340 | 0.483554 |
| 3 | 0.433016 | 0.483715 |
| 5 | 0.446720 | 0.486836 |

| Loss at five days | AP | F1 |
|---|---:|---:|
| bce | 0.446720 | 0.486836 |
| focal | 0.416859 | 0.472518 |
| dice | 0.226531 | 0.453164 |
| tversky | 0.002483 | 0.004953 |

Dice deteriorated after its early best checkpoint; Tversky stayed at prevalence-level AP. These are negative findings under the registered configuration, not universal claims about these losses. They must remain in the report; no test-driven hyperparameter retuning was performed.

## Calibration

The selected temporal model has raw test Brier 0.00192234 / ECE 0.00104863, and calibrated Brier 0.00191488 / ECE 0.00048969. Ranking AP is nearly unchanged. Raw F1 at threshold 0.5 and calibrated F1 at the validation-selected threshold differ in both calibration and decision threshold; their difference must not be attributed to calibration alone.

![Test comparison](../artifacts/wfts_final/test_comparison.png)

![Validation ablations](../artifacts/wfts_final/validation_ablations.png)

![Test reliability](../artifacts/wfts_final/test_reliability.png)

## Limits and remaining work

- Single fold and seed; no 12-fold replication or uncertainty estimate.
- Project architecture/preprocessing differ from the published paper.
- Scores describe satellite detection labels, not burned-perimeter or field accuracy.
- ECE is dominated by a rare-event background; inspect reliability support.
- Overall Role C acceptance and team delivery remain separate.

This closes the registered one-fold public benchmark, not all Role C work.
The current model card, bilingual final report and Role B review package are
now provided. The sampled final-model explanation/error study is now complete; see [its review](WFTS_EXPLANATIONS.md). Still required:
documented Tunisia satellite event study, M5 independent accuracy/uncertainty
evidence, and Role B agreement/integration. See [the delivery state](ROLE_C_DELIVERY_STATUS.md).

Evidence is preserved under artifacts/wfts_final, with archive provenance and checks in audit.json. The earlier Arabic/French teaching guide is dated November 11 and remains a historical snapshot.
