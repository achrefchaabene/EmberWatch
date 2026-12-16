# NDWS: measured public-data baseline reference

Local execution scanned **14,979 train / 1,877 eval / 1,689 test records**.
Train/eval/test are the published shard partitions. The report contains every
shard's size and SHA256. Logistic regression uses all training records that have
known targets, drawing at most 64 uniformly sampled valid pixels per record:
**955,402 fit pixels**, seed 42, balanced class weights, 500-iteration budget.
Inputs use the published train clipping/normalisation constants; unknown target
pixels are excluded. No NDWS patch ordering is treated as a temporal sequence.

| Model | Test AP (quantized) | Test F1 | Calibrated Brier | Calibrated ECE |
|---|---:|---:|---:|---:|
| Persistence | 0.10655 | 0.30933 | 0.015269 | 0.015261 |
| Pixel logistic regression | 0.14603 | 0.31248 | 0.011261 | 0.003761 |

Both are scored on the same **6,727,699 known test pixels**, including 84,331
positive pixels. Platt calibration for LR uses even-indexed eval records;
F1 threshold selection uses odd-indexed eval records. Persistence retains its
binary predictions. The eval subdivision cannot guarantee event independence,
because these exported TFRecords do not provide event IDs. Test data have
previously been inspected in the project; this is not a fresh blind test.

AP/Brier/ECE use 65,536 probability bins, not exact sorting of every floating
score. Reliability-bin arrays and raw/calibrated results are stored in
`artifacts/ndws_baselines/results.json`. The small F1 difference is descriptive;
no significance or uncertainty estimate is asserted.

The older U-Net experiment uses a smaller training/evaluation subset and different
preprocessing. Its score is **not a valid third row in this table**. The controlled
four-model temporal comparison will come from the prepared WildfireSpreadTS
Kaggle suite; until it runs, M6 public-benchmark acceptance remains open.

Reproduce: `python scripts/run_ndws_baselines.py` (dataset path can be supplied
with `--data-dir`). The defaults target the already-downloaded local NDWS folder.
