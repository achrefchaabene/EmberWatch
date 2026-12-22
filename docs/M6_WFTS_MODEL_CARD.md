# M6 model card for the completed WildfireSpreadTS benchmark

## Model identity

`emberwatch_wfts_convlstm_5d_bce_fold0_seed42`: small spatial U-Net with ConvLSTM
at its bottleneck, width 16. Five observed daily inputs predict next-day
active-fire detection. This is a research benchmark model, not a field-validated
or live incident forecast. The distinct 20-feature TensorFlow Tunisia model
and its 0.25-degree grid remain in [TUNISIA_PROTOCOL_REPORT.md](TUNISIA_PROTOCOL_REPORT.md).
Do not exchange their weights or preprocessing.

## Evidence and selection

All ten validation experiments and four held-out test evaluations completed.
Evidence: `artifacts/wfts_final/fold_0/seed_42` and `audit.json`. The temporal
configuration was selected by validation AP among seven temporal experiments,
before test. The selected BCE checkpoint is epoch 15; training ended in epoch 20.

## Dataset and splits

WildfireSpreadTS, Gerard et al. (2023), Zenodo 8006177, CC-BY-4.0. The original
archive has 48,359,369,821 bytes and MD5 `dc1a04e63ccc70037b277d585b8fe761`.
Fold 0 uses 2018–2019 train, 2020 validation, 2021 test. Validation is divided
by stable event hash into calibration and selection subsets. Every model uses
the same targets eligible for five consecutive input days. Sample IDs and
training statistics are saved. There is one seed, 42; no 12-fold mean is claimed.

## Input and inference contract

- Raw shape: **5 × 23 × H × W**, oldest day first, original WFTS band order/units.
- The active-fire band contains HHMM; encoding floors HHMM/100 then adds a
  binary fire mask. Land cover becomes 17 one-hot bands; three angles use
  sine/cosine. The network therefore receives **43 encoded channels** per day.
- Published training-year means/stds are frozen. NaNs in the detection band
  mean no detection under the dataset convention; other missing inputs are
  imputed to zero after standardization. Do not pass normalized tensors or
  the Tunisia cube to the raw-input wrapper.
- Five ordered consecutive dates are required. The wrapper requires H/W ≥32
  and divisible by 32. Benchmark full scenes were center-cropped to multiples
  of 32, then tiled at 256 pixels with halo 64. Preserve crop offsets in any
  upstream affine transform.
- Output: calibrated probability and alert arrays. No GPS or CRS is invented;
  the NPZ wrapper needs an upstream scene CRS/transform before map placement.

## Training and calibration

Unweighted BCE, Adam 0.001, batch 4, uniform 128-pixel train crops, max 30 epochs,
patience 5 on selection AP, gradient norm clipped at 5. No directional flips.
Architecture, sin/cos encoding, crop/validation policy, sampled LR fit and tiling
differ from the paper: this is not exact numerical reproduction.

Platt coefficient **1.0943433751710896**, intercept **−0.022194969433637825**,
fitted on calibration events. Nonnegative slope preserves ranking. The saved
selection-F1 threshold on calibrated probability is **0.2569427490234375**.
The threshold was not tuned on test.

## Held-out test results

Common domain: **226,485,248 pixels and 728,700 positives**. Learned rows are
calibrated; persistence is unchanged. Metrics are pooled pixels, not event means.

| Model | AP quantized | F1 | Precision | Recall | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 0.287397 | 0.534697 | 0.534467 | 0.534927 | 0.002995 | 0.002988 |
| Pixel LR | 0.361290 | 0.536181 | 0.542108 | 0.530382 | 0.002311 | 0.000704 |
| U-Net last day | 0.574486 | 0.573840 | 0.520237 | 0.639757 | 0.001913 | 0.000594 |
| Selected ConvLSTM | **0.581827** | **0.578250** | 0.529902 | 0.636307 | 0.001915 | **0.000490** |

The selected temporal model exceeds persistence and LR in AP/F1 for this
configured test. Its gain over U-Net is small: about +0.00734 AP and +0.00441
F1, without an uncertainty/significance estimate. U-Net has marginally better
Brier and recall at its own threshold. No universal ranking is established.

AP/Brier/ECE use 65,536 probability bins for bounded memory; ECE uses 15 groups.
Rare negatives dominate counts; reliability and positive-support counts matter.
Selected-model raw Brier/ECE: 0.00192234/0.00104863; calibrated:
0.00191488/0.00048969. Comparing raw F1 at 0.5 with calibrated F1 at the selected
threshold changes calibration and threshold together, not calibration alone.

## Controlled validation findings

Days at BCE AP/F1: 1 → 0.421311/0.474487; 2 → 0.434340/0.483554;
3 → 0.433016/0.483715; 5 → 0.446720/0.486836.

Loss at five days AP/F1: BCE 0.446720/0.486836; focal 0.416859/0.472518;
Dice 0.226531/0.453164; Tversky 0.002483/0.004953. Dice deteriorated after
its early best checkpoint; Tversky stayed at prevalence-level AP. These negative
findings are retained under the registered configuration, without test-driven retuning.

## Delivery and limits

`python scripts/package_role_c_delivery.py` prepares a portable bundle.
Its manifest lists raw band order, preprocessing and file hashes. Use
`scripts/predict_wfts_bundle.py` on an NPZ containing `raw` and `dates`.
The included synthetic example verifies plumbing only; it is not a real forecast.

No field accuracy, burned-perimeter accuracy, causal explanation, operational
weather availability, multi-seed replication or direct Tunisia transfer is
established. The frozen validation explanation study has now completed on CPU:
24 uniformly selected scenes out of 1682 eligible 2020 selection scenes, with
three permutation repeats and three centre-crop gradient-times-input maps.
Checkpoint SHA-256 matches the selected weights. Sample AP/F1 are
0.552682/0.559815, not a replacement for held-out 2021 test scores.
Mean AP drops: active fire 0.369286, vegetation/land cover 0.019202,
spectral 0.013088, terrain -0.008812, weather/drought -0.007815.
Negative drops do not establish useless variables. This is descriptive model
dependence, without causal attribution or confidence intervals. Wind and
positive-pixel activity strata and event/scene errors are preserved in the
received analysis JSON. The activity proxy is not independent burned area.
See [the explanation review](WFTS_EXPLANATIONS.md). Human review is required
before operational use.

Provenance: [authors](https://github.com/SebastianGer/WildfireSpreadTS),
[dataset](https://zenodo.org/records/8006177), reviewed commit
`f62dc49f2c2a6d249c071533ae5340c0d01bfb95`. Code hashes and archive SHA256
are saved with the results. See [the full analysis](WFTS_FINAL_RESULTS.md).
