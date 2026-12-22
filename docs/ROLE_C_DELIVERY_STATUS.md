# Role C delivery state updated 15 December 2026

## Update 16 December 2026

Annotation receipt later on 16 December: two proposed 2026 pixels were received
from Mouhib with an explicitly AI-assisted corroboration method, not independent
human review. Originals remain pending; no reference is promoted. A real CLI
gate check rejected the unchanged CSV before scoring. See
`M5_ANNOTATION_RECEIPT_AR_FR.md`; C12/C14 remain unvalidated, including historical
2022 pose applicability. This receipt adds evidence, not acceptance.

Later receipt on the same date: Mouhib's real Fairview M2 example and branch
metrics were received and audited. The 80 supplied scores agree with the stated
2-of-3 rule; first alert +360 s, zero alerts in the 39 supplied pre-ignition
frames. Field pose applicability and ground contact are not established.
`M5_MOUHIB_FAIRVIEW_REVIEW_AR_FR.md` records the mapping and local API
bearing-only test; no ground point/polygon is produced. C16 has progressed
from missing real example to received/restricted transport test, not full
platform or terrain acceptance. The earlier 20261216 report/package predates
this receipt and remains a snapshot. M5 field references still remain zero.

Targeted literature review (10 primary references), explicit WFTS protocol
deviations, two Copernicus GLO-30 tiles plus a checked local crop, and a frozen
scene/event error review are now supplied. Copernicus acquisition closes the
data-acquisition gap only; it does not replace the production Skadi DEM or
establish field accuracy. Four new sampler tests and the full 75-test Python
suite passed. Selected WFTS checkpoint SHA-256 is unchanged.

Use `EmberWatch_Role_C_Final_20261216_AR_FR.docx` and the matching 24-criterion
register for the latest consolidated status. The 15 December deliveries remain
historical snapshots. C03 protocol acceptance, C07 independent physical fire
sizes, C12/C14 field references, C13/C15 pose/height/uncertainty, and final A/B
integration remain open. No approval or colleague feedback was fabricated.

## Established evidence

- All ten configured WFTS validation experiments and four test models completed
  on fold 0 / seed 42. Selected temporal model: five days BCE. Test AP 0.581827,
  F1 0.578250; exceeds persistence and LR under the recorded protocol.
- Calibration, input-day and loss studies measured. Dice instability and
  Tversky prevalence-level predictions remain documented negative findings.
- Current model card, final results/figures, portable inference bundle and
  a proposed Role B handoff are provided. No message or invitation was sent.
- Tunisia local pipeline/cube/calibration/historical replay and geographic
  COG/manifest exist; these are distinct from WFTS inference.
- M5 analytic simulation, HPWREN image/lens adapter, conditional DEM-ground
  intersections and height-sensitivity scenarios exist.
- A detection-to-M5 POST adapter and local sensitivity-polygon review page are
  implemented and exercised with a synthetic box and real local terrain. The
  camera viewer now displays the bearing before the slower DEM calculation.
- A 27 July 2023 Tunisia replay was generated separately and documented with an
  independent UNOSAT Sentinel-2 analysis. It is selection-period qualitative
  evidence, not a new blind test. Matched native Sentinel-2 COG windows from 12/27 July are now preserved with SCL review, radiometry and hashes; full SAFE products are not claimed.
- Frozen WFTS explanation analysis completed on CPU in the user-provided cloud run.
  Received outputs are preserved under `artifacts/wfts_explanations_final`:
  24 of 1682 eligible 2020 selection scenes, three permutation repeats,
  three saliency crops, wind strata and scene/event errors. Checkpoint SHA-256
  matches the selected local weights. See `WFTS_EXPLANATIONS.md` for findings.
- Verification on 14 December: all 57 discovered Python tests passed; all three
  map/simulation/camera JavaScript runtime checks passed. Actual HTTP checks passed
  for M5 POST output, unknown-camera rejection and preserving the main replay date.
- The analysis notebook now downloads the original ZIP directly on Kaggle when
  not already attached, with free-space checks, partial-file resumption, bounded
  retries and strict size/MD5 verification. The small inputs work either zipped
  or extracted by Kaggle. Download tests used fake tiny HTTP transfers only;
  the cloud analysis output has now been received and checked locally; no local raw-data rerun is claimed.

## Remaining work with concrete completion evidence

| Task | What remains | Evidence needed to close |
|---|---|---|
| Final WFTS channel/error explanations | Completed for the sampled validation analysis | Actual analysis.json, five group permutations, three crop maps and matched checkpoint; not an exhaustive or causal study |
| Tunisia historical case | UNOSAT replay and matched before/after COG windows documented; independent incident review and compatible quantitative comparison remain | Matched Sentinel-2 products, cloud review, event identity and discussion; retain selection-period limitation |
| M5 angular accuracy | Confirm independent landmarks and applicable calibration/pose | Held-out reference table with uncertainty and measured angular errors; <=2° criterion assessed explicitly |
| M5 ground accuracy | Known ground targets or independently positioned fire events | WGS84 truth and median/p90 error, height/lens/DEM assumptions, uncertainty geometry |
| M5 platform integration | Adapter and local view implemented; real Role A output and Role B integration still needed | Reviewed actual detection example, not the synthetic software fixture |
| Forecast contract | Agree national-grid extension, IDs and URLs | Role B reviewed/frozen schema and integration evidence |
| Team report and demo | Merge Role C chapters and current card with other roles | Whole-team D6 30–45 pages, bibliography, reproducibility, rehearsed demo |

These require more than a rerun or a documentation edit. In particular, no
independent M5 field references are present; the Sentinel-2 contextual pair is now available, while independent event validation remains open. UNOSAT evidence now supports the qualitative context. M5 field accuracy remains unvalidated. The sampled WFTS descriptive explanation study is complete; causal attribution and exhaustive validation are not established.
Mesogeos is Enhancement under the adapted three-role tracker, not a prerequisite
for claiming every forecasting training run has completed.

## Suggested integration review

1. Role B checks the package checksum inventory, loads the synthetic example
   and displays the supplied Tunisia COG with NoData masked.
2. Agree the forecast manifest scope/version and event-ID rules.
3. Confirm the source and target cases for M5 and Tunisia so independent
   references can be collected and scored without inventing ground truth.
4. Merge final scientific results into the team report, with one-fold limits
   and rare-event/calibration limitations visible.

Completion of the configured public benchmark is established. Formal overall
acceptance of Role C, operational readiness and field accuracy remain separate.

A current bilingual Word update and a concrete acceptance/demo plan were prepared on 15 December; see `EmberWatch_Role_C_Actualisation_20261215_AR_FR.docx` and `ROLE_C_ACCEPTANCE_DEMO.md`.

## M5 reference audit, 15 December

The preserved camera/photo metadata and three source snapshot hashes were checked;
nine HPWREN geometry/terrain tests passed. Both empty-reference CSV paths correctly
refused to produce an accuracy score. One San Jacinto candidate remains excluded:
no independently confirmed landmark/pixel or quantified coordinate uncertainty.
The ±20 px sampled candidate box changes predicted azimuth by roughly ±0.70°;
this is sensitivity, not field validation. Accepted angular and ground references
remain zero. See `M5_REFERENCE_AUDIT.md` and `artifacts/m5_reference_review/audit.json`.
An arbitrary D-Fire detection cannot reuse the HPWREN pose; real integration
requires camera-compatible capture, calibration, coordinates and timestamp.

## USGS candidate coordinates and image/map comparison

Official GNIS records were retrieved for Morgan Hill (1661061), Gordon Point
(271368) and San Jacinto Peak (248862), with raw NAD83 coordinates, source hashes
and two USGS Topo maps. The offline `artifacts/m5_usgs_review/comparison.html`
allows manual original-image annotation and draft CSV export without projected
landmark hints. No image correspondence is accepted yet; field accuracy remains
unvalidated. See `M5_USGS_REFERENCE_COMPARISON.md`. Browser checks passed for map
alignment, pixel annotation, draft metadata, clearing and desktop/mobile rendering.

## M5 reference scoring gate completed

The angular and ground evaluation scripts now require reviewed-independent,
held-out declarations, exact camera/capture, provenance, uncertainties and
calibration applicability. Draft annotations are rejected before any metric
file is written. Datum/contact/height checks apply to ground references.
Reports retain failed intersections and label metrics nominal-only, with
field_validated false and no automatic uncertainty certification. See
`M5_FINAL_REVIEW_STATE.md`. Candidate annotation and calibration are unchanged.

Verification after the M5 review gate update: all 71 discovered Python tests passed (zero failures/skips); map/annotation browser checks passed. This is software verification, not field accuracy.
