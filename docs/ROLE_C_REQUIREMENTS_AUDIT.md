# Role C review against the supplied project requirements

## Consolidation du 16 décembre 2026 — precedence over older gap descriptions

The original task review below is retained as a historical audit. Current evidence:
T09 now has a targeted, cited Role C literature chapter (`ROLE_C_ETAT_ART_AR_FR.md`);
T11 now has two acquired Copernicus GLO-30 tiles and a checked camera-area crop
(`ROLE_C_DEM_DECISION_AR_FR.md`). T55/T63 have a matched Sentinel-2 pair and UNOSAT
context. Final-model explanations are complete on 24 selection scenes. The
frozen error review covers 21 sampled event IDs; true independent fire-size
strata remain unmeasured. See `WFTS_ERROR_REVIEW_AR_FR.md`.

Protocol deviations are now itemized with a pending supervisor decision in
`WFTS_PROTOCOL_DEVIATIONS_AR_FR.md`; documentation does not make the protocol an
exact paper reproduction. M5 production terrain remains Skadi/EGM96; Copernicus
EGM2008 is a separate review product, not an automatic datum-compatible swap.
All 75 Python tests passed on 16 December. Formal M5 references and real A/B
integration remain open. Use the dated 20261216 acceptance register for status.

Reviewed sources: Cahier des Charges v1.0 October 2026, the named 3-member Team Roles PDF, and Sprint Tracker. This is an evidence-based review, not an update of workbook Status cells or a change in agreed scope. All supplied tracker statuses remain To do and therefore do not establish actual completion. No overall completion percentage is assigned.

## Corrections to the prior progress explanation

- A deployed camera network and hardware installation are explicitly out of scope (§3.3). Public camera imagery and metadata are appropriate; physical ownership of a camera is not a requirement.
- M5 validation explicitly includes synthetic known-point tests and comparison to documented ignition locations when available (§7 M5). The <=2 degree criterion applies to calibrated test cases; a provisional unreviewed peak match does not establish it. Location error must be reported for events with known positions as median and 90th percentile.
- M6 has no numeric F1 floor of 0.80. That target belongs to M3, owned by Role A. M6 must report AP/F1 and beat persistence and logistic regression on the specified benchmark protocol, with calibration reported (§7 M6, §11).
- The current Tunisia ConvLSTM beats the two local baselines, but this custom coarse-grid experiment does not substitute for the NDWS/WildfireSpreadTS benchmark comparison. A CNN is not the specified 2D U-Net baseline, and cross-dataset numbers must not be mixed into one comparison.
- The Tunisia case study is explicitly qualitative. Training a full Tunisia forecasting system and collecting a local consented camera dataset are not MVP prerequisites. The latter is future work (§18).
- The 3-member tracker prioritises edge + Tunisian case study for the two Stage 2 features (Tasks T13 and Milestones & Metrics C5). Mesogeos danger is Enhancement T56; triangulation is an advanced feature, not a listed Core Role C task. T13 is the meeting task for confirming that adaptation; the workbook alone is not evidence that the meeting happened.
- The short Arabic Word report explains progress. It is not the complete D6 technical report (30–45 pages for the whole team). Role C contributes its forecasting, case-study and domain-gap chapters.

## Task traceability

Status terminology below describes observed implementation, not formal acceptance or the workbook dropdown.

| Tracker task | Requirement | Evidence and remaining work |
|---|---|---|
| T09 Core | Literature review of spread, danger and datacubes | Some technical documentation exists; a structured cited state-of-the-art review is not established. |
| T10 Core | Download NDWS and WildfireSpreadTS | NDWS inventoried; original WFTS ZIP verified and used for ten validation experiments plus held-out test. Final outputs and selected bundle preserved. |
| T11 Core | Copernicus DEM for camera areas | Local Skadi blended terrain acquired. Copernicus-specific deliverable is not established; document source substitution explicitly. |
| T12 Enhancement | Check Mesogeos Tunisia coverage | Not established; keep optional under the 3-member prioritisation. |
| T18 Core | Datacube loader T×C×H×W and normalisation | Tunisia cube, train-only scaling and sequence construction exist; current TensorFlow arrays are channels-last. Document/implement the agreed interface and benchmark loaders. |
| T19 Core | Persistence and logistic baselines | Tunisia/NDWS measured. WFTS persistence/LR/U-Net/selected ConvLSTM compared on matched targets. Selected model exceeds test AP/F1 of persistence and LR on fold 0, seed 42. |
| T25 Core | Last-day 2D U-Net | WFTS last-day U-Net measured on the common protocol: test AP 0.574486, F1 0.573840. Older NDWS subset remains separate. |
| T26 Enhancement | Missing values and categorical layers | Implemented in public preprocessing and Tunisia fractional land cover, with finite-value checks. |
| T32 Core | ConvLSTM or UTAE on multiple days | WFTS 1/2/3/5-day ConvLSTM measured. Selected five-day BCE test AP 0.581827/F1 0.578250. One fold/seed; no UTAE or multi-fold claim. |
| T33 Core | Pixel-to-bearing and synthetic tests | Implemented; native HPWREN fisheye adapter added. Package a calibrated-test report with the <=2 degree criterion, rather than infer it from test pass count. |
| T38 Core | Focal/Dice/Tversky loss study | All four five-day losses measured. BCE wins; Dice deteriorates and Tversky stays at prevalence AP. Negative findings retained without test-driven retuning. |
| T39 Core | Reliability diagram and ECE | Final WFTS reliability figure and raw/calibrated Brier/ECE measured. Quantization, low-support bins and rare-background dominance remain explicit limits. |
| T44 Core | DEM ray intersection and uncertainty | Ray intersection and assumed-height sensitivity implemented. Sensitivity scenarios are not a calibrated angular/location uncertainty area. |
| T45 Core | Location and uncertainty on map | Conditional terrain coordinates appear in the camera viewer; uncertainty-area geometry and final platform map integration remain. |
| T50 Core | Spread raster layer in dashboard | Masked COG, CRS/affine, checksums and proposed schema/HTTP delivery implemented and tested. Contract agreement and final Role B dashboard layer remain. |
| T51 Enhancement | Channel ablation/permutation | Implemented for public U-Net and grouped Tunisia CNN. This does not replace input-day and loss-function studies. |
| T55 Core | Tunisia FIRMS + Sentinel-2 case data | FIRMS prepared; Sentinel-2 burned-area evidence not identified. |
| T56 Enhancement | Mesogeos model and danger layer | Not implemented; not a Core task in the adapted tracker. |
| T63 Core | Historical Tunisia events and qualitative discussion | Dated replay exists. Select one or two documented events and add satellite evidence and explicit domain-gap discussion. |
| T64 Core | Errors by wind and fire size | Wind and daily fire-cell activity segments exist. Activity count is not individual-event fire size; complete event-based analysis or label the proxy explicitly. |
| T67 Core | Spread model card and case/domain-gap chapter | Current WFTS model card/final result report and bilingual supplement prepared. Still complete independent Tunisia incident evidence and merge the team D6. |

## Additional module and contract gaps

Cahier §11.1 requires spread ablations on input-day count, channel groups and losses. Controlled WFTS days/losses are now measured. Grouped permutation exists for older public U-Net/Tunisia CNN, not for the selected WFTS model. Final-model saliency/channel/error analysis remains open; changing CNN to ConvLSTM alone does not isolate input length.

The §8 forecast contract calls for versioned records with forecast_id, fire_event_id, issued_for, input_days, raster reference, CRS/geotransform and model identification. The example's numeric resolution_m=375 and input_days=5 are example values, not universal hard limits. A proposed schema and COG manifest now supply these fields with an explicit country_grid/null-event extension and true 0.25° resolution; Role B agreement remains necessary. See `docs/contracts/ROLE_B_FORECAST_HANDOFF.md`.

M5 outputs must include WGS84 location with uncertainty and approximate-location labelling. The current assumed-height variants should not be described as a probability confidence region. Connect a smoke-box/base input from Role A to the location output and final Role B map; a manually clicked landscape sample alone is not the required alert-to-location integration.

§10 and D1/D4 include versioned configs/splits, tests, reproducibility and CI. Team platform/CI/Docker ownership is mainly Role B; Role C supplies reproducible geospatial/forecast code, test evidence, model artifacts and contracts. Avoid treating every platform task as Role C ownership.

## Priority order

1. Restore the scientific benchmark track: documented NDWS/WildfireSpreadTS splits and loaders; persistence, LR, last-day U-Net and a multi-day temporal model under a comparable protocol.
2. Add controlled loss and input-day ablations, final calibration and explainability/error figures.
3. Finish the forecast raster and geolocation uncertainty contracts; integrate with Roles A/B, while documenting source/height/lens assumptions.
4. Complete the qualitative Tunisian event study with FIRMS and Sentinel-2, then the final model card and own D6 chapters.
5. Deliver reviewed source/artifacts, end-to-end demo contribution and defence preparation. Git publishing supports integration but does not by itself close the scientific acceptance gaps.
