# Paper 6 — Protocol 06B-SIM: sign-decision extension
Version: draft r01 | Date: 2026-12-09
Status: PROPOSED_FOR_REVIEW_NOT_FROZEN / HOLD_NEW_SCIENTIFIC_FITS

## 1. Rationale and evidence boundary
The historical 05e3b code compares M2 source-centered head retargeting against a fixed negative M1 score using held-out Uno C. Its README reports SIGN_INVERSION_EQUIVALENT at R5/29 events. It does not implement a target-training sign-selection method. This is a post-result motivated new simulation extension with fresh random draws, not independent confirmation, architecture rescue, or a reopening of historical A6. Historical results and HOLD decisions remain unchanged.

Source export SHA256: `b5bc174fc4a0c58349d9e71b3dff6ec5d781cfcbab26cced0103b1575edadf0e`.
Historical commit reported in manifest: `7622f715a9ec8e83961f1975ff6944e72d6eacb6`.
Authoritative generator: `scripts/05b_materialize_known_truth_simulation_recipes.py`, SHA256 `22e5695eb7774d1478e05a0d771ac269831d8921eb5c7e2bcd372eee7927b516`.
Source locations:
- 05e0 lines 87–122, 210–236, 263–320 (grid, seeds, interventions)
- 05e1 v3 lines 164–202 (parameter adapter)
- 05e2 lines 728–814 (M0, M1, M2 mechanics)
- 05e3b lines 695–833 (fixed minus sign and equivalence)
- 05b lines 244–321, 395–435, 497–599 (truth and RNG)
- 05c lines 137–169, 434–470, 655–722 (model constants and fitting)
- 05e3 lines 258–315 (historical evaluation horizon)
- 04b lines 1086–1093; 04c v3 lines 530–664 (clinical representation; not used as an expression transform in module-level simulations).

Historical output contracts required by 05e2 but absent from the export:
`controlled_mechanism_contract.json` expected SHA256 `05cd5bc9180909c4c76f4e9a086a6fa1a2c37faee2f2675008e6e1dd91c581fb`;
`controlled_recipe_manifest.tsv` expected SHA256 `8e2b4e5ade37d2cffdcc9450b21a60bba8598bd76f7eadb31c149ae1c6a3431e`.
Historical `model_implementation_contract.json` is also absent. Do not fabricate these outputs or bypass historical gates. Implement a distinct runner that imports hash-verified reusable source functions, records any necessary deviations, and writes new results only.

## 2. Recovered design, proposed unchanged for the extension
Source n=186, source events=124, p=50, 10 causal modules. Target test n=500, 300 observed events. Target train n=17,48,67 for 10,29,40 events respectively (exact event-count calibration, nominal censor fraction 0.40). Fixed covariance shift 0.00, mapping error 0.00, prior P0_CORRECT. The P0 prior is generated using truth; it is NOT available to ordinary sign policies. If a historical prior-using method is included, flag its privileged prior separately. Exact event-count calibration is a designed property, not a claim of natural independent censoring in clinical data.

| Regime | Transferable fraction | Effect retention parameter | Nontransferable causal sign flip fraction |
|---|---:|---:|---:|
| R0 | 1.0 | 0.90 | 0.00 |
| R2 | 0.5 | 0.50 | 0.10 |
| R4 | 0.0 | 0.00 | 0.50 |
| R5 | 0.0 | -0.50 | 1.00 |

Transportability masks are drawn over all 50 modules, not specifically the ten causal ones. For transferable causal modules, the retention parameter controls a positive jittered magnitude multiplier. Nontransferable causal modules are flipped with the frozen count and others set to zero. In R4, five of the ten causal coefficients reverse and five vanish; this is not an independent-source/null-target regime. In R5, all ten reverse with positive magnitude jitter; the -0.50 parameter is inactive because no modules are transportable. R5 is not exact `beta_target = -beta_source`. Do not generalize R4/R5 labels beyond this DGP.

## 3. Candidate seed registry and replication budget
Proposed 500 replicates per cell (6,000 total); no effect-based early stopping. For a binomial rate at 500 repeats the maximum Monte Carlo SE is about 0.0224 (normal 95% half-width about 0.044). Paired effect precision depends on replicate variance; report observed MC SE and intervals. This is a continuity-based budget, not a formal power claim.

Historical 05b seeds reconstructed from the 180-row recipe manifest and 05a/05b formulas:
21,600 distinct roots, 20,260,831–199,261,467 (non-contiguous).
Historical 05e0 6,000 roots reconstructed from its constants: 930,000,000–930,110,499 (non-contiguous).
Proposed new root `1_200_000_000 + cell_index*10_000 + replicate_index`, indices 0..11 and 0..499.
All 6,000 proposed roots are unique and disjoint from those reconstructed historical roots and the explicitly identified 05c derived root offsets +7,000,003, +8,000,003, +9,000,001. Generator child streams use SeedSequence(root).spawn(5), with child indices 1..4 for covariance, source, target train and target test; distinct root/child identities, not a proof of statistical independence or absence of all PRNG state collisions.
Historical 05c/05e2 use separate model seeds with base 20260901 and stride 100003; historical audit/bootstrap uses other bases. New model RNG and bootstrap namespace must be explicitly registered, not reuse historical model seeds. For example, distinct proposed positive integer bands starting at 1,300,000,000 (models) and 1,400,000,000 (analysis), checked against all known root/offset identifiers. Exact RNG mapping depends on implementation and must be locked before fit. Unavailable historical recipe arrays and unrelated untracked runs cannot be audited from this export; do not claim global verified disjointness.

| Cell | Events | Regime | Proposed seed start | End |
|---|---:|---|---:|---:|
| SIM06_000 | 10 | R0 | 1200000000 | 1200000499 |
| SIM06_001 | 10 | R2 | 1200010000 | 1200010499 |
| SIM06_002 | 10 | R4 | 1200020000 | 1200020499 |
| SIM06_003 | 10 | R5 | 1200030000 | 1200030499 |
| SIM06_004 | 29 | R0 | 1200040000 | 1200040499 |
| SIM06_005 | 29 | R2 | 1200050000 | 1200050499 |
| SIM06_006 | 29 | R4 | 1200060000 | 1200060499 |
| SIM06_007 | 29 | R5 | 1200070000 | 1200070499 |
| SIM06_008 | 40 | R0 | 1200080000 | 1200080499 |
| SIM06_009 | 40 | R2 | 1200090000 | 1200090499 |
| SIM06_010 | 40 | R4 | 1200100000 | 1200100499 |
| SIM06_011 | 40 | R5 | 1200110000 | 1200110499 |


## 4. Proposed primary orientation experiment
All methods within a replicate use exactly the same source data, target training and held-out target test. Train one source MLP and reuse that exact frozen network for all M1 orientations and M2. Source and target standardized independently using their training rows only (05c population-SD transform). No target-test covariates for fitting or orientation; test X is available only for inference. No test outcomes, latent event times, true coefficients, masks or truth-derived prior for deployable policies.

- `M0_HIST_B0`: historical target-only ridge Cox, alpha 2, 120 Adam epochs, lr .05, historical loss/penalty/clipping. Distinguish this fixed historical comparator from a separately specified tuned target-only baseline if included.
- `M1_POS`: historical frozen source MLP score. Hidden 32, latent 16, 120 epochs, lr .01, weight decay .0001, exact historical architecture/loss. Target train scaling and alignment as in 05e2.
- `M1_NEG`: exactly the negative of the same M1 score, no refit. This is a fixed comparator, not an oracle.
- `M1_TRAIN_SIGN`: let c_train be Harrell C of the positive M1 target-training risk vs observed target training times/events. Higher risk means earlier failure. Define comparable pairs by strictly earlier event and later observed time; assign half credit for score ties (freeze tolerance in implementation; proposed absolute 1e-8). Equal observed times are excluded under this proposed rule. Select positive if c_train >= .5 and negative otherwise. If no comparable pair, use positive and flag decision failure. This is a training statistic for choosing one bit, not an unbiased estimate of future prediction performance. No extra fitting and no target-test selection.
- `M1_TRAIN_SIGN_ABSTAIN`: same sign rule, transfer only if c_train is defined and abs(c_train-.5) >= .05; otherwise use M0. The .05 cutoff is a proposed fixed heuristic, not a calibrated confidence bound; do not tune it on opened benchmark outcomes. Abstention means choosing target-only, not dropping patients/replicates.
- `M2_HIST_A1`: exact historical source-centered target head retargeting (frozen shared source encoder; source head initialization; 80 epochs, lr .02, L2-to-source .01). Reuse source fit above. Evaluate against train-selected sign and fixed negative score.
- `ORACLE_PM_TEST`: max of the two held-out Uno C values for M1_POS and M1_NEG, computed only in evaluation. Retrospective optimistic envelope, not a method or an oracle of biological truth. Sign regret = envelope minus C of a policy restricted to these two signs. For abstention a different envelope that includes M0 is required and must be labeled separately.
- Coefficient-truth orientation (simulation-only): R0 and R5 provide clear aligned/reversed causal coefficient direction, respectively; R2/R4 have heterogeneous or attenuated effects. Report direction agreement only where a pre-defined coefficient-direction label is meaningful; do not equate it with best predictive sign of the learned M1 network. No truth-informed predictor enters the practical ranking.

This first contrast deliberately isolates orientation; it is not yet the comprehensive transfer benchmark. CoxTL, CoxRTL and POTL remain mandatory feasibility candidates for a separately locked full-comparator evaluation; verify their author code, environment, license, tuning/access contracts, and outputs before opening comparative results in that stage. Do not substitute simplified stand-ins. Include tuned target-only and simple classical sign baseline in the full benchmark under a common training-only tuning policy. No assertion that new abstention defeats historical A6 or passes historical architecture-selection criteria.

## 5. Proposed endpoints and analysis
Primary stratum R5, 29 target events (historical primary stratum, post hoc motivation). Main practical contrast is paired C(M2_HIST_A1) minus C(M1_TRAIN_SIGN); report signed mean and 95% paired replicate bootstrap interval. Secondary primary-question contrast C(M1_TRAIN_SIGN) minus C(M1_POS); report it as secondary rather than a second unadjusted primary claim. Report all twelve cells; do not silently select a favorable regime.

Use Uno IPCW C as primary. Historical 05e3 used the 0.80 quantile of training event times capped by both train and test maxima; new proposed rule sets the horizon from training only: min(q80 training event times, nextafter(max training time,-inf)), subject to pre-specified positive censoring KM and comparable-pair support. If support fails, mark the replicate metric unavailable with reason; no test-informed horizon reselection. Freeze exact IPCW implementation, support handling, tie convention and cross-check against a reference library before opening scientific fits. Test C, bootstrap and oracle only after predictions locked. Report number of failures and common paired denominator; no silent finite-only filtering.

For each deployable method report Delta_C vs M0, any deterioration (<0), historical negative transfer (<= -0.02), historical catastrophic transfer (<= -0.05), average loss max(0,-Delta_C), coverage, and within-cell paired comparisons. In the abstention analysis report the rate of fallback, utility vs forced sign, and negative/catastrophic rates vs M0; report all repeats, not selected transfers alone. For orientation accuracy use predeclared coefficient-direction label or held-out envelope choice explicitly distinguished. Use paired bootstrap within cells (candidate 5,000 resamples with locked analysis RNG); report uncertainty and denominators, multiplicity for additional formal claims, and descriptive sensitivity across events and regimes. No extrapolation from discrete R0/R2/R4/R5 to a continuous biological relationship.

IBS and calibration are secondary. Use target-training-only Breslow baseline for each fixed/selected risk score if defensible; abstaining uses M0 baseline. Specify common supported grid, IPCW, ties and probability construction before computing metrics, or mark unavailable by design. No calibration on held-out patients. Do not use the retrospective sign envelope for calibrated clinical prediction.

## 6. Implementation and execution gate
Before new scientific fits:
1. Review and approve 06A and this design; create immutable approved copies with digests. Changes after performance access are amendments.
2. Implement new runner without editing historical source or reconstructing historical outputs falsely. Fit/prediction/evaluation access separation, immutable per-run manifest, distinct output prefix, complete failure/warning logs.
3. Lock actual dependency versions, CPU/GPU execution and thread policy. Existing Mac replay passed 138/138 arrays, but model implementation has not yet been executed in this environment. Verify imports in temporary workspace and no historical output side effects.
4. Test sign selection, ties, fallback, permutation/invariance to test outcome or held-out covariate alteration during fitting, source-network sharing and score negation, generator invariants and metric reference agreement on synthetic technical fixtures. Do not use scientific benchmark seeds for iterative method development. Freeze separate technical seed namespace and output schema.
5. Verify 12-cell candidate registry against the source constants and generator API; run-time validation of dimensions, finite arrays, exact event counts, time positivity and binary event flags; log all warnings. Freeze exact model and analysis seeds and code hashes before scientific fits.
6. Freeze metric support, missingness/failure policy, probability construction, replication count and analysis before opening any comparative fit result. If infeasible, narrow scope prospectively or record an amendment.

Historical results remain separate. Clinical branch may proceed independently with its own endpoint/lineage and Hallmark gates. No clinical data accessed by this simulation proposal.
