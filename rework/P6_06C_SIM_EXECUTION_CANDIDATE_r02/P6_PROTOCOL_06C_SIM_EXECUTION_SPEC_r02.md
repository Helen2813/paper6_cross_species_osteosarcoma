# Paper 6 — 06C-SIM execution specification r02

Status: FINAL EXECUTION CANDIDATE — HOLD until Mac production-path technical replay and explicit local freeze approval. This version supersedes the execution-only draft r01; the paired comparator design r02 and all previously locked 06B results remain unchanged. The user has chosen a full, careful comparison without a deadline.

## Design and scientific allocation (unchanged)

- 20 cells, 250 draws per cell, 5,000 datasets and 19 methods/policies; 95,000 planned method results. All available methods, including POTL, use the same 250 draws in every cell.
- Exactly 4,500 datasets reuse indices 0–249 from the 18 locked 06B cells. The other 500 are new R0/80 and R0/150 datasets. The 06B paired extension is result-informed, not an independent replication. No selective stopping based on the new performance results.
- Registry SHA256: `f5e356a9b0d739ef49253db3b69f170de7b64dddf262ca0b051f37f51c9232ee`. Bootstrap plan: 540 contrasts, fixed seeds, 5,000 resamples. The verified allocation and old metric archive are fixed before any 06C science.
- The primary comparison is M4_UTILITY_GATE minus M0_TUNED_RIDGE in SIM06_005 (R2/29); two-sided paired percentile bootstrap CI, at least 238/250 paired results. Below the completeness threshold, the primary conclusion is inconclusive. Intervals excluding zero are interpreted in their observed direction; intervals including zero are inconclusive, not equivalence. All other contrasts are descriptive.
- All model algorithms, hyperparameters, fold allocation, source-score standardization, M3 unpenalized coefficient and M4 validation threshold remain as in the verified joint prediction preflight. The primary reference uses the original ridge grid; expanded ridge is sensitivity. Reuse the original eight predictions on old roots without re-fitting or replacing them. Reconstruct the source network only for new models, checking the original state and score hashes. Train all eight old methods on the new R0 roots.
- CoxTL-naive and CoxTL-LGD are distinct methods. CoxRTL-Author and CoxRTL-Certified share the author Cox stages; the latter substitutes a certified solution to the same density optimization problem. Keep as-returned original-author predictions, including uncertified density, and report certified-only comparisons separately. Keep transductive access separate from inductive access. POTL retains the Cox specialization, complete 32-candidate tuning, fixed CV folds across candidates and explicit convergence criteria. TransSurv is unavailable and is not a losing comparator. Covariate-shift stress experiments are separate future protocols.

## Lineage and technical approval

The r01 Mac checkpoint report is fixed by SHA256 `c70bf2588aa972310b2b38963c6f9e314fb00252ceb121a23fa22126eeb8cd3e`. All model adapters must be byte-identical to its bundle. The r02 technical mode verifies the old 9,000 prediction receipts, the same registry and bootstrap plan, the existing 06B scientific archive, and the environment. It repeats reserved technical Python replays and exercises the actual scientific R-dispatcher on the already reserved R2/10 and R0/150 technical roots. The latter checks previously observed availability, failures and prediction equality within fixed numerical tolerances; no held-out metric is calculated. No 06C scientific root is instantiated by technical mode.

The 06B reference evaluation is `P6_06B_SIM_SCIENTIFIC_EVAL_RECOVERY_wcunl9nf_review.zip`, SHA256 `73a4e75f12e31bf60b285ce73db626a3267f47cd3bec1c59353de5e9ec6ac097`. The technical stage validates its identity and coverage; its metrics were already open in 06B. No new metric from 06C is used in model development or tuning.

Scientific modes are available only following a successful r02 Mac report, exact archive/hash and code checks, committed protected files in main, matching environment and explicit approval token. The local freeze is not an external preregistration. Preserve the historical tag and public code provenance; do not push vendor sources, licensed GMT, patient data, predictions or result ZIPs.

## Execution and interruption policy

Four independently committed groups per draw: Python (12), CoxRTL (5), CoxTL-LGD (1), POTL (1). The core phase processes the first three groups; the POTL phase processes the fourth. Both are serial and can be resumed using the same run directory. Record START and FINISH attempt markers, output hashes, status and diagnostic reports. Never replace a committed group. A registered algorithm failure remains in the planned denominator. Unexpected interface/infrastructure errors stop the invocation, retaining attempts; explicit resume may repeat only unfinished groups at the same seed. Timeouts are interruptions, not model failure. Preserve inherited historical error handling for the old methods on new roots.

Freeze binds the registry, bootstrap plan, code hashes, prior scientific prediction lock, author archive commits, environment and technical report. Require all four groups for all 5,000 roots with identical generated-data digest before producing the prediction lock. Evaluate only after verifying the complete lock. Row-level evaluation checkpoints may be resumed, requiring previously recorded rows to reproduce. Do not remove interruption markers or retry scientific model failures for better results.

## Evaluation and reporting

The official Uno C implementation is scikit-survival 0.23.1 with the previously verified independent arithmetic check, identical train-only q80 horizon, IPCW support and tied tolerance. No IBS or calibration claims from risk scores alone. For every reused row, compare support, horizon, censoring survival and all eight original C-index values, including missingness, against the exact 06B evaluation archive. The absolute C-index tolerance is 1e-12; the 4,500 rows × 8 values must all agree. Report a failure as HOLD, not by silently accepting a changed result.

- `CELLS.json`: marginal performance and availability for all 380 cell-method combinations.
- `CONTRASTS.json`: 540 paired contrasts, bootstrap intervals, planned-grid worst-case mean bounds and harm counts. Comparison on common available pairs does not establish that missing results are random. Failures are never scored as C=0.
- `METHOD_STATUS_SUMMARY.json`: planned, returned, numerically valid/certified, uncertified, unavailable and scored denominators and known failure reasons. A finite but uncertified original CoxRTL result is not a certified result.
- `GATE_MECHANISMS.json`: 80 cell-policy rows for the three direction-based policies and M4. Decision acceptance is distinct from successful prediction. Report paired harm conditional on acceptance and observed harmful acceptance per planned draw, with conservative bounds counting accepted-unscored and unknown-action draws. Also report full-policy harm including fallback, with missingness bounds. Thresholds remain ΔC ≤ -0.02 and ΔC ≤ -0.05. Preserve mean sign regret and best-oriented utility. The ±M1 oracle diagnostic is not an oracle for M3/M4.
- `OLD_METRIC_REPLAY.json`: historical metric identity check.
- `REPLICATE_METRICS.jsonl`: individual simulated metrics, decisions, reasons and provenance; no prediction arrays exported.

Primary and descriptive reporting are fixed before new metric access. A positive result for M4 requires actual comparative predictive performance; technical availability alone is not superiority. R and C++ production-path replay and official metric fixtures must pass on Mac. The local Linux test report does not substitute for that validation.
