# Paper 6 — Protocol 06A: scientific design

**Version:** draft r02 | **Date:** 2026-12-09 | **Status:** PROPOSED_FOR_REVIEW_NOT_FROZEN  
**Scope:** new simulation extension and new cross-cohort survival benchmark.  
**Execution status:** HOLD_NEW_SCIENTIFIC_FITS pending reviewed design and branch-specific 06B manifests.

## 1. Research objective and evidence history

Determine when transferring source information improves target survival prediction, how reliably a transfer decision can be made with limited target events, and whether an explicit option to abstain reduces harmful transfer. Source similarity is a candidate predictor of utility, not a guarantee of positive utility. This is a proposed research question, not a demonstrated result or a claim of priority over existing methods.

Preserve all historical Paper 6 results, contracts, seeds and implementation files without modification. The new 05e-related simulation extension is motivated by previously examined historical results; fresh seeds do not make the hypothesis independently confirmatory. The clinical benchmark is a new evaluation, with documented exploratory access to metadata and aggregate endpoints; it is not retrospectively outcome-blind. No new comparative model performance may be inspected before the corresponding execution manifest is locked.

## 2. Technical evidence available at design time

- Historical repository HEAD reported by the operator: `7622f715a9ec8e83961f1975ff6944e72d6eacb6`; working tree reported clean before the replay.
- Replay checker: `p6_05b_generator_replay_check.py`; SHA256 of the uploaded checker: `75e7043e49676f1c1c7b997cc501442393c0fb1bfaa82cc8248e11f9e95dc156`.
- Operator-reported Mac replay: generator SHA and scenario registry SHA matched; 180 scenarios reconstructed, 6 fixtures, 138/138 array hashes matched; all 138 arrays numeric and finite. Identity multiplication and an independent matrix multiplication reference check passed. `PASS_05B_GENERATOR_BIT_EXACT_REPLAY` and `PASS_05B_NUMERIC_FIXTURE_AUDIT`.
- Reported environment: macOS 26.6 arm64, Python 3.9.6, NumPy 2.0.2, pandas 2.3.3, SciPy 1.13.1; NumPy BLAS/LAPACK = Apple Accelerate. Runtime warnings for divide-by-zero, overflow and invalid matmul occurred in both successful controls (2 of each) and fixture generation (71 of each). Do not infer that every future computation is safe; retain warning logs and enforce numeric QC. No environment or generator update is required merely to remove these warnings.
- Pancreas v062 reviewed run: `P6_V062_PANCREAS_ENDPOINT_FEASIBILITY_20261209T195901Z_a4ae5115_review.zip`; uploaded archive SHA256: `ebbd8b3404994166a5583aca7921ce0f82b84d369f0952bdc6a510dee4e7b335`. Technical audit completed; clinical endpoint/lineage HOLD remains. Inventory: 21 studies, 1710 samples; 11 potential cohorts and 990 records with time and status after ICGCSEQ quarantine. These are not validated independent survival observations.

The local replay and environment results above are based on operator logs, not a rerun on the reviewer's machine. Bit-exact evidence is limited to the six frozen fixtures. Historical 05c/05d/05e model output reproduction remains separate.

- Source export `P6_06A_HISTORICAL_SOURCE_CONTRACT_REVIEW_20261209T203800Z_review.zip`, SHA256 `b5bc174fc4a0c58349d9e71b3dff6ec5d781cfcbab26cced0103b1575edadf0e`: 147/147 listed entries match the supplied manifest in SHA256 and length; no unlisted payloads, CRC errors or skipped files. Manifest reports the historical commit above and branch `ieee-rework`. This establishes internal integrity, not independent GitHub attestation. Generator script SHA matches its frozen contract verbatim. Fixture and recipe TSV digests match after reconstructing historical CRLF line endings; raw LF export hashes differ, as expected for this representation. The historical 05e0 contract output, 05e1_v3 manifest, 05c implementation output, GMT bytes and historical results are not supplied by this export.
- README identifies the historical study as cross-species osteosarcoma, with frozen `HOLD_NO_SAFE_SELECTABLE_ARCHITECTURE` and closed A6 branch. README reports `SIGN_INVERSION_EQUIVALENT` in R5 at 29 events; historical numeric paired outputs have not been independently replayed. Source confirms the fixed inversion comparison and its equivalence rule.

## 3. Questions and estimands

**Q1 — Detectability.** Does a training-accessible source similarity or transfer decision score distinguish beneficial from harmful transfer on untouched target evaluation data?

**Q2 — Decision reliability.** How do target event budget, source relevance, distribution shift and mapping errors affect the performance and correctness of transfer decisions?

**Q3 — Abstention.** Does a pre-specified uncertainty-aware rule reduce harmful transfer while preserving useful transfer relative to a forced transfer decision? Treat this as a proposed extension, not the historical method.

Primary predictive endpoint: Uno's IPCW concordance on an explicitly defined supported horizon. For every common evaluation unit, define utility `Delta_C = C_method - C_target_only`, evaluated on the same patients and split. Target-only is a mandatory comparator and must be tuned using the same permitted target-training data. A negative value is any deterioration; zero is a tie. Preserve the historical terminology: negative transfer `Delta_C <= -0.02`, catastrophic transfer `Delta_C <= -0.05`, with any deterioration `Delta_C < 0` separately reported. Report the paired distribution, mean/median, all three rates, and average loss `max(0, -Delta_C)` (not only losses among failures). Retaining historical thresholds is a proposed design decision for the new evaluation, not a new architecture-selection rule.

Additional endpoints: integrated Brier score (IBS; lower is better) and calibration at supported, pre-specified horizons. Define the censoring estimator, truncation, time grid, follow-up support, tie treatment and failure rules in 06B. Test outcomes are permitted for evaluation after predictions are locked, not for training, selection or recalibration. Risk-only methods are not automatically comparable on absolute survival metrics; require a documented training-only probability construction or mark the metric unavailable.

Decision-specific outcomes: direction-selection accuracy in simulations with an unambiguous pre-defined truth label; decision coverage/abstention rate; negative-transfer risk and magnitude; paired utility relative to a forced decision. Distinguish a known-truth sign oracle from a retrospective best-on-test strategy (optimistic diagnostic envelope, not a deployable method). Specify the precise historical oracle/sign meaning, candidate set, treatment of ties and oracle comparator in 06B. Do not equate coefficient-sign recovery with positive prediction utility. Only label a difference as nonnegative oracle regret when the defined oracle genuinely maximizes the same candidate-set utility.

## 4. Data access and comparator policy

Primary regime: **inductive**. Labeled source data and target-training X, observed time and event indicator may be used, with all hyperparameter selection restricted to permissible training partitions. Target-test X is unavailable for fitting, normalization, selection and adaptation; a locked predictor may consume it at inference. Target-test times/events are withheld until predictions and decisions are locked.

Secondary regime: **transductive**. Unlabeled target-test covariates may be available for explicitly pre-specified adaptation. Test outcomes remain inaccessible until evaluation. Report this regime separately; do not compare methods across access regimes as if information budgets were equal. Source/target overlap restrictions apply in both regimes.

Proposed comparator families (exact algorithm, implementation, license, commit and tuning contract to be verified in 06B):

- Target-only and historical Paper 6 strategies; faithfully distinguish the original method from extensions.
- Forced/always-transfer and source-similarity policies, with a training-selected sign and an uncertainty-aware abstention extension; specify which components are held constant in the sign comparison.
- CoxRTL, with training covariates as the target-distribution sample in the inductive regime and explicitly allowed deployment/test covariates in the transductive regime. Audit both against the author's algorithm and declare any necessary deviations.
- CoxTL (Lu, Gu and Duan; distinct from CoxRTL's CoxTL-naive baseline) and POTL (Gu, Zeng and Lin). Include faithful implementations where feasible. Verify access regime, convergence, preprocessing and available outputs. If an implementation is unavailable or incompatible, record the reason before opening comparative performance; do not silently substitute a different method.
- Oracle sign as a simulation-only diagnostic. No oracle or test-selected decision may be included as a practical competitor.

## 5. Branch A — simulation extension

Use the frozen 05b generator and the 12-cell design recovered from the historical 05e0 source. The intended new comparison is training-selected orientation of a fixed source score vs fixed orientations, target-only and historical head retargeting. 05e3b evaluated a fixed negative M1 prediction, not a learned sign; its sign-inversion-equivalence finding motivated this new extension. The historical M6 truth-mask oracle is not a sign oracle. Do not treat the previous A6 closure or architecture-selection HOLD as superseded. Do not silently substitute newly reconstructed scenario parameters for missing historical definitions. Historical outputs are not required for new paired comparisons if all compared methods, including target-only, are run on the same new datasets. Historical exact reproduction and paired comparisons against historical outputs remain on HOLD until the required artifacts are obtained.

Before running scientific fits, 06B-SIM must lock:

1. Exact scenario/cell IDs, parameter values, data-generating mechanism, known-truth sign label, source and target sizes, event-budget design and test size; distinguish planned event targets from realized event counts.
2. New root seed registry, checked for overlap with all historical root seeds/ranges and derived stream identifiers using the actual generator's seed derivation. Fresh seed numbers alone are insufficient. Use common random numbers across methods within each new replicate, with reproducible method-specific RNG streams. If full historical seed coverage cannot be established, document the limitation and do not claim verified disjointness.
3. Model definitions, tuning budgets, train-only sign selection, abstention rule/threshold, oracle definition, event-budget handling and failure policy.
4. Fixed replication counts and Monte Carlo precision rationale (or a pre-specified stopping rule based on precision, not favorable outcomes). Freeze before comparative fits. Treat scenarios and strata as planned contrasts, not independent discoveries by default.
5. Paired analysis and interval construction at the replicate level within cells; avoid treating multiple methods or evaluation observations within a replicate as independent replicates. Account for multiplicity of scenario contrasts and label exploratory analyses.
6. Numerical checks for every generated dataset and fit: finite arrays, valid time/status, dimensional consistency, generator/seed invariants, convergence and finite predictions/metrics where defined. Preserve warning and failure records; no silent dropping, suppression or replacement of failed runs. A synthetic technical smoke test may precede the execution lock but may not choose algorithms from scientific effects.

## 6. Branch B — new clinical benchmark

Historical canine–human osteosarcoma results (DOG2/GSE238110, GSE16091 premise, and descriptive TARGET-OS) remain separate. TCGA-BRCA/METABRIC is not the historical Paper 6 benchmark. Reserved GSE21257 and GSE39055 outcomes remain outside this new work unless explicitly authorized in a separate prospective protocol. Candidate data sources: MetaGxPancreas and MetaGxOvarian; curatedOvarianData may support provenance recovery or additional independently justified cohorts, not automatically a distinct set of patients. Quarantine ICGCSEQ from independent train/test evaluation. Resolve PCSI/ICGC lineage even where exact identifiers do not match. A matched-patient cross-platform analysis, if supported by verified individual and material crosswalks, is a separate technical study, not an independent validation task.

Planning gate: aim for at least eight distinct, lineage-verified eligible new target cohorts across the pancreatic and ovarian collections (not eight source-target combinations, folds or resamples). This is a proposed feasibility threshold, not a formal power calculation. If the threshold cannot be met under pre-specified criteria, document it and revise scope before any new comparative performance is opened; do not relax eligibility after observing results. No clinical benefit or independent replication is claimed from the intake totals.

Eligibility and representation must be locked in 06B-CLIN:

- Verify source study/accession, patient/specimen lineage, histology, primary/metastatic material, clinically comparable endpoint definitions, time origin, unit, censoring status, zero-time treatment, available follow-up, duplicates and independence. Specify eligibility and missing-data rules using source documentation and permissible metadata rather than comparative model performance.
- Use Hallmark-50 as the proposed feature representation, subject to recovering the exact historical 04c scoring contract. Recovered historical reference name: `h.all.v2026.1.Hs.symbols.gmt` (MSigDB 2026.1.Hs); exact bytes/digest not supplied. 04b and 04c v3 implement unique probe-to-symbol resolution, median probe collapse, training-fold gene z-scores (population SD, epsilon 1e-12), unweighted mean of available nonconstant genes (at least ten per module), followed by training-fold module z-scoring (constant modules use SD=1). Freeze actual GMT digest, sorted module order, human-human gene universe and platform mappings; no use of target-test statistics. The historical dog-human-GPL96 feature intersection is not automatically the correct human-human universe. Any prospective changes to mapping or coverage must be declared. Verify that inductive preprocessing is possible without estimating transforms from target-test covariates. If historical scoring cannot satisfy this, document a prospective amendment rather than claim exact equivalence.
- Define target training/evaluation splits and event budgets (including small-event feasibility), source eligibility and source choice, patient-level grouping, separate access regimes, tuning and model-failure policy. Fit all data-dependent transforms within the permitted training fold. Use the same splits across methods and prohibit target-test outcome access before predictions are fixed.
- Freeze horizons, IPCW reference/estimator, metric availability and follow-up criteria, per-cohort aggregation and uncertainty. The primary summary must not count correlated source-target tasks or repeated splits as independent cohorts; report each target separately and use a pre-specified cohort-level aggregation. Overlapping source pools and limited numbers of independent target lineages constrain inference. Avoid pseudoreplication and overconfident population-general claims.
- Report the full screening flow, eligible and excluded studies, missing/invalid outcome counts, lineage evidence, usable pathway coverage, failed fits and denominators for each metric. Preserve locked prediction and evaluation artifacts separately.

## 7. Governance, versioning and phase gates

Proposed workspace: `ieee-rework` branch of the existing local repository. Protect the historical branch and files. Store additive code, protocols and test contracts in git; run outputs in an excluded directory with manifest hashes and independent backups. Do not move or delete historical data; do not upload raw clinical data or patient IDs in review packages. Each new run should record immutable run ID, commit, input/protocol hashes, environment, seed registry, exact commands, warnings, failures, outputs and an export manifest. Use unique stage-specific prefixes and collision-safe paths. No blind `git add .` of clinical or run files.

Phase gates:

- 06A: review and approve this design. Save a separate immutable approved revision and digest; this draft is not approval.
- 06B-SIM: recover exact source contracts, implementation checks, numerical QC and seed disjointness; review and freeze the execution manifest before scientific fits.
- 06B-CLIN: endpoint and lineage verification, ovarian inventory, feature compatibility, comparator checks, cohort/split/metric specification; review and freeze the execution manifest before comparative fits.
- Each branch may proceed when its own execution gate is met; the clinical HOLD need not block a valid simulation extension. Changes after opening performance outputs are documented as amendments/exploratory analyses, not retroactive prespecification.
- Proposed scope reviews: 2026-12-10 (design/repository), 2026-12-14 (source and comparator feasibility), 2026-12-18 (benchmark breadth), 2026-12-22 (progress and scope). These are review dates, not promised completion or submission deadlines.

## 8. Open items requiring explicit decisions before execution

Recovered 05e source definitions; review the proposed new 06B-SIM sign/oracle definitions, candidate seed registry and implementation/stream audit; method implementation and hyperparameter contracts; abstention uncertainty rule and meaningful harm threshold; replicate/event budgets; historical 04c feature scoring and coverage; independently eligible target cohort list; clinical time origins and censoring definitions; metric horizons/IPCW and calibration construction; primary cohort aggregation and interval methods; run failure/missing metric handling; approval and immutable protocol receipts.

**Current state:** design candidate only. No authorization to fit scientific models, claim a complete clinical cohort, or alter historical results follows from this document.

## 9. Source-review receipt and approval boundaries (r02)

Parent draft SHA256: `5e6562467f030aafaaea770017a86d9cab40367b4af5239cc858135cad6127dd`.

The new draft corrects the disease-history error in r01, distinguishes fixed sign inversion from train-selected sign, preserves historical harm terminology, and records the actual Hallmark scoring rule. It does not alter historical files or retrospectively change their scientific status.

See `P6_PROTOCOL_06B_SIM_SIGN_DECISION_DRAFT_r01.md` for a bounded implementation proposal. Scientific design and execution manifests remain drafts until reviewed and separately approved. No fit or comparative new outcome was opened for this revision.
