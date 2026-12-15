# Paper 6 — Clinical cohort closure and benchmark continuation

Version: r01 | Date: 2026-12-13 (Vancouver)  
Status: **PROPOSED_FOR_REVIEW_NOT_FROZEN**  
Execution: **HOLD_NEW_CLINICAL_SCIENTIFIC_FITS**; existing simulation locks remain unchanged.

## 1. Scope and governance

Preserve the full research programme. Prioritization is not cancellation. Publication-specific shortening, splitting or supplementary placement is a later manuscript decision, not a change to scientific work. The operator has explicitly approved this policy. Complete all scientifically justified studies subject to validity, feasibility, access and ethics gates. Record negative, inconclusive, HOLD and NOT_EVALUABLE outcomes. Do not tune eligibility or methods to improve comparative results. No new deadline is introduced.

This draft consolidates the existing 06A design and the ICGC evidence available for review. It does not supersede any frozen 06B/06C contract. The full MetaGx/TCGA/GEO screening roster and exact P1–P4 wording have not been recovered in this review; no final cohort count or scientific permission to fit is asserted.

## 2. Core questions and comparator policy

Retain the 06A questions: Q1 detectability of helpful versus harmful transfer; Q2 reliability of decisions under limited target events, source relevance, shift and mapping error; Q3 potential value of abstention. These Q1–Q3 labels must not be substituted for P1–P4, whose exact clinical definitions must be recovered from the latest design records.

Retain paired utility ΔC = Uno IPCW concordance(method) − Uno IPCW concordance(target-only), on identical evaluation units and a supported prespecified horizon. Keep the mandatory comparably tuned target-only baseline. Preserve sign, magnitude, harm frequency and mean max(0, −ΔC); secondary IBS/calibration where defined. Exact metric implementation, censoring reference, time horizons, event budgets, splits, tuning, method failures, uncertainty and multiplicity must follow the reviewed branch-specific contracts. Do not infer these from simulation results or substitute a new design.

Inductive evaluation remains primary: fitting, adaptation, feature selection and learned transformations use only permitted training data. Any transductive regime is explicitly separate. All representations of a patient/lineage must be grouped or quarantined; no leakage across source/target or training/evaluation sets. Do not count resamples or technical strata as independent cohorts.

## 3. Proposed clinical adjudication rules

These are proposed rules for review, not final authorizations. Apply without access to new comparative performance. Record source document, table/field, units, time origin, and decision for each cohort.

- Primary endpoint: all-cause overall survival (OS); a disease-specific survival (DSS) endpoint is not OS. TCGA: use the verified TCGA-CDR endpoint with a documented patient-level crosswalk. Other cohorts: verify primary-source endpoint definitions, event coding, censoring, time units and time origin. Require positive time and known event status for the strict candidate set; retain rejected/flagged rows in the local ledger. Do not automatically repair discrepancies, replace censoring values, or use competing deaths as OS censoring.
- Histology: primary pancreatic ductal adenocarcinoma (PDAC); ovarian serous carcinoma, with proposed late-stage and high-grade restriction where supported by the source. Exact stage/grade definitions, handling missing grade and compatibility of historical grading systems must be fixed before execution. Literal ICGC codes alone are not sufficient for a modern diagnosis.
- Material: primary pretreatment tumour; confirm material and collection timing relative to the intended prediction origin by individual data or original study design. Primary label alone does not establish pretreatment or baseline sampling. Retain ambiguity as HOLD. Different documented diagnosis/surgery origins may be reported and evaluated separately if the estimands are clinically defensible; they are not presumed identical. Within-cohort paired method contrasts do not guarantee elimination of time-origin bias.
- Time origin: do not infer exact collection date from enrollment age in years, `specimen_interval`, or therapy dates. The existing hypothetical landmark counts are feasibility evidence only; they neither establish acquisition dates nor authorize landmark modeling. A proper landmark or delayed-entry analysis requires suitable observed timing and a separate protocol.
- Independence: resolve cohort/study and patient/specimen lineage using literal ID matches, documentary crosswalks and group-level evidence. Choose one pre-specified representation per overlapping lineage for primary independent tasks; reserve matched versions for technical/sensitivity studies. Unmatched records from a known shared lineage are not presumed independent. Exclude unresolved duplicates from primary tasks under a documented symmetric rule, rather than selecting by outcome or performance.
- Selection: investigate outcome-related ascertainment (e.g., chemotherapy response enriched samples). If a selection process is confirmed and incompatible with the primary estimand, keep the cohort for separately labelled stress/selection analyses rather than representing it as an ordinary independent clinical target.
- Feasibility: aim for at least eight eligible distinct lineage-verified new targets, as proposed in 06A, not a formal power guarantee. Event, censoring, horizon support and training/evaluation requirements must be evaluated against the recovered P1–P4 budget and split contract. If fewer qualify, report the restricted scope before evaluating models; do not weaken criteria to reach eight.

## 4. Verified ICGC evidence and current candidate ledger

Counts below are unique-profile, clean-OS *candidates* from the submitted preparation reports, not final eligible patient counts. Individual source records and matrices remain on the operator's Mac; the review verifies archive integrity and aggregate evidence, not every underlying measurement. A dash means an exact count is not established here.

| Candidate / lineage | Candidate n | Events | Censored | Current primary decision and reason |
|---|---:|---:|---:|---|
| PACA-AU S003 PDAC primary solid / ICGCMICRO | 240 | 146 | 94 | HOLD: source version, pretreatment timing and final eligibility. 265/265 MetaGx ICGCMICRO records have a literal matching donor ID. |
| PACA-AU S005 PDAC primary solid / ICGCSEQ | 65 | 39 | 26 | QUARANTINE from independent tasks relative to ICGCMICRO; 69/95 literal matches, shared lineage. Preserve paired study. |
| PACA-CA S009 literal 8500/3 primary / PCSI | 105 | 85 | 20 | HOLD: histology/material, time origin, PCSI endpoint semantics, and choice of representation. 188/210 PCSI records have literal matches. |
| OV-AU S001 literal 8441/3 primary solid | 79 | 65 | 14 | HOLD: grade/stage, treatment-related sampling, source lineage, selection mechanism and time origin. |
| OV-AU S001 above with literal grade 3 | 64 | 53 | 11 | Nested subgroup, not another cohort. Grade 3 is not automatically modern HGSOC. |
| PAAD-US, OV-US | — | — | — | QUARANTINE as TCGA-related representations; do not count independently of TCGA. |
| PACA-CN, OV-CN | — | — | — | No expression files in recovered R28 inventory; NOT_EVALUABLE for this expression-based arm, not a deletion from the source inventory. |

The 71 confirmed PACA-AU primary sample/specimen pairs (70 clean endpoint pairs, including 58 PDAC pairs) are a technical/paired population, not independent target cohorts. ICGC Microarray and RNA-seq cannot be summed as independent patients.

Time-origin evidence: equal reported diagnosis/enrollment ages for all comparable records of the PACA-AU PDAC candidate groups (241 array, 64 RNA-seq); in the literal PACA-CA subgroup 14/108 have a higher enrollment age. Among 84 matched deceased PCSI records with clean ICGC endpoints, 52 MetaGx times are shorter by >1 day, 29 agree within 1 day and 3 are longer by >1 day (median signed difference −16 days). This supports investigating, but does not establish, a different time origin. PCSI censoring semantics are unresolved. The 191 additional therapy objects do not establish tumour acquisition dates. No automatic clinical unlock follows.

## 5. Other source issues to reconcile with the latest clinical records

The following were reported in the independent critique and earlier discussions. The corresponding primary-source files and full V064–V069 (and any successors) cohort ledger must be checked before finalizing decisions. They are not independently re-adjudicated by this draft.

| Item | Proposed treatment pending source/row-level confirmation |
|---|---|
| GSE13876 | If ovarian-cancer death is the event and other deaths are censored, EXCLUDE from primary all-cause OS; retain DSS sensitivity. |
| TCGA-PAAD | Verify curated specimen roster, histology and event reconciliation against TCGA-CDR; do not automatically retain historical cause-specific event coding. |
| TCGA-OV | Verify redacted records and duplicate adjudication; document exclusions and exact denominators. |
| GSE32062 | Resolve lineage/duplicates; HOLD if unresolved, not a presumed independent target. |
| Remaining MetaGxPancreas/MetaGxOvarian candidates | Recover complete screened roster, source evidence, overlap clusters, feature feasibility and post-filter counts. |
| OV-AU / Patch et al. 2015 | Confirm actual donor lineage and any response-related selection before a primary decision; preserve selected-population analysis if warranted. |

## 6. Required closure artifacts (before a clinical lock)

1. Complete cohort screening and lineage table, including every excluded or deferred candidate, source file receipts/hashes, original/publication evidence, eligibility reason, unique patient/event/censor counts, and unresolved dependencies.
2. Exact latest proposed P1–P4 wording and all contrasts, comparator/version/tuning contracts, feature representation, Hallmark-50 scoring/coverage contract, independent cohort definitions, event budgets, patient-grouped split registry, horizon/metric support, failure handling and statistical aggregation. Recover rather than invent missing historical specifications. Record explicitly which fields are new proposals.
3. Freeze the intended selection rules and patient/feature/split manifests with hashes before new comparative fits. Keep individual data local. Separate candidate clinical metadata already inspected from locked future model evaluations. Obtain operator approval of the reviewed contract. No clinical performance is authorized by this draft.

## 7. Parallel simulation continuation

Preserve 06B-SIM artifacts and the reported negative primary finding. Continue 06C only under its existing freeze and registered recovery policies. The latest critique reports 78% completion, 19,821 matching hashes, 1,078 Python repeats remaining, and POTL at zero; these numerical claims are not independently verified in the files available for this draft. Recover the newest 06C run receipt, progress/remaining registry, Python-only environment audit and continuation wrapper (plus any relevant recovery/amendment documentation). Do not run an older wrapper merely because its name is known. Before continuing, confirm separation from the blocked R adapter, exact task IDs, no overwrite, unchanged inputs/seeds/methods and applicable failure rules. Keep R/POTL execution on a separately verified environment if necessary. Cross-environment paired replay on prespecified shared tasks is a proposed equivalence check, with tolerances defined before comparison; not a claim that 30–50 tasks prove universal equivalence. Do not disable OS security or silently substitute an algorithm.

## 8. Preserved additional research register

| Direction | State |
|---|---|
| ICGC source acquisition, expression QC, gene/probe mapping, eight matrices and eleven candidate panels | Evidence completed; final analysis-specific locks pending |
| Paired platform agreement and held-out molecular reliability | Completed exploratory technical evidence; not survival validation |
| PCSI alternate endpoint sensitivity at fixed patients, features and splits | Pending endpoint adjudication |
| Reliability-guided selection and weighting, matched random and low-reliability controls | Proposed additional experiments; training-only selection, no survival-performance tuning |
| Paired cross-platform survival transfer | Pending endpoints, protocol and feasible patient-grouped budgets |
| Human cross-cohort and cross-cancer transfer | Pending eligible independent cohorts and protocol |
| Historical DOG² bridge and human panel reconciliation | HOLD original artifact not found on Mac; recover from Windows or reconstruct with new version if identity cannot be proven |
| Expanded cross-species transfer and simulation/empirical comparison | Pending appropriate feature and endpoint contracts |
| Historical and planned comparator, robustness, failure and sensitivity studies | Preserve; reconcile full existing registry; no silent cancellation |

The main clinical benchmark and 06C have priority. Additional directions do not block independent core tasks unless a scientific dependency requires them. No decision to abandon or split a publication is made here.

## 9. Reviewed evidence receipts

Design source: `P6_PROTOCOL_06A_SCIENTIFIC_DESIGN_DRAFT_r01.md` (2026-12-09), retrieved from the project history. This is itself labelled a proposed draft; later approved contracts take precedence. The following submitted ICGC review archives were available locally in this session. Hashes are calculated from the archive bytes; aggregate report contents are distinct from raw data verification.

- `P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP_20261213T231914Z_zwsgoh4m_review.zip` — SHA-256 `2cd7b90b2d1a4ab9bc8ecc1b5d361a7a68a9be72a8ac0151220f58576dad3cec`.
- `P6_ICGC_R28_CLINICAL_TIME_ORIGIN_AUDIT_20261214T001253Z_2yq5mhry_review.zip` — SHA-256 `89a43f9a0732b450c16c80cd7714b355cf950e8fd8a8c73b3c39a475f9e1823e`.
- `P6_ICGC_R28_LINEAGE_ANNOTATION_R02_REPAIR_20261213T164848Z_2_trglj2_review.zip` — SHA-256 `b7a90a6853356cf533807473ba48198fc67d044e1234cb71349658c282e31beb`.
- `P6_ICGC_R28_PAIRED_HELDOUT_VALIDATION_20261213T235434Z_iw_fzema_review.zip` — SHA-256 `a99de4ff831501a4b60a1dd2a7a8b970fdbddd687020b0eb99a59dd25bbf059b`.
- `P6_ICGC_R28_HISTORICAL_BRIDGE_RECOVERY_20261213T203825Z_orjs9sw2_review.zip` — SHA-256 `3e7c74b8ab478a47c18ea43be9c559cebf99f70d311af9b8933ccb8b38a009ee`.
- `P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_20261213T170319Z_5re7tzm8_review.zip` — SHA-256 `a57c1a2f3b5b161835767090c1425b9c2372cd949cd09140364e0f824cb30794`.
- `P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_20261213T202912Z_ycgcherk_review.zip` — SHA-256 `4ce19f97c2b266faacc9d425088dbbc3d6a4d3f8f784a06aef667058cb6a99f1`.

**Current disposition:** proposed closure framework only. Recover the latest clinical ledger and P1–P4 specification plus current 06C execution evidence, reconcile them with this draft, then prepare separate reviewed and hash-locked execution documents.
