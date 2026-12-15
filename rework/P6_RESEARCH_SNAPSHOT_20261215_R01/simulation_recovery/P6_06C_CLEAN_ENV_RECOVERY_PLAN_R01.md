# Paper 6 — 06C clean-environment recovery plan R01

**Status:** PROPOSED_FOR_REVIEW_NOT_EXECUTION_AUTHORIZATION  
**Date:** 2026-12-14  
**Purpose:** resolve the infrastructure/security interruption without changing the scientific design, replacing seeds, dropping planned analyses or overwriting historical artifacts. This document is not a security clearance or an assertion that XProtect was mistaken.

## 1. Evidence boundary

The operator-provided macOS log records a behavioral detection at 10:58:55 and explicit execution denial at 11:06:46 and 11:19:04 on 2026-12-12 (local clock). The latter two times align with interrupted RTL attempts. The actual object and rule are unidentified (`identifier=<private> path=(none)`). An earlier attempt at 10:06:05 is reported by the partial audit; it is not independently confirmed by the latest pasted log excerpt. Prior package RECORD and source hashes establish limited integrity, not authenticity or safety. The causal relationship between the earlier behavioral detection and later denials has not been established.

Read-only parent archives (SHA-256):

- `P6_06C_SIM_SECURITY_PARTIAL_AUDIT_R01_20261212T203125Z_f3mtjnc0_review(1).zip` — `e478a0072437a5ba2c6d796da85a20c0eeaf530681f33f78fcc9cb8d2dfd0d91`
- `P6_06C_SIM_PYTHON_ENV_READONLY_REVIEW_R01_20261213T003053Z_8f0al3ln_review(1).zip` — `38cca118314b43d42088ff7ddf0de124caf30108877c369636dcefbc27e584e6`
- `P6_CORE_PYTHON_CONTINUATION_SOURCE_20261213_165001_27612_review.zip` — `bbe0d3e9805914c34080670910ab7ba18b5f12e6cfcebe195aaaf472dd0da51a`

The original freeze is `7724e82bc78ac872309db425bbdd2fbbd7d27b681c2fdc9f5373c760de9f66d9`. The seed registry is `f5e356a9b0d739ef49253db3b69f170de7b64dddf262ca0b051f37f51c9232ee`. The primary contrast remains M4_UTILITY_GATE minus M0_TUNED_RIDGE in SIM06_005 (R2/29), minimum paired completeness 238/250. No new held-out metrics were calculated for this plan.

| Group | Recorded | Planned | Remaining |
|---|---:|---:|---:|
| python | 3922 | 5000 | 1078 |
| rtl | 3921 | 5000 | 1079 |
| lgd | 3921 | 5000 | 1079 |
| potl | 0 | 5000 | 5000 |

Recorded groups include failures and uncertified predictions. The 11764 stored checkpoint manifest entries are not 11764 independent replicates.

## 2. Security gate — required before execution

- Preserve evidence and consult Apple Support, and university cybersecurity/IT if the device accesses institutional systems or data. Follow the incident team's containment and remediation instructions. Use a known-trusted device for reporting and credentials. Do not dismiss detections as false positives. Do not disable, bypass, or change XProtect, Gatekeeper or quarantine protections. Do not re-run the blocked executable/script on this or another device to test whether detection is avoidable.
- Do not copy or reuse suspect interpreters, installed virtual environments, R libraries, binaries, vendor executable components, startup hooks or executable caches. Any transferred data/checkpoint artifacts must first be approved for transfer and inspected on a trusted system. Treat serialized data as potentially unsafe until vetted; do not load untrusted pickles or R objects.
- Obtain independent security approval for the proposed compute path and its dependencies before any technical fits. Record scope, date, responsible reviewer, remediations and unresolved items. A clean installation alone is not clearance. If a new warning appears, stop and preserve logs.

## 3. Reconstruct the frozen environment inventory

Original simulation interpreter: Python 3.9.6 (from the read-only inventory). Python 3.9 reached end of life on 2025-10-31; do not deploy it as a new general-purpose environment. The required scientific versions in the source code are numpy 2.0.2, pandas 2.3.3, scipy 1.13.1 and torch 2.8.0. The evaluator additionally requires scikit-survival 0.23.1, scikit-learn 1.5.2 and ecos 2.0.14. The old continuation compares the entire `record_env()` object, including Python build, platform and all installed distributions, to the freeze. A new OS, interpreter, package build, or dependency set therefore requires an additive migration amendment, not an edit to the original freeze or removal of the guard.

Historical simulation package inventory (observed locally, not a recommended install list and not independent proof of publisher authenticity):

| Distribution | Reported version |
|---|---|
| filelock | 3.19.1 |
| fsspec | 2025.10.0 |
| Jinja2 | 3.1.6 |
| MarkupSafe | 3.0.4 |
| mpmath | 1.3.0 |
| networkx | 3.2.1 |
| numpy | 2.0.2 |
| pandas | 2.3.3 |
| pip | 21.2.4 |
| python-dateutil | 3.0.0 |
| pytz | 2026.6 |
| scipy | 1.13.1 |
| setuptools | 58.0.4 |
| six | 1.17.0 |
| sympy | 1.14.0 |
| torch | 2.8.0 |
| typing_extensions | 4.16.0 |
| tzdata | 2026.6 |

Recover the original `FREEZE.json` from `~/P6_NEW_BENCHMARK_RUNS/P6_06C_SIM_SCIENTIFIC_20261211T163803Z__3rr2qjq/` with its expected digest. It records the full simulation, evaluator and R environments plus vendor/source fingerprints. The full R and evaluator fingerprints were not present in the read-only inventory used here; do not guess their versions. Inventory only; no outcome or prediction arrays required.

## 4. Candidate replacement environment (after security approval)

Use a separately vetted machine or a remediated Mac. Prefer a supported Python version (3.12 is a candidate, subject to wheel compatibility and numerical tests); recover packages from independently verified official sources and record hashes of the actual distribution artifacts, interpreter, OS/architecture, BLAS and relevant build flags. Do not copy the old environment. The exact versions above are scientific compatibility targets, not a guarantee that they are currently secure or compatible. Review security updates and vulnerabilities with the responsible IT reviewer; any necessary upgrade is a documented migration rather than a silent substitution. Pin the approved environment independently. Preserve the original scientific code, inputs, seeds, access rules and hashes. Resolve R and POTL separately with their author versions, source provenance and vetted runtime. Do not use a new environment as a means of bypassing a block.

## 5. Technical bridge — predetermined completion-based replay roster

From the archived checkpoint manifest, intersect recorded `python`, `rtl` and `lgd` row IDs per cell. In each of the 16 represented cells select the first, middle (zero-based floor(n/2)) and last lexicographically sorted common row ID. This yields 48 unique IDs, selected without reading any prediction arrays or performance metrics. The four entirely unexecuted cells are not included in this historical replay roster; include separate synthetic non-scientific smoke tests covering new/null cells and failure cases. The roster does not imply every fit succeeded, and it must not be filtered after seeing replay results. POTL has no historical scientific predictions for an equivalence comparison, so it requires separate preregistered technical/author-reference checks before its planned draws.

| Cell | Regime | Events | Common recorded groups | Replay ID |
|---|---|---:|---:|---|
| SIM06_000 | R0 | 10 | 250 | SIM06_000_000 |
| SIM06_000 | R0 | 10 | 250 | SIM06_000_125 |
| SIM06_000 | R0 | 10 | 250 | SIM06_000_249 |
| SIM06_001 | R2 | 10 | 250 | SIM06_001_000 |
| SIM06_001 | R2 | 10 | 250 | SIM06_001_125 |
| SIM06_001 | R2 | 10 | 250 | SIM06_001_249 |
| SIM06_002 | R4 | 10 | 250 | SIM06_002_000 |
| SIM06_002 | R4 | 10 | 250 | SIM06_002_125 |
| SIM06_002 | R4 | 10 | 250 | SIM06_002_249 |
| SIM06_003 | R5 | 10 | 250 | SIM06_003_000 |
| SIM06_003 | R5 | 10 | 250 | SIM06_003_125 |
| SIM06_003 | R5 | 10 | 250 | SIM06_003_249 |
| SIM06_004 | R0 | 29 | 250 | SIM06_004_000 |
| SIM06_004 | R0 | 29 | 250 | SIM06_004_125 |
| SIM06_004 | R0 | 29 | 250 | SIM06_004_249 |
| SIM06_005 | R2 | 29 | 250 | SIM06_005_000 |
| SIM06_005 | R2 | 29 | 250 | SIM06_005_125 |
| SIM06_005 | R2 | 29 | 250 | SIM06_005_249 |
| SIM06_006 | R4 | 29 | 250 | SIM06_006_000 |
| SIM06_006 | R4 | 29 | 250 | SIM06_006_125 |
| SIM06_006 | R4 | 29 | 250 | SIM06_006_249 |
| SIM06_007 | R5 | 29 | 250 | SIM06_007_000 |
| SIM06_007 | R5 | 29 | 250 | SIM06_007_125 |
| SIM06_007 | R5 | 29 | 250 | SIM06_007_249 |
| SIM06_008 | R0 | 40 | 250 | SIM06_008_000 |
| SIM06_008 | R0 | 40 | 250 | SIM06_008_125 |
| SIM06_008 | R0 | 40 | 250 | SIM06_008_249 |
| SIM06_009 | R2 | 40 | 250 | SIM06_009_000 |
| SIM06_009 | R2 | 40 | 250 | SIM06_009_125 |
| SIM06_009 | R2 | 40 | 250 | SIM06_009_249 |
| SIM06_010 | R4 | 40 | 250 | SIM06_010_000 |
| SIM06_010 | R4 | 40 | 250 | SIM06_010_125 |
| SIM06_010 | R4 | 40 | 250 | SIM06_010_249 |
| SIM06_011 | R5 | 40 | 250 | SIM06_011_000 |
| SIM06_011 | R5 | 40 | 250 | SIM06_011_125 |
| SIM06_011 | R5 | 40 | 250 | SIM06_011_249 |
| SIM06_012 | R2 | 80 | 250 | SIM06_012_000 |
| SIM06_012 | R2 | 80 | 250 | SIM06_012_125 |
| SIM06_012 | R2 | 80 | 250 | SIM06_012_249 |
| SIM06_013 | R4 | 80 | 250 | SIM06_013_000 |
| SIM06_013 | R4 | 80 | 250 | SIM06_013_125 |
| SIM06_013 | R4 | 80 | 250 | SIM06_013_249 |
| SIM06_014 | R2 | 150 | 250 | SIM06_014_000 |
| SIM06_014 | R2 | 150 | 250 | SIM06_014_125 |
| SIM06_014 | R2 | 150 | 250 | SIM06_014_249 |
| SIM06_015 | R4 | 150 | 171 | SIM06_015_000 |
| SIM06_015 | R4 | 150 | 171 | SIM06_015_085 |
| SIM06_015 | R4 | 150 | 171 | SIM06_015_170 |

### Acceptance criteria (proposed before replay)

1. Preserve immutable originals. Run technical replay into a new directory with a new manifest; never overwrite original checkpoints, outcomes, locks or receipts. No held-out metric evaluation or use of test outcomes for fitting/selection.
2. Check exact registry and row/seed identities, generator array digests, training array digests, mappings, source network state digests, selected parameters and decisions, fit status classifications, and prediction identity where required by the original contracts. Compare array contents separately from ZIP/container serialization timestamps. Recheck train/test isolation with the existing mutation tests in the new environment. Preserve warnings and failed/uncertified cases. A changed failure status must be investigated, not silently accepted or counted as an improvement.
3. The existing Python continuation requires exact old source state and locked prediction replay. Do not weaken that check merely because another platform uses different floating-point arithmetic. For any mismatch, retain HOLD and document it. If approximate equivalence is later scientifically justified, specify an independently reviewed tolerance and decision-equivalence criteria prospectively on technical data; it does not satisfy the original bit-exact guard by itself.
4. Only after security and reproducibility approval, register an additive environment migration amendment describing the changed environment, evidence, and permitted execution path. Never rewrite `FREEZE.json`. If exact compatibility cannot be established, use a separately registered complete rerun with all necessary matched comparators and identical planned scenarios/seeds; keep historical runs separate. No pooling of incompatible results or substitution of an old comparator on differently generated data.
5. Complete all 5000 planned groups for each method family subject to safety and validity gates; retain every infrastructure interruption, failure and unavailable metric explicitly. No scientific comparison of unequal coverage as if complete. Keep held-out evaluation locked until appropriate manifests and analysis plan are ready.

## 6. Parallel clinical recovery

V072 lacks individual metadata exports for eight of ten candidates. The existing `LOCAL_EXPORT_METAGX.R` must not be executed in the affected runtime. Recover the exact ExperimentHub snapshot/resource IDs and package versions in a vetted R environment from approved official sources. Do not automatically trust old serialized caches or replace cohort versions without recording identity checks. Reconcile the new row counts and individual identifiers against the previous reports; send aggregates only. Continue clinical eligibility, Hallmark fold-specific coverage, nested CV, leakage and overfitting/generalization checks independently of the historical orthology HOLD when feasible. Keep the additional ICGC, endpoint sensitivity, reliability-guided and cross-species investigations in scope. Journal-specific manuscript shortening is distinct from scientific scope.

## 7. Current gate

`HOLD_SECURITY_CLEARANCE_AND_ENVIRONMENT_MIGRATION` — no installation, execution or clearance has been performed by this document. Exact R/environment details and actual trusted machine availability are outstanding. The 48-row roster is proposed and requires author review; it is not 48 completed technical replays.

Official reference links: https://support.apple.com/guide/security/protecting-against-malware-sec469d47bd8/web ; https://devguide.python.org/versions/ ; https://privacymatters.ubc.ca/report-incident .
