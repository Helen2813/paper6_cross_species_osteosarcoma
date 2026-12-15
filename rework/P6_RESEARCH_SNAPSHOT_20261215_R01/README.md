# Paper 6 research snapshot — 2026-12-15 R01

**Development snapshot, not scientific freeze, not security clearance.**
This additive directory preserves work available at packaging time. It is intended for the existing private Paper 6 repository and its established IEEE-rework branch, subject to operator review. Do not replace, move or edit any historical file, freeze, checkpoint or original run. Do not execute code in an environment under security HOLD.

- `clinical_engine_r05/`: complete unmodified 397-member R05 package, including R01–R04 source, tests and reports (R01 manifest was renamed in the original R02 package), synthetic screen and pilot predictions. Three official reference tests remain HOLD. Real clinical fits are not authorized. See `R05_IMPLEMENTATION_REPORT.md`.
- `icgc_scripts/`: 17 available ICGC R28 Python scripts, all retained versions including repairs. They use the original local input/cache layout; relocating their source copies does not relocate data or authorize reruns.
- `clinical_intake/`: V072 and V073. Individual eligibility still on HOLD. Preserve the original input archives on approved storage.
- `protocol_history/`: available draft protocols and source adjudication notes. Unified r06 and its P3/IBS candidate notes are also preserved in the R05 package. These are not a final approved protocol.
- `leakage_audits/`: three original technical audit bundles (code, synthetic tests, aggregate reports). Passing tests are scoped, not proof of no overfitting.
- `simulation_recovery/`: preserved continuation code and recovery reference, including immutable original 06C FREEZE (contains historical local paths; private repository only), not a new execution contract. 06C remains HOLD for security/host and unfinished methods. The continuation export does not contain LOCAL_TECHNICAL_TESTS.json; this reference is not a complete runnable recovery bundle.
- `ORIGINAL_ARCHIVE_INDEX.tsv`: exact SHA-256 of available original archives, for backup verification. Indexing a file is not backing it up. Archive copies are not uploaded by this package, except extracted curated source/report and synthetic files.
- `FILE_ORIGINS.tsv`, `SHA256SUMS.txt`: package provenance and integrity check.

Not included: raw clinical/expression data, per-patient clinical records, real predictions/checkpoints, caches, virtual environments, security logs, historical third-party vendor sources (verify licenses before redistribution), original large or sensitive review archives. Some source scripts and historical manifests refer to public accessions or local paths. Review repository visibility and data-use terms before upload. This is not a comprehensive scan for secrets and not proof all required historical material is in the repository. The actual Git remote and branch status have not been checked. Preserve original research runs and archive files in authorized separate storage; a git source snapshot alone cannot restore missing historical artifacts.

Still required: verify existing 06B/06C code and original freezes are in Git and remotely backed up; recover DOG2 bridge and 03a/03b artifacts from old computer; complete clinical source metadata/eligibility, IBS and runner, all simulation comparators, overfitting/generalization and all ICGC/mechanistic experiments. Do not change scientific scope or claim that development is complete.
