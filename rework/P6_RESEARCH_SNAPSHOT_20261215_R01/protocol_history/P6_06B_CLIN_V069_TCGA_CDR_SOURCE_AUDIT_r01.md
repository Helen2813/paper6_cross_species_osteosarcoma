# Paper 6 — V069 TCGA-CDR source audit r01

Status: PASS_SOURCE_SUBSET_INTEGRITY — HOLD_SAMPLE_CROSSWALK_AND_COHORT_ELIGIBILITY

## Input and provenance
- Input: P6_TCGA_CDR_PAAD_OV_EXTRACT_R01_review.zip
- Archive SHA256: d03be53aa81c1d1e4e095db4be3e7b2577010db314971d2f273450802ca1422d
- ZIP CRC and both internal SHA256 entries verified.
- CSV SHA256: b6cf389d5e6edca4a4899f24af5c2c5ccc1ce87e3696a96e930ab14f4bfdc214
- Source manifest reports original XLSX MD5 a4591b2dcee39591f59e5e25a6ce75fa and size 2945129 bytes. Both agree with the official NCI manifest. Original XLSX bytes were not available for independent verification.
- Official manifest: https://gdc.cancer.gov/system/files/public/file/PanCan-Clinical_Open_GDC-Manifest_1.txt
- Official data: https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81

## Recomputed counts (source table, not MetaGx intersection)

| Measure | PAAD | OV |
|---|---:|---:|
| Rows / unique patient IDs | 185 | 587 |
| OS=1 | 100 | 349 |
| OS=0 | 85 | 236 |
| OS unknown | 0 | 2 |
| Zero OS time | 1 | 0 |
| Missing OS time | 0 | 5 |
| Positive time and binary OS | 184 | 582 |
| Redaction flag | 0 | 45 |
| Positive time and binary OS, unredacted | 184 | 538 |
| Events in preceding subset | 100 | 322 |
| Censored in preceding subset | 84 | 216 |

There are 772 unique patient barcodes across the two projects. All 770 known OS flags agree with vital status. All 767 comparable OS times agree with death_days_to (event) or last_contact_days_to (censored); three records with known OS lack a usable time comparison. PAAD OS time ranges from 0 to 2741 days; OV nonmissing times range from 8 to 5481 days.

## Histology and stage diagnostics
- PAAD: 154 records labeled Pancreas-Adenocarcinoma Ductal Type, 153 with positive time and known OS (92 events, 61 censored). The label is not a substitute for the curated 150-PDAC expression specimen whitelist.
- OV: all 587 records labeled Serous Cystadenocarcinoma.
- OV unredacted, stage III–IV: 493 total, 491 positive-time binary OS (309 events, 182 censored).
- OV unredacted, stage III–IV, grade G2/G3: 473 total, 471 positive-time binary OS (297 events, 174 censored).
- OV unredacted, stage III–IV, grade G3 only: 419 total, 417 positive-time binary OS (258 events, 159 censored).
- These are diagnostic counts; they do not freeze a grade definition.

## Proposed eligibility rules pending author approval
1. Quarantine all cases flagged Redacted; do not count such cases toward eligible events or use them as sources. The original resource remains unchanged.
2. Prefer CDR OS and OS.time for TCGA after an exact barcode crosswalk. Record mismatches with MetaGx, rather than silently coalescing endpoints or choosing a favorable outcome.
3. Verify primary tumor biospecimen identity, the PAAD curated specimen list and the existing ovarian duplicate quarantine before approving samples.
4. Retain diagnosis-based time origin as a separate compatibility field; do not assume it equals surgery-based follow-up in other cohorts.
5. No scientific fits, outcome-based feature selection, or final inclusion decisions have been performed.

## Sources and next gate
- Liu et al., 2018: https://pmc.ncbi.nlm.nih.gov/articles/PMC6066282/
- NCI annotation categories and redactions: https://docs.gdc.cancer.gov/Encyclopedia/pages/Annotations_TCGA/
- TCGA PDAC 2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5964983/
- Independent pancreatic sample curation, 2019: https://pmc.ncbi.nlm.nih.gov/articles/PMC6357157/
- Supplement filename correction supported by correspondence: https://groups.google.com/g/cbioportal/c/5_oEV8M4UDg/m/xKU1JLabAgAJ
- Candidate PAAD table: https://pmc.ncbi.nlm.nih.gov/articles/instance/5964983/bin/NIHMS898701-supplement-2.xlsx — direct retrieval failed in this environment; actual workbook contents not yet verified.

Next gate: obtain and inspect the curated PAAD whitelist; perform patient- and specimen-level crosswalk to the original MetaGx snapshot in a trusted environment. The current report is aggregate-only and contains no individual patient rows.
