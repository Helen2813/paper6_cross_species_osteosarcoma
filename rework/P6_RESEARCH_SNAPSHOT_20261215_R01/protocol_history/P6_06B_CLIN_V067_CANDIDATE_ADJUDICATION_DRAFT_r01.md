# Paper 6 — v067 candidate adjudication ledger

Draft r01 | 2026-12-10 | HOLD_CLINICAL_FITS

This is a bounded closeout of broad metadata intake, not a frozen eligibility list. The clinical directional predictions draft r01 and historical simulation records are unchanged. All ten candidates remain HOLD; no patient-level evidence is exported and no expression or predictive performance has been inspected for this decision. The hypothetical quarantine counts do not establish eligibility.

## Provenance

- v067 review archive SHA256: 2b0280c29f2b06b53716cce879dd3de74002fd11d2c19ad1db741378ed62f81a; 8/8 internal checksums verified.
- v066 review archive SHA256: f22f519ed4529ba15e9d13be1b5cfbca28ee61c952773bc3d9d54fa8015649de; all shared graph fields across 26 studies reproduced.
- External registry: https://raw.githubusercontent.com/waldronlab/curatedOvarianData/71f15acf8319263bb883c712ec600a70b1d09328/inst/extdata/patientselection.config ; reported SHA256 f07aa8cdd701ad6b8f42ef6dbbe4b91181a6b94e4933fba81f64c84d350ab267. Raw registry was not included in the review archive; its content hash is reported, not independently revalidated here.
- v067: 292 unique external entries, 86 alias-only matches, 206 unmatched, zero unique primary-column matches. 272 package removal tokens and 227 matched rows; 341 hypothetical union quarantine rows. The package and external registry rules are diagnostic, not approved exclusion lists. All 81 GSE32062 platform-scoped entries are unmatched. The current script collapses GPL scope for candidate mapping and must not be used as an authoritative platform-specific exclusion function.

## Fixed shortlist and remaining evidence

Pancreas counts are v064 positive-time/status, excluding ICGCSEQ at the cohort level. Ovarian counts are v067 serous-late tumor-label strata after the hypothetical conservative union. These are labels, not verified OS events or independent patients. No row selection using survival values is permitted.

| Disease | Candidate | Records | Deceased labels | Alive labels | Decision | Required evidence |
|---|---|---:|---:|---:|---|---|
| PANCREAS | ICGCMICRO_SumExp | 265 | 160 | 105 | HOLD | Verify ICGC project, primary PDAC case crosswalk, OS origin and relationship to PCSI. ICGCSEQ remains excluded. |
| PANCREAS | PCSI_SumExp | 130 | 93 | 37 | HOLD | Verify original PCSI donor/project identifiers and eligibility; zero exact overlap is not evidence of independence. |
| PANCREAS | TCGA_SumExp | 144 | 75 | 69 | HOLD | Crosswalk to TCGA pathologically curated PDAC cohort and one primary specimen per participant; establish OS origin. |
| PANCREAS | UNC_SumExp | 123 | 83 | 40 | HOLD | GSE71729 includes primary, metastatic and normal material; confirm exact primary PDAC subset and endpoint. |
| OVARIAN | E.MTAB.386 | 127 | 72 | 55 | HOLD | One alias-only external exclusion; confirm identity, primary HGSOC and OS origin. |
| OVARIAN | GSE13876 | 157 | 113 | 44 | HOLD | No union removals; establish one profile per patient despite original replicate assays and confirm HGSOC/OS mapping. |
| OVARIAN | GSE26712 | 185 | 129 | 56 | HOLD | Five sample flags/union rows in full study, none in current serous-late positive subset; confirm excluded normal samples, primary HGSOC, OS and independence. |
| OVARIAN | GSE32062 | 258 | 120 | 138 | HOLD | 81 platform-specific external records unmatched; 2 flagged profiles quarantined in scenario only. Resolve GPL6480/GPL570 and GSE17260/GSE32063 lineage; exclude unresolved lineage if necessary. |
| OVARIAN | GSE9891 | 221 | 109 | 112 | HOLD | Nine union rows in full study; verify remaining advanced HGSOC, primary site, unique patients and OS. |
| OVARIAN | TCGAOVARIAN | 438 | 244 | 194 | HOLD | 93 full-study union rows; 82 flags, 41 reciprocal pairs, conflicting clinical metadata. Verify platform-specific registry aliases and one correct primary profile per participant; reconcile against published duplicate adjudication. |

## Evidence already located (not complete patient-level reconciliation)

- Sandhu et al. PCOSP, PMID 31070984: https://pubmed.ncbi.nlm.nih.gov/31070984/ ; 89 PDAC dual-platform tumors and a postsurgical prognosis setting. This supports ICGCSEQ quarantine but does not prove PCSI independence or every current endpoint's time origin.
- TCGA PDAC, PMID 28810144: https://pmc.ncbi.nlm.nih.gov/articles/PMC5964983/ ; 150 curated PDAC specimens. Match exact MetaGx subset before clearance.
- UNC, GSE71729: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE71729 ; original series contains mixed specimen types including 145 primary and 61 metastatic PDAC tumors. Do not infer the type of the MetaGx subset from counts alone.
- GSE32062: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE32062 ; 260 advanced-stage HGSOC cases and ten cross-platform measurements. Platform-specific reconciliation is still required.
- GSE26712: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE26712 ; 185 primary ovarian tumors and ten normal epithelial samples. Exact patient and endpoint crosswalk remains necessary.
- Waldron et al., https://pmc.ncbi.nlm.nih.gov/articles/PMC4580554/ ; published duplicate adjudication, including 40 TCGA Affymetrix duplicate pairs with inconsistent clinical data, and study-specific filtering. The published GSE32062 analysis subset (91) is not automatically the eligibility target for our different study.
- curatedOvarianData documentation: https://waldronlab.io/curatedOvarianData/articles/curatedOvarianData.html ; external registry is an exclusion list, including QC outliers. It does not establish identity or independence in MetaGx without reconciliation.

## Closeout rule (proposed, not authorized to fit)

1. Stop expanding the cohort inventory. Review only the ten listed candidates and their linked lineages. Maintain the already excluded ICGCSEQ, PMID17290060, PMID19318476, GSE32063 and GSE30009 outside the primary benchmark. Do not use GSE17260 as an additional source while its overlap remains unresolved.
2. Clear each candidate only with documented primary tissue, disease-specific histology/stage, OS time origin/unit/event/censoring, one primary profile per patient, and between-cohort lineage review. Accept an externally documented exclusion or an outcome-independent conservative quarantine only after correct specimen/platform mapping. If unresolved overlap cannot be bounded, hold/exclude the affected lineage group, not an arbitrary single record. No outcome-dependent representative selection.
3. Preserve local patient-level crosswalks and hashes, export aggregate counts only. Require the same held-out patients and at least 50 verified test events and 10 censored observations. Candidate count thresholds alone do not prove split feasibility. With current labels, 10/20 training events are provisionally possible in 10 targets under serous-late and 8 under literal high-grade labels; 40 in 7/4, and 80 in 2/2. The strict primary histology remains advanced HGSOC, not all serous-late cases. Missing grade can only be resolved by appropriate independent source evidence.
4. Freeze final eligible/excluded/HOLD registry, exact gene maps, split identities and evaluation rules before clinical comparative fits. If fewer than eight independent lineages qualify, explicitly narrow the benchmark before performance rather than relaxing clinical criteria. Keep the requirement of at least two independent same-disease source cohorts per target.
5. Parallel work: complete S1/S2 without refitting; start 06C-SIM comparator feasibility and prespecified utility gate. Neither depends on further broad clinical metadata intake.

## Open decisions

No candidate is cleared yet. The original raw registry and installed datasets remain local; the review ZIP includes aggregates rather than patient-level crosswalks. The eight-target planning threshold may fail after adjudication. This file records decisions for review only and does not modify any frozen protocol or authorize model fitting.
