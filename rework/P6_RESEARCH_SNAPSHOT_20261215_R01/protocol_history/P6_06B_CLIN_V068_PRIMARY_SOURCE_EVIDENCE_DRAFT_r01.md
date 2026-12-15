# Paper 6 — v068 bounded primary-source evidence review

Draft r01 | 2026-12-12 (project date) | HOLD_CLINICAL_FITS

Purpose: advance the ten-candidate adjudication using public study documentation without running R, Python research models, or the blocked 06C pipeline. This is a source evidence update, NOT an eligible cohort registry. Aggregate clinical labels and simulation findings were previously viewed. No new clinical model performance was examined in this review. Security HOLD remains independent of clinical eligibility.

## Prior records

- `P6_06B_CLIN_V067_CANDIDATE_ADJUDICATION_DRAFT_r01.md`, SHA256 `540e2a09e893cbcd7ccddab9eb6d22e53854e1f7404325ab31a1403448343c8f`.
- `P6_PROTOCOL_06B_CLIN_CV_AND_ELIGIBILITY_AMENDMENT_DRAFT_r03.md`, SHA256 `695bd11a770fc5775f07df71ae85ae0c6034bf6575c6bba33429848757b9db9b`.
- Existing v063 source hints and v067 registry report were reopened. The raw exclusion registry and local row-level MetaGx mappings are not present. The v067 record counts below are unchanged provisional labels, not verified eligible patients or events.

## Main new endpoint finding

Crijns et al., GSE13876, explicitly define survival from primary surgery to ovarian-cancer death or last follow-up, censoring intercurrent deaths at death. The study calls this OS; operationally it is a cause-specific endpoint, not all-cause OS. See Materials and Methods, Patients and Tumor Samples: https://doi.org/10.1371/journal.pmed.1000024. The 157 specimens were obtained at primary surgery before chemotherapy; the array design included duplicate assays. The local `DECEASED` label does not establish which endpoint was imported. HOLD this cohort for primary OS unless independent row-level evidence establishes all-cause death and time. Do not recode every censored observation as alive or infer cause of death from time, expression, or model results. If unrecoverable, exclude from both primary roles. A separate disease-specific endpoint study would require its own design, not a substitute for OS.

## Ten-candidate ledger

| Candidate | Prior records / deceased labels | Source-supported evidence | Remaining blocker and proposed resolution | Status |
|---|---:|---|---|---|
| ICGCMICRO_SumExp | 265 / 160 | PCOSP documents paired ICGC expression platforms and a postsurgical PDAC task [1]. A separate study describes Australian PACA-AU microarray data [2]. | Confirm that the local ICGC microarray object is the relevant project; reconcile donor and specimen IDs with PCSI, primary PDAC and local OS. Do not infer project assignment solely from the cohort label. ICGCSEQ excluded from both roles. | HOLD |
| PCSI_SumExp | 130 / 93 | OICR PCSI is an ICGC initiative; EGA lists Canadian PACA-CA releases [3]. PCOSP names PCSI as a separate validation collection [1]. | Map local donors to exact public release/project, reconcile with ICGCMICRO and verify primary PDAC, endpoint origin/unit/censoring. Separate project labels are not proof of nonoverlap. Do not request controlled raw sequencing for this step. | HOLD |
| TCGA_SumExp | 144 / 75 | TCGA primary PDAC publication describes 150 characterized PDAC specimens [4]. TCGA-CDR provides diagnosis-based all-cause OS [5,6]. | Join local sample to patient and curated PDAC case list; verify untreated primary specimen, sample QC, one profile per patient, original local outcome versus CDR, timing comparability and source independence. | HOLD |
| UNC_SumExp | 123 / 83 | GSE71729 includes 145 primary and 61 metastatic PDAC specimens plus other material [7]. Moffitt et al. document reuse of 106 primaries from GSE21501 [8]. | Join exact local GSM to source sample annotations and patient IDs; retain only eligible primary specimens. Verify endpoint origin, units and censoring; record known GSE21501 lineage (not a candidate), and review overlap with all retained pancreas sources. | HOLD |
| E.MTAB.386 | 127 / 72 | Bentink et al. report 129 advanced high-grade serous cases, with twelve technical replicate assays [9]; archive exposes survival in months and death/progression fields [10]. | Match mRNA rather than miRNA or replicate assays, confirm primary specimen site and one patient per row, resolve the alias exclusion, time origin and all-cause event coding. Reconcile publication-wide HGSOC definition with actual submitted records, not simply fill missing grade. | HOLD |
| GSE13876 | 157 / 113 | Crijns et al. primary surgery tissue, prechemotherapy, advanced serous; cause-specific death endpoint described above [11]. GEO includes multiple assays [12]. | All-cause OS reconstruction and grade/one-patient mapping required. If only cause-specific data available, exclude from main source and target roles. | HOLD_ENDPOINT_MISMATCH |
| GSE26712 | 185 / 129 | Bonome et al. describe 185 untreated primary high-grade stage III papillary serous tumors, 56 living patients and postsurgical survival [13]; normal tissue was also collected. Aggregate N and living count match the current candidate. | Verify exact tumor accessions, specimen/patient mapping, death definition and last contact; exclude normal tissue and unresolved duplicate groups using existing rules. Aggregate agreement is not patient-level identity. | HOLD (strong source evidence) |
| GSE32062 | 258 / 120 | Original GEO and Yoshihara et al. describe a 260-case advanced HGSOC cohort and additional cross-platform assays [14,15]. | Resolve platform-scoped 81-entry duplicate registry by exact GSM tokens, not full-string matching. Exclude GSE17260 and GSE32063 from both roles; require evidence for remaining within-study/retained-cohort links. If unresolved overlap cannot be bounded, exclude. Confirm primary tissue, all-cause OS, origin, units and unique patients. | HOLD_LINEAGE |
| GSE9891 | 221 / 109 | Tothill et al. explicitly distinguish primary site and site sampled for expression; their cohort contains multiple histologies and sampling sites (Table 1) [16]. | Join individual supplement annotations for histology, grade, stage, primary site AND arrayed site. Do not equate primary disease site with primary tumor specimen. Retain only qualifying primary HGSOC and verify OS, patient IDs and independence. | HOLD_TISSUE_AND_ENDPOINT |
| TCGAOVARIAN | 438 / 244 | TCGA report describes 489 HGS ovarian cancers [17]; TCGA-CDR defines all-cause diagnosis-based OS [5,6]. | Apply the predeclared quarantine of both sides of all unresolved duplicate components and correctly mapped QC exclusions; join remaining profiles to CDR patient IDs and confirm primary advanced HGSOC. Do not use the 489 publication count to infer identity of the larger local expression inventory. | HOLD_DUPLICATES |

## Endpoint and time-origin contract (proposed clarification before approval)

Primary event: death from any cause. Censor at last known alive follow-up for patients without known death. Preserve source unit and original endpoint name, as well as verified semantic event definition. Convert units by a documented source-specific rule; do not infer units from magnitude alone. TCGA-CDR uses diagnosis as time zero; some surgical studies use primary surgery. Do not assume they are equal. Document the difference, ascertain time of specimen procurement relative to origin, and justify comparable landmark/time origin for each disease before fits. If the available dates permit a common baseline, specify and validate re-derivation including delayed entry/selection issues before analysis. If comparable endpoints cannot be established, hold the affected cohort or predefine a separate descriptive stratum; do not silently mix all-cause and cause-specific survival. Changing the endpoint or landmark after performance is prohibited. PCOSP's early-death analysis removes patients censored before one year [18]; that rule must NOT be imported into our right-censored survival benchmark.

## Bounded next acquisitions (data only; no R or third-party code execution)

1. Official GDC TCGA-CDR workbook: https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81 (official landing page [6]). Save unchanged locally; record SHA256 and release/file UUID. Use `OS` and `OS.time` after patient-ID crosswalk; don't replace local outcomes silently. Obtain curated PDAC case and OV specimen/quality records from the GDC publication pages if available. Public CDR records are not an authorization to export local patient-level joins.
2. Primary sample/clinical tables: GSE26712 (Bonome Supplementary Table S1, PMID 18593951), GSE9891 (Tothill Supplementary Table S1), UNC GSE71729 (public sample annotations). Only download necessary public data/metadata, no raw expression archive. Verify that the local ID is represented before applying a row filter. For E-MTAB-386 use submitted mRNA SDRF, not miRNA. Original file names and byte hashes must be recorded when acquired. No spreadsheet macros or external code execution.
3. Pinned external duplicate registry already captured by v067 on the Mac; preserve as text, never source it as R: https://raw.githubusercontent.com/waldronlab/curatedOvarianData/71f15acf8319263bb883c712ec600a70b1d09328/inst/extdata/patientselection.config . Expected SHA256 as reported by v067: `f07aa8cdd701ad6b8f42ef6dbbe4b91181a6b94e4933fba81f64c84d350ab267`. Not independently fetched in this session. Match GSE/GPL/GSM scopes and local specimen aliases; do not conflate a duplicate blacklist with an explicit counterpart mapping.
4. After a trusted execution environment is available, do a single bounded local patient-level join for these ten cohorts, keeping all IDs and clinical values local. Export only counts, source hashes, gate status and reasons. Recalculate actual event-budget feasibility and eligible same-disease source pools. No new broad intake, no performance access for eligibility.

## Planning implications (not verified counts)

The prior ten-candidate planning set totals 2,048 rows and 1,198 death labels. Removing GSE13876 alone leaves at most 1,891 rows and 1,085 death labels across nine candidates; if GSE32062 also fails, at most 1,633 rows and 965 death labels across eight. The common 10→40 event comparison may still be possible subject to all other gates. The 80-event subset drops from six provisional candidates to five, or four if both fail. These arithmetic scenarios cannot establish eligibility, true OS events, censor support, or independent lineages. The r03 directional rule stays unchanged; fewer than eight eligible/evaluable targets cannot be called corroboration under that rule. Do not relax eligibility to reach the target count.

## Source index

[1] Sandhu et al. PCOSP (2019), PMID 31070984. https://pubmed.ncbi.nlm.nih.gov/31070984/ ; https://doi.org/10.1200/CCI.18.00102

[2] The limits of molecular signatures for pancreatic ductal adenocarcinoma subtyping (2022), Materials and Methods. https://doi.org/10.1093/narcan/zcac030 (publisher page: https://academic.oup.com/narcancer/article/4/4/zcac030/6761902)

[3] EGA PCSI OICR study and release descriptions. https://ega-archive.org/studies/EGAS00001000395

[4] TCGA PDAC (2017), PMID 28810144. https://pubmed.ncbi.nlm.nih.gov/28810144/

[5] Liu et al., TCGA-CDR (2018), STAR Methods, Definitions and derivation of clinical survival outcome endpoints. https://pmc.ncbi.nlm.nih.gov/articles/PMC6066282/ ; https://doi.org/10.1016/j.cell.2018.02.052

[6] NCI GDC official CDR and PanCanAtlas resources. https://gdc.cancer.gov/about-data/publications/PanCan-Clinical-2018 ; https://gdc.cancer.gov/about-data/publications/pancanatlas

[7] NCBI GEO GSE71729 overall design. https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE71729

[8] Moffitt et al. (2015), Virtual microdissection of PDAC; Supplementary Table 4 (sample overlap). https://pmc.ncbi.nlm.nih.gov/articles/PMC4912058/ ; https://doi.org/10.1038/ng.3398

[9] Bentink et al. (2012), Materials and Methods. https://doi.org/10.1371/journal.pone.0030269

[10] EBI BioStudies E-MTAB-386. https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-386

[11] Crijns et al. (2009), Patients and Tumor Samples. https://doi.org/10.1371/journal.pmed.1000024

[12] NCBI GEO GSE13876 overall design. https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE13876

[13] Bonome et al. (2008), Tissue specimens and Clinical characterization of the tumor isolates. https://pmc.ncbi.nlm.nih.gov/articles/PMC7039050/ ; https://doi.org/10.1158/0008-5472.CAN-07-6595

[14] NCBI GEO GSE32062. https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE032062

[15] Yoshihara et al. (2012), PMID 22241791. https://pubmed.ncbi.nlm.nih.gov/22241791/

[16] Tothill et al. (2008), Table 1 and Materials and Methods. https://doi.org/10.1158/1078-0432.CCR-08-0196

[17] NCI GDC TCGA ovarian publication. https://gdc.cancer.gov/about-data/publications/ov_2011 ; https://doi.org/10.1038/nature10166

[18] Author PCOSP demonstration in PDATK, section 1.1. https://bioconductor.posit.co/packages/release/bioc/vignettes/PDATK/inst/doc/PCOSP_model_analysis.html

## Review limitations

Some public records returned CAPTCHA or limited previews; accessible official abstracts/alternate publisher pages were used where possible. No raw registry or CDR workbook was downloaded and verified in this environment (direct network retrieval unavailable); no individual source-to-MetaGx matches were established. No cohort is cleared, no security block is resolved and no scientific computation is authorized by this document. Existing protocol drafts, frozen simulation code, and results are untouched.
