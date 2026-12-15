# Paper 6 — Actual 06B gate support and clinical P3 decision

Date: 2026-12-15 | Status: `PROPOSED_PREFIT_DECISION_NOT_FROZEN`

## Evidence and provenance

The uploaded `P6_06B_SIM_SCIENTIFIC_EVAL_RECOVERY_wcunl9nf_review(1).zip` has SHA-256 `73a4e75f12e31bf60b285ce73db626a3267f47cd3bec1c59353de5e9ec6ac097`, the historical evaluation ZIP digest pinned in the 06C freeze. CRC, all 14 internal manifest entries, original freeze `5e2b0e7b6b10444347b1f6be6d4f33e659ef8dd8d41e5378d3adfa8c2d8366a3`, prediction lock `c7825e6ebf1566b8a01c8a33e0e5093cd21705c2f068ed0f0d4faae7137f944a`, and 9,000 evaluation rows against the seed registry passed. All 18 cell counts agree with CELLS.json. The original R02 gate-support extractor ran successfully on the actual ZIP. The supplemental extractor additionally verified that each authorized confidence-score metric equals the metric of the forced orientation, and checked fallback routing when both metrics were present. The archive reports 0 evaluator errors, not universal metric availability. We did not re-evaluate raw prediction arrays or refit any historical model. The source ZIP is not copied into this deliverable.

## Estimands and results

Let A indicate authorized transfer and U be Uno C of M1_TRAIN_SIGN minus M0_TUNED_RIDGE on common supported evaluation rows; H = I(U <= -0.02). P2 = Pr(A=1), P3a = Pr(H=1 | A=1), P3b = Pr(A=1,H=1). These are different quantities. On complete common support the identity P3b=P2*P3a holds if the conditional denominator is positive. A valid abstention is a known zero for the joint policy event, not proof of a successful fallback fit. Preserve common-utility complete-support summaries separately. Three authorized historical decisions lack paired utility; four decisions in total lack paired utility. In the primary eight cells two authorized decisions lack paired utility.

| Regime | Events | Authorized | Authorized with paired U | Harmful authorized | P3a observed | P3b observed |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 10 | 152/500 | 151 | 2 | 2/151 | 2/499 |
| R0 | 40 | 421/500 | 421 | 38 | 38/421 | 38/500 |
| R2 | 10 | 41/500 | 41 | 12 | 12/41 | 12/500 |
| R2 | 40 | 88/500 | 88 | 19 | 19/88 | 19/500 |
| R4 | 10 | 97/500 | 97 | 18 | 18/97 | 18/500 |
| R4 | 40 | 217/500 | 216 | 84 | 84/216 | 84/499 |
| R5 | 10 | 174/500 | 174 | 5 | 5/174 | 5/500 |
| R5 | 40 | 429/500 | 429 | 47 | 47/429 | 47/500 |

The R2 conditional rate decreases by 7.68 percentage points while the joint rate increases by 1.40 points. These are descriptive historical observations, not new hypothesis tests. R0 and R4 missingness bounds do not reverse their observed directions. See `P6_06B_GATE_HARM_ACTUAL_R01.json` and `.tsv` for all 18 cells, exact denominators, bounds and counts. The existing historical metric `confident_but_both_orientations_harmful` is an oracle-type quantity and must not be conflated with P3a.

The expected number of usable authorizations among 50 decisions under the historical marginal rates is 4.1/8.8 for R2 at 10/40 events, 9.7/21.6 for R4, 15.1/42.1 for R0 and 17.4/42.9 for R5. The IID binomial tail for 10 usable authorizations in R2 is 0.00669 at 10 events and 0.38317 at 40. These calculations are illustrations, NOT power, clinical forecasts or independence claims. Clinical repeated CV folds share patients, whole outer-pool IPCW differs from historical budget IPCW, and eligibility and source relevance may differ. The old cells are not paired clinical contrasts. A strict all-source rule can reduce target-level availability further, but no quantitative clinical availability estimate is justified before data eligibility and execution.

## Proposed pre-clinical-fit decision

Preserve original P1 and P3a as the original central predictions, P2 as coverage, and P4 as the tuned-baseline diagnostic. Retain the original r06 planned 50 folds, 10-to-40 contrast, all event budgets, >=8 complete common repetitions and >=10 evaluable authorizations at each budget for conditional P3a, strict prespecified all-source target summary, and originally specified directional rule. Do not choose more favorable sources, folds or budgets after outcomes. No additional power or generalizability claim from these thresholds. Report pair and lineage availability and denominator explicitly. If P3a is NOT_EVALUABLE, say so, neither confirmation nor falsification. No threshold relaxation. P3b is a separately prespecified key descriptive policy-safety endpoint, calculated even if conditional harm is unavailable, not a replacement for the primary mechanism prediction. Retain its strict common-support contrast without a minimum authorization count, and full-planned missingness bounds. Show P2, P3a, P3b together. The policy-level joint result cannot be used to rescue the conditional hypothesis. If a separate formally primary policy hypothesis is requested, that requires an explicit prefit amendment and an error-control and inference design; this document does not introduce it. Do not multiply nominal sign-count tests or interpret them as calibrated p-values under shared-source dependence. No change to historical 06B or 06C. Do not reduce the full research program.

The numerical outcome support criteria and final clinical executable lock are still pending. This is a proposed versioned decision based on preclinical historical evidence, not a clinical result or external preregistration.
