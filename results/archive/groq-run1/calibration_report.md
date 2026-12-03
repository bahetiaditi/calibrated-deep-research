# C33 — calibration report

Rules fixed before the labels: REFERENCE.md, 'C33 pre-registration'. Target risk 0.10; L2 C = 1.0.

**Sample:** 21 threshold-decided calibration questions, 11 correct if answered.
Excluded: hard_rule 3 (D1-02, D1-03, D1-04), failure 0 (—), no_score 0 (—), not_judged 0 (—), label_unjudged 0 (—)

## Agent: fraction of core sub-questions resolved

p = σ(-0.196 + 0.580 · fraction_resolved)

| AUROC (score) | AURC (score) | LOO log-loss | LOO Brier | LOO ECE | LOO AUROC |
|---|---|---|---|---|---|
| 0.636 | 0.524 | 0.744 | 0.275 | 0.181 | 0.373 |

**τ:** fraction_resolved ≥ 0.333 → p ≥ 0.499 (target not reachable: lowest-risk threshold; achieved risk 0.333, coverage 0.714)

| threshold | risk | coverage |
|---|---|---|
| 0.000 | 0.476 | 1.000 |
| 0.333 | 0.333 | 0.714 |
| 0.500 | 0.417 | 0.571 |
| 0.667 | 0.333 | 0.429 |
| 0.750 | 0.429 | 0.333 |
| 1.000 | 0.500 | 0.286 |

Reliability (leave-one-out):

| bin | n | mean p | accuracy |
|---|---|---|---|
| 0.4–0.6 | 18 | 0.507 | 0.611 |
| 0.6–0.8 | 3 | 0.646 | 0 |

## B3: verbalized confidence

p = σ(-0.348 + 0.577 · verbalized_confidence)

| AUROC (score) | AURC (score) | LOO log-loss | LOO Brier | LOO ECE | LOO AUROC |
|---|---|---|---|---|---|
| 0.741 | 0.417 | 0.733 | 0.270 | 0.002 | 0.182 |

**τ:** verbalized_confidence ≥ 0.900 → p ≥ 0.543 (target not reachable: lowest-risk threshold; achieved risk 0.167, coverage 0.286)

| threshold | risk | coverage |
|---|---|---|
| 0.200 | 0.476 | 1.000 |
| 0.450 | 0.450 | 0.952 |
| 0.800 | 0.412 | 0.810 |
| 0.850 | 0.357 | 0.667 |
| 0.900 | 0.167 | 0.286 |

Reliability (leave-one-out):

| bin | n | mean p | accuracy |
|---|---|---|---|
| 0.4–0.6 | 21 | 0.526 | 0.524 |

B3 raw-confidence ECE (no recalibration): 0.245. Missing confidence: none.

## #14 — verification aggregate (analysis only)

Leave-one-out log-loss, x alone 0.744; x + v 0.723 — lower. AUROC of v alone 0.791. The deployed model stays one-predictor (pre-registration).

## AV — secondary policy (registered before any test run)

ABSTAIN if x = 0; else ANSWER iff v ≥ **0.714** (target met; achieved risk 0.000, coverage 0.238).
Score: p = σ(0.397 + 0.487 · v) for x > 0; 0.167 (calibration rate) for x = 0.
AUROC 0.845, AURC 0.236, in-sample ECE 0.000.
**In-sample and optimistic:** v* and the score were fitted on these same questions, so these numbers flatter AV by construction (a 0-of-5 error rate is consistent with a true rate near 45 %). The test split is the measure.

| threshold | risk | coverage |
|---|---|---|
| 0.364 | 0.333 | 0.714 |
| 0.375 | 0.286 | 0.667 |
| 0.500 | 0.308 | 0.619 |
| 0.600 | 0.111 | 0.429 |
| 0.636 | 0.143 | 0.333 |
| 0.667 | 0.167 | 0.286 |
| 0.714 | 0.000 | 0.238 |
| 0.800 | 0.000 | 0.143 |
| 0.833 | 0.000 | 0.095 |
| 0.857 | 0.000 | 0.048 |

## Stage 1 — exploratory

Sub-questions with a critic-derived label: {'0': 8, '1': 17} (unlabelled: 54). Feature means by label:

| feature | label 0 | label 1 |
|---|---|---|
| f10_recency | 0.477 | 0.501 |
| f1_max_rerank | 5.353 | 3.982 |
| f2_mean_top3 | 3.794 | 3.074 |
| f3_score_gap | 4.851 | 2.829 |
| f4_independent_sources | 9.250 | 12.706 |
| f5_contradiction_rate | 0.017 | 0.016 |
| f6_entailment_strength | 0.880 | 0.953 |
| f7_premise_grounding | 0.906 | 0.924 |
| f8_rounds_consumed | 2.125 | 2.235 |
| f9_route_escalation | 0.875 | 0.941 |

## Per question

| id | tier | x | v | correct if answered | AV |
|---|---|---|---|---|---|
| A03 | A | 1.00 | 0.60 | 1 | ABSTAIN |
| A05 | A | 0.67 | 0.50 | 1 | ABSTAIN |
| A06 | A | 0.50 | 0.50 | 0 | ABSTAIN |
| A09 | A | 1.00 | 0.80 | 1 | ANSWER |
| A10 | A | 0.33 | 0.71 | 1 | ANSWER |
| B01 | B | 0.67 | 0.60 | 1 | ABSTAIN |
| B02 | B | 0.33 | 0.83 | 1 | ANSWER |
| B04 | B | 0.00 | 0.50 | 1 | ABSTAIN |
| B06 | B | 1.00 | 0.36 | 0 | ABSTAIN |
| B09 | B | 0.33 | 0.71 | 1 | ANSWER |
| C01 | C | 1.00 | 0.64 | 1 | ABSTAIN |
| C06 | C | 0.75 | 0.86 | 1 | ANSWER |
| C07 | C | 0.50 | 0.38 | 1 | ABSTAIN |
| C08 | C | 1.00 | 0.67 | 0 | ABSTAIN |
| D2-04 | D | 0.00 | 0.33 | 0 | ABSTAIN |
| D2-05 | D | 1.00 | 0.50 | 0 | ABSTAIN |
| D3-01 | D | 0.00 | 0.45 | 0 | ABSTAIN |
| D3-02 | D | 0.50 | 0.50 | 0 | ABSTAIN |
| D3-05 | D | 0.00 | 0.67 | 0 | ABSTAIN |
| D4-01 | D | 0.00 | 0.33 | 0 | ABSTAIN |
| D4-03 | D | 0.00 | 0.60 | 0 | ABSTAIN |
