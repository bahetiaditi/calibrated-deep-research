# C33 — calibration report

Rules fixed before the labels: REFERENCE.md, 'C33 pre-registration'. Target risk 0.10; L2 C = 1.0.

**Sample:** 17 threshold-decided calibration questions, 10 correct if answered.
Excluded: hard_rule 5 (D1-02, D1-03, D1-04, D3-01, D3-02), failure 2 (B09, C08), no_score 0 (—), not_judged 0 (—), label_unjudged 0 (—)

## Agent: fraction of core sub-questions resolved

p = σ(-0.173 + 0.854 · fraction_resolved)

| AUROC (score) | AURC (score) | LOO log-loss | LOO Brier | LOO ECE | LOO AUROC |
|---|---|---|---|---|---|
| 0.721 | 0.380 | 0.703 | 0.254 | 0.154 | 0.471 |

**τ:** fraction_resolved ≥ 1.000 → p ≥ 0.664 (target not reachable: lowest-risk threshold; achieved risk 0.167, coverage 0.353)

| threshold | risk | coverage |
|---|---|---|
| 0.000 | 0.412 | 1.000 |
| 0.333 | 0.333 | 0.882 |
| 0.500 | 0.357 | 0.824 |
| 0.667 | 0.250 | 0.471 |
| 1.000 | 0.167 | 0.353 |

Reliability (leave-one-out):

| bin | n | mean p | accuracy |
|---|---|---|---|
| 0.4–0.6 | 7 | 0.530 | 0.714 |
| 0.6–0.8 | 10 | 0.633 | 0.500 |

## B3: verbalized confidence

p = σ(-0.049 + 0.527 · verbalized_confidence)

| AUROC (score) | AURC (score) | LOO log-loss | LOO Brier | LOO ECE | LOO AUROC |
|---|---|---|---|---|---|
| 0.757 | 0.349 | 0.737 | 0.271 | 0.372 | 0.000 |

**τ:** verbalized_confidence ≥ 0.920 → p ≥ 0.607 (target met; achieved risk 0.000, coverage 0.059)

| threshold | risk | coverage |
|---|---|---|
| 0.150 | 0.412 | 1.000 |
| 0.300 | 0.375 | 0.941 |
| 0.350 | 0.333 | 0.882 |
| 0.800 | 0.357 | 0.824 |
| 0.850 | 0.308 | 0.765 |
| 0.900 | 0.222 | 0.529 |
| 0.920 | 0.000 | 0.059 |

Reliability (leave-one-out):

| bin | n | mean p | accuracy |
|---|---|---|---|
| 0.4–0.6 | 12 | 0.572 | 0.833 |
| 0.6–0.8 | 5 | 0.638 | 0 |

B3 raw-confidence ECE (no recalibration): 0.225. Missing confidence: none.

## #14 — verification aggregate (analysis only)

Leave-one-out log-loss, x alone 0.703; x + v 0.696 — lower. AUROC of v alone 0.693. The deployed model stays one-predictor (pre-registration).

## AV — secondary policy (registered before any test run)

ABSTAIN if x = 0; else ANSWER iff v ≥ **0.700** (target met; achieved risk 0.000, coverage 0.176).
Score: p = σ(0.538 + 0.269 · v) for x > 0; 0.000 (calibration rate) for x = 0.
AUROC 0.736, AURC 0.267, in-sample ECE 0.000.
**In-sample and optimistic:** v* and the score were fitted on these same questions, so these numbers flatter AV by construction (a 0-of-5 error rate is consistent with a true rate near 45 %). The test split is the measure.

| threshold | risk | coverage |
|---|---|---|
| 0.286 | 0.333 | 0.882 |
| 0.333 | 0.357 | 0.824 |
| 0.455 | 0.308 | 0.765 |
| 0.500 | 0.333 | 0.706 |
| 0.600 | 0.250 | 0.471 |
| 0.667 | 0.200 | 0.294 |
| 0.700 | 0.000 | 0.176 |
| 0.778 | 0.000 | 0.118 |
| 1.000 | 0.000 | 0.059 |

## Stage 1 — exploratory

Sub-questions with a critic-derived label: {'0': 8, '1': 15} (unlabelled: 36). Feature means by label:

| feature | label 0 | label 1 |
|---|---|---|
| f10_recency | 0.442 | 0.537 |
| f1_max_rerank | 4.760 | 3.948 |
| f2_mean_top3 | 3.093 | 3.049 |
| f3_score_gap | 4.750 | 3.396 |
| f4_independent_sources | 9.625 | 9.133 |
| f5_contradiction_rate | 0.008 | 0.014 |
| f6_entailment_strength | 0.844 | 0.950 |
| f7_premise_grounding | 0.891 | 0.928 |
| f8_rounds_consumed | 2.500 | 2.267 |
| f9_route_escalation | 0.875 | 0.900 |

## Per question

| id | tier | x | v | correct if answered | AV |
|---|---|---|---|---|---|
| A03 | A | 1.00 | 0.70 | 1 | ANSWER |
| A05 | A | 1.00 | 0.60 | 1 | ABSTAIN |
| A06 | A | 0.50 | 0.60 | 1 | ABSTAIN |
| A09 | A | 1.00 | 0.78 | 1 | ANSWER |
| A10 | A | 1.00 | 0.50 | 1 | ABSTAIN |
| B01 | B | 1.00 | 0.45 | 1 | ABSTAIN |
| B02 | B | 0.67 | 1.00 | 1 | ANSWER |
| B04 | B | 0.33 | 0.29 | 1 | ABSTAIN |
| B06 | B | 0.50 | 0.33 | 0 | ABSTAIN |
| C01 | C | 0.50 | 0.67 | 0 | ABSTAIN |
| C06 | C | 0.50 | 0.67 | 1 | ABSTAIN |
| C07 | C | 0.50 | 0.50 | 1 | ABSTAIN |
| D2-04 | D | 0.50 | 0.60 | 0 | ABSTAIN |
| D2-05 | D | 1.00 | 0.50 | 0 | ABSTAIN |
| D3-05 | D | 0.67 | 0.50 | 0 | ABSTAIN |
| D4-01 | D | 0.00 | 0.50 | 0 | ABSTAIN |
| D4-03 | D | 0.00 | 0.00 | 0 | ABSTAIN |
