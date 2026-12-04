# C33 — calibration report

Rules fixed before the labels: REFERENCE.md, 'C33 pre-registration'. Target risk 0.10; L2 C = 1.0.

**Sample:** 19 threshold-decided calibration questions, 12 correct if answered.
Excluded: hard_rule 5 (D1-02, D1-03, D1-04, D3-01, D3-02), failure 0 (—), no_score 0 (—), not_judged 0 (—), label_unjudged 0 (—)

## Agent: fraction of core sub-questions resolved

p = σ(-0.003 + 0.827 · fraction_resolved)

| AUROC (score) | AURC (score) | LOO log-loss | LOO Brier | LOO ECE | LOO AUROC |
|---|---|---|---|---|---|
| 0.714 | 0.328 | 0.685 | 0.245 | 0.072 | 0.488 |

**τ:** fraction_resolved ≥ 1.000 → p ≥ 0.695 (target not reachable: lowest-risk threshold; achieved risk 0.125, coverage 0.421)

| threshold | risk | coverage |
|---|---|---|
| 0.000 | 0.368 | 1.000 |
| 0.250 | 0.294 | 0.895 |
| 0.333 | 0.312 | 0.842 |
| 0.500 | 0.333 | 0.789 |
| 0.667 | 0.273 | 0.579 |
| 0.750 | 0.222 | 0.474 |
| 1.000 | 0.125 | 0.421 |

Reliability (leave-one-out):

| bin | n | mean p | accuracy |
|---|---|---|---|
| 0.4–0.6 | 6 | 0.557 | 0.667 |
| 0.6–0.8 | 13 | 0.669 | 0.615 |

## B3: verbalized confidence

p = σ(0.064 + 0.609 · verbalized_confidence)

| AUROC (score) | AURC (score) | LOO log-loss | LOO Brier | LOO ECE | LOO AUROC |
|---|---|---|---|---|---|
| 0.804 | 0.223 | 0.706 | 0.254 | 0.053 | 0.214 |

**τ:** verbalized_confidence ≥ 0.920 → p ≥ 0.651 (target met; achieved risk 0.000, coverage 0.105)

| threshold | risk | coverage |
|---|---|---|
| 0.150 | 0.368 | 1.000 |
| 0.300 | 0.333 | 0.947 |
| 0.350 | 0.294 | 0.895 |
| 0.800 | 0.312 | 0.842 |
| 0.850 | 0.267 | 0.789 |
| 0.880 | 0.182 | 0.579 |
| 0.900 | 0.125 | 0.421 |
| 0.920 | 0.000 | 0.105 |

Reliability (leave-one-out):

| bin | n | mean p | accuracy |
|---|---|---|---|
| 0.4–0.6 | 1 | 0.525 | 1 |
| 0.6–0.8 | 18 | 0.641 | 0.611 |

B3 raw-confidence ECE (no recalibration): 0.188. Missing confidence: none.

## #14 — verification aggregate (analysis only)

Leave-one-out log-loss, x alone 0.685; x + v 0.642 — lower. AUROC of v alone 0.839. The deployed model stays one-predictor (pre-registration).

## AV — secondary policy (registered before any test run)

ABSTAIN if x = 0; else ANSWER iff v ≥ **0.667** (target met; achieved risk 0.000, coverage 0.263).
Score: p = σ(0.537 + 0.607 · v) for x > 0; 0.000 (calibration rate) for x = 0.
AUROC 0.851, AURC 0.160, in-sample ECE 0.000.
**In-sample and optimistic:** v* and the score were fitted on these same questions, so these numbers flatter AV by construction (a 0-of-5 error rate is consistent with a true rate near 45 %). The test split is the measure.

| threshold | risk | coverage |
|---|---|---|
| 0.286 | 0.294 | 0.895 |
| 0.333 | 0.312 | 0.842 |
| 0.364 | 0.214 | 0.737 |
| 0.455 | 0.154 | 0.684 |
| 0.500 | 0.182 | 0.579 |
| 0.556 | 0.111 | 0.474 |
| 0.600 | 0.125 | 0.421 |
| 0.667 | 0.000 | 0.263 |
| 0.700 | 0.000 | 0.211 |
| 0.778 | 0.000 | 0.158 |
| 0.833 | 0.000 | 0.105 |
| 1.000 | 0.000 | 0.053 |

## Stage 1 — exploratory

Sub-questions with a critic-derived label: {'0': 9, '1': 18} (unlabelled: 42). Feature means by label:

| feature | label 0 | label 1 |
|---|---|---|
| f10_recency | 0.467 | 0.540 |
| f1_max_rerank | 3.646 | 4.275 |
| f2_mean_top3 | 2.263 | 3.166 |
| f3_score_gap | 3.843 | 4.169 |
| f4_independent_sources | 9.444 | 8.333 |
| f5_contradiction_rate | 0.007 | 0.023 |
| f6_entailment_strength | 0.783 | 0.978 |
| f7_premise_grounding | 0.866 | 0.940 |
| f8_rounds_consumed | 2.667 | 2.222 |
| f9_route_escalation | 0.944 | 0.861 |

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
| B09 | B | 1.00 | 0.56 | 1 | ABSTAIN |
| C01 | C | 0.75 | 0.33 | 0 | ABSTAIN |
| C06 | C | 0.50 | 0.67 | 1 | ANSWER |
| C07 | C | 1.00 | 0.45 | 1 | ABSTAIN |
| C08 | C | 0.25 | 0.83 | 1 | ANSWER |
| D2-04 | D | 0.50 | 0.60 | 0 | ABSTAIN |
| D2-05 | D | 1.00 | 0.50 | 0 | ABSTAIN |
| D3-05 | D | 0.67 | 0.36 | 0 | ABSTAIN |
| D4-01 | D | 0.00 | 0.33 | 0 | ABSTAIN |
| D4-03 | D | 0.00 | 0.00 | 0 | ABSTAIN |
