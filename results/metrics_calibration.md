# Metrics — calibration split

| config | n | fail | A–C acc (answered) | A–C false abstain | A–C coverage | D correct | D false answer | D wrong reason | halluc. | of which uncited | miscitation | unjudged | AURC | acc@80% | ECE | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent | 24 | 0 | 0.692 [0.45, 0.92] | 0.071 [0.00, 0.21] | 0.673 [0.52, 0.81] | 0.800 [0.50, 1.00] | 0.200 [0.00, 0.50] | 0.000 [0.00, 0.00] | 0.297 [0.20, 0.39] | 0.297 [0.20, 0.39] | 0.000 [0.00, 0.00] | 0 | 0.524 [0.18, 0.74] | 0.588 [0.38, 0.79] | 0.353 [0.23, 0.51] | 14.583 |
| B2 | 24 | 0 | 0.714 [0.50, 0.93] | 0.000 [0.00, 0.00] | 0.717 [0.59, 0.84] | 0.700 [0.40, 0.90] | 0.300 [0.10, 0.60] | 0.000 [0.00, 0.00] | 0.389 [0.33, 0.45] | 0.379 [0.33, 0.44] | 0.017 [0.00, 0.04] | 0 | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | 0.917 [0.75, 1.00] | 14.333 |
| B3 ¹ | 24 | 0 | — | — | — | — | — | — | — | — | — | 3 | 0.451 [0.20, 0.68] | 0.529 [0.31, 0.69] | 0.293 [0.16, 0.45] | — |

Each rate and score: point estimate [95 % bootstrap CI] — questions resampled within tiers, 1000 resamples, seed 20261130 (REFERENCE, C37.5).

¹ decisions pending: B3's threshold is chosen at C33; score metrics only.

## Paired comparisons

Bootstrap over shared questions, resampled within tiers (1000 resamples, seed 20261130). "better" names a configuration only when the whole interval excludes zero; P(A not better) is the share of resamples in which the agent did not beat B (lower = stronger evidence for the agent).

### agent (A) vs B2 (B) — 24 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.200 | 0.300 | -0.100 [-0.40, 0.20] | 0.385 | neither |
| d_correct | 0.800 | 0.700 | 0.100 [-0.20, 0.40] | 0.385 | neither |
| ac_accuracy_answered | 0.692 | 0.714 | -0.022 [-0.21, 0.14] | 0.655 | neither |
| ac_false_abstention | 0.071 | 0.000 | 0.071 [0.00, 0.21] | 1.000 | neither |
| hallucination | 0.297 | 0.389 | -0.092 [-0.17, -0.03] | 0.001 | A |
| aurc | 0.524 | 1.000 | -0.476 [-0.82, -0.26] | 0.000 | A |
| ece | 0.353 | 0.917 | -0.563 [-0.74, -0.32] | 0.000 | A |

### agent (A) vs B3 (B) — 24 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| hallucination | 0.297 | — | — | — | — |
| aurc | 0.524 | 0.451 | 0.073 [-0.27, 0.33] | 0.658 | neither |
| ece | 0.353 | 0.293 | 0.060 [-0.14, 0.26] | 0.702 | neither |


Rules: REFERENCE.md, C37, C37.2 and C37.5 entries. Judge: gemini-3.1-flash-lite (JUDGE role).
