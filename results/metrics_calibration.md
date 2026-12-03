# Metrics — calibration split

| config | n | fail | A–C acc (answered) | A–C false abstain | A–C coverage | D correct | D false answer | D wrong reason | halluc. | of which uncited | miscitation | unjudged | AURC | AURC ties avg | acc@80% | ECE | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent | 22 | 2 | 0.909 [0.73, 1.00] | 0.000 [0.00, 0.00] | 0.780 [0.66, 0.88] | 0.889 [0.67, 1.00] | 0.111 [0.00, 0.33] | 0.000 [0.00, 0.00] | 0.380 [0.28, 0.47] | 0.370 [0.27, 0.45] | 0.017 [0.00, 0.06] | 0 | 0.308 [0.03, 0.57] | 0.188 [0.03, 0.39] | 0.750 [0.54, 0.92] | 0.133 [0.03, 0.36] | 12.227 |
| B2 | 17 | 0 | 0.900 [0.70, 1.00] | 0.000 [0.00, 0.00] | 0.821 [0.70, 0.94] | 0.571 [0.14, 1.00] | 0.429 [0.00, 0.86] | 0.000 [0.00, 0.00] | 0.429 [0.34, 0.51] | 0.421 [0.34, 0.50] | 0.012 [0.00, 0.04] | 0 | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | 0.750 [0.44, 1.00] | 12.750 |
| B3 ¹ | 21 | 0 | — | — | — | — | — | — | — | — | — | 0 | 0.154 [0.05, 0.31] | 0.142 [0.04, 0.27] | 0.692 [0.53, 0.92] | 0.182 [0.05, 0.37] | — |

Each rate and score: point estimate [95 % bootstrap CI] — questions resampled within tiers, 1000 resamples, seed 20261130 (REFERENCE, C37.5).

¹ decisions pending: B3's threshold is chosen at C33; score metrics only.

## Paired comparisons

Bootstrap over shared questions, resampled within tiers (1000 resamples, seed 20261130). "better" names a configuration only when the whole interval excludes zero; P(A not better) is the share of resamples in which the agent did not beat B (lower = stronger evidence for the agent).

### agent (A) vs B2 (B) — 16 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.000 | 0.500 | -0.500 [-0.83, -0.17] | 0.017 | A |
| d_correct | 1.000 | 0.500 | 0.500 [0.17, 0.83] | 0.017 | A |
| ac_accuracy_answered | 0.900 | 0.900 | 0.000 [0.00, 0.00] | 1.000 | neither |
| ac_false_abstention | 0.000 | 0.000 | 0.000 [0.00, 0.00] | 1.000 | neither |
| hallucination | 0.367 | 0.426 | -0.059 [-0.17, 0.06] | 0.183 | neither |
| aurc | 0.104 | 1.000 | -0.896 [-1.00, -0.73] | 0.000 | A |
| aurc_ties_avg | 0.083 | 1.000 | -0.917 [-1.00, -0.78] | 0.000 | A |
| ece | 0.083 | 0.750 | -0.667 [-0.91, -0.28] | 0.000 | A |

### agent (A) vs B3 (B) — 20 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| hallucination | 0.380 | — | — | — | — |
| aurc | 0.308 | 0.135 | 0.173 [-0.06, 0.37] | 0.851 | neither |
| aurc_ties_avg | 0.188 | 0.121 | 0.067 [-0.07, 0.21] | 0.790 | neither |
| ece | 0.133 | 0.141 | -0.008 [-0.19, 0.22] | 0.566 | neither |


Rules: REFERENCE.md, C37, C37.2 and C37.5 entries. Judge: gemini-3.1-flash-lite (JUDGE role).
