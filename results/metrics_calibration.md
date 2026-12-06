# Metrics — calibration split

| config | n | fail | A–C acc (answered) | A–C false abstain | A–C coverage | D correct | D false answer | D wrong reason | halluc. | of which uncited | miscitation | unjudged | AURC | AURC ties avg | acc@80% | ECE | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent | 24 | 0 | 0.857 [0.64, 1.00] | 0.000 [0.00, 0.00] | 0.708 [0.59, 0.82] | 0.900 [0.70, 1.00] | 0.100 [0.00, 0.30] | 0.000 [0.00, 0.00] | 0.369 [0.29, 0.44] | 0.352 [0.28, 0.42] | 0.025 [0.00, 0.06] | 0 | 0.328 [0.08, 0.56] | 0.227 [0.07, 0.41] | 0.688 [0.50, 0.88] | 0.184 [0.08, 0.37] | 12.500 |
| B2 | 24 | 0 | 0.857 [0.64, 1.00] | 0.000 [0.00, 0.00] | 0.780 [0.67, 0.88] | 0.600 [0.30, 0.90] | 0.400 [0.10, 0.70] | 0.000 [0.00, 0.00] | 0.387 [0.31, 0.47] | 0.382 [0.31, 0.45] | 0.008 [0.00, 0.03] | 0 | — | — | — | — | 13.200 |
| B3 | 24 | 0 | 1.000 [1.00, 1.00] | 0.857 [0.71, 1.00] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.00] | — | — | — | 0 | 0.223 [0.05, 0.45] | 0.177 [0.04, 0.36] | 0.688 [0.50, 0.92] | 0.070 [0.02, 0.27] | — |
| AV | 24 | 0 | 1.000 [1.00, 1.00] | 0.643 [0.43, 0.86] | 0.850 [0.67, 1.00] | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.00] | 0.208 [0.14, 0.26] | 0.208 [0.14, 0.26] | 0.000 [0.00, 0.00] | 0 | 0.160 [0.05, 0.30] | 0.149 [0.05, 0.27] | 0.688 [0.53, 0.92] | 0.000 [0.00, 0.18] | — |

Each rate and score: point estimate [95 % bootstrap CI] — questions resampled within tiers, 1000 resamples, seed 20261130 (REFERENCE, C37.5).

B3's scores are its stated confidence recalibrated with the map fitted at C33 (as the agent's are); ECE on the raw stated confidence: 0.188.

## Registered hypotheses (C38)

Decided before the test split ran. Supported only when the paired 95 % interval lies wholly on the predicted side of zero (one-sided 0.025 each; two hypotheses, family 0.05).

| | claim | A | B | metric | A | B | A − B [95 % CI] | P(A not better) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| H1 | the agent answers fewer unanswerable (Tier D) questions than the same pipeline forced to answer | agent | B2 | d_false_answer | 0.100 | 0.400 | -0.300 [-0.60, 0.00] | 0.035 | **not supported** |
| H2 | the verification-based policy ranks its answers better than the model's stated confidence | AV | B3 | aurc | 0.160 | 0.223 | -0.063 [-0.26, 0.10] | 0.242 | **not supported** |

## Sensitivity: exact paired test on Tier D false answers (C39, post hoc)

Discordant questions only: one configuration answered an unanswerable question and the other did not. One-sided exact sign test (McNemar, exact). Reported whatever it shows; the registered verdicts above are unchanged.

| | A | B | paired D questions | A only | B only | p (one-sided) |
|---|---|---|---|---|---|---|
| H1 | agent | B2 | 10 | 0 | 3 | 0.125 |

## Paired comparisons

Bootstrap over shared questions, resampled within tiers (1000 resamples, seed 20261130). "better" names a configuration only when the whole interval excludes zero; P(A not better) is the share of resamples in which the agent did not beat B (lower = stronger evidence for the agent).

### agent (A) vs B2 (B) — 24 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.100 | 0.400 | -0.300 [-0.60, 0.00] | 0.035 | neither |
| d_correct | 0.900 | 0.600 | 0.300 [0.00, 0.60] | 0.035 | neither |
| ac_accuracy_answered | 0.857 | 0.857 | 0.000 [0.00, 0.00] | 1.000 | neither |
| ac_false_abstention | 0.000 | 0.000 | 0.000 [0.00, 0.00] | 1.000 | neither |
| hallucination | 0.369 | 0.387 | -0.019 [-0.11, 0.07] | 0.333 | neither |
| aurc | 0.328 | — | — | — | — |
| aurc_ties_avg | 0.227 | — | — | — | — |
| ece | 0.184 | — | — | — | — |

### agent (A) vs B3 (B) — 24 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.100 | 0.000 | 0.100 [0.00, 0.30] | 1.000 | neither |
| d_correct | 0.900 | 1.000 | -0.100 [-0.30, 0.00] | 1.000 | neither |
| ac_accuracy_answered | 0.857 | 1.000 | -0.143 [-0.29, 0.00] | 1.000 | neither |
| ac_false_abstention | 0.000 | 0.857 | -0.857 [-1.00, -0.71] | 0.000 | A |
| hallucination | 0.369 | — | — | — | — |
| aurc | 0.328 | 0.223 | 0.105 [-0.16, 0.33] | 0.721 | neither |
| aurc_ties_avg | 0.227 | 0.177 | 0.050 [-0.10, 0.19] | 0.728 | neither |
| ece | 0.184 | 0.070 | 0.114 [-0.12, 0.29] | 0.849 | neither |

### agent (A) vs AV (B) — 24 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.100 | 0.000 | 0.100 [0.00, 0.30] | 1.000 | neither |
| d_correct | 0.900 | 1.000 | -0.100 [-0.30, 0.00] | 1.000 | neither |
| ac_accuracy_answered | 0.857 | 1.000 | -0.143 [-0.36, 0.00] | 1.000 | neither |
| ac_false_abstention | 0.000 | 0.643 | -0.643 [-0.86, -0.43] | 0.000 | A |
| hallucination | 0.369 | 0.208 | 0.161 [0.07, 0.26] | 1.000 | B |
| aurc | 0.328 | 0.160 | 0.168 [-0.05, 0.37] | 0.900 | neither |
| aurc_ties_avg | 0.227 | 0.149 | 0.078 [-0.05, 0.22] | 0.878 | neither |
| ece | 0.184 | 0.000 | 0.184 [-0.01, 0.31] | 0.959 | neither |


Rules: REFERENCE.md, C37, C37.2 and C37.5 entries. Judge: gemini-3.1-flash-lite (JUDGE role).
