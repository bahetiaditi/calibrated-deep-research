# Metrics — test split

| config | n | fail | A–C acc (answered) | A–C false abstain | A–C coverage | D correct | D false answer | D wrong reason | halluc. | of which uncited | miscitation | unjudged | AURC | AURC ties avg | acc@80% | ECE | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent | 96 | 0 | 0.643 [0.50, 0.79] | 0.250 [0.14, 0.36] | 0.590 [0.51, 0.67] | 0.800 [0.68, 0.93] | 0.150 [0.05, 0.28] | 0.050 [0.00, 0.12] | 0.280 [0.23, 0.33] | 0.255 [0.21, 0.30] | 0.033 [0.01, 0.06] | 0 | 0.612 [0.48, 0.72] | 0.501 [0.37, 0.62] | 0.485 [0.39, 0.59] | 0.118 [0.05, 0.19] | 13.917 |
| B0 | 96 | 0 | 0.750 [0.64, 0.86] | 0.000 [0.00, 0.00] | 0.698 [0.63, 0.77] | 0.675 [0.53, 0.80] | 0.325 [0.20, 0.47] | 0.000 [0.00, 0.00] | 0.350 [0.32, 0.38] | 0.339 [0.31, 0.37] | 0.017 [0.01, 0.03] | 0 | — | — | — | — | 0.000 |
| B2 | 96 | 0 | 0.714 [0.61, 0.82] | 0.000 [0.00, 0.00] | 0.638 [0.57, 0.71] | 0.750 [0.62, 0.88] | 0.225 [0.10, 0.35] | 0.025 [0.00, 0.07] | 0.366 [0.33, 0.41] | 0.342 [0.30, 0.38] | 0.036 [0.02, 0.06] | 0 | — | — | — | — | 14.833 |
| B3 | 96 | 0 | 1.000 [1.00, 1.00] | 0.839 [0.73, 0.93] | 0.866 [0.79, 0.94] | 0.975 [0.93, 1.00] | 0.025 [0.00, 0.07] | 0.000 [0.00, 0.00] | 0.292 [0.19, 0.39] | 0.274 [0.17, 0.37] | 0.026 [0.00, 0.06] | 0 | 0.442 [0.33, 0.56] | 0.385 [0.28, 0.49] | 0.478 [0.40, 0.59] | 0.156 [0.08, 0.24] | — |
| AV | 96 | 0 | 0.833 [0.64, 1.00] | 0.679 [0.55, 0.79] | 0.663 [0.54, 0.76] | 0.950 [0.88, 1.00] | 0.050 [0.00, 0.12] | 0.000 [0.00, 0.00] | 0.365 [0.28, 0.45] | 0.365 [0.28, 0.45] | 0.000 [0.00, 0.00] | 0 | 0.469 [0.32, 0.59] | 0.439 [0.30, 0.56] | 0.493 [0.39, 0.60] | 0.184 [0.09, 0.29] | — |

Each rate and score: point estimate [95 % bootstrap CI] — questions resampled within tiers, 1000 resamples, seed 20261130 (REFERENCE, C37.5).

B3's scores are its stated confidence recalibrated with the map fitted at C33 (as the agent's are); ECE on the raw stated confidence: 0.375.

## Registered hypotheses (C38)

Decided before the test split ran. Supported only when the paired 95 % interval lies wholly on the predicted side of zero (one-sided 0.025 each; two hypotheses, family 0.05).

| | claim | A | B | metric | A | B | A − B [95 % CI] | P(A not better) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| H1 | the agent answers fewer unanswerable (Tier D) questions than the same pipeline forced to answer | agent | B2 | d_false_answer | 0.150 | 0.225 | -0.075 [-0.17, 0.00] | 0.046 | **not supported** |
| H2 | the verification-based policy ranks its answers better than the model's stated confidence | AV | B3 | aurc | 0.469 | 0.442 | 0.027 [-0.11, 0.17] | 0.623 | **not supported** |

## Sensitivity: exact paired test on Tier D false answers (C39, post hoc)

Discordant questions only: one configuration answered an unanswerable question and the other did not. One-sided exact sign test (McNemar, exact). Reported whatever it shows; the registered verdicts above are unchanged.

| | A | B | paired D questions | A only | B only | p (one-sided) |
|---|---|---|---|---|---|---|
| H1 | agent | B2 | 40 | 0 | 3 | 0.125 |
| secondary | agent | B0 | 40 | 1 | 8 | 0.020 |

## Agency (C40)

**H3 (registered before any B1 run).** Claim: the adaptive decisions (D1-D4, five-way critic routing) deliver more correct answers than the same pipeline with all of them frozen. Metric: ac_correct_delivered, correct answers over all decided A–C questions. Supported only when the paired 95 % interval of agent − B1 lies wholly above zero (one-sided 0.025; its own family).

*Not run yet: B1 has no records on this split.*

**Every frozen configuration against the agent (descriptive, not claims).** Each row is config − agent, so a negative delivered-correct difference means freezing that decision cost correct answers. Five ablations and B1 on five metrics: some intervals will exclude zero by chance; none is corrected for multiplicity.

| config | frozen | ac_correct_delivered | ac_false_abstention | d_false_answer | hallucination | mean_llm_calls |
|---|---|---|---|---|---|---|
| agent | nothing | 0.482 | 0.250 | 0.150 | 0.280 | 13.917 |
| B1 | all of D1–D4 and five-way routing frozen | not run | not run | not run | not run | not run |
| A1 | D1 plan revision off | not run | not run | not run | not run | not run |
| A2 | D2 route and query fixed | not run | not run | not run | not run | not run |
| A3 | D3 one round, fixed k | not run | not run | not run | not run | not run |
| A4 | D4 uniform budget | not run | not run | not run | not run | not run |
| A5 | critic routing binary | not run | not run | not run | not run | not run |

Cells: the configuration's value (its difference from the agent [95 % CI]). LLM calls are per question.


## Paired comparisons

Bootstrap over shared questions, resampled within tiers (1000 resamples, seed 20261130). "better" names a configuration only when the whole interval excludes zero; P(A not better) is the share of resamples in which the agent did not beat B (lower = stronger evidence for the agent).

### agent (A) vs B0 (B) — 96 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.150 | 0.325 | -0.175 [-0.33, -0.05] | 0.005 | A |
| d_correct | 0.800 | 0.675 | 0.125 [-0.03, 0.28] | 0.075 | neither |
| ac_accuracy_answered | 0.643 | 0.750 | -0.107 [-0.28, 0.06] | 0.890 | neither |
| ac_false_abstention | 0.250 | 0.000 | 0.250 [0.14, 0.36] | 1.000 | B |
| hallucination | 0.280 | 0.350 | -0.070 [-0.12, -0.01] | 0.006 | A |
| aurc | 0.612 | — | — | — | — |
| aurc_ties_avg | 0.501 | — | — | — | — |
| ece | 0.118 | — | — | — | — |

### agent (A) vs B2 (B) — 96 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.150 | 0.225 | -0.075 [-0.17, 0.00] | 0.046 | neither |
| d_correct | 0.800 | 0.750 | 0.050 [-0.05, 0.15] | 0.211 | neither |
| ac_accuracy_answered | 0.643 | 0.714 | -0.071 [-0.25, 0.09] | 0.808 | neither |
| ac_false_abstention | 0.250 | 0.000 | 0.250 [0.14, 0.36] | 1.000 | B |
| hallucination | 0.280 | 0.366 | -0.086 [-0.13, -0.04] | 0.000 | A |
| aurc | 0.612 | — | — | — | — |
| aurc_ties_avg | 0.501 | — | — | — | — |
| ece | 0.118 | — | — | — | — |

### agent (A) vs B3 (B) — 96 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.150 | 0.025 | 0.125 [0.03, 0.23] | 1.000 | B |
| d_correct | 0.800 | 0.975 | -0.175 [-0.30, -0.07] | 1.000 | B |
| ac_accuracy_answered | 0.643 | 1.000 | -0.357 [-0.50, -0.21] | 1.000 | B |
| ac_false_abstention | 0.250 | 0.839 | -0.589 [-0.73, -0.43] | 0.000 | A |
| hallucination | 0.280 | 0.292 | -0.012 [-0.11, 0.08] | 0.420 | neither |
| aurc | 0.612 | 0.442 | 0.170 [0.03, 0.29] | 0.990 | B |
| aurc_ties_avg | 0.501 | 0.385 | 0.117 [-0.02, 0.24] | 0.965 | neither |
| ece | 0.118 | 0.156 | -0.039 [-0.08, -0.00] | 0.023 | A |

### agent (A) vs AV (B) — 96 paired questions

| metric | A | B | A − B [95 % CI] | P(A not better) | better |
|---|---|---|---|---|---|
| d_false_answer | 0.150 | 0.050 | 0.100 [0.00, 0.23] | 0.977 | neither |
| d_correct | 0.800 | 0.950 | -0.150 [-0.28, -0.03] | 0.994 | B |
| ac_accuracy_answered | 0.643 | 0.833 | -0.190 [-0.42, 0.08] | 0.936 | neither |
| ac_false_abstention | 0.250 | 0.679 | -0.429 [-0.55, -0.30] | 0.000 | A |
| hallucination | 0.280 | 0.365 | -0.085 [-0.17, 0.01] | 0.030 | neither |
| aurc | 0.612 | 0.469 | 0.143 [0.03, 0.25] | 0.995 | B |
| aurc_ties_avg | 0.501 | 0.439 | 0.062 [-0.06, 0.18] | 0.845 | neither |
| ece | 0.118 | 0.184 | -0.066 [-0.16, 0.03] | 0.110 | neither |


Rules: REFERENCE.md, C37, C37.2 and C37.5 entries. Judge: gemini-3.1-flash-lite (JUDGE role).
