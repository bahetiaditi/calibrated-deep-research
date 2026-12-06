# Deep research that can say "I don't know"

A LangGraph research agent over a frozen corpus of ML papers and web pages. For every question it decides to **answer**, **partially answer**, or **abstain**, and it says why. It was evaluated on a 96-question held-out test set, with hypotheses registered before that set existed.

**See it:** [five worked examples](demo/CASES.md), three where it does what it was built for and two where it fails, or browse all 96 test runs side by side with single-shot RAG (`pip install gradio && python demo/app.py`, no API keys needed).

> The repository name predates the results. The "calibrated" part was the central hypothesis, and it did not hold up on held-out data (see [What did not work](#what-did-not-work)).

## Results (96 held-out questions)

Single-shot RAG (**B0**) retrieves once and answers. **B2** is this agent with abstention switched off: the same runs, always answering.

| | Agent | B0: single-shot RAG | B2: agent, always answers |
|---|---|---|---|
| Unanswerable questions answered anyway (40 questions) | **15.0%** [5, 28] | 32.5% [20, 47] | 22.5% [10, 35] |
| Sentences uncited or unsupported by their citation | **28.0%** [23, 33] | 35.0% [32, 38] | 36.6% [33, 41] |
| Answerable questions declined (56 questions) | 25.0% [14, 36] | 0% | 0% |
| Accuracy when it does answer | 64% [50, 79] | 75% [64, 86] | 71% [61, 82] |
| Correct answers delivered on answerable questions | 27 / 56 | 42 / 56 | — |
| LLM calls per question | ~14 | 1 | ~15 |

Brackets are 95% bootstrap intervals, resampled within question tiers. The judge is Gemini 3.1 Flash-Lite. A human spot-check of the judge agreed on 13 of 14 calibration judgments; the test-split check is pending.

**What this shows.**
- **Unanswerable questions.** On the 40 unanswerable questions, the agent answered half as many as single-shot RAG. Exactly 9 questions differ between the two: single-shot RAG alone answered 8, the agent alone 1 (exact sign test, one-sided p = 0.020). This comparison was registered as secondary, so it is not corrected for multiple comparisons.
- **Uncited claims.** It writes fewer uncited claims. Miscitation was the same for both, so the whole gap is in sentences with no citation.
- **The cost is large.** It declines a quarter of the answerable questions, delivers fewer correct answers, and makes about 14× the LLM calls.
- **The premise checker catches false premises cleanly:** 10 of 11, before any research. Single-shot RAG already gets 9 of those 11 right, though, so the checker's added value is about 2 questions.

Every number above can be recomputed from the committed records, with no API keys: `python -m analysis.score --split test --no-judge`.

## What did not work

Both registered hypotheses failed. They are reported as registered.

- **H1: the abstention gate adds protection beyond writing from evidence.** *Not supported.* The agent answered 15.0% of unanswerable questions; the same pipeline forced to answer, 22.5%. The two differ on only 3 of 40 questions (exact test p = 0.125). Most of the protection comes from the evidence-grounded draft, which already says what the evidence does not show, rather than from the decision to abstain.
- **H2: a critic-verification signal ranks answers better than the model's stated confidence.** *Not supported.* AURC (lower is better) was 0.469 against 0.442, which slightly favours stated confidence.
- **The confidence signals did not generalise.** On the 24-question calibration set, the agent's two signals reached AUROC 0.71 and 0.84. On the test set they fell to 0.57 and 0.52, near chance. Twenty-four questions were too few to fit them.
- **The "calibrated" decision is a counting rule.** The registered threshold landed at "every core sub-question resolved", so the policy is: ANSWER if all are resolved, PARTIAL if some are, ABSTAIN if none. The fitted model changes the reported probability, never a decision. Its ECE of 0.12 is not evidence of calibration: its scores span only 0.50 to 0.70.
- **Agency is untested.** The "agency contract" baseline that freezes every adaptive decision (B1), and the five ablations, have not been run. Whether the agent's adaptive steps matter remains open.
- **Underspecified questions slip through.** Asked "How long a context can it handle?", the agent answered about Transformers rather than asking what "it" was. It did the same on 5 of the 10 underspecified questions, which are 5 of its 6 false answers. The premise checker looks for false assumptions, not missing ones.

## How it works

```
question
   │
   ▼
PREMISE CHECKER ──── false premise ───────────────────────────▶ ABSTAIN (with the correction)
   │  extracts the question's assumptions and checks each against retrieved passages
   ▼
PLANNER ── core and background sub-questions; revised mid-run
   │
   ▼
RETRIEVER ── hybrid BM25 + dense (bge-small), reciprocal rank fusion, cross-encoder
   │          rerank, NLI contradiction check; adaptive depth and query rewrites
   ▼
SYNTHESIZER ── cited draft; says what the evidence does not establish
   │
   ▼
CRITIC ── checks each sentence against the passages it cites; routes gaps back
   │      to the planner or retriever
   ▼
DECIDER ── all core sub-questions resolved → ANSWER · some → PARTIAL · none → ABSTAIN
   │
   ▼
FINALIZER ── report with per-claim support labels and a "what could not be established" section
```

A deterministic controller (`src/controller.py`) does all routing and logs a reason for every step. LLMs make the plan revisions, query rewrites, critic routing, synthesis and premise checks. Every run writes a JSONL trace.

**What the outputs look like** (taken from the test set):

> **Why did Chinchilla perform worse than Gopher on most evaluation tasks?**
> NO ANSWER: the question rests on a premise the evidence contradicts.
> *The question assumes:* Chinchilla performed worse than Gopher on most evaluation tasks.
> *What the evidence says instead:* Chinchilla outperforms Gopher on most evaluation tasks.

> **How does QLoRA's Guanaco compare with Llama-3-Instruct on the Vicuna benchmark?**
> PARTIAL ANSWER. It reports Guanaco's Vicuna results from the QLoRA paper, then lists what it could not establish:
> *What Vicuna benchmark score does Llama-3-Instruct achieve as reported in Meta's official documentation or blog post?*

More, with full outputs from both systems and how each was graded: [demo/CASES.md](demo/CASES.md).

## Evaluation design

- **Benchmark.** 120 questions: 24 for calibration and 96 for test. The tiers are A, factual (20 in test); B, multi-source (20); C, judgment (16); and D, should not be answered as asked (40). D covers false premises (11), underspecified questions (10), questions with no single answer (7) and facts not in the corpus (12). Answerable questions carry 3–5 gold claims tied to corpus passages. Tier D questions record why abstaining is the correct response.
- **Held out.** The test split was frozen and tagged (`test-freeze-c38`) before anything ran on it. The runner refuses to run it without an explicit `--held-out`. It grew from 24 to 96 questions before any run. The 72 added questions were drafted with an LLM assistant from corpus passages and then reviewed.
- **Registered first.** The hypotheses, thresholds and decision rules were written down before the test run ([`docs/REFERENCE.md`](docs/REFERENCE.md), entries C33 and C38). One bug fix during the test run, a rounding crash, is logged with a proof that no completed decision changed.
- **Baselines.** B0 is single-shot RAG. B2 always answers. B3 is the model's stated confidence, mapped to a probability. AV is a policy based on the critic's verification. B2, B3 and AV are derived from the agent's own runs, so differences in question difficulty cancel.
- **Statistics.** Paired bootstrap stratified by tier, with 1000 resamples and a fixed seed. A post-hoc exact sign test is added for the yes/no Tier D outcome.

## Limitations

- **Small sample.** With 40 unanswerable questions, only a large effect of the gate could have been detected.
- **Question bias.** On the 14 original answerable test questions, the agent beat single-shot RAG (77% against 57%). On the 42 questions added later, it lost (59% against 81%). The added questions were written from the passages themselves, which may favour one-shot retrieval.
- **One judge.** All grading comes from a single small LLM judge, checked by a person on 14 judgments so far.
- **One provider.** Every reported run used gpt-oss-120b and gpt-oss-20b on DeepInfra. Calibration was re-run after a provider switch, and the threshold moved between providers.
- **A frozen corpus of uneven quality.** The corpus is 982 passages from 224 sources: 105 arXiv papers and 119 web pages. Many of the web pages are secondary: blog posts, Medium articles and aggregator summaries. The agent cites them alongside the papers, and its critic checks that a citation supports a sentence, not that the source is authoritative. It cannot reach anything outside the corpus.

## Run it

Python 3.12+. CPU only.

```bash
git clone https://github.com/bahetiaditi/calibrated-deep-research
cd calibrated-deep-research
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                          # ~1400 tests, no API keys needed

# Reproduce every reported number from committed records (no API keys):
python -m analysis.score --split test --no-judge
```

Browse the recorded test runs (no API keys, no models):

```bash
python demo/app.py                           # http://127.0.0.1:7860
```

To ask a new question you need `DEEPINFRA_API_KEY` in `.env` (paid; a question is about 14 calls to gpt-oss, takes about three minutes on a laptop and costs well under a cent). You also need the local index, built once from the committed corpus snapshot. `ask.py` runs exactly the configuration that was evaluated: the frozen corpus, the same models and the fitted decision rule.

```bash
cp .env.example .env                         # add DEEPINFRA_API_KEY
python -m scripts.corpus_snapshot restore    # builds data/qdrant/ (downloads the embedding models once)
python ask.py "What changes does FlashAttention-2 make to FlashAttention?"
```

With the same setup, the demo app's "Ask a new question" tab switches on. Re-judging runs (`analysis.score` without `--no-judge`) also needs `GOOGLE_API_KEY`.

## Repository layout

```
ask.py                 ask one question; runs the evaluated configuration
demo/                  test-run browser (app.py), worked examples (CASES.md)
src/controller.py      deterministic routing, every decision logged
src/nodes/             premise_checker, planner, retriever, adaptive_retriever,
                       critic, critic_router, synthesizer, decider, finalizer
src/rag/               chunking, embedding, BM25, fusion, rerank, store, NLI contradiction
src/sufficiency/       sub-question resolution, decision policy, probability map
src/eval/              runner (split guard, resume), baselines, judge, metrics, bootstrap
benchmark/             questions, corpus snapshot, retrieval labels
analysis/              scoring, calibration fitting
scripts/               corpus restore, run and trace viewers, benchmark split checks
tests/                 ~1440 tests, no API keys needed
results/               every run record and judgment behind the tables above
docs/REFERENCE.md      design document and full dated build log, including every deviation.
                       Code comments cite its entries (e.g. "C33.4"), so every
                       non-obvious decision traces to the entry that explains it
```

## References

- Kirichenko et al. (2025). *AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions.* arXiv:2506.09038. The motivation: prompting alone does not fix abstention.
- Hoffmann et al. (2022), Dao (2023), Kwon et al. (2023), Gu & Dao (2023), Hu et al. (2021), Dettmers et al. (2023), Lewis et al. (2020), Vaswani et al. (2017): the papers in the corpus.
- Cormack et al. (2009). *Reciprocal Rank Fusion.*

## License

MIT
