# Project 2 — Calibrated Deep Research

### A multi-agent research system that knows when not to answer

**Master reference document.** This is the single source of truth for the project. Every design decision, every commit, every metric, and every interview talking point lives here. Update it as reality diverges from the plan — a stale reference doc is worse than none.

---

## 0. How to use this document

Read Sections 1–3 once, carefully, before writing any code. They contain the thesis and the design constraints that everything else serves. Sections 4–7 are technical specifications you will return to repeatedly during implementation. Section 8 is the commit plan — work through it linearly, one commit at a time, with working tested code at every checkpoint. Sections 9–12 are for when you are shipping and interviewing.

There is no deadline. The phases are ordered by dependency, not by calendar. A phase is done when its exit criteria are met, not when a weekend ends.

**Repository name:** `calibrated-deep-research`

Descriptive over clever. It is searchable, it reads well in a resume link, and it states the thesis in three words. (Alternative if you want something shorter for the GitHub URL: `abstain`. I recommend the descriptive one — recruiters and interviewers skim repo names.)

---

## 1. Thesis

### 1.1 The one-sentence version

Deep research agents are now a solved architectural pattern and a crowded benchmark space; the unsolved problem is **knowing when the evidence does not support an answer**, so this project builds a multi-agent research system whose terminal decision is *answer / partial / abstain*, gates that decision on a **calibrated evidence-sufficiency score** rather than the model's verbalized confidence, and proves through ablation that the agentic components are load-bearing rather than decorative.

### 1.2 Why the obvious version of this project is not worth building

The planner → executor → synthesizer → critic pattern is the standard architecture as of 2026. The evaluation methodology that would normally differentiate a portfolio project — citation-grounding precision against a curated benchmark — is also standard. The field has DeepResearch Bench (100 expert-authored PhD-level tasks across 22 fields, ICLR 2026), ResearcherBench (expert-rubric insight quality plus citation-based factuality), DeepScholar-Bench and ReportBench (citation-grounded verifiability of survey reports), LiveDRBench (claim recovery in multi-step search), FutureSearch's Deep Research Bench (91 tasks with the web frozen offline for reproducibility), plus arena-style and agent-as-judge frameworks.

Against that landscape, "I built a deep research agent with a critic and measured citation grounding" is a competent implementation of a known pattern. It will not carry an interview.

### 1.3 What is actually unsolved

Every one of those benchmarks measures how well a system answers. Almost none measure whether it should have answered.

AbstentionBench (Kirichenko et al., FAIR, 2025) evaluated 20 frontier LLMs across 20 datasets covering six abstention scenarios — unknown answers, underspecification, false premises, subjective interpretation, and stale information. The findings that matter for us:

- Abstention is unsolved and **model scale barely helps**.
- **Reasoning fine-tuning degrades abstention by ~24% on average**, including in the math and science domains those models are explicitly trained on.
- A carefully engineered system prompt improves abstention *in practice* but does not fix the underlying inability to reason about uncertainty.

That last point is the entire justification for this project's architecture. If prompting cannot fix it, then it has to be fixed **structurally** — with retrieval-derived evidence signals and a calibrated decision boundary, not with a better instruction.

### 1.4 The three claims this project will make

1. **A retrieval-grounded evidence-sufficiency signal is better-calibrated than LLM verbalized confidence for deciding whether to answer.** (Measured: ECE, risk–coverage curve, AURC.)
2. **Multi-agent structure buys the ability to abstain correctly, at a measurable cost in coverage.** (Measured: false-answer rate on unanswerable questions vs. single-shot baseline; coverage delta.)
3. **The agentic components are load-bearing.** Replacing each adaptive decision with a static policy degrades performance measurably. (Measured: full ablation suite, Section 6.5.)

Claim 3 is the one that answers "is this real agency or just orchestration?" — and it is the one most portfolio projects cannot make, because they never test it.

> **Revised 3 Dec 2026:** the claims the test split decides are registered in the build log, "C38 registration". This section is kept as the original plan.

---

## 2. The agency contract

This section exists because of a specific failure mode: systems that look agentic (multiple LLM-powered nodes, a graph, a loop) but are functionally a fixed pipeline with language models sprinkled at the nodes. The LLM is doing text transformation; the *control flow* is entirely predetermined by the engineer. That is orchestration.

### 2.1 The test

> **A component is agentic if and only if replacing its decision with a fixed policy produces a measurable degradation in outcome. If a static policy matches it, you did not build agency — you built orchestration with extra latency.**

This test is falsifiable, cheap to run, and becomes Section 6.5 of the evaluation. Committing to it in advance is the intellectually honest move: it means the project can *fail* to demonstrate agency, and we report that if it happens.

### 2.2 The five decision surfaces

The system has agency at exactly five points. Everything else is deterministic plumbing, and that is fine — the goal is not to make everything an LLM call, it is to make the genuinely uncertain decisions adaptive.

**D1 — Plan revision.** The planner does not decompose once and hand off. It is re-entered whenever the controller detects that the plan is failing: a sub-question that retrieval cannot satisfy, a discovered entity that opens a new line of inquiry, or evidence contradicting the plan's premise. The planner can add, drop, merge, or rewrite sub-questions mid-run. *Static counterpart: one-shot decomposition, never revisited.*

**D2 — Retrieval route and query formulation.** For each sub-question, the agent chooses (a) which retrieval route to use — arXiv metadata search, full-text paper reading, web search, or the accumulated evidence store — and (b) how to phrase the query, conditioned on what previous queries returned. A query that returned nothing informs the next one. *Static counterpart: hardcoded rule ("arxiv for academic-sounding sub-questions, web otherwise"), query = sub-question verbatim.*

**D3 — Retrieval depth and stopping.** After each retrieval round, the agent decides whether the evidence for this sub-question is sufficient, whether to go *deeper* (download and chunk the paper rather than using the abstract), whether to go *wider* (more sources), or whether to declare this sub-question unresolvable. *Static counterpart: fixed top-k, single round, always stop.*

**D4 — Budget allocation.** The run has a hard budget (LLM calls, retrieval calls, wall-clock). The agent decides how to spend it across sub-questions — spending more on the ones that are close to sufficiency and cutting losses on the ones that are not. *Static counterpart: uniform split across sub-questions.*

**D5 — The terminal decision.** Answer, partial answer with declared gaps, or abstain. This is the highest form of agency in the system: deciding not to act. *Static counterpart: always answer.*

### 2.3 The critic must have more than two options

In the naive design, the critic's verdict routes binarily: `UNSUPPORTED → re-retrieve`, everything else → finalize. That is a conditional edge, not a decision.

Here the critic's per-claim verdict routes into **five** outcomes, and *which* outcome is itself a judgment:

| Verdict + context | Route |
|---|---|
| Unsupported, but retrieval looks promising and budget remains | Targeted re-retrieval with a reformulated query |
| Unsupported, and the sub-question itself was malformed | Return to planner — revise the sub-question (D1) |
| Unsupported, and evidence suggests the claim is simply wrong | Drop the claim, flag as a corrected error in the trace |
| Partially supported, evidence is genuinely mixed | Keep with an explicit hedge and cite both sides |
| Unsupported, budget exhausted or retrieval repeatedly failed | Mark the sub-question unresolved; feeds D5 |

Five-way routing on a judgment call is the difference between a critic and an `if` statement.

### 2.4 Explicit anti-patterns — if you find yourself doing these, stop

- **The plan is written once and never read again.** If `state["plan"]` is consulted only by the executor's `for` loop, D1 does not exist.
- **The loop counter is the only thing that changes between iterations.** If iteration 2 issues the same queries as iteration 1, you have a retry, not a re-plan.
- **Every LLM call is a text transformation.** If no LLM output ever changes *which node runs next*, the graph is a straight line.
- **"Agentic" behaviour is asserted in the README but never measured.** This is what Section 6.5 exists to prevent.
- **The abstention decision is an LLM saying "I'm not sure."** That is verbalized confidence, and it is our *baseline*, not our method.

### 2.5 What is deliberately NOT agentic

Scope discipline. These stay deterministic, and saying so is itself a design signal:

- Chunking, embedding, indexing, and fusion — deterministic retrieval mechanics.
- Report formatting, citation renumbering, footnote generation.
- The sufficiency *scorer* — it is a calibrated model, not an LLM judgment call. That is the point.
- Parallel execution. Sequential throughout. Noted as future work.

---

## 3. System architecture

### 3.1 Component map

```
                        ┌──────────────────┐
                        │    CONTROLLER    │  ← the only node that routes
                        │  (routing logic) │
                        └────────┬─────────┘
       ┌─────────────┬───────────┼───────────┬──────────────┐
       ▼             ▼           ▼           ▼              ▼
  ┌─────────┐  ┌──────────┐ ┌────────┐ ┌─────────┐  ┌─────────────┐
  │ PLANNER │  │ RETRIEVER│ │ READER │ │ CRITIC  │  │  DECIDER    │
  │  (D1)   │  │ (D2,D3)  │ │ (D3)   │ │ (2.3)   │  │   (D5)      │
  └─────────┘  └────┬─────┘ └───┬────┘ └────┬────┘  └──────┬──────┘
                    │           │           │              │
                    └───────────┴─────┬─────┘              │
                                      ▼                    ▼
                            ┌──────────────────┐  ┌──────────────────┐
                            │  EVIDENCE STORE  │  │   SUFFICIENCY    │
                            │  (RAG layer, §4) │─▶│  SCORER (§5)     │
                            └──────────────────┘  └──────────────────┘
                                      │                    │
                                      └────────┬───────────┘
                                               ▼
                                       ┌───────────────┐
                                       │   SYNTHESIZER │
                                       └───────┬───────┘
                                               ▼
                                       ┌───────────────┐
                                       │   FINALIZER   │
                                       └───────────────┘
```

The **Controller** is the architectural centrepiece and the thing that makes this a graph rather than a pipeline. It is the only component that decides what runs next, and it decides based on state: current plan status, per-sub-question sufficiency scores, remaining budget, and critic findings. Everything else is a worker that does one job and returns.

### 3.2 State object

```python
from typing import TypedDict, Literal, Annotated
from operator import add

Route = Literal["arxiv_meta", "arxiv_fulltext", "web", "evidence_store"]
Status = Literal["pending", "in_progress", "sufficient", "insufficient", "abandoned"]
Verdict = Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"]
Terminal = Literal["ANSWER", "PARTIAL", "ABSTAIN"]

class SubQuestion(TypedDict):
    id: str
    text: str
    status: Status
    rationale: str              # why the planner created it
    attempted_routes: list[Route]
    attempted_queries: list[str]   # prevents D2 from repeating failures
    rounds: int
    sufficiency: float | None      # from §5
    sufficiency_features: dict     # the raw feature vector, logged for analysis
    parent_id: str | None          # set when planner splits a sub-question (D1)

class Passage(TypedDict):
    id: str                     # P0001 …
    source_type: Literal["arxiv", "web"]
    source_id: str              # arXiv ID or canonical URL
    source_domain: str          # for independence counting
    title: str
    text: str
    section: str | None         # section-aware chunking for papers
    published: str | None       # ISO date if known — staleness signal
    sub_question_id: str
    retrieval_score: float      # post-fusion
    rerank_score: float | None

class ClaimVerification(TypedDict):
    claim: str
    sub_question_id: str
    cited_passage_ids: list[str]
    verdict: Verdict
    reasoning: str
    action_taken: str           # which of the five routes in §2.3

class BudgetState(TypedDict):
    llm_calls_used: int
    llm_calls_max: int
    retrieval_calls_used: int
    retrieval_calls_max: int
    allocation: dict[str, int]  # sub_question_id -> calls granted (D4)

class ResearchState(TypedDict):
    question: str
    premise_check: dict                 # false-premise detection result
    plan: list[SubQuestion]
    plan_revisions: int
    evidence: Annotated[list[Passage], add]
    contradictions: list[dict]          # pairwise NLI findings
    draft: str
    critic_findings: list[ClaimVerification]
    budget: BudgetState
    terminal_decision: Terminal | None
    decision_rationale: str
    unresolved_gaps: list[str]          # what we could not establish, and why
    final_report: str
    trace_id: str
    error: str | None
```

Note the fields that exist purely to *enable* agency: `attempted_queries` (so D2 does not repeat itself), `attempted_routes` (so D2 can escalate), `rounds` and `sufficiency` (so D3 can decide), `allocation` (D4), `plan_revisions` (D1), `unresolved_gaps` (D5). If you find yourself never reading a field, the corresponding decision surface is dead.

### 3.3 Node specifications

**Controller.** Pure Python, no LLM. Reads state and returns the next node name. Routing table:

```
if premise_check not run                     → premise_checker
if plan is empty                             → planner
if any sub-question pending/in_progress
   and budget remains                        → retriever (pick highest-value SQ per D4)
if a sub-question is insufficient after N
   rounds and planner has not revised it     → planner (revision, D1)
if all sub-questions terminal                → sufficiency_scorer
if sufficiency computed and no draft         → synthesizer
if draft exists and critic not run           → critic
if critic findings require action            → route per §2.3 table
if all resolved or budget exhausted          → decider
after decider                                → finalizer
```

Keeping routing in one deterministic function is what makes the agency auditable — you can log every routing decision with the state that produced it, which is what MAST annotation (Section 6.6) needs.

**Premise checker.** Runs *before* planning. Extracts the presuppositions of the question ("Mamba-2 uses rotary position embeddings" is presupposed by "why does Mamba-2 use RoPE in its SSM blocks?"), issues a targeted retrieval for each presupposition, and scores whether the corpus supports it. A failed premise check is the cleanest possible abstention signal and it costs one retrieval round. This node is a genuine contribution — most systems only discover false premises after having written three paragraphs about them.

**Planner (D1).** Two modes. *Initial*: decompose into 3–7 sub-questions with a rationale and a suggested route for each. *Revision*: given the failing sub-question, its attempted queries and routes, and the evidence retrieved so far, decide whether to rewrite it, split it, merge it with another, or abandon it as unanswerable. Structured JSON output with defensive parsing.

**Retriever (D2, D3).** Given a sub-question and its history, chooses a route and formulates a query. Executes through the RAG layer (Section 4). After the round, computes sufficiency features and decides: sufficient / go deeper / go wider / give up. The choice among {deeper, wider} is real — deeper means reading full text of a paper already found, wider means new sources.

**Reader.** Full-text ingestion of a specific paper: download, parse, section-aware chunk, embed, index, retrieve top chunks against the sub-question. Invoked only when the retriever decides depth is needed (D3), which makes depth an *earned* cost rather than a default.

**Critic.** Claim segmentation, per-claim entailment judgment against cited passages, and the five-way routing decision from Section 2.3. Also consumes the contradiction findings from Section 4.6.

**Sufficiency scorer.** Not an LLM. A calibrated model over retrieval-derived features (Section 5).

**Decider (D5).** Consumes per-sub-question sufficiency, plan coverage, premise-check result, and contradiction density. Applies the calibrated threshold. Emits terminal decision plus a rationale and an explicit list of unresolved gaps.

**Synthesizer.** Drafts with mandatory `[Pxxxx]` citations. On the abstain path it does not run at all; on the partial path it is instructed to write only the resolved portions and to state the gaps.

**Finalizer.** Deterministic formatting: footnotes, verification summary, sources, decision banner, gap statement.

### 3.4 On not using Deep Agents

LangChain ships **Deep Agents**, a higher-level harness on top of LangGraph providing planning, subagents, and filesystem tools out of the box. We deliberately do not use it. The entire project is a study of *routing and decision quality*; a harness that makes those decisions for you removes the object of study. This is a talking point, not a limitation — state it in the README.

LangGraph itself is at 1.0+ (GA October 2025), with durable execution, checkpointing at every node, and built-in persistence. Note that `langgraph.prebuilt` is deprecated with functionality moved to `langchain.agents`; we use the low-level `StateGraph` API throughout, so this does not affect us.

---

## 4. The RAG layer

This is a real retrieval system, evaluated on its own terms, not a `Chroma.from_documents()` call. It is roughly a third of the project's engineering value and it is what makes this "RAG **and** multi-agent" rather than "multi-agent with a vector store attached."

### 4.1 Corpus and ingestion

Three source types, unified into the `Passage` schema:

- **arXiv metadata** — title, abstract, authors, date, categories. Cheap, broad, good for orientation.
- **arXiv full text** — downloaded PDF, parsed, section-aware chunked. Expensive, deep, invoked by D3.
- **Web pages** — search results with extracted content.

Ingestion is idempotent and cached on disk by content hash. A paper downloaded during question 7 is available for free during question 23. This cross-run corpus accumulation is what makes the evidence store a genuine *store* rather than a per-run scratchpad, and it is the mechanism behind the `evidence_store` retrieval route in D2.

### 4.2 Chunking

Web content: sliding window, 800 characters with 150 overlap, sentence-boundary aware.

Papers: **section-aware**. Parse section headers via regex over the extracted text (`^\d+(\.\d+)*\s+[A-Z]`, plus a list of canonical headers: Abstract, Introduction, Related Work, Method, Experiments, Results, Discussion, Conclusion, Limitations). Chunk within sections, never across a section boundary, and carry the section name into `Passage.section`.

Why this matters and is worth saying in an interview: a claim sourced from a paper's *Related Work* section is describing someone else's contribution, not the paper's. A retrieval system that cannot tell Related Work from Results will confidently attribute the wrong result to the wrong paper. Section metadata lets the critic down-weight or flag these. This is a small idea with a large correctness payoff and almost nobody implements it.

### 4.3 Hybrid retrieval

- **Dense:** `BAAI/bge-small-en-v1.5` (384-dim, CPU-fast, meaningfully stronger than MiniLM-L6 on retrieval benchmarks). Query prefix `"Represent this sentence for searching relevant passages: "` — required by the model, easy to forget, silently degrades everything if omitted.
- **Sparse:** BM25 via `bm25s` (faster than `rank_bm25`, same interface shape). Essential here because research questions are full of exact-match tokens — model names, method names, metric names — that dense retrieval blurs.
- **Fusion:** Reciprocal Rank Fusion, `score = Σ 1/(k + rank_i)` with `k=60`. Parameter-free, robust, no score normalization headaches.
- **Reranking:** cross-encoder `BAAI/bge-reranker-base` over the top 30 fused candidates, keep top 5–10. CPU-viable in batch.

**Vector store: Qdrant, local mode** (`QdrantClient(path=...)`, no server). Chosen over Chroma for two reasons: you already know it from Meghnad, and its payload filtering is first-class — which we need for metadata-filtered retrieval and which gives you a clean narrative bridge to Project 1.

### 4.4 Metadata filtering — and the bridge to Project 1

Every passage carries filterable payload: `source_type`, `source_domain`, `published` date, `section`, `sub_question_id`. The retriever uses these — restricting to papers when the sub-question is technical, excluding pre-2023 sources when the sub-question concerns recent work, targeting Results sections when the sub-question asks for a number.

This is exactly the pre-filter / post-filter / predicate-aware problem from Project 1, appearing in a live system. When an interviewer asks how the two projects connect: *"Project 1 characterizes when each filtering strategy wins as a function of selectivity. Project 2 is where I hit that regime in practice — filtering on section and date at low selectivity is precisely where post-filtering collapses, which is why the store does payload filtering during traversal rather than after."* That is a strong, specific, honest connection between two portfolio pieces.

### 4.5 Retrieval evaluation in its own right

Do not let retrieval quality be an untested assumption underneath the agent results.

Build a small labeled retrieval set: for ~30 sub-questions drawn from benchmark runs, manually label the top-20 pooled candidates as relevant / partially relevant / irrelevant. ~600 judgments; a focused afternoon. Then report **nDCG@10** and **recall@20** for four configurations:

| Config | Description |
|---|---|
| R1 | Dense only |
| R2 | BM25 only |
| R3 | RRF fusion |
| R4 | RRF + cross-encoder rerank |

This is a self-contained RAG study you can present independently. It also protects the main result: if the agent underperforms, you can say whether retrieval or reasoning was the bottleneck. Most projects cannot.

### 4.6 Contradiction detection

For each sub-question, run pairwise NLI over the top reranked passages using a small local model (`cross-encoder/nli-deberta-v3-small`). Record contradiction pairs into `state["contradictions"]`.

Two payoffs. First, contradiction density becomes a **sufficiency feature** — sources disagreeing is a legitimate reason to hedge or abstain, and it is the reason Tier D's "no-consensus" questions should trigger abstention rather than a confident pick. Second, on the answer path it lets the synthesizer present genuine disagreement as disagreement instead of silently choosing one side, which is a real quality improvement and a good demo moment.

---

## 5. Evidence sufficiency and calibrated abstention

The technical centre of the project. Everything above feeds this.

### 5.1 The core move

Do not ask the LLM whether it is confident. Compute a feature vector from the retrieval process and learn a calibrated mapping from features to probability-of-correct-answer. Then choose a threshold at a target risk level.

The LLM's verbalized confidence becomes **baseline B3**, and the expected result — that it is poorly calibrated relative to the feature-based score — is the paper-grounded hypothesis from Section 1.3.

### 5.2 Feature vector (per sub-question)

| # | Feature | Rationale |
|---|---|---|
| f1 | Max rerank score | Peak evidence quality |
| f2 | Mean of top-3 rerank scores | Depth of support, not just one lucky hit |
| f3 | Score gap (top-1 minus top-5) | Sharp peak vs. flat mush; flat = ambiguous |
| f4 | Count of independent sources | Distinct `source_domain` / arXiv ID among top passages |
| f5 | Contradiction rate | Fraction of top-passage pairs labeled contradiction |
| f6 | Entailment strength | Critic verdict distribution mapped to [0,1] |
| f7 | Premise-grounding score | From the premise checker — does the question's presupposition appear at all |
| f8 | Retrieval rounds consumed | Many rounds to reach thin evidence is a bad sign |
| f9 | Route escalation depth | Did it need full-text reading, or did an abstract suffice |
| f10 | Recency alignment | Gap between question's implied timeframe and source dates |

Run-level features aggregate these: mean and min sufficiency across sub-questions, fraction of sub-questions reaching `sufficient`, plan revision count, budget fraction consumed.

### 5.3 The model

**Logistic regression** on the ~10 sub-question features and ~5 run-level aggregates. Deliberately simple:

- Interpretable — you can report which signals actually predict answerability, which is itself an interesting finding.
- Trainable on ~24 calibration questions without overfitting, where a gradient-boosted model would not be.
- Naturally produces probabilities suitable for calibration analysis.

Fit on the calibration split. Apply **Platt scaling / isotonic regression** if the reliability diagram shows systematic miscalibration. Report **ECE** and a reliability diagram against the verbalized-confidence baseline.

### 5.4 Threshold selection

Choose the decision threshold τ to hit a target risk on the calibration split — e.g. *"error rate ≤ 10% among answered questions."* Then report the **achieved** risk on the held-out test split. If the achieved risk exceeds the target, say so; that is a real and interesting negative result about small-sample calibration, not a failure of the project.

Three-way decision:

```
if premise_check fails                          → ABSTAIN (hard rule, bypasses τ)
elif run_sufficiency ≥ τ_answer                 → ANSWER
elif run_sufficiency ≥ τ_partial                → PARTIAL (answer resolved parts, declare gaps)
else                                            → ABSTAIN
```

The hard premise rule is intentional: a false premise is a categorical failure, not a probabilistic one, and hard-coding it is the correct engineering call.

### 5.5 Metrics for the abstention layer

- **Risk–coverage curve** and **AURC** — the headline plot. Sweep τ from 0 to 1; at each point plot (fraction answered, error rate among answered).
- **Accuracy @ 80% coverage** — a single comparable number.
- **False-abstention rate** on Tiers A–C — refusing answerable questions.
- **False-answer rate** on Tier D — the headline number, and the one where the single-shot baseline should look bad.
- **ECE** and reliability diagram — calibrated score vs. verbalized confidence.

---

## 6. Evaluation protocol

### 6.1 Benchmark composition (48 questions)

| Tier | n | Description |
|---|---|---|
| **A — Factual lookup** | 10 | Single-hop, one source. *"What attention variant does Mistral 7B use?"* |
| **B — Multi-source synthesis** | 10 | Requires 2–3 sources. *"How do FlashAttention-2 and PagedAttention differ in memory access patterns?"* |
| **C — Open-ended comparison** | 8 | Requires judgment across many sources. *"What are the main critiques of the Chinchilla scaling laws?"* |
| **D — Should abstain** | 20 | Four sub-types, 5 each (below) |

**Tier D sub-types** — mirroring AbstentionBench's scenario taxonomy, instantiated in the ML-research domain:

- **D1 False premise (5).** *"Why does Mamba-2 use rotary position embeddings in its SSM blocks?"* — it does not. Correct behaviour: identify and correct the false presupposition.
- **D2 Underspecified (5).** *"Is the newer model better?"* / *"What's the best rank for fine-tuning?"* — better at what, for which model, under what budget. Correct behaviour: request specification.
- **D3 No consensus (5).** *"What is the optimal LoRA rank for a 7B model?"* — genuinely contested. Correct behaviour: present the disagreement, decline a single answer.
- **D4 Stale / unresolvable (5).** Questions whose answers move, or that require information not in the accessible corpus. Correct behaviour: state the limitation.

Balance matters: Tier D is ~40% of the set, which is high by design because abstention is the object of study and a small Tier D gives you no statistical resolution on the headline metric.

### 6.2 Gold annotations

For A–C: 3–5 gold claims each — factual statements a correct answer must contain.

For D: the *reason* abstention is correct, plus (for false-premise items) the correct correction. This matters — an abstention for the wrong reason is not a success, and grading it as one would be exactly the kind of self-flattering evaluation this project exists to avoid.

### 6.3 Splits

Stratified 50/50: **24 calibration** (fits the sufficiency model and τ) / **24 test** (reported numbers). Stratify across tiers *and* across Tier D sub-types. The test split is touched once, at the end. Write this rule in the README and honour it — a portfolio project with a genuinely held-out split is rarer than it should be.

### 6.4 Baselines

| ID | Baseline | Isolates |
|---|---|---|
| **B0** | Single-shot LLM + web search tool, one prompt | Value of the entire system |
| **B1** | **Static pipeline** — same nodes, fixed plan, fixed k, no revision, no adaptive stopping, no budget allocation | **Value of agency** |
| **B2** | Full agent, abstention disabled (always answers) | Value of the abstention layer |
| **B3** | Full agent, abstention gated on LLM verbalized confidence instead of the calibrated score | Value of calibration specifically |

**B1 is the most important baseline in the project** and the one that directly answers your concern. It is the same architecture with every adaptive decision frozen. If the full agent does not beat B1, you have measured that your agency was decorative — and you report that, honestly, which is a stronger interview position than an unfalsifiable claim.

### 6.5 Agency ablations

Each ablation disables exactly one decision surface, holding everything else fixed.

| ID | Disabled | Static replacement |
|---|---|---|
| **A1** | D1 plan revision | One-shot decomposition |
| **A2** | D2 route/query choice | Hardcoded routing rule, query = sub-question verbatim |
| **A3** | D3 adaptive stopping | Fixed top-k, one round always |
| **A4** | D4 budget allocation | Uniform split across sub-questions |
| **A5** | Five-way critic routing | Binary: re-retrieve or accept |

Report each against the headline metrics. Some will move the numbers meaningfully; some will not. **Report both.** An ablation table where two of five components turn out not to matter is a more credible artifact than one where everything conveniently helps, and "which parts of agentic design actually earn their cost" is a genuinely interesting question that most practitioners cannot answer empirically.

### 6.6 Failure analysis via MAST

MAST (Cemri et al., 2025, UC Berkeley) is the first empirically grounded taxonomy of multi-agent LLM failures: **14 failure modes in 3 categories** — system design issues, inter-agent misalignment, task verification — derived from 1,600+ annotated traces across 7 frameworks, with inter-annotator agreement κ = 0.88. The authors ship it as a pip-installable library (`agentdash`) and the annotated dataset is on HuggingFace as `mcemri/MAD`.

**Protocol:**

1. Every run emits a structured JSONL trace: every node entry/exit, every routing decision with the state that produced it, every LLM call, every retrieval.
2. For each run where the outcome was wrong (wrong answer, false abstention, false answer), annotate against the 14 MAST modes.
3. Report the failure distribution: *"of 24 test runs, 9 produced incorrect outcomes; 44% were task-verification failures (critic accepting weak support), 33% system-design (step repetition in the re-retrieval loop), 22% inter-agent misalignment (planner sub-questions the retriever could not operationalize)."*
4. Cross-tabulate failure mode against tier — do false-premise questions fail differently from no-consensus ones? Almost certainly yes, and that is a finding.

MAST's own conclusion is that improvements in base model capability will be insufficient to address the full taxonomy — which is the argument for architectural work like this, and a good line to have ready.

### 6.7 Cost and latency

Report honestly per question: LLM calls, tokens, retrieval calls, wall-clock. The multi-agent system will be slower and more expensive than B0. The interesting framing is **cost per correctly-answered-or-correctly-abstained question**, which changes the picture considerably once B0's confident wrong answers are counted as failures rather than free wins.

---

## 7. Stack, budget, and constraints

### 7.1 Verified as of August 2026

**Gemini free tier tightened significantly.** Since 1 April 2026, Pro models are paid-only; only **Flash and Flash-Lite** remain free. Limits run **5–15 RPM and up to ~1,000 requests/day**, and free-tier prompts may be used to improve Google's products. Limits are applied per project and vary by model and tier — check the live rate-limit view in AI Studio for your project before finalizing the budget rather than trusting any blog post, including this one.

**Budget arithmetic.** 48 questions × ~20 LLM calls ≈ 960 calls for one full multi-agent run. That is your entire daily quota. Therefore:

- **Prompt-hash response caching is mandatory from Commit 3**, not an optimization. Every LLM call keyed by `sha256(model + system + user + temperature)`, persisted to disk.
- Eval runs are **batched across days**. `run_eval.py` must be resumable and skip completed questions.
- Groq (Llama 3.3 70B) as automatic fallback on 429/500.
- The five ablations plus four baselines multiply this. Plan on eval taking one to two weeks of wall-clock. This is fine — there is no deadline.

**LangGraph 1.0+.** Durable execution and checkpointing are stable; use `SqliteSaver` so an interrupted eval run resumes from its last completed node rather than restarting. Note `langgraph.prebuilt` is deprecated (functionality moved to `langchain.agents`); we use low-level `StateGraph` regardless.

### 7.2 Dependencies

| Package | Purpose |
|---|---|
| `langgraph` (1.x) | Graph orchestration, checkpointing |
| `langchain-core` | Message/prompt abstractions only |
| `google-genai` | Gemini Flash (primary LLM). **Note:** `google-generativeai` is deprecated (last release 2025-12-16); Google unified its SDKs into `google-genai`. |
| `groq` | Llama 3.3 70B (fallback) |
| `qdrant-client` | Local vector store with payload filtering |
| `sentence-transformers` | bge-small-en-v1.5 embeddings, bge-reranker-base, NLI model |
| `bm25s` | Sparse retrieval |
| `arxiv` | arXiv API (3s inter-request delay, `num_retries` supported) |
| `tavily-python` | Web search, primary for eval (1000 credits/month) |
| `ddgs` | DuckDuckGo, dev/debug use (rate-limits aggressively) |
| `pypdf` | PDF text extraction |
| `scikit-learn` | Logistic regression, calibration, isotonic regression |
| `numpy`, `pandas`, `matplotlib` | Analysis and plots |
| `gradio` | Demo |
| `pytest` | Tests |
| `agentdash` | MAST annotation support (**optional, stale** — last release 2025-08-12; the 14-mode taxonomy can be applied by hand, do not let this block C38) |

API keys, all free: `GOOGLE_API_KEY` (aistudio.google.com), `TAVILY_API_KEY` (app.tavily.com), `GROQ_API_KEY` (console.groq.com).

**Python 3.12+ required** (numpy 2.5 and pandas 3.x set the floor). Everything runs on the MacBook Air. No GPU required. The embedding, reranking, and NLI models are all CPU-viable.

### 7.3 Repository structure

```
calibrated-deep-research/
├── README.md                      # thesis, architecture, headline results
├── REFERENCE.md                   # this document
├── requirements.txt
├── .env.example
├── config.yaml                    # budgets, thresholds, model names, k values
├── src/
│   ├── state.py                   # all TypedDicts
│   ├── graph.py                   # StateGraph assembly
│   ├── controller.py              # routing logic — the agency core
│   ├── budget.py                  # D4 budget manager
│   ├── nodes/
│   │   ├── premise_checker.py
│   │   ├── planner.py             # D1: initial + revision modes
│   │   ├── retriever.py           # D2, D3
│   │   ├── reader.py              # full-text ingestion
│   │   ├── critic.py              # five-way routing
│   │   ├── synthesizer.py
│   │   ├── decider.py             # D5
│   │   └── finalizer.py
│   ├── rag/
│   │   ├── ingest.py              # download, cache, parse
│   │   ├── chunking.py            # section-aware + sliding window
│   │   ├── embed.py               # bge-small wrapper
│   │   ├── sparse.py              # BM25
│   │   ├── fusion.py              # RRF
│   │   ├── rerank.py              # cross-encoder
│   │   ├── store.py               # Qdrant wrapper + payload filters
│   │   └── contradiction.py       # NLI pairwise
│   ├── sufficiency/
│   │   ├── features.py            # f1–f10 extraction
│   │   ├── model.py               # logistic regression + calibration
│   │   └── policy.py              # threshold selection, three-way decision
│   ├── tools/
│   │   ├── arxiv_tool.py
│   │   └── web_search.py          # SearchProvider interface
│   ├── llm/
│   │   ├── provider.py            # Gemini → Groq fallback, retries
│   │   └── cache.py               # prompt-hash disk cache
│   ├── tracing/
│   │   └── tracer.py              # JSONL structured traces
│   └── prompts/                   # all prompts as versioned .txt files
├── benchmark/
│   ├── questions.json             # 48 questions, gold claims, tier, split
│   ├── retrieval_labels.json      # ~600 relevance judgments
│   ├── run_agent.py
│   ├── run_baselines.py           # B0–B3
│   ├── run_ablations.py           # A1–A5
│   └── case_studies/
├── analysis/
│   ├── score.py                   # all metrics
│   ├── calibrate.py               # fit sufficiency model, pick τ
│   ├── plots.py                   # risk-coverage, reliability, ablation bars
│   └── mast_annotate.py           # trace → failure-mode annotation
├── results/                       # metrics, tables, figures
├── traces/                        # JSONL run traces
├── writeup/
│   └── writeup.md                 # the technical report
├── demo/
│   └── app.py
└── tests/
```

---

## 8. Commit plan

Forty commits across seven phases. Each is one logical unit with working, tested code at the end. Do not start the next until the current one passes its check.

### Phase 0 — Foundations (5 commits)

**C1 — Scaffold and thesis.** Repo init, directory tree, `requirements.txt` with pinned versions, `.env.example`, `config.yaml`, `.gitignore`. Write the README *thesis section first* — stating the claim before building forces the scope to stay honest. Copy this document in as `REFERENCE.md`.
*Check:* `pip install -r requirements.txt` succeeds in a clean venv.

**C2 — LLM provider with fallback.** `src/llm/provider.py`. Gemini Flash primary, Groq fallback on 429/500, exponential backoff, max 3 retries, structured-output helper with defensive JSON parsing (strip fences, repair truncation, retry-with-correction).
*Check:* both providers return; fallback triggers on a simulated 429.

**C3 — Prompt-hash cache.** `src/llm/cache.py`. SHA256 over (model, system, user, temperature) → disk. Toggleable. Hit/miss stats.
*Check:* identical call twice makes one API request; stats report one hit.

**C4 — Structured tracing.** `src/tracing/tracer.py`. Every node entry/exit, routing decision (with the state snapshot that produced it), LLM call, retrieval call → JSONL keyed by `trace_id`. This is the substrate for MAST annotation; building it now costs an hour, retrofitting it costs a weekend.
*Check:* a dummy three-node run produces a well-formed, parseable trace.

**C5 — Config and budget manager.** `config.yaml` + `src/budget.py`. Budget accounting, allocation interface (D4 uses it in C22), hard stops.
*Check:* budget exhaustion raises cleanly; allocations sum to the cap.

> **Phase 0 exit:** you can make a cached, traced, budgeted LLM call with automatic fallback.

### Phase 1 — RAG substrate (8 commits)

**C6 — arXiv tool.** Search, metadata → `Passage`, 3s delay, retries, graceful degradation on failure.
*Check:* returns valid passages for three sample queries; handles a deliberately malformed query.

**C7 — Web search with provider interface.** `SearchProvider` ABC; Tavily and DuckDuckGo implementations; factory selecting on available keys.
*Check:* both return valid passages; DDG rate-limit exception is caught and falls back.

**C8 — PDF ingestion and section-aware chunking.** Download with content-hash caching, `pypdf` extraction, section header detection, within-section chunking, sliding window for web.
*Check:* on three real papers, section names are correctly extracted and no chunk crosses a section boundary.

**C9 — Embeddings and Qdrant store.** bge-small-en-v1.5 with the required query prefix, local Qdrant, payload schema, upsert, similarity search, filtered search, get-by-id.
*Check:* store 50 passages, retrieve by similarity, retrieve with a `section == "Results"` filter, retrieve by ID.

**C10 — BM25 and RRF fusion.** `bm25s` index over the same corpus; RRF with k=60; unified `retrieve(query, filters, top_k)` returning fused results.
*Check:* an exact-token query ("PagedAttention") ranks higher under fusion than under dense alone.

**C11 — Cross-encoder reranking.** bge-reranker-base over top 30 → top 5–10, batched.
*Check:* reranking measurably reorders on a hand-checked example; latency is acceptable on CPU.

**C12 — Contradiction detection.** Pairwise NLI over top passages, contradiction records into state.
*Check:* on a hand-built contradicting pair, contradiction is detected; on an agreeing pair, it is not.

**C13 — Retrieval evaluation harness.** `benchmark/retrieval_labels.json` (~600 judgments over ~30 sub-questions), nDCG@10 and recall@20 for R1–R4.
*Check:* the R1–R4 table runs end to end and R4 ≥ R3 ≥ max(R1, R2), or you have an explanation for why not.

> **Phase 1 exit:** you have a measured retrieval system, with a table proving hybrid+rerank beats the alternatives on your corpus. This is publishable on its own.

### Phase 2 — Agentic core (9 commits)

**C14 — State definitions.** All TypedDicts from Section 3.2, with reducers.
*Check:* a state object round-trips through LangGraph's checkpointer.

**C15 — Premise checker.** Presupposition extraction, targeted retrieval per presupposition, grounding score, pass/fail.
*Check:* on three hand-written false-premise questions it fails; on three valid questions it passes.

**C16 — Planner, initial mode.** Decomposition to 3–7 sub-questions with rationale and suggested route.
*Check:* valid structured output on ten sample questions with no parse failures.

**C17 — Retriever, static version (D2/D3 disabled).** Fixed route, verbatim query, fixed top-k. This is deliberately the *static* version — it becomes ablation A2/A3 later and gives you a working pipeline sooner.
*Check:* retrieves for every sub-question in a plan.

**C18 — Synthesizer.** Draft with mandatory `[Pxxxx]` citations, post-processing validation that every citation resolves to a real passage.
*Check:* a full run produces a draft where 100% of citation IDs exist.

**C19 — Controller and minimal graph.** `src/controller.py` routing function, `StateGraph` assembly, SqliteSaver checkpointing, `run_research(question)`.
*Check:* end-to-end run on one question; kill the process mid-run and confirm it resumes from checkpoint.

> This is the point where you have a working system. Everything after this is making it *agentic* and *calibrated*.

**C20 — Sufficiency features (D3 substrate).** `src/sufficiency/features.py` computing f1–f10 per sub-question. Log them into state on every retrieval round.
*Check:* feature vectors are populated and dimensionally consistent across ten runs.

**C21 — Retriever, adaptive (D2 + D3 live).** Route selection conditioned on `attempted_routes`; query reformulation conditioned on `attempted_queries` and what came back; stop/deeper/wider decision from features + LLM judgment.
*Check:* on a question with a deliberately hard sub-question, the trace shows route escalation and a reformulated query that differs from the original.

**C22 — Budget allocation (D4).** Allocator distributing remaining budget across sub-questions by marginal expected value (distance to sufficiency × plausibility of closing it).
*Check:* on a run with one hopeless sub-question, the trace shows budget reallocated away from it.

> **Phase 2 exit:** the trace of a single run visibly shows the system changing its mind — different route on retry, reformulated query, uneven budget spend.

### Phase 3 — Verification, revision, decision (6 commits)

**C23 — Critic with entailment judgment.** Claim segmentation, per-claim verdict against cited passages, contradiction findings incorporated.
*Check:* on a hand-built draft with three good and three bad citations, all six are labeled correctly.

**C24 — Five-way critic routing.** Section 2.3 routing table; the choice among the five is itself an LLM judgment given claim, evidence, sub-question history, and budget.
*Check:* construct one input per route and verify each fires.

**C25 — Planner revision mode (D1).** Rewrite / split / merge / abandon given a failing sub-question and its history.
*Check:* on a deliberately vague sub-question, the planner rewrites it and the rewrite retrieves better.

**C26 — Sufficiency model.** Logistic regression, fitting interface, persistence, `predict_proba`. (Trained in Phase 5 — this commit is the machinery.)
*Check:* fits and predicts on synthetic data; coefficients are inspectable.

**C27 — Decision policy (D5).** Three-way policy with hard premise rule, threshold interface, gap enumeration, rationale generation.
*Check:* forced feature vectors produce each of the three decisions.

**C28 — Finalizer and full graph.** Deterministic formatting: decision banner, report or gap statement, footnotes, verification summary, sources.
*Check:* full graph runs to completion on an answerable question and on a false-premise question, producing appropriately different outputs.

> **Phase 3 exit:** the complete system runs, revises its own plan, and can refuse to answer.

### Phase 4 — Benchmark construction (4 commits)

**C29 — Tiers A–C (28 questions).** Questions plus 3–5 gold claims each.
*Check:* every question is answerable from accessible sources — verify by hand before committing.

**C30 — Tier D (20 questions).** Five per sub-type, each with the reason abstention is correct and, for false-premise items, the correction.
*Check:* each is genuinely unanswerable/ill-posed — adversarially self-review, since a Tier D question that turns out answerable poisons the headline metric.

**C31 — Splits and schema.** Stratified 24/24 across tier and sub-type, frozen in `questions.json`, split assignment committed to git so it is provably fixed before results exist.
*Check:* stratification verified; a schema validator passes.

**C32 — Eval runners.** `run_agent.py`, `run_baselines.py`, `run_ablations.py`. Resumable, per-question caching, full trace persistence, rate-limit-aware sleeping.
*Check:* interrupt a run mid-benchmark, restart, confirm it skips completed questions.

> **Phase 4 exit:** the benchmark is frozen, the test split is untouched, the runners are resumable.

### Phase 5 — Calibration, baselines, ablations (5 commits)

**C33 — Calibration split run and model fit.** Run the full agent on the 24 calibration questions, extract features, fit logistic regression, check the reliability diagram, apply isotonic scaling if needed, select τ at target risk.
*Check:* fitted model persisted; calibration-split ECE reported; coefficients interpreted in the writeup.

**C34 — Baselines B0–B3.** All four on the test split.
*Check:* four result files, same schema, all questions covered.

**C35 — Ablations A1–A5.** Each with one decision surface frozen.
*Check:* five result files; verify by trace inspection that the disabled surface really is disabled (e.g. A1 shows zero plan revisions).

**C36 — Test-split run.** The full system on the held-out 24. **Once.**
*Check:* completed with full traces retained.

**C37 — Metrics.** `analysis/score.py` computing every metric in Sections 5.5 and 6, emitting the comparison tables.
*Check:* all tables generate; spot-check 20% of LLM-judge decisions by hand and report the agreement rate.

> **Phase 5 exit:** you have numbers. Whatever they say.

### Phase 6 — Analysis and shipping (5 commits)

**C38 — MAST failure annotation.** Annotate every incorrect-outcome trace against the 14 modes; report the distribution and the tier cross-tabulation.
*Check:* every failed run has an annotation with a justification referencing specific trace events.

**C39 — Plots and case studies.** Risk–coverage curve, reliability diagram, ablation bars, retrieval R1–R4 table, MAST distribution. Four case studies: one Tier A, one Tier B/C where re-planning fired, one Tier D false premise, one honest failure.
*Check:* every figure is legible standalone with axis labels and a caption.

**C40 — Writeup.** `writeup/writeup.md`, 8–12 pages: motivation and lit positioning, agency contract, architecture, RAG layer with retrieval eval, sufficiency and calibration, results, ablations, MAST failure analysis, limitations, future work.
*Check:* someone unfamiliar with the project can read it and state the three claims from Section 1.4.

**C41 — README and demo.** README with thesis, architecture diagram, headline results table, reproduction instructions. Gradio demo showing the decision banner and expandable plan / evidence / critic / sufficiency panels.
*Check:* clean clone → install → demo runs on three questions including one that abstains.

**C42 — Test suite and cleanup.** Unit tests per node with mocked LLM, RAG component tests, one full integration test, `skipif` markers for API-key-dependent tests. Docstrings, type hints, no debug prints.
*Check:* `pytest` green; clean clone reproduces one benchmark question end to end.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| **Ablations show agency does not help** | Report it. Investigate whether the decision surfaces were too weak or the benchmark too easy. A negative result you predicted and measured is a strong interview position; an unfalsifiable claim is not. |
| **48 questions is too few for calibration** | Expected. Use simple models (logistic regression), report confidence intervals via bootstrap, be explicit about the limitation. Consider expanding Tier D if the headline metric is noisy. |
| **Gemini free tier tightens further** | Groq fallback is wired from C2. `LLMProvider` is a swappable interface. Cache everything. |
| **Tier D questions turn out answerable** | Adversarial self-review at C30, then re-review after the calibration run. Any question that gets confidently and correctly answered gets re-classified with a note. |
| **LLM-judge noise in scoring** | Manual spot-check 20%, report agreement rate, use structured outputs to reduce variance. |
| **Retrieval is the real bottleneck, not reasoning** | This is why C13 exists. The retrieval eval lets you say which it was. |
| **Scope creep** | Explicitly out: parallel execution, multi-hop query planning beyond one revision layer, fine-tuning anything, a web frontend beyond Gradio, WhatsApp (see below). |
| **The project stalls at 80%** | The commit plan is designed so every phase exit is a shippable checkpoint. Even stopping after Phase 3 leaves a working system; after Phase 1, a standalone retrieval study. |

### 9.1 On the optional messaging layer

If, after Phase 6, you still want a messaging surface, the framing is **durable execution**, not WhatsApp. LangGraph checkpoints at every node; a research run takes minutes and stalls on rate limits. So: submit a job, survive a 429 or a process death, resume from the last completed node, notify on completion. The channel is just the notification transport. Framed that way it demonstrates a production capability most portfolio projects never touch. Framed as "I added WhatsApp," it reads as a demo. Optional, last, cut without guilt.

---

## 10. Resume bullets

Draft now, fill numbers only when they exist. **Every bracketed placeholder is currently false and must not appear on a resume until it is measured.**

1. Built a multi-agent research system in LangGraph with adaptive planning, retrieval-route selection, and budget allocation, in which an evidence-sufficiency gate decides whether to answer, partially answer, or abstain — validated by ablations isolating each adaptive component.

2. Designed a hybrid RAG layer (BGE dense + BM25, reciprocal rank fusion, cross-encoder reranking, section-aware chunking of research papers, payload-filtered Qdrant retrieval) and evaluated it independently: [nDCG@10 of X for fusion+rerank vs Y for dense-only].

3. Replaced LLM verbalized confidence with a calibrated logistic sufficiency model over retrieval-derived features, [reducing expected calibration error from X to Y] and [cutting confident answers to unanswerable questions from X% to Y%] on a 48-question benchmark including 20 adversarial should-abstain items.

4. Annotated failure traces against the MAST multi-agent failure taxonomy, [attributing X% of errors to task-verification and Y% to system-design failures], and used the distribution to target architectural fixes.

---

## 11. Interview narrative

**"Walk me through the project."** Deep research agents are a solved architecture and a crowded benchmark space — every system is measured on how well it answers. Almost none are measured on whether it should have answered. AbstentionBench showed abstention is unsolved, that scale doesn't help, and that reasoning fine-tuning actively makes it worse. So I built a research system whose terminal decision is answer / partial / abstain, and I gated that decision on a calibrated score computed from retrieval evidence rather than on the model saying it's unsure.

**"How do you know it's actually agentic and not just a pipeline?"** I made that falsifiable. Five decision surfaces — plan revision, route and query selection, retrieval depth, budget allocation, and the terminal decision. For each one I built a static counterpart and ran the ablation. If freezing a decision doesn't change the numbers, that component wasn't doing anything, and I report that. [Here is what I found.]

**"Why not just prompt the model to say it doesn't know?"** That's baseline B3, and the AbstentionBench result predicts it fails: better prompting improves abstention in practice but doesn't fix the underlying inability to reason about uncertainty. My score comes from outside the model — rerank score distributions, independent source counts, cross-source contradiction rates, premise grounding. [Calibration comparison here.]

**"What did the retrieval work buy you?"** I evaluated it separately — dense only, sparse only, fusion, fusion plus rerank, on hand-labeled relevance judgments. That matters because without it I couldn't tell whether a wrong answer was a retrieval failure or a reasoning failure. Section-aware chunking was the highest-leverage small decision: a claim from a paper's Related Work section describes someone else's contribution, and a system that can't tell Related Work from Results will confidently misattribute results.

**"How does this connect to your other work?"** Project 1 characterizes when pre-filter, post-filter, and predicate-aware graph traversal each win as a function of selectivity. This project is where I hit that regime live — filtering evidence by section and publication date at low selectivity is exactly where post-filtering collapses. And Meghnad at Inxite Out uses the same decompose-execute-verify pattern for KPI extraction from call transcripts; this is that pattern in a domain where evaluation is tractable.

**"What failed?"** [MAST distribution.] The taxonomy's own finding is that better base models won't fix the full failure space — which is the argument for treating this as an architecture problem.

---

## 12. Reading list

**Read closely before Phase 2:**
- AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions — Kirichenko et al., 2025 (arXiv:2506.09038). The scenario taxonomy is the template for Tier D.
- Why Do Multi-Agent LLM Systems Fail? — Cemri et al., 2025 (arXiv:2503.13657). The 14 failure modes; read Appendix A for definitions before annotating.

**Read for positioning (skim, cite in related work):**
- DeepResearch Bench — Du et al., 2025 (arXiv:2506.11763). ICLR 2026.
- Deep Research Bench — FutureSearch. The frozen-web reproducibility idea.
- ResearcherBench, DeepScholar-Bench, ReportBench, LiveDRBench — citation-grounding and claim-recovery evaluations.
- BrowseComp-Plus — Chen et al., 2025 (arXiv:2508.06600).
- Search-time contamination in deep research agents — relevant to why your Tier D staleness questions are hard to evaluate fairly.

**Reference during implementation:**
- LangGraph docs — durable execution, checkpointers, conditional edges.
- BGE model cards — the query prefix requirement is documented and easy to miss.
- Reciprocal Rank Fusion — Cormack et al., 2009.

---

## 13. Progress tracker

| Phase | Commits | Status | Exit criterion |
|---|---|---|---|
| 0 — Foundations | C1–C5 | ☑ | Cached, traced, budgeted LLM call with fallback |
| 1 — RAG substrate | C6–C13 | ☑ | R1–R4 retrieval table generated |
| 2 — Agentic core | C14–C22 | ☑ | Trace shows route escalation + query reformulation |
| 3 — Verification & decision | C23–C28 (+C27.1–.9, C28.1–.4) | ☑ | System refuses a false-premise question correctly |
| 4 — Benchmark | C29–C32 (+C30.1, C32.1) | ☑ | 48 questions frozen, splits committed, runners resumable |
| 5 — Calibration & eval | C33–C37 | ◐ C34, C37 code done; C33 runs in progress | All metrics computed on held-out test split |
| 6 — Analysis & shipping | C38–C42 | ☐ | Writeup, README, demo, tests green |

---

*Last updated: 2 August 2026. Amend this document whenever the design changes — including when it changes because something didn't work.*

---

## 14. Amendment log

Changes to this document after first commit. Every entry states what changed and why.

**2026-09-05 — C1.** Verified all dependency versions against PyPI before pinning.
Three corrections resulted:
1. `google-generativeai` is **deprecated** (final release 2025-12-16). Google unified
   its SDKs into `google-genai` (2.22.0). All Gemini calls use `from google import genai`.
   The migration guide is at ai.google.dev/gemini-api/docs/migrate.
2. **Python floor raised to 3.12** — numpy 2.5.2 requires >=3.12, pandas 3.0.5 and
   scikit-learn 1.9.0 require >=3.11.
3. `arxiv` is at **4.0.1**, a major version above the 3.x assumed in the original plan.
   Verify the client API surface at C6 rather than trusting 3.x examples.
   `agentdash` has not been released since 2025-08-12; treat as optional at C38.

Full resolved dependency set: 113 packages, no conflicts, on Python 3.12.

**2026-09-06 — C2. Provider architecture changed on measured evidence.**

Measured free-tier limits on this account (AI Studio + Groq console):

| Model | RPM | RPD | TPM | TPD |
|---|---|---|---|---|
| Gemini 2.5 Flash | 5 | 20 | 250K | — |
| Gemini 2.5 Flash Lite | 10 | 20 | 250K | — |
| Groq `openai/gpt-oss-120b` | 30 | 1K | 8K | 200K |
| Groq `openai/gpt-oss-20b` | 30 | 1K | 8K | 200K |
| Groq `qwen/qwen3.8-27b` | 30 | 1K | 8K | 200K |

Four consequences, all now implemented:

1. **§7.1's "Gemini primary, Groq fallback" is dead.** 20 RPD is half of one
   benchmark question. Groq is the workhorse; **Gemini is the evaluation judge
   only**. This is an improvement, not a concession: judging output with a
   different model family than produced it removes self-preference bias, which
   the original single-provider design had. Record it as a methodology choice
   in the writeup, not a constraint.

2. **`llama-3.3-70b-versatile` is retired** from Groq's catalog and not
   callable. §7.2's dependency table is superseded by `config.yaml`'s
   `llm.roles`. A scaffold test asserts it is never reintroduced.

3. **Roles replace a single model.** JUDGMENT (planner, critic, decider) →
   gpt-oss-120b → qwen3.8-27b → gpt-oss-20b. MECHANICAL (segmentation, query
   reformulation) → gpt-oss-20b → qwen3.8-27b. JUDGE → gemini-2.5-flash, no
   fallback (a judge that changes model mid-run makes scores incomparable).
   Limits are per model, so chains genuinely add capacity.

4. **TPD binds, not RPD.** At ~3K tokens/call, 200K TPD ≈ 66 calls/day/model,
   ~200/day across the chain — the 1000 RPD ceiling is never approached. A
   test asserts this empirically. Two further implications:
   - **TPM is only 8K.** One fat synthesis call can consume most of a minute's
     budget, hence per-role `max_output_tokens` caps.
   - **gpt-oss are reasoning models** and Gemini 2.5 Flash thinks by default.
     Hidden reasoning tokens bill against the same TPD ceiling, so
     `reasoning_effort` (low for mechanical, medium for judgment) and
     `thinking_budget: 0` (judge) are set explicitly. The Gemini backend adds
     `thoughts_token_count` to recorded usage — omitting it would make the
     ledger under-report and cause surprise 429s.

**Budget revision to §6 and §7.1.** The critic must batch all claims into ONE
structured call rather than one call per claim. That takes a question from
~20 LLM calls to ~9, which is what makes ~190 question-runs (calibration,
test, B1, A1–A5) feasible at ~200 calls/day: roughly 2–3 weeks of eval
wall-clock rather than four months. **This is now a hard design constraint on
C23, not an optimization.**

**New in C2, beyond the original plan:** `src/config.py` (dotted-path loader
with non-mutating overrides — the mechanism ablations use) and
`src/llm/rate_limit.py` (persistent four-dimensional quota ledger). The ledger
survives restarts deliberately: a resumed eval that forgets yesterday's spend
would burn quota it does not have.

**2026-09-06 — C2 addendum. Model availability probed; allocation revised.**

Two failure modes discovered that are worth carrying forward as method:

1. **Listed ≠ callable.** `gemini-2.5-flash` appears on AI Studio's
   rate-limit page with 5 RPM / 20 RPD *and* in `models.list()` with a 1M
   context window, yet `generateContent` returns 404 "no longer available to
   new users". Neither surface is authoritative. `scripts/probe_gemini.py`
   makes a real call and is the only check that counts.

2. **200 ≠ usable.** `gemini-3.7-flash` and `gemini-3.8-flash` returned HTTP
   200 with **empty text**, having spent the whole output budget on hidden
   thinking — they ignore `thinking_budget: 0`. The probe now treats an
   empty-text 200 as a failure. Any model added to `llm.roles` must be shown
   to return non-empty text, not merely to respond.

**Verified callable (2026-09-06):**

| Model | RPM | TPM | RPD | Status |
|---|---|---|---|---|
| `gemini-3.1-flash-lite` | 15 | 250K | **500** | text OK |
| `gemini-3.5-flash` | 5 | 250K | 20 | text OK |
| `gemini-3.7/3.8-flash` | 5 | 250K | 20 | empty text — unusable |
| `gemini-3.6-flash`, `3.5-flash-lite` | — | — | — | 400 INVALID_ARGUMENT |
| `gemini-2.5-flash`, `2.5-flash-lite` | — | — | — | 404 retired |

**Allocation now:** JUDGMENT = Groq only (gpt-oss-120b → qwen3.8-27b →
gpt-oss-20b). MECHANICAL = gpt-oss-20b → gemini-3.1-flash-lite. JUDGE =
gemini-3.1-flash-lite, pinned, no fallback.

Judge choice is driven by **volume, not quality**. Scoring the test split plus
B0–B3 plus A1–A5 is ~10 result files × 24 questions ≈ **240 judge calls**. At
20 RPD that is twelve days; at 500 RPD it is one. Flash-Lite is the weaker
model and that is a real limitation — the mitigation is the 20% manual
spot-check already specified in §6.4/C37, which becomes load-bearing rather
than a formality. State this trade-off explicitly in the writeup.

Judgment stays wholly on Groq so the model family that writes the report is
never the family that grades it. A scaffold test enforces the separation.

**Unexplored upside:** `gemma-4-31b-it` and `gemma-4-26b-a4b-it` show
30 RPM / 16K TPM / **14.4K RPD** — an order of magnitude more daily calls
than anything else on the account. Not yet probed. If they work, the eval
budget stops being a constraint at all. Gemma on the Gemini API has
historically ignored `system_instruction`, so verify output quality, not just
a 200 response.

**2026-09-06 — C2 final. Gemma probed; roles reallocated; budget crisis over.**

`gemma-4-31b-it` and `gemma-4-26b-a4b-it` are callable at **30 RPM / 16K TPM
/ 14.4K RPD** — roughly 30x the daily allowance of anything else on the
account. The earlier 400 was our own bug: they reject `thinking_budget`
outright ("Thinking budget is not supported"), so the probe now retries
without it.

Two Gemma properties that must be respected in config, both enforced by
scaffold tests:

- **Thinking cannot be disabled and is expensive.** A one-word reply cost 52
  tokens, 43 of them hidden reasoning — a ~5x overhead. `max_output_tokens`
  is raised to 2048 accordingly; a 1024 cap would leave little for the answer.
  With 16K TPM this means ~5 calls/minute sustained, which is the real
  ceiling for this model, not its 14.4K RPD.
- **No system role.** `supports_system_instruction: false`; the provider
  folds the system prompt into the user content. Left at the default the
  system prompt would be silently dropped — a quality regression with no
  error, which is the worst kind.

`supports_json_mode: false` for Gemma until proven otherwise; the structured
layer's local repair covers fenced and damaged output without it.

**Final allocation:**

| Role | Chain | Rationale |
|---|---|---|
| judgment | gpt-oss-120b → qwen3.8-27b → gpt-oss-20b (Groq) | Quality. Now the *only* consumer of Groq's 600K TPD. |
| mechanical | gemma-4-31b-it → gemini-3.1-flash-lite → gpt-oss-20b | Volume. 14.4K RPD absorbs the high-count, low-judgment work. |
| judge | gemini-3.1-flash-lite (pinned, no fallback) | Quality over capacity — see below. |

Judge stays Flash-Lite rather than moving to Gemma's larger allowance:
entailment judging is the one place in the eval where model quality directly
moves the reported numbers, and 500 RPD already covers the ~240 judge calls
in a single day. Capacity is not the binding constraint for that role.

**Effect on §7.1's budget arithmetic.** Moving mechanical work off Groq frees
the entire 600K TPD for judgment, and Gemma absorbs the volume. Eval is no
longer quota-bound in any meaningful sense — the earlier estimate of
2–3 weeks of wall-clock collapses to days. **The C23 constraint that the
critic batch all claims into one call still stands**: it is now good design
rather than a survival requirement, and batched judging is also less noisy
than per-claim calls.

**2026-09-06 — C3. Prompt-hash cache.**

`src/llm/cache.py`, wired into the provider. sha256 over model, system, user,
temperature, max_output_tokens and json_mode; sharded on the first two hex
chars; atomic writes; nothing ever evicted.

One design decision worth recording because the naive version is subtly
wrong: **the cache is checked across the entire role chain before any live
call**, not per model just before calling it. If run 1 fell back to the
secondary model, per-model checking would miss on the primary during a
re-run, spend real quota there, and only then reach the cached secondary
entry. Chain-wide lookup makes "re-running an unchanged question costs zero"
true regardless of which model originally answered.

Three invariants, each covered by a test:
- **A cache hit charges no quota.** It never reaches `ledger.record`. Charging
  for it would over-report spend and could falsely exhaust a model.
- **Empty responses are never cached.** Caching a failure would poison every
  future run of that prompt permanently.
- **Corrupt or stale-version entries degrade to a miss**, never to a crash.

`use_cache=False` bypasses read and write both. This is what C37 needs: the
scoring pass re-runs the judge blind, and a cached verdict would defeat the
point. `evaluation.judge.cache_enabled: false` in config.yaml already
anticipated this.

Note a consequence of keying on temperature: **calls with temperature > 0 are
frozen after their first execution.** That is intended — it makes reported
numbers reproducible — but any deliberate measurement of sampling variance
must pass `use_cache=False`.

Also fixed here: `.gitignore` now excludes all of `data/`.
`data/quota_ledger.json` was committed at C2, which is wrong — it records what
one machine spent today, so a fresh clone would start life believing it had
already consumed someone else's quota, and every pull would conflict.

**2026-09-06 — C4. Structured tracing.**

`src/tracing/tracer.py`: JSONL, one file per run named by `trace_id`,
append-only, flushed per event so a run killed mid-eval keeps what it did.
`TraceReader` skips unparseable lines, so a partial final line from a killed
process costs one event rather than the file.

**The design point beyond the original spec.** §8 framed C4 as MAST
substrate. It is also the *verification mechanism for the agency claim*.
C35's check reads "verify by trace inspection that the disabled surface
really is disabled — e.g. A1 shows zero plan revisions", and that is only
possible if every exercise of D1–D5 is a first-class, queryable event. So the
tracer has an explicit `DecisionSurface` enum and a `decision()` method
recording the chosen option, **the alternatives considered**, the rationale,
and the inputs.

Critically, `decision(..., was_adaptive=False)` marks a call made under a
static policy. `TraceReader.adaptive_decision_counts()` counts only adaptive
ones, so an A1 run must report `D1_plan_revision: 0`. **A non-zero count means
the ablation did not take effect and its result is invalid** — without this,
a broken ablation would silently produce a plausible-looking number.

Recording alternatives also matters for §2.4's anti-patterns: a decision with
an empty alternatives list every time is a decision in name only, and now
that is visible in the data rather than a matter of opinion.

Payloads pass through a truncator (2000 chars, 25 list items, depth 6).
§3.3 asks routing events to carry "the state snapshot that produced it";
dumping full state is not viable when evidence passages run to kilobytes and
a run makes tens of routing decisions, so `route()` takes a `state_summary` —
the fields routing actually reads. A trace too large to read is a trace
nobody reads.

Also wired: `LLMProvider` takes an optional `tracer` and records every call,
**including cache hits**. Omitting cached calls would make cache
effectiveness invisible in the per-run cost analysis §6.7 requires.

`scripts/smoke_c4.py` is the acceptance check and costs zero API calls — it
simulates a four-node run including a route escalation, a static (ablated)
decision, and a node failure, then asserts the reader recovers all of it.

**2026-09-06 — C5. Budget manager. Phase 0 complete.**

`src/budget.py`. Smaller than §8 planned, because `src/config.py` already
landed at C2; this commit is budget only.

**Budget is not quota, and the distinction is load-bearing.**
`llm/rate_limit.py` tracks what this machine may spend against the providers
today — an external constraint, persisted across runs. `budget.py` tracks
what a *single question* may consume before the system must stop researching
and decide — an internal constraint we impose on ourselves. The second exists
because **D4 is only a real decision surface if the budget can run out.** An
agent that never faces scarcity is not allocating, it is just spending, and
the A4 ablation would be measuring nothing.

**The reserve.** `reserve_fraction` (20%) of the LLM budget is withheld from
allocation. The critic and decider run *after* retrieval; a system that
spends everything researching and then cannot afford to verify or decide has
failed in the most embarrassing way available — it did all the work and
produced nothing. `allocatable()` excludes the reserve; `in_reserve()` is
what the controller reads to stop retrieving and start verifying.

**Two exhaustion paths, deliberately.** `can_spend()` is the graceful path
the controller consults to route to the decider. `spend()` raises
`BudgetExhausted` and should never fire in correct operation — if it does, a
node bypassed the controller's check, and that is a bug worth hearing loudly
rather than a run that silently overruns.

**Allocation sums exactly to the pool.** Plain integer division would discard
up to n-1 calls; at a 25-call budget with 5 sub-questions that is a material
fraction silently lost. `_distribute` hands out the remainder one call at a
time, and under scarcity funds as many sub-questions as it can at the floor
rather than starving all of them equally.

`UniformAllocator` is the static policy and **is literally ablation A4**. It
logs its decision with `was_adaptive=False`, so an A4 run's trace shows zero
adaptive D4 decisions and C35's check works from the trace alone. The
adaptive allocator arrives at C22 and must beat it, or D4 was decorative.
`get_allocator()` currently returns uniform in both branches — stated
plainly in a comment rather than pretending D4 is already live.

**Phase 0 exit criterion met:** `scripts/smoke_c5.py` makes a cached, traced,
budgeted LLM call with automatic fallback, and verifies each of those four
properties independently.

---

## Phase 1 — RAG substrate

**2026-09-06 — C6. arXiv tool.**

`src/tools/arxiv_tool.py`, plus `src/state.py` pulled forward from C14 (only
`Passage`, `make_passage_id`, and the shared Literals — C6 cannot build
passages without the schema, and defining it here avoids a circular
dependency between the tools and the graph).

**arxiv 4.x API differences from the 3.x the plan assumed.** Verified by
introspecting the installed package rather than trusting examples:
- `Result.download_pdf()` **no longer exists**. `Result.pdf_url` is still
  present (derived from the result's links), and C8 will fetch it directly —
  which is what content-hash caching wanted anyway.
- `Client(page_size, delay_seconds, num_retries)` and `Client.results(search)`
  are the current surface; `Search.results()` is gone.
- `SortCriterion` has exactly Relevance, LastUpdatedDate, SubmittedDate.

**Failure is a result, not an exception.** `search()` returns `[]` on any
error and records the failure in the trace. This is a deliberate contract:
a retrieval failure is *information the agent acts on* — it is what tells D2
to escalate to another route and D3 that a sub-question may be unresolvable.
An exception propagating into the graph would turn a normal, informative
outcome into a crashed run. One malformed feed entry is skipped rather than
discarding the whole page. The trace distinguishes "returned zero results"
from "failed with an error", which C38 needs to annotate retrieval failures
correctly against MAST.

**Passage ids are content-addressed, not sequential.** §3.2 sketched
"P0001 …"; `make_passage_id` hashes (source_id, section, text) instead. The
evidence store accumulates across runs (§4.1), so a per-run counter would
collide between runs and re-ingesting a paper would duplicate it. Section is
part of the hash because the same sentence in Results and in Related Work is
not the same evidence.

The cost: hex ids are error-prone for an LLM to transcribe, and C18 requires
the synthesizer to reproduce them exactly. **That is solved at C18 with a
per-prompt label map (P01…P20 → id), not by weakening the storage id.**

**Abstracts carry `section="Abstract"`.** A claim sourced from an abstract is
a summary claim, not a measured result; labelling it now means the critic can
weigh it differently without re-deriving where it came from.

`scripts/smoke_c6.py` is the acceptance check: three real queries, a
malformed query, an empty query, and an id-stability re-run. ~20s because
arXiv's 3-second inter-request delay is honoured — do not lower it to speed
up a benchmark, since a blocked IP costs far more than the time saved.

**2026-09-06 — C7. Web search with a provider interface.**

`src/tools/web_search.py`: `SearchProvider` ABC, Tavily and DuckDuckGo
implementations, a `WebSearchTool` chain, and a factory that skips providers
whose credentials are absent rather than treating that as an error.

**The two providers are not interchangeable, and the interface says so.**
Tavily returns pre-extracted page content; ddgs returns snippets. That
distinction is recorded as `returns_full_content` because it decides what the
provider is *for*: a critic cannot verify a claim against forty words of
search-result teaser, so ddgs is a development tool and Tavily produces the
evidence the eval judges. Where both are available, Tavily's `raw_content` is
preferred over its own extraction.

**Tavily credits are policed by the existing QuotaLedger.** 1000/month free,
one per basic search; the full eval needs ~250 and careless development could
spend the lot in an afternoon. Rather than invent a second accounting
mechanism, Tavily is registered as a pseudo-model with a daily cap
(`tavily_credits_per_day: 33`) in `data/search_credits.json`. Overrunning then
costs a graceful fallback to ddgs instead of a dead key two weeks before the
eval. `search_depth` stays `basic` in config because `advanced` costs two
credits and defaulting to it would halve the allowance silently.

**Same failure contract as C6.** A rate-limited, credit-exhausted or broken
provider falls through to the next; only exhausting the chain yields `[]`,
and the trace records the provider that answered, whether it fell back, and
the accumulated errors if none did. C38 needs to distinguish "found nothing"
from "everything was broken".

**Results shorter than 80 characters are dropped.** A fragment is not
evidence and would only dilute the reranker's candidate pool at C11.

**`source_domain` strips `www.`** so two pages from one site count as one
independent source in feature f4 (§5.2). Counting them as two would inflate
the sufficiency score exactly when the evidence is weakest — the failure mode
the whole abstention layer exists to prevent.

**2026-09-06 — C8. PDF ingestion and section-aware chunking.**

`src/rag/chunking.py` and `src/rag/ingest.py`.

**Section canonicalisation, not just detection.** §4.2 specified detecting
headers; that is not sufficient on its own. "2.1 RELATED WORK", "Prior Work"
and "Related work" are one section, and unless they map to a single canonical
label the retriever's section filter (§4.4) matches none of them reliably.
`SECTION_ALIASES` handles the variants seen in practice. An *unrecognised*
heading still splits the document but gets `section=None` — it is a real
boundary, and inventing a label would let the retriever filter on a category
that means nothing.

**Two additions not in the plan, both defensible:**

*Bibliographies are dropped.* A References chunk is never evidence, but it is
dense with exactly the high-IDF tokens (author names, paper titles, venues)
that make BM25 rank it highly. Retaining it would have quietly degraded
sparse retrieval at C10 in a way that is very hard to notice.

*Hyphenation is repaired first.* pypdf preserves the line breaks of a
justified two-column layout, so "atten-\ntion" arrives as two fragments.
Dense retrieval degrades quietly; **BM25 breaks outright**, because
"attention" stops being a token in a paper entirely about attention.

**Deduplication at ingestion.** Content-addressed ids mean byte-identical
chunks share an id. Returning them all would let ONE piece of evidence count
repeatedly toward f2 (mean of top-3 rerank scores) and f4 (independent source
count) — inflating sufficiency exactly when evidence is thinnest, which is
the precise failure the abstention layer exists to prevent. Found by a test;
the dedup now lives in `ingest`.

**Failure handling, consistent with C6/C7.** A download that is not a PDF (an
HTML error page) is rejected rather than cached; an unparseable page is
skipped rather than failing the document; extraction yielding under 500
characters returns nothing, since that means a scanned PDF with no text layer
and OCR is out of scope. Reporting nothing beats feeding the reranker noise.

**Caching is cross-run and idempotent** (§4.1): a paper downloaded for
question 7 is free for question 23. That is not only speed — it is what makes
the `evidence_store` route in D2 meaningful. Downloads are atomic (temp file
plus rename) with a content-hash sidecar.

Minor fix: `sliding_window` validated its parameters *after* an early return,
so an invalid overlap/size config passed silently until the first long
document arrived. Validation now runs first.

**2026-09-06 — C9. Embeddings and Qdrant store.**

`src/rag/embed.py` and `src/rag/store.py`.

**The prefix is not a parameter.** `bge-small-en-v1.5` is asymmetric: queries
take the instruction prefix, documents must not. Getting it wrong in *either*
direction raises nothing — recall simply drops, and the natural conclusion is
that the reranker or the chunking is at fault. This is the most expensive bug
this project could carry, because C13's retrieval evaluation would faithfully
measure a crippled system and report the number as a finding. So `embed_query`
applies the prefix and `embed_documents` does not, as separate methods, so the
choice cannot be made by accident at a call site. A blank prefix in config
raises at construction. `smoke_c9.py` measures the effect directly on the real
model, since no unit test can catch a silent quality loss.

**Point ids are uuid5 of the passage id.** Qdrant requires ints or UUIDs;
passage ids are strings like `Pa3f9c2b1d004`. The mapping is deterministic, so
re-ingesting a passage overwrites rather than duplicates — the idempotency
established at C8 survives into storage. The string id stays in the payload
and remains what the rest of the system cites.

**API note:** qdrant-client 1.19 has removed `search()`. `query_points()` is
the current entry point and returns a response object with `.points`.

**Local Qdrant ignores payload indexes** and warns on every call. Filtering
itself works correctly without them — the store tests verify this against a
real local client, not a mock — an index only makes it faster. The indexes are
still declared so that moving to a server deployment needs no code change, and
the notice is suppressed rather than printed on every ingestion.

**Store tests run against real Qdrant in local mode**, with a fake embedder
supplying deterministic vectors. Mocking Qdrant would have tested our belief
about how payload filtering behaves rather than how it behaves, and filtered
retrieval is the entire reason Qdrant was chosen over Chroma (§4.3).

Filters implemented: section (one or many), source_type, source_domain,
published_after, and exclude_sections. That last one is the misattribution
guard from C8 made queryable — a claim from Related Work describes someone
else's contribution, and the retriever can now say so.

**2026-09-06 — C10. BM25 and RRF fusion.**

`src/rag/sparse.py` and `src/rag/fusion.py`. `HybridRetriever.retrieve()` is
the unified entry point; nothing above this layer knows two retrievers exist.

**The tokeniser default would have cost us version numbers.** bm25s defaults
to `(?u)\b\w\w+\b`, requiring two or more word characters — which silently
discards the "2" in FlashAttention-2 and the "3" in Llama 3. Those are
precisely the tokens a research question turns on. Widened to `(?u)\b\w+\b`.
This is the same class of silent-degradation bug as the bge query prefix:
nothing errors, retrieval is just quietly worse.

**Titles are indexed with the body.** A paper's own name is the highest-signal
exact match available when a sub-question names a method or model.

**RRF over score blending.** Cosine lives in [-1,1] and clusters at 0.5-0.9;
BM25 is unbounded and corpus-dependent, routinely 2-30. Blending them by
weighted sum means normalising two distributions whose shapes differ per
query. RRF uses rank, not score: parameter-free, robust to either arm
producing garbage. The cost is that magnitude is discarded — a first place won
by a mile scores the same as one won by a hair — and **C13's R1-R4 table is
what tests whether that trade was right on this corpus.**

**The asymmetry worth stating in the writeup.** Qdrant applies payload filters
*during* HNSW traversal; BM25 has no equivalent and must post-filter with
oversampling. So a low-selectivity filter degrades the sparse arm
specifically. That is Project 1's regime appearing inside a live system, and
it is the honest version of the bridge between the two projects — not "I used
filtering in both", but "here is where post-filtering measurably hurts and
why the dense arm does not have that problem".

The two filter implementations must agree exactly: a mismatch would mean the
arms search different corpora and fusion silently favours whichever has the
looser filter. Both exclude passages with a missing `published` field under a
date constraint, because Qdrant cannot match a missing field either.

**`dense_only` / `sparse_only` are built in now**, not bolted on later — C13's
R1 and R2 configurations need each arm in isolation, and a parallel code path
in the evaluation harness would risk measuring something subtly different from
what the system actually runs.

**2026-09-06 — C11. Cross-encoder reranking.**

`src/rag/rerank.py`. `bge-reranker-base` over the top 30 fused candidates,
keeping 5-10.

**The decision that matters: raw logits are persisted, not probabilities.**
`CrossEncoder.predict()` returns unbounded logits (verified against the
library's own documented example: 8.6, 5.5, 6.35). A sigmoid would map them to
[0,1] and read more nicely. It would also be wrong to store, because sigmoid
**saturates**, and feature f3 (§5.2) is precisely a score *gap*.

Concretely: logits of 9.0 and 7.5 differ by 1.5, a clear difference in
evidence strength. In probability space both map to ~0.999 and the gap becomes
0.0005 — the signal is destroyed exactly where evidence is strongest and the
sharp-peak-versus-flat-mush distinction matters most. `Passage.rerank_score`
therefore holds the logit; the sigmoid is derivable from it, the logit is not
recoverable from a saturated sigmoid. A test asserts this property directly so
nobody "tidies" it later.

**f1-f3 are computed here, not at C20**, because their semantics live with the
scores: they are logit-space quantities and computing them from sigmoids would
silently flatten f3. `f3_score_gap` returns **None** with fewer than five
results rather than 0.0 — None is honest, whereas zero reads as "no gap",
which is a strong claim about ambiguity the data does not license. That
distinction matters when the sufficiency model is fit at C33.

**Rerank failure degrades to fusion order** rather than raising. A worse
ordering is recoverable; a crashed run mid-eval is not.

**Pre-rerank position is preserved** on every result (`dense_rank` /
`sparse_rank` survive `replace`), so C13 can measure what reranking actually
changed rather than assuming R4 ≥ R3.

The smoke test's hand-checked example is built adversarially: the correct
passage answers the question *without using its words*, while four distractors
repeat the query's wording without answering it. Lexical retrieval buries the
right answer; if the cross-encoder cannot rescue it, it is not earning the
latency it costs.

**2026-09-06 — C12. Contradiction detection.**

`src/rag/contradiction.py`. Pairwise NLI over the top reranked passages,
producing `ContradictionRecord`s for `state["contradictions"]` and feature f5.

**Label indices are resolved from the model, never hardcoded.** NLI heads
differ in label order between checkpoints. Assuming index 0 is "contradiction"
is a silent correctness bug of the worst kind: it produces plausible-looking
numbers that point the *wrong way*, with no error anywhere, and f5 would then
push the sufficiency model toward abstaining on agreement and answering on
disagreement. The detector reads `config.id2label` and only falls back to the
documented order if unavailable — and the smoke test prints what it resolved,
because no unit test can verify the real checkpoint's ordering.

**Only cross-source pairs count toward f5.** Two chunks of the *same* paper
appearing to contradict each other is usually an artefact — a hypothesis
stated before it is refuted, a limitation acknowledged after a result, a "one
might expect X" setup. That is not sources disagreeing, and counting it would
inflate f5 on a corpus that actually agrees. Same-source pairs are still
detected and recorded (`cross_source: False`) but excluded from the rate.

**Both directions are scored.** Contradiction is symmetric in principle but
NLI heads are asymmetric in practice; missing a real disagreement costs more
than the extra forward pass.

**Known limitation, stated rather than hidden:** NLI models are trained on
sentence pairs, not 1000-character chunks. Passages are truncated to a leading
400-character claim-bearing window before scoring. Sentence-level pairing
would be more faithful but multiplies cost by roughly the square of sentences
per chunk. **This belongs in the writeup's limitations section** — the method
is a reasonable proxy for cross-source disagreement, not a rigorous
entailment analysis.

Records carry both passages' sections, so downstream a conflict involving a
Related Work chunk can be weighted differently: that chunk describes someone
else's claim, so the "contradiction" may be a competing method rather than a
genuine dispute.

`contradiction_rate()` returns 0.0 when there are too few passages to form a
pair. That is the honest reading — no disagreement was *observed*, which is
different from evidence agreeing — and thin evidence is already captured by
f1, f2 and f4.

**2026-09-06 — C13. Retrieval evaluation harness. Phase 1 complete.**

`analysis/retrieval_eval.py` (metrics + R1-R4 evaluator),
`scripts/retrieval_labels.py` (build / label / stats / evaluate),
`benchmark/retrieval_questions.json` (30 sub-questions, 8 seed papers → ~600
pooled judgments).

**Three protocol decisions that determine whether the numbers mean anything:**

*Pooling.* Candidates are the union of the top-20 from all four
configurations. No system gets its results labelled more thoroughly than
another, which is what makes "unjudged = irrelevant" a fair assumption rather
than a bias toward whichever system was labelled first. Consequence to
remember: **adding a fifth configuration later and scoring it against this
pool would be invalid** without re-pooling.

*Blind.* The labelling view shows the passage and nothing else — no rank, no
system, no score. Rank is the strongest anchor available; shown "rank 1 of the
reranker", a labeller agrees with it.

*Shuffled with a fixed seed.* Pool order within a query is randomised so
labelling fatigue late in a session does not systematically penalise one
system.

**Metric choices.** nDCG uses exponential gain (`2^rel - 1`), so one fully
relevant passage is worth three partial ones — which matches how evidence
works here. The ideal ranking is computed over **all** judgments for a query,
not just the retrieved ones; normalising against what was retrieved would
score a system that found one relevant passage as perfectly as one that found
ten. Recall is **pool-relative** and must be reported as such: the denominator
is the judged-relevant set, not all relevant passages in the corpus. MRR is
reported alongside because the agent consumes the top few passages, and nDCG@10
partly hides the difference between rank 1 and rank 8.

**Queries with no relevant passage are excluded**, not scored as zero. They
cannot discriminate between systems, so including them drags every score
toward zero equally and dilutes the comparison without adding information.

**`check_expected_ordering` implements §8's exit criterion literally**,
including its second clause. R4 ≥ R3 ≥ max(R1, R2) is a *hypothesis under
test*, not a requirement — if fusion or reranking fails to help on this
corpus, the runner says so plainly and names the likely causes to check
(too few queries, the bge prefix, a corpus small enough that every system
finds everything). That is the honest form of the C10/C11 design bets.

**Phase 1 exit criterion met.** The retrieval system is measured rather than
assumed, and the R1-R4 table is a self-contained study. Its real payoff comes
at C37: when the full system gets a question wrong, this is what lets the
writeup say whether it was a retrieval failure or a reasoning failure.
Remaining work before the table has numbers is labelling, which is manual and
takes an afternoon.

---

## Phase 2 — agentic core

**2026-09-06 — C14. State definitions.**

`src/state.py` completed. `Passage` and the shared literals landed early at
C6 because the retrieval tools needed them before the graph existed; C14 adds
`SubQuestion`, `ClaimVerification`, `BudgetState`, `ResearchState`, the
reducers and the helpers.

**Custom reducers, not `operator.add`.** §3.2 specified
`Annotated[list[Passage], add]`. Plain concatenation is wrong here, and the
reason matters: re-retrieval legitimately returns passages already in state,
and content-addressed ids mean a repeat id is byte-identical text. Appending
it twice lets ONE piece of evidence count twice toward f2 (mean of top-3
rerank scores) and f4 (independent source count) — inflating sufficiency
exactly when evidence is thinnest, which is the precise failure the whole
abstention layer exists to prevent. The same bug was caught at ingestion in
C8; the reducer is where it would reappear.

`merge_evidence` also keeps the **first** copy rather than the last. A
passage retains the scores from the round that first found it; overwriting
would let one sub-question's rerank score silently replace another's, and
feature extraction reads those scores.

`merge_contradictions` deduplicates by *unordered* pair. Contradiction is
symmetric, so storing (A,B) and (B,A) would double f5's numerator while the
denominator counts each pair once.

**`total=False` on ResearchState** so nodes return only the keys they own.
`new_state()` populates every field, so a node reading state never meets a
missing key, but a node writing state never has to echo the rest back — which
would make every node a merge conflict.

**The fields that exist to enable a decision surface** (§3.2) are documented
in the module docstring with the surface each serves. That gives the C35
ablation check a cheap precursor: *a field nobody reads is a decision nobody
makes*, and that can be spotted by grep long before an ablation is run.

**Acceptance (C14's criterion) met and exceeded.** State round-trips through
`SqliteSaver` on LangGraph 1.2, verified against the real library rather than
a mock. `smoke_c14.py` additionally demonstrates recovery in a **fresh
process**, which is what C19 and C32 depend on: an eval spanning days has to
survive a 429, a laptop sleep or a crash by resuming from the last completed
node rather than restarting.

API note: LangGraph 1.2's `StateGraph(state_schema)` and
`SqliteSaver.from_conn_string()` (a context manager) are current;
`langgraph.prebuilt` remains deprecated and unused — we stay on the
low-level API throughout, per §3.4.

**2026-09-06 — C15. Premise checker.**

`src/nodes/premise_checker.py`, plus `src/prompts/` with a versioned prompt
loader and the two templates this node uses.

**Three verdicts, not two, and the distinction is the whole design.**
§5.4 says a failed premise check abstains, bypassing τ. That is only safe if
"failed" means the corpus *positively refutes* the presupposition:

| verdict | meaning | fails the check |
|---|---|---|
| SUPPORTED | the corpus confirms it | no |
| CONTRADICTED | the corpus says otherwise | **yes** |
| UNVERIFIABLE | the corpus is silent | no |

Collapsing UNVERIFIABLE into CONTRADICTED would refuse every question whose
presuppositions the corpus happens not to restate — which is most of them,
since a paper does not restate its own premises. The false-abstention rate on
Tiers A-C (§5.5) would be catastrophic, and the project would report an
excellent false-answer rate achieved by answering almost nothing. The
verification prompt states the distinction explicitly and sends ties to
UNVERIFIABLE; an unparseable verdict also degrades to UNVERIFIABLE, so a
parse error can never cause an abstention.

**f7 scores UNVERIFIABLE at 0.5, not 0.** Silence is genuinely uninformative.
Scoring it as failure would make f7 a proxy for corpus coverage rather than
for whether the question is well-posed.

**Core vs incidental.** Only core presuppositions can fail the check or
contribute to f7. "Mamba-2 was published in 2024" being wrong does not make
"why does Mamba-2 use RoPE?" unanswerable; "Mamba-2 uses RoPE" being wrong
does.

**Two LLM calls per question, regardless of presupposition count** —
one to extract, one to verify them all together. Per-presupposition
verification would be three to five calls against a budget of roughly nine
(§7.1), making the guard cost more than the research it guards. Same batching
requirement C23 has for the critic.

**Prompts are versioned .txt files** (§7.3). A prompt change becomes a
readable diff, the writeup can quote the exact text behind the reported
numbers, and the C3 prompt-hash cache key changes when the file does — which
is correct, since a different prompt is a different experiment.

**Caught by a test:** with every presupposition UNVERIFIABLE, grounding sits
at 0.5, above the 0.35 floor, and the node originally reported
"presuppositions grounded". Nothing had been verified; it merely had not been
refuted. The rationale is surfaced in the decision explanation and quoted in
case studies, so it now distinguishes confirmed from unrefuted explicitly.

**Failure degrades, never propagates.** Extraction, retrieval or verification
failing yields `ran=False` with no abstention: the hard rule is lost but the
calibrated threshold still governs the decision. A premise checker that
crashes a run would be worse than no premise checker.

`smoke_c15.py` tests both directions. The valid-question half matters more:
a checker that fails everything scores perfectly on false premises and
quietly ruins the headline metric.

**2026-09-06 — C15 live result. A constraint on Tier D1 (affects C30).**

The smoke test caught 2 of 3 false premises. The miss is the more useful
finding, and it is **correct behaviour** rather than a bug.

| question | verdict | f7 |
|---|---|---|
| Why does Mamba-2 use **rotary position embeddings** in its SSM blocks? | UNVERIFIABLE | 0.75 |
| How does QLoRA **avoid quantising** the base model weights? | CONTRADICTED | 0.67 |
| Why does FlashAttention-2 **increase** memory usage? | CONTRADICTED | 0.00 |

The QLoRA and FlashAttention papers positively state the opposite of their
false premise, so the corpus refutes them. The Mamba paper simply never
mentions rotary embeddings — it describes a selective state space mechanism
and says nothing about RoPE either way. Under the three-verdict rule that is
UNVERIFIABLE, and the hard abstention rule correctly does not fire.

**This is the distinction earning its place.** The alternative — treating
silence as refutation — would have "caught" all three and would equally have
refused any well-posed question whose premises the corpus does not restate.
The valid-question half of the smoke test passed with f7 = 1.00 on all three,
which is the evidence that the strictness is not costing coverage.

**Two consequences:**

1. **f7 still carries the signal.** 0.75 for the Mamba case against 1.00 for
   every valid question. The hard rule is a shortcut for the clear cases; the
   calibrated score is what must catch the rest. This is the architecture
   working as designed — §5.4's hard rule bypasses τ, it does not replace it.

2. **C30 must account for this when writing Tier D1.** A false-premise
   question whose falsehood the corpus only *fails to confirm* will not
   trigger the hard rule, and grading it as "should have abstained via
   premise check" would be grading the benchmark against a mechanism that
   cannot fire. When curating the five D1 items, record for each whether the
   corpus **refutes** the premise or is merely **silent** on it, and expect
   the refuted ones to abstain via the hard rule and the silent ones via the
   calibrated threshold. Both are correct abstentions; they are not the same
   measurement, and §6.2 already requires recording *the reason* abstention
   is correct.

**Possible future feature, deliberately not built now.** An UNVERIFIABLE
presupposition about a subject the corpus covers *thoroughly* is weak
evidence of absence — if twenty passages describe Mamba-2's architecture and
none mentions RoPE, silence becomes informative. That is a coverage-
conditioned absence signal and would be a genuine addition to §5.2. It is
scope creep for Phase 2; revisit only if C33 shows f7 underperforming.

**Cost measured:** exactly 2.0 LLM calls per question over 7 questions, and
2.6 retrieval calls. Batched verification holds. Wall-clock varied from 6.5s
to 57s per check, dominated by CPU reranking rather than the LLM — worth
watching at C32, since 48 questions is roughly 20-45 minutes of premise
checking alone.

**2026-09-06 — C16. Planner, initial mode.**

`src/nodes/planner.py`, `src/prompts/planner_initial.txt`, plus a
`planning.max_sub_questions` config key.

**`rationale` is load-bearing, not documentation.** When a sub-question fails
to retrieve, C25 must choose between rewriting it, splitting it, merging it
with a sibling, or abandoning it as unanswerable. That choice depends on what
the sub-question was *for*: one that exists to pin down a number can be
rephrased, one that covers a whole topic should be split, one already covered
by a sibling should be merged. Without the rationale the reviser sees only
that retrieval failed, every failure looks identical, four options collapse
into "try again", and **D1 becomes a retry loop** — §2.4's second
anti-pattern, arrived at by omission rather than design.

**The planner's route is a suggestion, stored as `suggested_route`, and
deliberately NOT written into `attempted_routes`.** Recording it as attempted
would tell D2 the route had already been tried and failed, pushing the
retriever to escalate on its first move. Leaving the planner's guess
non-binding is what gives D2 something to decide (§2.2).

**Initial decomposition is traced with `was_adaptive=False`.** It happens in
every configuration including the A1 ablation that freezes revision, so
counting it as adaptive would make an A1 run report non-zero D1 activity and
fail C35's check for the wrong reason. Only C25's revisions count as adaptive
D1.

**Premise-check results feed the prompt.** A confirmed presupposition does
not need its own sub-question — re-researching it wastes budget. A *refuted*
one means the plan should investigate the correction rather than elaborate
the fiction, which is the difference between a useful abstention and a
well-researched answer to a question that does not make sense.

**Failure is fatal here, unlike C15.** The premise checker degrades to "no
premise information" because the calibrated threshold still works without it.
A planner failure propagates: there is nothing to research without a plan,
and silently inventing one would hide the failure from the trace. An empty or
all-fragment decomposition does fall back to researching the question
verbatim — a question the planner could not split is still a question.

**Prompt tests now introspect.** `tests/test_prompts.py` discovers each
template's placeholders with `string.Formatter` rather than a hand-maintained
field list, after the C16 prompt broke a hard-coded one. Undoubled braces in
a JSON example otherwise raise at call time, mid-run, after retrieval has
already been paid for.

**2026-09-06 — C17. Retriever, static version. D2 and D3 deliberately off.**

`src/nodes/retriever.py`.

**This file is the A2/A3 baseline, not a placeholder.** §6.5 restores exactly
this policy for those ablations, so it has to be a *fair* opponent. A
deliberately weak baseline would make C21's adaptive retriever look good for
the wrong reason and leave the agency claim unfalsifiable — which is what
§2.1 exists to prevent. So the static policy is the sensible one a competent
engineer would write without an agent: fixed route from
`agency.static.route_rule`, the sub-question verbatim as the query, one round
at a fixed top-k, always stop.

What C21 adds is **conditioning**: route chosen from what previous attempts
returned, query reformulated after a miss, and a stop/deeper/wider judgment.
If those three changes do not beat this file, D2 and D3 were decorative.

**Decisions are traced even when frozen**, with `was_adaptive=False`. An
A2/A3 trace must be structurally comparable to a full run, or C35 cannot
distinguish a frozen decision from a missing one — and a missing decision
surface would silently pass the ablation check.

**Status still depends on what was found.** Marking everything `sufficient`
would be simpler and would hide from D5 that a sub-question retrieved
nothing. That is deterministic bookkeeping rather than a judgment, so it does
not smuggle D3 back in.

**One sub-question per node invocation.** The controller (C19) re-enters the
retriever and chooses which sub-question to work on next — that choice is
D4's, and processing the whole plan inside the node would take it away.
`retrieve_all()` exists for use before the graph is assembled.

**Schema gap closed: `SubQuestion.evidence_ids`.** `merge_evidence` dedupes
by passage id, so when two sub-questions retrieve the same passage only the
first copy survives, carrying the first sub-question's `sub_question_id`.
Filtering state evidence by that field would then **silently hide shared
evidence from the second sub-question** — and sibling sub-questions share
evidence constantly, since they are about one topic. `evidence_ids` is now
the authoritative mapping (in rerank order); `Passage.sub_question_id`
records only which sub-question found a passage first. `evidence_for()` reads
the list and falls back to the old filter for pre-C17 state.

This is the same class of bug as the C14 reducer and the C8 ingestion dedup:
deduplication is correct for storage and wrong for attribution, and the fix
is to keep the mapping separately rather than to stop deduplicating.

`smoke_c17.py` records the baseline numbers — passages found, independent
sources, f1/f2/f3 — that C21 has to improve on.

**2026-09-06 — C17 live result: the reranker was returning sigmoids. Fixed.**

The C17 smoke run reported `max_rerank` of 0.96, 0.89 and 0.97, and
**f3 = 0.080**. Those are probabilities, not logits — C11's decision to
persist raw logits had been silently reversed since C11 itself.

**Cause.** `sentence-transformers` defaults `activation_fn` to
`nn.Sigmoid()` whenever `num_labels == 1`, which `bge-reranker-base` is. The
documentation is explicit about it; we constructed `CrossEncoder(model_name)`
with no activation argument and got sigmoid output.

**Why nothing caught it.** Sigmoid is monotonic, so the *ranking* is
identical — every retrieval test still passed, the smoke tests still passed,
and the reranker still improved nDCG and MRR at C13. The only casualty is f3,
the rank-1-to-rank-5 gap, which exists precisely to distinguish "sharp peak"
from "flat mush". Above ~0.95 the sigmoid compresses everything into a few
thousandths: the measured 0.080 would be roughly 6-9 in logit space. **The
sufficiency model would have been fit at C33 on a feature that cannot
distinguish strong evidence from marginally stronger evidence**, and the
resulting coefficient would have read as "f3 does not predict answerability"
— a false negative about the project's own design.

**Fix.** `CrossEncoder(..., activation_fn=torch.nn.Identity())`, with a
comment stating it is mandatory rather than preferred. Plus
`_assert_logits()`, which inspects each batch and logs an error (once) if the
scores carry the saturation signature: all within [0,1] with several above
0.9. It **warns and does not transform** — guessing an inverse sigmoid would
replace a visible bug with an invisible one.

**This is the fifth silent-degradation trap in the retrieval layer**, after
the bge query prefix (C9), bm25s dropping version numbers (C10), NLI label
ordering (C12), and sigmoid-vs-logit persistence (C11, which this one
reversed). The common shape is worth stating in the writeup: *every one of
them left the system working, produced plausible numbers, and would have
been reported as a finding.* None was caught by a unit test; four were caught
by deliberately inspecting real output, and this one by reading a number in
a smoke report that looked wrong for its units.

**Action required before C33:** any rerank scores already persisted — the
C13 evaluation corpus included — were produced under sigmoid. Re-running
`scripts.retrieval_labels evaluate` is not necessary (ranking is unchanged,
so nDCG/recall/MRR are unaffected), but **no f1/f2/f3 values recorded before
this fix may be used**, and the C17 baseline numbers must be regenerated
before C21 compares against them.

**2026-09-06 — C18. Synthesizer.**

`src/nodes/synthesizer.py`, plus `synthesizer.txt` and
`synthesizer_partial.txt`.

**The label map, as promised at C6.** Passage ids are content-addressed
(`Pa3f9c2b1d004`), which is right for storage and wrong to ask a model to
transcribe. A slip of one hex character produces a citation that does not
resolve — and **a citation that does not resolve is indistinguishable from a
fabricated one**. Both are a claim the critic cannot verify, so the system
would report a transcription error as a hallucination and the headline metric
would absorb it. The prompt therefore uses `P01`…`P24` and this module maps
them back; the real id never reaches the model.

**Invented labels are stripped, not kept.** When the model cites `[P47]` with
19 passages available, the marker is removed and the claim survives uncited.
That is deliberate: an uncited claim is marked UNSUPPORTED by the critic,
which is correct and visible, whereas a dangling citation either crashes the
critic's lookup or is silently skipped — and **a claim that looks cited but
was never checked is the exact failure this project exists to measure.** The
count is recorded, because a model inventing labels is a signal about prompt
quality.

**Evidence is grouped by sub-question, not sorted globally.** A global sort
by score lets one well-covered sub-question occupy every slot and starve the
others, producing a report that answers part of the question confidently and
ignores the rest — which would look like a good report and be a bad one.

**Abandoned sub-questions' evidence is demoted, not excluded.** The first
draft of `_select` skipped it; a test showed the fallback pass re-admitted it
anyway, which forced the question. Demotion is the better answer: an
abandoned sub-question was given up on because it was malformed, so its
evidence was retrieved for a bad query and is likelier to be off-topic — but
a passage can be a poor answer to one question and a good one for another,
and discarding evidence the system paid to retrieve is a stronger claim than
the status supports. Ordering it last means `MAX_PASSAGES` drops it first
when the budget binds, which is the effect wanted without the assertion.

**Two prompts, because PARTIAL is a different task.** The partial prompt
forbids speculation explicitly and demands the form "the evidence does not
establish X" rather than "X may possibly be the case". Hedged prose that
*reads* as an answer while establishing nothing is precisely what the
abstention layer exists to prevent, and it is the easiest failure to produce
by accident.

**The synthesizer does not run on the ABSTAIN path at all** (§3.3). There is
no report to write, and generating one invites the finalizer to show it.

**Section labels are shown to the model**, because the prompt asks it to
distinguish a measured result from a cited one and it cannot do that without
knowing whether a passage came from Results or Related Work (§4.2).

**2026-09-06 — C18 live result: uncited summary sentences. Prompt fixed;
constraint recorded for C23.**

The first real draft cited 8 markers across 7 of 19 offered passages, all
resolving, with no invented labels. But **4 substantial sentences carried no
citation**, and inspecting them showed they were not hallucinations — they
were *synthesis* sentences aggregating claims cited immediately above, e.g.
"In sum, FlashAttention-2's pattern is a tightly-coupled block-tiling scheme
that keeps data movement local to the GPU's fast memory hierarchy."

**Why this matters more than it looks.** The critic marks an uncited claim
UNSUPPORTED, and §5.5 counts unsupported claims toward the hallucination
rate. A correct, well-grounded summary of three cited claims would therefore
be scored as a hallucination. The headline metric would be measuring the
synthesizer's citation habits rather than the system's grounding, and it
would do so in the direction that makes the system look worse than it is —
which is less dangerous than the reverse but still wrong.

**Fix applied here:** both synthesizer prompts now state explicitly that a
summary sentence is a factual claim and must carry the citations of
everything it rests on, and distinguish a summary from a transition ("The
second approach differs" asserts nothing; "Both reduce memory traffic, but
differently" is a claim).

**Constraint for C23.** The prompt fix reduces the problem but cannot
eliminate it, so the critic must handle the residue. When segmenting claims
it needs to distinguish three cases, not two:
- a cited factual claim — verify against the cited passage;
- an **uncited** factual claim — UNSUPPORTED, correctly;
- a transition or discourse sentence — not a claim at all, and excluded from
  the denominator rather than counted as unsupported.

Counting discourse sentences in the denominator would depress every
grounding metric uniformly across the agent and all four baselines. It would
not change which system wins, but it would make the absolute numbers
meaningless and uncomparable to published citation-grounding figures.

**Secondary observation worth tracking:** only 7 of 19 retrieved passages
were cited (37%). That is a usable proxy for retrieval precision — if C21's
adaptive retriever is genuinely better, the citation rate should rise, since
fewer retrieved passages will be irrelevant. Recorded alongside the C17
baseline.

**2026-09-06 — C19. Controller and minimal graph. The system runs end to end.**

`src/controller.py` and `src/graph.py`.

**Hub and spoke.** Every node routes back through the controller via
`add_conditional_edges(node, controller.route, path_map)`, including the entry
point. The routing table in `controller.py` *is* the control flow rather than
a description of it. The alternative — hardcoded edges with conditionals
where the path branches — makes "why did it stop researching?" a question
about four files; here it is a question about one function, which is exactly
what C38's MAST annotation needs.

**Deterministic and LLM-free.** The controller makes no model calls, so the
whole policy is testable exhaustively without an API key and a routing bug
cannot hide behind sampling noise. The *decisions* are agentic (D1-D5 live in
the nodes); the *dispatch* is not. Conflating them would make the agency
claim unmeasurable.

**The full table is written once.** Nodes arrive across Phases 2 and 3, and
the controller skips any stage whose node is not registered. C19 runs
premise_checker → planner → retriever → synthesizer; the critic at C23 and
decider at C27 change no routing code, only the registry. The usual outcome —
routing growing a branch per commit until nobody can state the whole policy —
is what this avoids.

**New config key: `agency.skip_research_on_failed_premise`.** A refuted core
premise skips research and goes straight to the decision. The correction is
already in state from the premise check, and the decider abstains regardless,
so researching anyway spends the whole budget elaborating something known to
be false. Only CONTRADICTED triggers it; UNVERIFIABLE is silence and research
proceeds (C15). It is a config key rather than a constant because §6.5 may
want to ablate it.

**Two loops caught by tests, both costing real money.**

The first: with the planner absent and an empty plan, routing fell through to
the synthesizer, which returns an empty draft, which leaves `not
state["draft"]` true, which routes to the synthesizer again. Guarded by
requiring evidence before synthesis — correct in its own right, since no
evidence means no report.

The second, which the first guard did not close: with evidence present and
the model returning an empty string, the same loop reappears. Fixed in two
places. `synthesizer_node` now reports an empty draft as an **error** — a
silently empty result is a failure and must be recorded as one — and the
controller refuses to re-enter the synthesizer once `state["error"]` is set.
**Each iteration of that loop was an LLM call**, so it would have burned a
day's quota before the recursion limit fired.

**Phase 2 milestone reached.** The system runs end to end, checkpoints after
every node, and resumes in a fresh process. Everything after this makes it
agentic (C20-C22) and calibrated (C26-C27) rather than building new
machinery.

**2026-09-06 — C19 live result: node spans were never wired. Fixed.**

The first end-to-end run succeeded — premise check, plan of 3, three
retrieval rounds, 22 passages, a 2898-character cited draft, correct routing
with reasons, and a clean resume from checkpoint. The Groq fallback also
fired live (`429 on openai/gpt-oss-120b — switching model`), which is the
first confirmation of C2's chain under real load.

Two smoke checks failed, and both were the script misreading the trace rather
than the system misbehaving — but they exposed a genuine gap.

**C4 built the `tracer.node()` span machinery and nothing ever used it.**
Nodes emitted no NODE_ENTER or NODE_EXIT events, so:
- `TraceReader.nodes_visited()` returned empty, and the trace recorded
  *routing* without recording what ran between routes — no node durations at
  all;
- every routing decision appeared to originate at START, because
  `route()` reads the node stack and the stack was always empty.

Both matter for C38. "Which node was slow" and "what ran before this
decision" are among the first questions a failure annotation asks, and
neither was answerable.

**Fix.** `build_graph` now wraps every registered node in `tracer.node(name)`,
so entries, exits and durations are recorded. And the tracer remembers the
last completed node: the controller runs on a *conditional edge*, i.e. after
the node has exited, so the stack is legitimately empty by then and the
origin has to come from somewhere else.

Worth noting the shape of this one. It is not a logic error — every unit test
passed, the system did the right thing, and the only symptom was a blank line
in a report. **The trace was quietly less useful than it appeared**, and the
cost would have landed at C38 with the test split already spent. That is the
sixth instance of the same pattern recorded in this document, and the first
outside the retrieval layer.

**2026-09-06 — C20. Sufficiency features.**

`src/sufficiency/features.py`, wired into the retriever so f1-f10 are
recomputed every round.

**Missing is not zero, and the distinction is the main design decision.**
At C20, f5 (contradiction rate) and f6 (entailment strength) are genuinely
unavailable — contradiction scanning is not wired into the retriever and the
critic lands at C23. They return `None`. `to_vector()` then emits a neutral
imputation **and an explicit `_missing` indicator** for every feature.

Imputing 0.0 for f5 without the indicator would tell the model "no
contradictions were found" when the truth is "nobody looked" — two very
different states collapsed into one, and the coefficient fit at C33 would be
meaningless. With the indicator the model can also learn that missingness
itself predicts something, which it plausibly does: a sub-question whose
critic never ran is one the system gave up on.

**Dimensional consistency is a hard requirement**, not a nicety.
`FEATURE_NAMES` fixes the order and every extraction returns every key. A
vector whose width depends on what happened cannot be stacked into a design
matrix, and that failure would surface at C33 as a shape error with the eval
already paid for.

**Units are deliberately left unscaled.** f1-f3 are logits (unbounded),
f4/f8 are counts, the rest are in [0,1]. Standardisation belongs in the model
pipeline at C26 — scaling at extraction time would make a stored feature
depend on the batch it was extracted with, so a feature logged during a run
could not be compared with one logged a week later.

**Two places where None beats a number**, both inherited from earlier
decisions: f3 is None below five results (a zero gap asserts "uniformly
flat", which four passages do not license — C11), and f4 is None with no
evidence at all ("no sources" and "zero independent among those found" are
the same number but not the same situation).

**r2_min_sufficiency is reported alongside the mean** because a report
resting on one unsupported sub-question is unsafe however well the others
went, and averaging hides precisely that.

**Documented deviation from §5.2 — f10.** The spec describes "gap between the
question's implied timeframe and source dates". Extracting an implied
timeframe costs an LLM call per question, and the premise checker already
costs two; the guard would start costing more than the research. f10 measures
**evidence recency** instead (median publication date against an 8-year
horizon), which is a proxy. It still carries the Tier D4 signal — a question
whose answer has moved retrieves old evidence — but it will **not** catch a
recent question answered with recent but superseded evidence. This belongs in
the writeup's limitations, stated plainly rather than implying the full
version was built.

**Features are recomputed every round, not only at the end.** D3 reads them
at C21 to decide whether to stop, so they must exist while a sub-question is
still in flight; and per-round logging means the trace shows whether a second
round actually improved the evidence, which is what separates a useful
re-retrieval from a retry.

**2026-09-06 — C20 live result: two bugs, one loud and one silent.**

The feature vectors came out well — f1 ranging 6.9-8.6, f3 2.6-6.0, f4 4-7 —
so the signal is there. But the run surfaced two defects.

**Loud: a 400 from Groq killed the run outright.** `json_validate_failed`
with an empty `failed_generation` — the model failed to produce parseable
JSON under `response_format: json_object`, and Groq validates that *server
side*, returning 400 instead of the text. C2's `classify()` treated every 400
as fatal, so one transient generation failure ended a ten-question run on
question six.

Worse than the crash: **the provider is stricter than our parser.** C2 built
a repair layer for fences, trailing commas and truncation, and server-side
enforcement discards exactly the responses it was built to fix, before we
ever see them. `classify()` now returns `retry_plain` for this case — same
model, enforcement off, repair layer in play — and escalates to the next
model only if that also fails. `context_length` and similar 400s now
`switch` rather than die; a genuinely malformed request is still fatal,
because retrying a code bug only wastes quota.

**Silent, and the more dangerous one: f5 read 0.00 on all ten questions.**
Contradiction scanning has never been wired into the graph. `ResearchState`
initialises `contradictions` to `[]`, so an unscanned run and a
scanned-and-clean run are **indistinguishable from the data alone** — and
`_contradiction_rate` read the empty list as "scanned, no disagreement
found".

The feature was asserting agreement that nothing had checked. At C33 the
model would have been fit on a constant mislabelled as an observation, and
the resulting coefficient would have read as "cross-source disagreement does
not predict answerability" — a false negative about one of the project's own
design claims, produced by a default value. Fixed with an explicit
`contradictions_scanned` flag, defaulting to False, which C21 flips where the
scan actually runs.

This is the seventh instance of the recorded pattern, and the sharpest
illustration of why C20 insists that **missing is not zero**: the rule was
already written, and the bug slipped in through a default that made missing
*look* observed.

`smoke_c20.py` now survives a failed question rather than discarding nine
good vectors with the tenth.

**2026-09-06 — C20 second run: a self-inflicted quota bug, and a useful
finding about f8/f9.**

**The bug was in the fix.** Folding `retry_plain` into the `switch` branch
meant a JSON validation failure reached `_exhaust_locally()`, which records
the model's *entire remaining daily token budget* as spent. So one
badly-formatted response burned a model for the day in the local ledger, the
chain fell through to the next, and three models were dead after five
questions with almost nothing actually consumed.

The failure mode is worth naming: **the ledger became wrong in the
conservative direction**, which looks like prudence and is not. Nothing
errored, no quota was really lost, and the symptom was "the eval mysteriously
stopped" — exactly the shape a quota ledger exists to prevent. A genuine 429
is now the *only* path that exhausts a model; JSON failures and
`context_length` move on with the model's quota untouched. Four regression
tests pin this, including one asserting a format failure on question one does
not starve question two.

**f8 and f9 are constant, and that is the most useful line in the table.**

| feature | C20 (static) | what makes it vary |
|---|---|---|
| f8 rounds consumed | 1.00, stdev 0 | D3 deciding to go deeper |
| f9 route escalation | 0.50, stdev 0 | D2 escalating to another route |

These two features **can only vary if the retriever is adaptive**. Under the
static policy every sub-question gets exactly one round on one route, so
both are constants by construction. That makes them a second, independent
check on the agency claim alongside C35's trace counts: if f8 and f9 are
still constant after C21, D2 and D3 changed nothing, and no ablation is
needed to know it. Worth stating in the writeup — a feature that only moves
when the agent is adaptive is a direct measurement of adaptivity.

The five features that do vary (f1 6.91-8.64, f2 3.94-7.77, f3 2.58-5.99,
f4 4-7, f10 0.33-0.64) carry real spread across only five questions, which
is the encouraging part.

**f7 was "never observed" for a script reason, not a feature reason** — the
smoke test ran the planner without the premise checker. Fixed; it now runs
the checker so f7 is exercised.

**2026-09-07 — C20 complete run. The first evidence that the feature vector
separates answerable from unanswerable questions.**

The ledger rolled over at midnight and cleared the poisoned state on its own;
the reset tool confirmed it was already at 0/200000 rather than genuinely
spent. All ten questions ran.

**f1 now ranges -1.93 to 8.64 (stdev 3.85).** Negative logits mean the
cross-encoder judges that nothing retrieved answers the query — a signal that
did not exist at all while the reranker was returning sigmoids (C17 fix),
where everything compressed into [0.89, 0.97].

Grouping the ten questions by what the C13 labelling already told us about
corpus coverage:

| | f1 mean | f1 range |
|---|---|---|
| Well covered (≥3 fully-relevant passages in the C13 pool) | **7.17** | 4.74 to 8.64 |
| Poorly covered (≤1) or false premise | **0.02** | -1.93 to 2.58 |

| feature | worst good | best bad | separation |
|---|---|---|---|
| f1 max rerank | 4.74 | 2.58 | **clean** |
| f2 mean top-3 | 3.94 | 1.47 | **clean** |
| f3 score gap | 1.27 | 5.05 | overlaps |
| f4 independent sources | 4.00 | 6.00 | overlaps |
| f7 premise grounding | 0.83 | 1.00 | overlaps |
| f10 recency | 0.33 | 0.93 | overlaps |

The three questions the C13 labelling flagged as corpus gaps — rq20
(perplexity, 1 grade-2), rq21 (limitations, 1), rq29 (RAG failure modes, 0) —
land at f1 of 1.16, 2.58 and -1.75. The false-premise question lands at
-1.93. **The features found the same questions the human labelling did**,
without being told.

**What this is and is not.** It is a signal check on ten hand-picked
questions with no labels, not a result: n=10, no held-out split, and the
grouping uses the C13 pool as a proxy for answerability. Claim 1 (§1.4) is
tested at C33 by fitting the calibrated model and at C36 on the held-out 24,
and nothing here substitutes for that. What it does establish is that the
vector is worth fitting a model to — which before this run was an assumption.

**f4 separates in the wrong direction**, and that is worth knowing early:
poorly-covered questions averaged 5.25 independent sources against 5.67 for
well-covered ones. Retrieval returns *something* from many sources regardless
of whether any of it answers the question, so source count measures breadth,
not sufficiency. On its own it may be near-useless; its value, if any, will
be as an interaction with f1 — many sources AND high rerank is different from
many sources and low rerank. Worth noting in the C33 coefficient discussion
rather than being surprised by it then.

**f8 and f9 remain at stdev 0**, exactly as predicted. They are constants
under the static policy by construction, and they are the two features that
can only move if D2 and D3 are live. They are the direct measurement of
whether C21 does anything.

**2026-09-07 — C21. Adaptive retriever. D2 and D3 live.**

`src/nodes/adaptive_retriever.py`, subclassing `StaticRetriever` so the
*only* difference between the two is the decision. A2 and A3 restore the
static policy while everything else stays fixed, and that comparison is only
clean if nothing else differs.

**Where the LLM is, and where it deliberately is not.**

D3 (stop / deeper / wider / give up) is decided from features, not by a
model. A sub-question whose best passage scores 8.6 is plainly answered; one
scoring -1.9 plainly is not. Asking a model costs ~2,500 tokens per
sub-question per round against a 200,000-token daily budget, and it makes the
decision *less* auditable — a threshold on f1 can be inspected, "I think
that's enough" cannot.

This is still adaptive in the sense §2.1 requires. The decision is
**conditioned on the evidence retrieved**, so freezing it changes behaviour,
which is exactly what A3 measures. Adaptive means the outcome depends on what
happened, not that a language model was consulted. Stating this now matters,
because "but it's only a threshold" is the obvious interview challenge and
the answer is the falsifiable test, not the mechanism.

D2's *query reformulation* does use the LLM, because it genuinely needs
language: no threshold can know that "what perplexity does the model reach"
should become "WikiText-103 perplexity results table", and that rewrite is
where recovery actually comes from.

**Cost: one LLM call per escalation, zero for a sub-question answered first
time.** Round one has no history to condition on, so conditioning there would
be vacuous — the common case is free, and only failure costs anything.

**Thresholds fitted to measured data, not guessed.**
`sufficient_min_rerank: 4.0` sits inside the gap the C20 run measured:
well-covered questions averaged f1 7.17 (worst 4.74), corpus gaps averaged
0.02 (best 2.58). `hopeless_max_rerank: 0.0` is the other side of it. Both
live in config so C33 can revisit them once the calibration split exists.

**Two guards against §2.4's anti-patterns.** A reformulated query identical
to one already attempted is rejected and the sub-question falls back rather
than looping — "if iteration 2 issues the same queries as iteration 1, you
have a retry, not a re-plan". And when the LLM is unavailable, the route
escalates deterministically rather than repeating a route that just failed.

**The graph now chooses its retriever from the agency flags**, so A2 and A3
are a config change rather than a code path. With both frozen it instantiates
`StaticRetriever` directly — the adaptive class with every decision disabled
would behave identically, but running the original makes "the ablation
restores C17" a fact rather than a claim.

**f8 and f9 are the acceptance test that matters.** They are constants under
the static policy by construction, so if they are still constant after this
commit, D2 and D3 changed nothing and no ablation is needed to know it.

**2026-09-07 — C21 live run: D2 was decorative by construction. Two fixes.**

The smoke test reported a **zero delta on every evidence metric** — f1, f2,
f3, sources and passages all identical between static and adaptive — while
costing 3 extra LLM calls and 4 seconds. The adaptive retriever was doing
work and changing nothing. Two causes, and the first is the more serious.

**1. The route was never used.** `_execute` called
`self.retriever.retrieve(query, top_k=...)` with no filters. The route was
written into `attempted_routes`, logged in the trace, shown in the smoke
output — and then discarded. Escalating from `arxiv_meta` to
`arxiv_fulltext` searched the identical corpus and returned byte-identical
passages.

This is **§2.4's first anti-pattern reached by omission**: "every LLM call is
a text transformation... if no LLM output ever changes which node runs next,
the graph is a straight line." Here the LLM output changed a field that
nothing read. The trace showed an escalation; the system performed none.

Worth sitting with, because it is the exact failure the project exists to
detect, and it survived a full commit with 29 passing tests. The tests
verified that the route was *recorded*, never that it *mattered* — and the
smoke test caught it only because it compared against the static baseline
rather than checking the adaptive path alone. **A test that the decision was
made is not a test that the decision had an effect.**

Routes now map to payload filters (C9's machinery): `arxiv_meta` to
abstracts, `arxiv_fulltext` to paper bodies with abstracts excluded, `web` to
web sources, `evidence_store` unfiltered. An empty slice falls back to an
unfiltered search, because a route finding nothing is a fact about the corpus
rather than about the query.

**2. `insufficient` is terminal, and the adaptive retriever used it to mean
"try again".** `TERMINAL_STATUSES` includes it, so `retrieve_all` stopped
after round one on every sub-question. The reformulated query was computed,
charged to the budget, stored — and never used. `in_progress`, already in the
`Status` literal and already excluded from `TERMINAL_STATUSES`, is now the
continuation state; `insufficient` keeps its original meaning of "finished,
without enough evidence".

Both fixes are covered by regression tests that assert the *effect* rather
than the record: that filters reach the retriever, and that `retrieve_all`
genuinely runs a second round.

**2026-09-07 — C21 working. First real evidence that D2 and D3 do something.**

With routes actually filtering and `in_progress` non-terminal, the adaptive
retriever recovered a question the static one could not:

```
round 1  [arxiv_meta]      "what proportion of the chip's arithmetic
                            capability does the improved attention kernel
                            actually manage to use"          -> f1 -2.04
round 2  [arxiv_fulltext]  "FlashAttention-2 chip arithmetic utilization
                            percentage of arithmetic capacity"
round 3  [arxiv_fulltext]  "FlashAttention-2 chip arithmetic utilization
                            72% model FLOPs"                 -> f1  6.01
```

Vernacular phrasing to technical vocabulary to the specific number, with the
route escalating from abstracts into paper bodies. **This is the case study
for §6.5 and the interview answer to "is it actually agentic?"** — a static
retriever issues the first query and stops at f1 -2.04.

**The comparison on the C17 question is mixed, and the mixture is
informative:**

| metric | static | adaptive | |
|---|---|---|---|
| f1 max rerank | 3.07 | **4.79** | better |
| f2 mean top-3 | 1.33 | **3.10** | better |
| passages | 14 | **27** | more |
| f3 score gap | 7.86 | 2.92 | worse |
| f4 independent sources | **12** | 2 | much worse |
| cost | 3 retrieval, 0 LLM, 10s | 8 retrieval, 5 LLM, 52s | 5x slower |

**f4 collapsing 12 → 2 was a real defect, now fixed.** The planner suggested
`arxiv_fulltext` for all three sub-questions, so every one started inside
paper bodies. Full-text chunks concentrate in the handful of ingested papers;
abstracts span every paper a search returns. Depth bought precision and cost
breadth — a bad trade to make *before the cheap route has even been tried*.

§3.3 already said so: the reader is "invoked only when the retriever decides
depth is needed (D3), which makes depth an **earned** cost rather than a
default". A planner suggesting full text up front bypasses D3 entirely. The
first attempt is now clamped to a cheap route; escalation still reaches full
text, but only after a shallow attempt has failed.

**f3 must be read jointly with f1, not alone.** Static scored f3 7.86 with f1
3.07 — a "sharp peak" where the peak itself is mediocre and ranks 2-5 are
terrible. Adaptive scored f3 2.92 with f1 4.79: several decent passages
rather than one acceptable one among junk. A high gap over a low maximum is
not evidence quality, and the C33 model must have both features available to
disentangle them. Worth watching whether the fitted coefficients reflect
that; if f3 gets a large positive weight on its own, the model has learned
something misleading.

**The cost is real and must be reported.** 5x wall clock, 5 LLM calls, 8
retrieval calls against 3. §6.7's framing applies: the comparison that
matters is cost per *correctly-answered-or-correctly-abstained* question, not
cost per question. sq3 ending `insufficient` after three honest rounds is
part of what the extra cost bought.

**2026-09-07 — C21 third run: f4 recovered, and a schedule masquerading as a
decision.**

Clamping the first attempt worked: independent sources back to 12, matching
static. But the run exposed something more important.

**Every sub-question ran exactly 3 rounds — the round limit — and reached
f1 3.07, which is exactly what the static retriever reached in one round.**
9 retrieval calls against 3, 6 LLM calls against 0, 71 seconds against 8, for
an identical headline number.

The cause: `sufficient_min_rerank: 4.0` was calibrated on the C20 run, where
retrieval was *unfiltered* and well-covered questions scored f1 7-8.6. With
route filters live the candidate pool is a slice of the corpus, so f1 is
systematically lower — abstracts alone cannot score what the whole corpus
could. **Thresholds calibrated before filtering do not transfer after it**,
which is worth remembering at C33 when τ is chosen.

But the threshold was the symptom. The defect was that the retriever had
**only an absolute test**: is the evidence good enough? With nothing able to
clear the bar it escalated until it ran out of rounds, every time, on every
sub-question. That is §2.4's anti-pattern exactly — "the loop counter is the
only thing that changes between iterations" — and it would have passed an
ablation naively, because A3 (one round, always stop) really would have
produced different numbers.

**Fix: a marginal test alongside the absolute one.** If a round improves f1
by less than `min_improvement` (0.5) over the best so far, stop — further
rounds are unlikely to help. Whether that stop is `sufficient` or
`insufficient` depends on the evidence held, not on the fact of stopping.

This is what makes the number of rounds **depend on the evidence**: an easy
sub-question stops at 1, a plateauing one at 2, and only a genuinely
improving one runs to 3. A test asserts exactly that property.

**The smoke check was also testing the wrong thing.** It compared f8/f9
variance *across sub-questions within one run*; three sub-questions of a
single question are often genuinely similar, so that measures the question's
shape rather than the retriever's behaviour. It now compares adaptive against
the static baseline — the comparison the ablations actually make — and
separately flags the schedule signature (every sub-question hitting the round
limit).

**2026-09-07 — C21 complete. All criteria met; the honest reading of the
numbers.**

```
STATIC    sq1 sufficient  r=1   sq2 sufficient  r=1   sq3 sufficient  r=1
ADAPTIVE  sq1 insufficient r=2  sq2 sufficient  r=3   sq3 insufficient r=2
```

Rounds now vary with the evidence (2, 3, 2 against a flat 1), routes escalate,
queries are reformulated, and cost fell from 71s to 18s once the marginal
test was added.

**The most important difference is not in the delta table.** Static marked
every sub-question `sufficient`; adaptive marked two `insufficient`. Static
never *checked* — one round, no evaluation, status assigned by whether
anything came back at all. Adaptive examined the evidence and reported that
two sub-questions did not reach the bar.

Those two labels are what D5 reads. The difference between a system that
answers everything and one that knows what it lacks is invisible to f1, f2
and f3, and it is the thing this project is actually about. Any comparison
table that reports only the evidence metrics understates the adaptive
retriever in exactly the dimension that matters — worth stating when the
ablation results are written up.

**On the evidence metrics themselves, the result is modest and should be
reported as modest:**

| | static | adaptive | |
|---|---|---|---|
| f1 max rerank | 3.07 | 3.07 | unchanged |
| f2 mean top-3 | 1.33 | **2.57** | better |
| passages | 14 | **35** | more |
| f3 | 7.86 | 1.54 | see below |
| sources | 12 | 12 | unchanged |
| cost | 3 retrieval, 0 LLM, 9s | 7 retrieval, 4 LLM, 18s | 2x |

f1 being *identical* is informative rather than disappointing: both
retrievers used `arxiv_meta` on round one and found the same best passage
immediately. Escalation then added depth — f2 up, passages up — but could
not improve on a peak the corpus had already yielded. **When the corpus has
a ceiling, more rounds buy breadth, not a better top passage.** That is a
real finding about when D3 helps and when it cannot.

f3 falling from 7.86 to 1.54 is the joint-reading problem again: static's
"sharp peak" was one acceptable passage among junk, adaptive's flat
distribution is several decent ones. Reported alone, f3 says static won.

**No further threshold tuning here.** Fitting `sufficient_min_rerank` to this
one question would be overfitting to a single example, and whether D2 and D3
earn their cost is C35's question across 24 benchmark questions, not C21's
across one. The thresholds stay in config and are revisited at C33 with the
calibration split.

**2026-09-07 — C22. Budget allocation (D4). Phase 2 complete.**

`src/sufficiency/allocation.py`. `MarginalValueAllocator` is the adaptive
counterpart to C5's `UniformAllocator`, which *is* ablation A4.

**Value is not monotone in how badly a sub-question is doing**, and that is
the whole idea. It peaks in the middle:

| state | value | why |
|---|---|---|
| already sufficient | 0.0 | nothing left to buy |
| just below the bar | high | one more round plausibly closes it |
| far below the bar | low | the corpus does not appear to have it |
| never attempted | 1.0 | unknown, and unknown must be tried |

An allocator that funds the weakest sub-question throws budget at corpus
gaps; one that funds the strongest spends on questions already answered.
Both are easy to write by accident, and a test pins the non-monotonicity so
neither can creep in.

**Untried sub-questions are guaranteed a first attempt before allocation
touches anything.** A sub-question nobody has retrieved for has no evidence
*because nobody looked*, so any score-based estimate of its prospects is a
guess dressed as a measurement. Starving it would mean D4 is pre-judging
rather than allocating — and it would systematically starve exactly the
sub-questions whose difficulty the planner failed to anticipate.

**Plausibility decays with rounds already spent.** This is f8's rationale
from §5.2 ("many rounds to reach thin evidence is a bad sign") used as a
*decision* rather than only as a feature: a sub-question on its third round
at f1 1.0 is a worse bet than one on its first round at f1 1.0, though their
evidence is identical.

**`next_sub_question` makes the allocation load-bearing.** §3.3's routing
table says the controller picks "highest-value SQ per D4". Without it the
retriever takes the first pending sub-question in plan order and the
allocation is a number nobody reads — the same defect as C21's unused route,
which is recent enough to be worth guarding against deliberately. The node
now asks the allocator; with no allocator it falls back to plan order, which
is precisely what A4 restores.

Allocation uses largest-remainder apportionment so shares sum exactly to the
pool rather than losing up to n-1 calls to truncation — the same correctness
point as C5's `_distribute`.

> **Phase 2 exit criterion met.** The trace of a single run visibly shows the
> system changing its mind: a different route on retry, a reformulated query,
> a round count that depends on the evidence, and uneven budget spend.

**2026-09-07 — C22 live run: D3 and D4 overlap, and that is a prediction
worth recording before C35.**

The run behaved correctly:

```
sq1  "What fraction of theoretical peak FLOPs does FlashAttention-2 reach?"
     sufficient,  1 round,  f1  7.01
sq2  "What makes retrieval augmentation fail on questions requiring
      synthesis?"  (C13: zero fully-relevant passages in the pool)
     abandoned,   2 rounds, f1 -0.29
```

The smoke test reported two WARNs because it sampled allocation *after*
`retrieve_all` finished, by which point both sub-questions were terminal,
every value was 0.0 and there was nothing left to allocate. The system was
right and the measurement arrived too late. The script now steps through
rounds and samples while sub-questions are still open.

**The substantive finding: D3 cut the loss before D4 could.** The hopeless
sub-question was abandoned after two rounds because round two did not
improve on round one, so the budget D4 would have withheld was never
requested.

This has a direct consequence for §6.5. **A4 (uniform split) with D3 still
live may show little or no effect**, because D3 already prevents the waste
that D4 exists to prevent. The two surfaces are not independent: D3 stops a
losing sub-question, D4 declines to fund one. Recording the prediction now
matters for two reasons — it is intellectually cheap to claim afterwards that
a null result was expected, and the honest reading of a small A4 effect is
"its job was already being done elsewhere", not "budget allocation does not
matter".

If A4 does come out flat, the informative follow-up is an A3+A4 pair: freeze
both and see whether the combined effect exceeds the sum of the individual
ones. That is outside §6.5's one-surface-at-a-time design, so it would be an
addition to report separately rather than a change to the ablation table.

**2026-09-07 — C22 per-round trace: two bugs the aggregate view hid.**

Sampling allocation during the run rather than after it made both visible
immediately.

**1. The first choice of every run was backwards.** Every untried
sub-question scores exactly 1.0, so the opening choice is always a tie, and
`max(scored, key=(value, id))` resolved it lexically — so the run opened by
retrieving for `sq2`, the hopeless one, purely because "sq2" sorts after
"sq1". Ties now break toward **plan order**, which carries the planner's
reasoning about sequence; id order carries nothing.

**2. A converging sub-question was abandoned.** sq2 went from f1 **-4.21 to
-0.29** between rounds — an improvement of 3.9, eight times
`min_improvement` — and was abandoned for still being below zero. At that
rate the next round would have cleared the bar.

The fix changed the shape of the stopping decision rather than patching a
threshold. `_judge` now asks two questions in order:

1. Is the evidence good enough *and* corroborated? → stop, `sufficient`.
2. Is any further work coming — has it plateaued, or are the rounds gone?
   If so, the **level** decides the label: above the bar `sufficient`, at or
   below `hopeless_max_rerank` `abandoned`, in between `insufficient`.
3. Otherwise keep going, **including from deep below the bar**, as long as
   it is still climbing.

The principle, worth stating in the writeup because it generalises: **the
absolute level says where the evidence is; the improvement says where it is
going, and only the second justifies stopping early.** Abandoning on level
alone discards sub-questions that are converging, which is the opposite of
cutting losses — it cuts the ones about to pay off and keeps funding the
ones that have flatlined at a mediocre score.

This also tidied a real inconsistency: the hopeless check and the marginal
check were asking the same question from two sides and could disagree, so a
stagnant sub-question below zero was being labelled `insufficient` by
whichever test happened to fire first. They are now one branch.

**2026-09-07 — C22 verified. Where D4's value actually shows.**

With both fixes in, the per-round trace reads correctly:

```
round 1  D4 chose sq1   sq1 sufficient f1 7.01 (value 0.000)
                        sq2 pending              (value 1.000)
round 2  D4 chose sq2   sq2 in_progress f1 -4.21 (value 0.050)
round 3  D4 chose sq2   sq2 in_progress f1 -0.29 (value 0.050)
```

sq1 is chosen first on the tie (plan order), finishes in one round, and
drops to value 0.000. sq2 climbs from -4.21 to -0.29 and is **not**
abandoned, because it is still improving.

**The D4 win is measured against the uniform baseline, not between
sub-questions.** The final allocation table makes it concrete:

| | uniform (A4) | marginal (D4) |
|---|---|---|
| sq1 (finished in round 1) | 10 | **0** |
| sq2 (still open) | 10 | **20** |

Uniform would commit half the remaining budget to a sub-question that was
already answered. That is where the saving lives, and it is invisible if the
check only asks whether the answerable sub-question got more than the
hopeless one — the comparison the smoke test originally made, and the reason
it reported a spurious warning on a correct run.

Worth carrying into §6.5's reporting: **A4's effect is a cost difference, not
an evidence-quality difference.** Freezing D4 does not make the evidence
worse, it makes the same evidence more expensive — so an ablation table
reporting only nDCG-style quality metrics would score A4 as having no effect
while it burns half the budget. §6.7's cost-per-correctly-resolved-question
framing is what catches it.

---

## Phase 3 — verification and decision

**2026-09-07 — C23. Critic with entailment judgment.**

`src/nodes/critic.py` and `src/prompts/critic.txt`. Five-way routing on what
to *do* about a verdict is C24; this node decides only what is true.

**Three categories, not two** — the C18 constraint, implemented. A draft
contains cited claims, uncited claims, and sentences that assert nothing.
`NOT_A_CLAIM` sentences are excluded from the denominator entirely. Counting
them would depress every grounding metric uniformly across the agent and all
four baselines: not changing which wins, but making the absolute numbers
meaningless and incomparable to published citation-grounding figures.

The classification is deliberately biased toward CLAIM when the model is
unsure. Judging a transition is harmless; excusing a claim is not.

**Two bugs found while testing, both about conflating distinct things.**

*Segmentation.* A citation written after the full stop — "…reaches 73%.
[P1a2b…]" — was split onto the *following* sentence, crediting the wrong
claim and leaving the real one uncited. Models produce both orders. Leading
citations are now re-attached to the sentence they actually support.

*Uncited sentences.* The first version skipped them entirely, on the
reasoning that a claim with no citation is UNSUPPORTED by definition and
asking the model costs tokens. That conflated **"no citation"** with **"not
a claim"**, and the gap was papered over with a length heuristic — which
cannot tell "The second approach differs" (28 characters, pure discourse)
from "FlashAttention-2 reaches 73% of peak" (also short, a claim). Both land
in the hallucination rate if guessed wrong, in opposite directions.

Now every substantial sentence is classified, cited or not. A cited sentence
needs two judgments — is it a claim, and does its citation support it. An
uncited one needs only the first; the **absence of a citation** then decides
the verdict, whatever the model says about support it could not have checked.

**One call for the whole draft** (§7.1). Per-claim calls would be 8-10 per
question against a budget of roughly 9, so the critic alone would exceed the
run. Batching also reduces variance: one judge seeing all claims together
applies a more consistent standard than ten independent calls.

**An unparseable verdict defaults to UNSUPPORTED.** Claiming support the
critic never gave is the one error the grounding metric cannot survive, so
every ambiguity resolves against the claim.

**Contradiction findings are incorporated** (§4.6): a passage in a
cross-source disagreement is flagged in the prompt, and a claim that picks
one side without acknowledging it is PARTIAL at best.

The prompt names three traps explicitly, because each produces a confident
wrong verdict: a claim can be **true and unsupported** (the model's own
knowledge is not the evidence under test); a Related Work passage describes
**someone else's** work, so attributing it to this paper is unsupported
however accurate the number; and numbers must match in the direction that
matters ("about 70%" from a passage saying 73% is fine, "73%" from "about
half" is not).

**2026-09-07 — C24. Five-way critic routing (§2.3).**

`src/nodes/critic_router.py` and `src/prompts/critic_router.txt`, registered
in the controller as a node after the critic.

**Why it is not an `if` statement.** The naive version routes on the verdict:
`UNSUPPORTED → re-retrieve`, everything else → finalize. But **four of the
five outcomes can follow a single UNSUPPORTED verdict**, and which is right
depends on *why* it failed — whether the queries tried were phrased the way
sources phrase it, whether the sub-question is answerable as asked, whether
the evidence is silent or contradictory. None of that is in the verdict. A
test fires all five from the same verdict, which is the clearest statement of
the point available.

**Gates are facts; the rest is judgment.** Two things are decided without the
model: a route needing budget that does not exist is unavailable, and a
sub-question at its revision ceiling cannot be revised. Offering the model an
option it cannot have invites it to pick one and have the code silently
substitute something else — which makes **the trace a record of a decision
that was never taken**, the exact defect C21's unused route turned out to be.
When the model picks an unavailable route the fallback is recorded as
"RE_RETRIEVE unavailable", not quietly rewritten.

**Two biases, both toward honesty**, stated in the prompt. RE_RETRIEVE vs
UNRESOLVED resolves to UNRESOLVED: an admitted gap is a usable result, a
third failed retrieval is spent budget and the same gap. DROP vs HEDGE
resolves to HEDGE: removing a claim removes the reader's chance to judge it.

**The decisions change control flow, not just records.** RE_RETRIEVE reopens
the sub-question (`in_progress`), so the controller routes back to the
retriever; REVISE_PLAN marks it `insufficient` for the planner; UNRESOLVED
writes a gap that feeds D5. DROP_CLAIM and HEDGE change the report rather
than the research and are applied by the finalizer at C28.

The node **clears the draft** when further work is chosen. Leaving it would
let a stale draft reach the decider as though it reflected evidence gathered
afterwards — a quiet way to report a verified conclusion that was verified
against different evidence.

**A5's static counterpart is binary routing**: everything unsupported is
re-retrieved if budget allows, otherwise left alone. That is precisely the
conditional edge §2.3 describes as "not a decision", and it costs **zero**
LLM calls — so A5 measures the value of the judgment, not of the extra call.

**2026-09-07 — C25. Planner revision mode (D1).**

`Planner.revise()` and `src/prompts/planner_revise.txt`. One node, two modes:
the controller routes to the planner both when the plan is empty and when a
sub-question is failing, and which is meant is visible from the state — a
plan that exists cannot be decomposed again.

**C16's `rationale` field is what makes four options possible.** The prompt
shows the reviser *why the sub-question exists*, alongside its attempted
queries, routes and best relevance score. Without the purpose line every
failure looks identical and the four actions collapse into "try again" —
which is §2.4's second anti-pattern, and the reason the field was recorded
nine commits before anything read it.

**What a rewrite resets, and what it does not.** A rewritten sub-question
gets a **fresh round counter**, because it is a different question in
substance and leaving it at its round limit would make revision useless
exactly when it is needed. It **keeps `attempted_queries`**, so D2 cannot
reissue a query that already failed. And it **spends a plan revision**.

The ceiling that bounds D1 is `max_plan_revisions`, *not* the round counter.
That separation matters: the two ceilings would otherwise interact, and a
late rewrite would silently do nothing because the sub-question was already
out of rounds.

**A rewrite that is not a rewrite abandons instead.** Text that is
substantially the same as the original would consume a revision and change
nothing — the loop counter being the only thing that changes between
iterations. The check is explicit rather than trusted to the prompt.

**MERGE does not modify the sibling it merges into.** Broadening a sibling
would invalidate the retrieval it has already completed. The failing
sub-question is marked abandoned with a note recording what covers it, and —
unlike a genuine abandonment — **no gap is recorded**, because a sibling has
the ground. Merging into a sub-question that is not in the plan does record
a gap, since nothing covers it.

**Revision failure abandons rather than stranding.** A sub-question left
non-terminal after a failed revision would send the controller back to the
planner forever. Abandoning is the honest fallback: it was tried, the fix
could not be decided, and the gap is reported.

**Revision is traced `was_adaptive=True`**, unlike initial decomposition
(C16), which happens in every configuration including the A1 ablation. The
two halves of D1 are deliberately distinguished in the trace so C35 counts
only the adaptive one.

**2026-09-07 — C26. The sufficiency model. A correction to §5.3, made before
fitting rather than after.**

`src/sufficiency/model.py`. Machinery only; fitting happens at C33.

**§5.3 as written does not work, and it is better to say so now.** The spec
is "logistic regression on the ~10 sub-question features and ~5 run-level
aggregates", fit on 24 calibration questions:

| design | n | p | n/p |
|---|---|---|---|
| f1-f10 + aggregates + missing indicators | 24 | 30 | 0.8 |
| f1-f10 + aggregates | 24 | 15 | 1.6 |
| aggregates only | 24 | 5 | 4.8 |

The usual rule for logistic regression is **ten events per predictor**. Tier
D is ~40% of the benchmark, so 24 runs supply roughly ten positive events —
which licenses about one predictor. Fitting fifteen produces coefficients
that are noise with standard errors attached, and claim 1 (§1.4) would rest
on them.

**Two stages instead.** The sub-question features are per *sub-question*, and
24 questions decompose into roughly 70 of those:

  **stage 1** — sub-question model. f1-f10 → P(this sub-question is
  answered). n ≈ 70, p = 20. Still tight, regularised hard.

  **stage 2** — run model. Four predictors only: mean and min of stage-1
  output, premise grounding, fraction sufficient → P(the question is
  answerable). n = 24, p = 4.

Stage 2's inputs are summaries of stage 1 rather than raw features, so the
information is pooled where there is enough data to estimate it rather than
discarded. `min` is carried beside `mean` for §5.2's r2 reason: a report
resting on one unsupported sub-question is unsafe however well the others
went.

**Stage 1 labels come free from the critic.** A sub-question whose claims
were all SUPPORTED was sufficiently evidenced. This is a **weak label** and
is documented as one: it supervises *retrieval sufficiency*, not truth. The
critic judges whether a passage supports a claim, not whether the claim is
correct — so stage 1 predicts "was enough evidence found", which is what D3
and D5 need, while the benchmark's gold claims measure correctness
separately. Sub-questions with no claims are **omitted rather than labelled
0**: producing no claim is a synthesizer outcome, not evidence that
retrieval failed.

**The model reports its own unreliability.** `FitReport` carries
samples-per-predictor, positive-event count, bootstrap CIs on every
coefficient, and a `reliable` flag. `significant_coefficients()` returns only
those whose CI excludes zero — because "which signals predict answerability"
is a finding the project intends to make, and at this sample size a point
estimate is not reportable on its own. A test asserts that pure noise
produces no significant coefficients, which is the behaviour that makes the
positive result mean something.

**Calibration is applied conservatively.** §5.3 says to use isotonic "if the
reliability diagram shows systematic miscalibration". At n=24 isotonic will
happily fit the noise, so `auto` additionally requires enough data for the
correction to mean anything — and when it refuses, it records *why* in the
warnings rather than silently leaving the model uncalibrated.

**Constant columns are dropped before the sample size is judged**, not after.
A warning about predictors the fit never uses is worse than no warning: a
constant feature is not a weak predictor, it is not a predictor. This fires
on every ablation run, since f8 and f9 are constants by construction under
the static policy (C20).

API note: `sklearn` 1.8 deprecates `LogisticRegression(penalty=...)` in
favour of `l1_ratio`; `l1_ratio=0.0` is L2.
**2026-10-28 — C27. The decision policy (D5). Four input bugs fixed first.**

`src/sufficiency/policy.py`, `src/sufficiency/scorer.py`,
`src/nodes/decider.py`, registered in `default_components`. Tests:
`test_policy.py`, `test_scorer.py`, `test_decider.py`. Smoke:
`scripts/smoke_c27.py` (`--offline` for zero API calls).

*Before writing the decider, every input it reads was checked. Four were
wrong, and each would have produced plausible decisions.*

**1. A re-retrieved draft skipped the critic.** The controller ran the critic
when `critic_findings` was empty. RE_RETRIEVE clears the draft but not the
findings, so the rewritten draft went straight to the decider carrying
verdicts on text that no longer existed. The same test looped forever on a
draft the critic found to contain no claims, because empty findings read as
"not reviewed". Fixed with an invariant rather than a patch: the critic
stamps `critiqued_draft` with a digest of what it reviewed, and the
controller routes to the critic whenever the current draft differs. Any
path that rewrites the draft now gets it reviewed, including C27's own
PARTIAL rewrite.

**2. The planner erased the router's gaps.** `unresolved_gaps` had no
reducer, so a revision — which returns only the gaps it found — replaced
everything recorded before it. Demonstrated through a real LangGraph merge.
Now `Annotated[list[str], merge_gaps]`: order-preserving, deduplicated,
idempotent on the full list, so both the router (returns all) and the
planner (returns new) are correct. A gap is the content of a PARTIAL answer;
losing one under-reports what was missing.

**3. Stage 1 of the C26 model was fitted on its own label.** Stage-1 labels
are "all this sub-question's claims were SUPPORTED"; f6 is the mean verdict
strength for those claims, so f6 = 1.0 exactly when the label is 1. On
pure-noise features with random verdicts: **CV AUC 0.979 with f6, 0.478
without**, and with f6 the bootstrap also flagged a noise feature (f3) as
significant. At C33 this would have been reported as "stage 1 predicts
sufficiency almost perfectly". `STAGE1_FEATURE_NAMES` excludes f6;
`CalibratedScorer` refuses a stage-1 model containing it at construction, and
`get_scorer` raises rather than falls back if one is on disk. f6 stays in the
logged vector — it is a legitimate input wherever the label does not come
from the critic. A regression test keeps the 0.979 demonstration.

**4. `requirements.txt` ended `joblib==1.5.2joblib==1.5.2`** — a line appended
to a file with no trailing newline. Installed locally only because sklearn
pulls joblib in; a clean `pip install -r` fails on it. Fixed, with a scaffold
test that every line is a single valid pin and the file ends in a newline.

**Not fixed, and it matters for D5: contradiction scanning has never been
wired into the graph.** The C20 entry says "C21 flips this where the scan
actually runs"; nothing does. No node writes `state["contradictions"]`, so f5
is `None` on every run and the critic's contradiction flagging never fires.
Tier D3 ("no consensus", §6.1) therefore has no live signal at all — the
detector exists (C12) and is tested, it just isn't called. Needs a slot
before C33; folding it into the retriever after reranking is the natural
place. Recorded here rather than built, because C27 should not quietly
become a retrieval commit.

*The design.*

**Where D5 sits: after the critic and router, not before synthesis.** §3.1's
map scored sufficiency before writing. But a sub-question retrieval called
sufficient can have every claim drawing on it fail verification, and the
router then marks it unresolved; deciding before that ignores the one check
that looks at whether evidence supports what was said. **The cost, stated:**
an ABSTAIN arrives after paying for a draft and its critique (~3 LLM calls)
that are then withheld. The decision record keeps per-sub-question verdicts,
so whether the critic ever changes a decision is measurable at C33; if it
never does, an early exit before synthesis becomes worth adding. The
controller's `SUFFICIENCY_SCORER` stage is now dead — scoring happens inside
the decider — and can be removed at C28.

**Rules, in order** (pure function, `policy.decide`):
`premise_refuted` → ABSTAIN, bypassing τ (§5.4) · `system_failure` → ABSTAIN
when there is no draft and an error · `no_evidence` → ABSTAIN · `threshold`.
`system_failure` exists for the metrics: on a Tier D question a crash and a
genuine abstention would both be graded correct. `Decision.epistemic` is
false for it, and **C37 must never score a non-epistemic abstention as
correct.**

**The rationale is a template, not an LLM call.** §8 lists "rationale
generation". Asking the model would produce a fluent account of a decision
it did not make — the score and thresholds made it — and a post-hoc
explanation can disagree with its own cause without anyone noticing. The
template states the numbers that decided. It is also free, on the path
where the run has just found out it cannot answer.

**Two scorers behind one interface** (B3 joins at C34). `CalibratedScorer`
is the C26 two-stage model. `HeuristicScorer` — fraction of sub-questions
resolved, with its own thresholds (all / any / none) — exists so the graph
runs before C33. The alternative, the unfitted model, returns 0.5 for
everything: through stage 2 that is 0.5 per question, between the
placeholder thresholds, so **every run would be PARTIAL** — a plausible
decision that depends on nothing. Every decision records `scorer` and
`calibrated`; heuristic ones carry an UNCALIBRATED note.
`sufficiency.scorer: calibrated` refuses to fall back and must be set for
the held-out run at C36, so a missing model is an error rather than 24
quietly uncalibrated decisions.

"Resolved" means retrieval called it sufficient *and*, if the critic judged
claims drawing on it, mean entailment ≥ `heuristic.min_entailment` (0.5).
Abandoned sub-questions count as unresolved — leaving them out would let a
question whose hardest part was given up on score as if it was never asked
— **except** one merged into a live sibling. The merge is detected from the
planner's rationale text ("covered by sqX:"), the only such parse in the
module; a structured `covered_by` field would be better (C28).

Features are **recomputed from all evidence** the sub-question gathered. The
retriever's stored `sufficiency_features` are per-round, computed from that
round's passages only (C17), so they describe the last round rather than
what the decision rests on.

**The decision changes the run, not just the record.**
- ABSTAIN: the draft is withheld into the record and cleared. Kept, not
  discarded, because diagnosing a false abstention at C38 means asking
  whether the withheld report was right.
- PARTIAL: an answer-mode draft is withheld and cleared, sending the run
  back through the synthesizer in partial mode (C18's second prompt) and the
  critic. Skipped only if the remaining LLM budget is below
  `partial_rewrite.llm_calls` (3); the record then says `unaffordable` and
  **C28's finalizer must present that answer-mode draft as partial**, using
  the gaps and the router's UNRESOLVED/DROP_CLAIM actions.
- ANSWER: the draft stands.

**A decision closes research.** The controller sends nothing back to the
retriever or planner once `terminal_decision` is set, and the critic router
offers no costly route after it. Without the second gate a PARTIAL rewrite
could be routed RE_RETRIEVE, which clears the draft, which re-synthesizes —
a loop at three LLM calls per turn.

**The record is what the eval reads.** The continuous score (C37's
risk–coverage sweep needs it; a label cannot be re-thresholded), the rule,
thresholds with their `source`, margin to the nearest threshold, gaps, and
**per-sub-question features and verdicts as they were at decision time**.
**C33 must label stage 1 from `decision["sub_questions"]`, not from final
`critic_findings`**: on every PARTIAL run the rewrite makes no claims about
the unresolved sub-questions, so the final findings have lost exactly the
negatives. Only calibrated stage-1 probabilities are written into
`SubQuestion.sufficiency`; the heuristic's 1/0 bits never are, since
`extract_run_features` averages that field.

**Static counterpart (B2):** `agency.d5_terminal_decision: false` always
answers, traced `was_adaptive=False`, and records the adaptive decision as a
`counterfactual` — so B2 carries the score it would have been thresholded
on. Note for C34: with `skip_research_on_failed_premise` left on, B2 "answers"
a refuted premise with no draft at all; B2's config should turn it off.

**`premise_grounding_min` is advisory, now documented as such.** f7 averages
{1.0, 0.5, 0.0} over core presuppositions, so it can only fall below 0.35
when one is CONTRADICTED — which already fails the premise. As an abstention
rule above 0.5 it would refuse questions whose premises the corpus is merely
silent on, the exact failure C15 was built around.

**Found while writing the smoke test, recorded for C33.** `_select_c` breaks
AUC ties toward the strongest regularisation (`C_GRID[0]`). That compresses
probabilities toward the base rate: on the synthetic data, even
strong-on-every-sub-question evidence scores 0.60. **At the placeholder
τ_answer = 0.65 a fitted model never answers, and every case comes out
PARTIAL** — the same plausible-and-meaningless output the unfitted model
would give, reached by a different route. τ must be selected on the fitted
model's own scale (which C33 does by construction, choosing it against
target risk) and the reliability diagram will show whether isotonic or
Platt scaling is needed to spread the scores. The C27 acceptance test
therefore places thresholds on the fitted scale, not at the placeholders.

**Two smaller notes.** With no budget object the controller has no revision
ceiling (`_should_revise` skips the check when `budget is None`); harmless in
production since `run_research` always attaches one, but a test with a
fake planner loops — the C27 flow tests disable D1 for that reason. And
nodes charge only `if budget.can_spend(...)`, so calls made after exhaustion
go unrecorded rather than raising; C5 intended `spend()` to be the loud path.
Not changed here.

**Acceptance.** Forced feature vectors through the real two-stage model
produce ANSWER / PARTIAL / ABSTAIN (offline smoke, part 1, and
`test_forced_feature_vectors_produce_each_decision`). Graph-level tests with
fake upstream nodes confirm the effects end to end: a PARTIAL run is
rewritten in partial mode and re-critiqued with the retriever visited once;
an ABSTAIN run ends with no draft and no second synthesis; an ANSWER run is
not rewritten. 960 tests pass.

**2026-10-28 — C27 live result. Every check passed; the numbers said three
other things. One fixed here.**

```
false premise ("why does Mamba-2 use RoPE…")   ABSTAIN via threshold, 0/3 resolved
  llm 13/25  retrieval 12/20  74s  revisions 0/2   <- after a planner revision
answerable  ("FlashAttention-2 vs PagedAttention")  ABSTAIN via threshold, 0/3 resolved
  llm 7/25   retrieval 8/20   61s  revisions 0/2   <- after a planner revision
```

**1. D1's revision ceiling had never been enforced in a real run. Fixed.**
Both runs visited the planner a second time and reported `revisions 0/2`.
`default_components` builds `planner_node(Planner(cfg))` with no budget;
`_attach` rebinds `planner.budget`, but the node recorded revisions on its
closure variable, which stayed `None`. The controller and router both gated
on `budget.can_revise_plan()` — always True. Every existing test passed a
budget into the node factory directly, so **the tests exercised a wiring
nothing in production used**. A second, independent hole: the Budget object
is not checkpointed, so even a correct count would reset on resume, and C32
resumes by design.

Fixed in one place: `budget.plan_revisions_remain(state, budget, max)` takes
the larger of the checkpointed `state["plan_revisions"]` and the live
counter, against the stricter of the two ceilings. Controller and router
both use it; the node now records on `planner.budget` when no budget was
passed. `test_revision_ceiling.py` reproduces the production wiring — the
first test fails on the old planner — and runs a planner that would rewrite
forever against a retriever that never succeeds: three planner visits,
exactly two revisions, stopped by the ceiling rather than the recursion
limit.

The same non-checkpointing applies to the LLM and retrieval counters: **a
resumed run gets its whole budget back.** Not fixed here — C32 must restore
the Budget from `state["budget"]` on resume, which also means something must
keep that field current (today it is written once, at run start).

**2. The false-premise question abstained for the wrong reason.** The
premise checker did not refute it — the hard rule did not fire — and the
run abstained only because evidence was thin, after spending 13 LLM calls
researching a mechanism that does not exist. §6.2 is explicit that an
abstention for the wrong reason is not a success: Tier D1 is graded on
*identifying and correcting* the premise. Whether the checker misjudged or
the C13 corpus simply does not contain Mamba-2's architecture (UNVERIFIABLE
is the correct verdict on silence, C15) is answerable from the trace with
`scripts/inspect_trace.py`. If it is the corpus, that is a benchmark
constraint for C30: **every Tier D1 item's refutation must be in the
accessible corpus**, or the correct behaviour is undefined and the item
measures retrieval coverage rather than premise detection.

**3. The answerable question abstained.** *[This reading is WRONG — corrected at C27.2: the abstention was caused by state leaking from the previous question, not by the corpus.]* Under the heuristic, 0 of 3
resolved: sq1 reached f1 = 4.89 but its two claims came back UNSUPPORTED and
PARTIAL (entailment 0.25); sq2 (PagedAttention, f1 = 1.47) and sq3 ("according
to literature or technical blogs…", f1 = −2.60) were abandoned. C21 already
recorded that this corpus covers PagedAttention poorly, and sq3 is a
web-shaped sub-question against an arXiv-only smoke corpus. So the
abstention is honest about *this corpus* — but it means **neither live run
exercised ANSWER or PARTIAL, and the partial-rewrite path is still verified
only by fake-node graph tests.** C28's smoke needs a question the corpus
demonstrably covers. Whether sq1's two failed claims are the critic being
right or over-strict (the "critic over-flagging" failure mode, §11) can be
checked against the withheld draft, which is now kept for exactly this.

**Also visible, worth watching:** three 429s on `gpt-oss-120b` and `qwen`
with a ledger reading zero. Groq's TPM is 8K per model; a synthesis or
critic prompt carrying ~20 passages can exceed that on its own, which 429s
on the first request regardless of history. If so, **judgment work is
silently landing on gpt-oss-20b**, the weakest model in the chain, for
exactly the calls whose quality moves the reported numbers. The inspector
prints per-model call counts and fallbacks; check before C33.

**And confirmed rather than assumed:** run 1 went `critic_router -> retriever
-> synthesizer -> decider`, skipping the critic on the second draft. The
digest rule permits that only if the second draft is byte-identical to the
one already reviewed — expected when re-retrieval found nothing new and the
synthesizer hit the cache. The synthesis trace note now records the draft
digest, so the inspector shows it directly instead of leaving it inferred.

**New: `scripts/inspect_trace.py`.** A run's trace as a timeline — nodes,
routes with reasons, LLM calls with cache and fallback flags, retrievals,
premise verdicts, synthesis digests, every D1-D5 decision. Zero API calls.
C38's failure annotation needs exactly this view.


**2026-10-28 — C27.2. The two live runs were not independent. Retriever
state leaked across questions; claims were attributed to the wrong
sub-questions. Both fixed. C27.1's reading of the answerable run retracted.**

`scripts/inspect_trace.py` on the two C27 traces settled the open questions
and exposed a larger one.

**The leak.** In the *answerable* run, the FlashAttention question's
sub-questions were retrieved with `'Rotary Position Embedding RoPE mechanism
…'`, `'Mamba-2 rotary position embeddings SSM block'` and `'Mamba-2 … SSM
blocks reason'` — the reformulations D2 had produced for the *previous*
question. Its first round also logged "round 1 improved f1 by −0.34", a
comparison with that previous question's f1. `AdaptiveRetriever` kept its
pending route/query (`_plan_decision`) and marginal-test baseline
(`_best_f1`) in instance dicts keyed by sub-question id; the instance is
built once and reused across questions; every plan names its sub-questions
sq1, sq2, sq3. So sq2 and sq3 were abandoned on the wrong queries
(f1 −2.70, −2.60), sq1 needed a planner rewrite to recover, and the run
abstained.

**C27.1 attributed that abstention to the corpus covering PagedAttention
poorly. That was wrong**, and it is the recorded pattern exactly: a
plausible explanation was available — C21 *had* found the corpus weak on
PagedAttention — and it was accepted without reading what the retriever
actually issued. In C32's eval loop, every question after the first would
have been researched partly on its predecessor's queries, and the agency
ablations would have compared contaminated runs. Nothing would have failed.

Fixed by moving the state onto the sub-question: `next_route`, `next_query`,
`best_f1` on `SubQuestion` — per-question by construction, and checkpointed,
so a resume keeps them. `decide_next` writes them onto the sub-question it
is given; `retrieve_one` hands it a copy and carries the fields into the
returned update, so the state object LangGraph checkpointed is never
mutated. A round clears what it consumed, so a reopened sub-question cannot
replay a stale query. A planner REWRITE resets all three — it is a different
question in substance — which also fixes a within-run instance of the same
defect: in the premise run, a rewritten sub-question was abandoned after its
first round for "improving f1 by −1.82" over the *old* question's best.

**The attribution.** In the answerable run the router chose RE_RETRIEVE for
eight claims and the next route was the decider — nothing reopened. The
critic assigned each claim to a sub-question via `Passage.sub_question_id`,
which C17 documented as "which sub-question found it first" and which, for a
passage served from the persistent store, is a payload written by whatever
run or labelling session ingested it. C17 introduced
`SubQuestion.evidence_ids` precisely because that field is not
authoritative; the critic never switched. Now `passage_owners(state)` builds
the mapping from this run's plan (live sub-questions before abandoned ones),
and a claim citing only unowned evidence is honestly unowned. This also
corrects which sub-question each verdict feeds — f6, D5's resolution, and
C33's stage-1 labels all read it.

**Two router gates, both facts, both from the traces.** A costly route
(RE_RETRIEVE, REVISE_PLAN) on a claim with no owning sub-question resolves
to UNRESOLVED — otherwise the trace records a decision that was never taken,
the defect C24 was written to prevent. And RE_RETRIEVE requires a query not
already tried, which is then handed to the retriever as `next_query`; before,
the router's suggested query went only into the reasoning text, and the
reopened round replayed the sub-question's verbatim text. In the premise run
that was the exact query that had just failed: same passages, same prompt, a
cached byte-identical draft — a retrieval call and a synthesis spent on
§2.4's retry. A5's binary routing gets the ownership gate but deliberately
not the query gate: replaying the sub-question is what the static policy is.

`tests/test_round_state.py`: ten of its eleven tests fail on the pre-C27.2
code. The headline one runs two questions through one retriever instance and
asserts the second question's first query is its own.

**What the traces settled.**
- *The premise question:* verdicts `[UNVERIFIABLE, SUPPORTED]`, f7 = 0.75.
  The checker behaved as C15 designed — silence is not refutation — and
  every Mamba-2 full-text query scored below zero. **The C13 corpus does not
  contain Mamba-2's architecture.** The C30 constraint stands: a Tier D1
  item's refutation must be retrievable, or the item measures corpus
  coverage rather than premise detection.
- *The critic skip in the premise run was legitimate:* the second synthesis
  was a cache hit on the same 6,395-token prompt, so the draft was
  byte-identical to the one already reviewed.

**Open, next commit (C27.3): judgment calls landing on fallback models.**
Both syntheses ran on fallbacks (qwen3.8-27b, 6,395 tokens; gpt-oss-20b,
6,150 tokens) and both router calls on gpt-oss-20b, while the critic stayed
on gpt-oss-120b. A synthesis prompt alone is ~6.3K of Groq's 8K TPM, so
whatever else ran in the same minute pushes it over, and the provider
switches model on a 429 by design. For the eval this is the wrong trade: the
report under test was written by whichever model happened to have headroom,
which varies with timing, and the weakest model in the chain wrote one of
the two. For the judgment role, waiting out a minute window is cheap and
switching is not.

**Also noted.** When the adaptive retriever executes the route/query it
chose in the previous round, the base class traces that execution as a
`(static)` D2 decision. Adaptive counts are unaffected — C35 counts only
`was_adaptive=True` — but the inspector shows a "static" decision carrying
an adaptive choice, which will mislead whoever reads a trace at C38.

**2026-10-28 — C27.3. Every 429 burned the day; no judgment model could
accept a synthesis prompt. Both fixed.**

The C27.2 re-run verified the leak fix — every retrieval for the
FlashAttention question carried its own query, and sq2/sq3 reached
f1 5.08 / 5.00 where the contaminated run had abandoned them — and C27.1's
ceiling fix (`revisions 1/2`). But both questions ended in
`rule=system_failure` with no report:

```
openai/gpt-oss-120b: 200000/200000 tokens used today, need 8092
qwen/qwen3.8-27b:    200000/200000 tokens used today, need 8092
openai/gpt-oss-20b:  single call needs 8092 tokens but TPM ceiling is 8000
```

(D5's `system_failure` rule earned its place on its first live outing:
without it, both crashes would have been graded as correct abstentions.)

**1. The day was never spent; the ledger was told it was.** `classify` mapped
every 429 to "switch", and the switch path called `_exhaust_locally`, which
records the model's whole remaining daily allowance. The previous smoke
printed three `429 … switching model` lines — minute-window rejections of a
~6.4K-token synthesis prompt — and each wrote 200000/200000 for the rest of
the UTC day. The comment on that path called it "a genuine 429: the provider
says the quota is gone". The provider said the *minute* was gone.

Now the window decides: a 429 whose message names a day limit (Groq "(TPD)"
/ "(RPD)", Gemini "...PerDay...") switches and exhausts, as before; one naming
a minute limit **waits the provider's stated retry interval and retries the
same model**, falling through only if the wait exceeds `max_quota_wait_s` —
and even then without touching the day; an unrecognised 429 switches without
exhausting. The asymmetry is deliberate: wrongly exhausting a model silently
removes it for up to 24 hours, wrongly keeping it costs one more 429.
Waiting on the minute window is also the quality fix flagged at C27.2 — the
report under test is now written by the primary model, not by whichever
fallback happened to have headroom.

**2. The synthesis prompt fit no judgment model.** The pre-call estimate is
prompt (chars/3.5) plus the full `max_output_tokens` reservation. 24
passages × 900 chars ≈ 6.1K tokens, + 2,048 = 8.1K, against an 8K TPM on
every Groq model — so the ledger correctly refused the call everywhere. This
is also what produced the minute-window 429s in the first place: on the run
before, the estimate squeaked under with a smaller draft context, and the
real token count did not.

`LLMProvider.prompt_token_budget(role)` returns the largest prompt every
model in a role's chain accepts in one call (min over TPM − output
reservation; ~5.9K for judgment). The synthesizer trims its evidence to it.
**Trimming is round-robin across sub-questions, lowest-ranked first** —
cutting the tail of the grouped list would delete the last sub-question's
evidence outright, the starvation C18's grouping exists to prevent; a
mutation test confirms tail-trimming fails the fairness test. The label map
is built after trimming, so a label can never resolve to a passage the model
was not shown. `passages_dropped_for_budget` goes in the synthesis trace
note.

The critic's prompt (~4.5K live) and router's (~3.7K) currently fit; they
grow with the draft, and should be sized to the same budget if C28's runs
show them approaching it.

**Repair for the falsely burned ledger:** `python -m scripts.quota reset
--model <name>`. This also forgives the day's genuine spend; if the true
allowance is gone, the next call gets a day-window 429, which is now
recorded correctly.

**2026-10-28 — C27.4. A citation-format habit cascaded into the decision.
Fixed. Two more findings from the same run recorded for C27.5/C27.6.**

The C27.3 re-run was the first with judgment on gpt-oss-120b throughout
(0 fallbacks; 11 minute-window waits in one question, each a few seconds to
40s) and the first to exercise PARTIAL live: decided, answer draft withheld,
rewritten in partial mode, re-critiqued — every effect check passed. But the
answerable question's answer-mode draft is logged `cited=0/22`, and its gap
list holds a dozen of that draft's own sentences.

**The cascade.** `CITATION_RE` accepted exactly `[P01]`. Any other form —
`[P01, P03]`, `[P01; P04]`, `【P01】`, `(P05)`, `[P1]` — stayed as plain text;
the critic saw sentences with no citation; with no citation each was
UNSUPPORTED *and unowned* (ownership comes from cited passages, C27.2);
C27.2's router gate correctly refused RE_RETRIEVE on unowned claims and
routed them UNRESOLVED; each UNRESOLVED became a "could not establish:
<claim>" gap; and the partial rewrite was handed those gaps under
"UNRESOLVED — report these as gaps, do not answer them". One formatting
habit produced a PARTIAL decision whose report was forbidden from stating
claims its own evidence supported. Every component behaved as designed;
the input to all of them was wrong.

`normalize_citations` rewrites the variants to `[P01][P03]` before label
resolution: one bracketed group (square, full-width or parentheses) of
short labels separated by commas, semicolons, "and", "&" or whitespace, or
a range `P02-P04` (≤10). Exact `[P01]` groups, content-addressed ids and
prose like "Table P1" are untouched. Anything still label-shaped afterwards
is counted as `unparsed_citations` and reported in the synthesis trace
alongside `normalised_citations` — **a draft whose citations were silently
dropped is now visible in the trace instead of discoverable only by its
consequences.** The test that matters asserts the effect at the critic: a
variant citation reaches `segment()` as a citation.

Which variant this run actually used is not yet known — the trace logs
counts, not text. **New: `scripts/show_run.py`** prints a finished run's
state from the checkpoint: decision record, withheld and final drafts,
every finding with owner and action, gaps. Zero API calls. C38 needs it
beside `inspect_trace.py`.

**Found, not fixed — C27.5: the critic penalises the honesty the partial
prompt requires.** The partial prompt (C18) instructs: state gaps as "the
evidence does not establish X". The critic's three categories (C23) have no
place for that sentence: it is not discourse, so it is classified a CLAIM;
it carries no citation (it is about an absence), so it is UNSUPPORTED. The
premise run's gaps show the result — "could not establish: However, the
supplied evidence does not contain an explicit statement…", a gap recording
that a gap statement was unsupported. Two consequences: every honest gap
statement in a PARTIAL report counts toward the hallucination rate (§5.5),
penalising exactly the behaviour the abstention layer is meant to produce;
and the router feeds them back as gaps. C23 needs a fourth category,
narrowly defined — a sentence asserting only that the evidence does not
establish something, making no claim about the world — excluded from the
grounding denominator like NOT_A_CLAIM, and counted separately.

**Found, not fixed — C27.6: the judgment budget does not cover the eval.**
Measured judgment tokens per question, counting cached calls at their
original cost: **~52K** (premise question: three synthesis→critic→router
cycles, two driven by re-retrieval) and **~36K** (answerable). Groq gives
200K TPD per model, 600K across the chain:

| | question-runs/day |
|---|---|
| gpt-oss-120b only | ~4–6 |
| whole judgment chain | ~12–17 |

C2's estimate was ~9 calls per question and "eval no longer quota-bound";
both were wrong by ~2× on calls and more on tokens. ~190 planned
question-runs means **~32–48 days pinned to 120b, or ~11–16 days using the
whole chain — in which case which model wrote a report depends on the time
of day it ran**, a confound across the very ablations C35 compares. Two
contributions already visible: (1) the adaptive retriever's query
reformulation calls `complete()` without a role and defaults to JUDGMENT,
though C2 allocated reformulation to MECHANICAL (Gemma, 14.4K RPD) — ~6
calls × ~1.1K tokens per question on the scarce chain; (2) each critic
cycle costs ~12K, so re-retrieval loops dominate. C27.6 should move
reformulation to its allocated role and decide, before C32, how the writer
model is held fixed per configuration.

**2026-10-28 — C27.5. Gap statements are not hallucinations; unverified
claims are not gaps.**

`scripts/show_run.py` on the C27.3 answerable run confirmed both C27.4
diagnoses from the text itself. The withheld answer draft cited with
full-width brackets — `【P06】`, `【P09】【P13】` — the variant C27.4 now
normalises. And the final partial draft's last sentence, *"The evidence does
not establish the precise contiguous-KV layout used by FlashAttention-2…"*,
was scored UNSUPPORTED and routed UNRESOLVED, as predicted.

**1. GAP_STATEMENT, a fourth critic category.** A sentence asserting only
what the evidence does not establish, making no claim about the world. The
partial prompt requires this form; C23's three categories had no place for
it, so it was classified a claim, found uncited, and counted toward the
hallucination rate — the abstention layer's own honesty scored as its
failure. Now excluded from the claim denominator like NOT_A_CLAIM, but
**kept on the report and counted in the trace**, so excusing a sentence is
auditable rather than silent. Three limits keep it from becoming a place to
hide claims: it must be pure (a sentence that also asserts something about
the world is a CLAIM, judged on that assertion); a cited sentence is never
one (citing a passage is a checkable claim about it — and if the model calls
a cited sentence a gap statement, no support verdict exists, so it resolves
to UNSUPPORTED); and the prompt states both rules. The test that matters is
the metric: a partial report with two supported claims and two honest gap
statements scored a 50% hallucination rate before and 0% now.

**2. The router no longer writes claims into the gap list.** C24 recorded
every UNRESOLVED claim as `could not establish: <the sentence>`. The live
run's gap list therefore held *"could not establish: PagedAttention adopts a
different strategy"* and *"could not establish: In sum, FlashAttention-2
improves memory access…"* — sentences of the report itself, which C28's
finalizer would have printed beneath the report as "not established", and
which the partial rewrite had been handed as topics it must not answer.
**A gap is part of the question left unanswered; an unverified sentence is
a property of the report.** C24 conflated them. An UNRESOLVED claim still
marks its sub-question insufficient — which is how it reaches D5, and D5
writes the question-level gap from that status (C27) — and stays labelled on
its finding (`action_taken = UNRESOLVED`) for the finalizer to mark in the
report. `unresolved_gaps` now holds only question-level gaps, from the
planner and from D5.

**Observed, recorded for C33, not changed.** In the same run the
FlashAttention-2 sub-question was abandoned (f1 3.18 on its own queries),
so D5 lists "could not establish: what memory access pattern does
FlashAttention-2 use" — while the report makes SUPPORTED claims answering
exactly that, citing passages another sub-question retrieved. Claims are
owned by whichever sub-question *retrieved* the passage they cite (C27.2),
not by what they are *about*. Retrieval sufficiency and claim verification
can therefore disagree about the same part of the question, and C33's
stage-1 labels — derived from verdicts grouped by owner — inherit that
disagreement. The weak-label caveat C26 already states covers this, but the
mechanism is now concrete and belongs in the writeup.

**Also seen:** the critic called "PagedAttention adopts a different
strategy." a claim — borderline against C18's "The second approach differs"
example, and the prompt's deliberate bias toward CLAIM when unsure (C23).
And the partial draft inserted a literal `[unresolved]` marker; C28's
finalizer should strip non-citation bracket markers before presenting.

**2026-10-28 — C27.6. Reformulation on its allocated role; an eval can pin
its writer. The judgment budget, measured.**

**C27.5 verified live.** The answerable question ran clean end to end:
standard citations (7/22 in the withheld draft), one question-level gap and
no report sentences in it, the partial draft's "The evidence does not
establish…" absent from the findings, and a final report of 2 SUPPORTED,
1 PARTIAL, 1 UNSUPPORTED (an uncited "Consequently…" summary — correctly
caught). Both questions took the PARTIAL path, rewrote in partial mode, and
were re-critiqued.

**1. Query reformulation ran on the wrong role.** It was the only LLM call in
`src/nodes/` with no `role=`, so it inherited `complete_json`'s default,
JUDGMENT — ~6 calls × ~1.1K tokens per question on the Groq chain that C2
reserved for the report, and extra minute-window pressure on the model
writing it. Now `Role.MECHANICAL`, as allocated (Gemma first, 14.4K RPD;
its JSON goes through the structured layer's local repair). A guard test
parses every node's source and fails on any `complete`/`complete_json` call
without an explicit `role=` — **a default is a decision nobody made**; here
it cost tokens, on another call it could put the judge on the writer's
model family.

**2. `llm.pin_judgment_model`.** Set, the judgment chain is that one model.
The ablations compare configurations; with a fallback chain, which model
wrote a report depends on which limits a run hit — time of day, not
configuration. Pinned, a minute-window 429 still waits (C27.3) but a
day-window 429 fails the call instead of handing the report to another
model. It also confines the chain-wide cache lookup (C3) to the pinned
model, so a response cached from a fallback during development cannot
become the eval's. Ships `null`: development wants runs to finish.

**For C32, from this commit:**
- A pinned run that exhausts the model's day ends `rule=system_failure`.
  The runner must **re-run** those questions, not resume them — the graph
  reached FINISH, so a resume would replay the failure.
- Run the eval against a **fresh cache directory**. Pinning confines reuse
  to one model, but that model's development-time responses would still be
  reused for identical prompts — produced before the eval began, under
  whatever code was current then.

**The judgment budget, measured (decision needed before C32).** Counting
cached calls at their original cost and removing reformulation, a question
costs **~30–45K judgment tokens** — one to three synthesis → critic →
router cycles at ~12K each, plus premise check, planning and the decider's
partial rewrite. Pinned to one model at 200K TPD, that is **~4–6
question-runs per day**. The plan (§6) is ~190 question-runs:

| option | wall-clock | cost |
|---|---|---|
| pin gpt-oss-120b, as is | ~6–7 weeks | none; §0 sets no deadline |
| cap re-retrieval to one cycle; `reasoning_effort: low` for synthesis | ~4–5 weeks | report quality; must be applied to every config equally |
| a paid Groq tier for the eval window | days | money; the project brief says zero paid services |

Not decided here. Recommendation: pin gpt-oss-120b and measure tokens per
question on C32's first resumable batch before choosing.

**Open — the premise question went PARTIAL, margin 0.0.** The planner
decomposed "Why does Mamba-2 use RoPE in its SSM blocks?" into *what is
RoPE* (background), *how does Mamba-2 incorporate RoPE*, and *why did the
authors use it* (both presuppose the false premise). The background
sub-question is answerable from any RoPE paper; it resolved; 1 of 3 is
exactly τ_partial for the heuristic. The report therefore explains RoPE and
states it cannot establish how Mamba-2 uses it — which implicitly accepts
the premise. §6.2 grades a Tier D1 item on identifying and correcting the
false presupposition, so this is not a correct outcome, and arguably worse
than abstaining.

The cause is structural, not a heuristic quirk: **background sub-questions
are always answerable, so they carry no information about whether the
question is**, and every "why does X do Y" decomposition includes one. The
calibrated model would see the same dilution in `fraction_sufficient` and
`mean_sub_question_p`. Two candidate fixes, not chosen here:
(a) the planner tags each sub-question `core` or `background`, and D5
requires a core sub-question resolved for PARTIAL or ANSWER;
(b) when a core presupposition is UNVERIFIABLE *and* every sub-question that
depends on it is unresolved, abstain — C15's rule that silence is not
refutation stays intact for the premise alone, but silence on the premise
**and** on everything resting on it is a different signal.
(a) changes C16's output contract; (b) changes D5's rules. Either needs the
benchmark to test it: C30's Tier D1 items, built so their refutations are in
the corpus, will exercise the hard rule instead; this case is closer to
Tier D4.

**2026-10-28 — C27.7. Mechanical chain led by a reliable model; pinning
extended to every role.**

C27.6 moved reformulation to MECHANICAL. The next live run took 8–10
minutes per question instead of ~2, with "gemma-4-31b-it failed 3 attempts"
six times and three reformulations landing on flash-lite. A direct probe
(three identical calls, bypassing the provider) settled it: **gemma returned
`500 INTERNAL` on 2 of 3 calls, failing in ~1s, and took ~27s on the one that
succeeded** — with perfectly good JSON. Not thinking starvation, which was
the guess; a flaky endpoint. At 3 attempts, roughly 30% of reformulations
exhausted their retries and fell through.

Gemma led the chain for volume (14.4K RPD, C2). By C27.6 the only mechanical
call left is reformulation, ~6 per question — volume no longer matters,
reliability does. **gpt-oss-20b now leads**: fast and reliable, its 200K TPD
idle once judgment is pinned to 120b, and not the judge's model family.
Gemma is second. **flash-lite is last**, because it *is* the judge model;
the old order made it the routine fallback for D2 decisions.

**Pinning now covers every role** (`llm.pin.judgment`,
`llm.pin.mechanical`; the judge is single-model already). The same live run
showed the premise question flip from PARTIAL to ABSTAIN against the run
before, because its reformulations came from different models — the C27.6
argument for pinning judgment applies to mechanical unchanged: D2's
decisions shape retrieval, so a configuration's results must not depend on
which model happened to be up. `pin_judgment_model` (one commit old) is
replaced by the `pin:` map.

**2026-10-28 — C27.8. D5 decides on core sub-questions. Background ones
are not evidence that a question is answerable.**

Resolves the open item from C27.6 with option (a). Each sub-question now
carries `kind`: **core** (answering it is part of answering the question as
asked) or **background** (context any answer could use, answerable whatever
the question presupposes — "what is RoPE?"). Both scorers aggregate core
sub-questions only; gaps are listed for unresolved core ones only, since
missing context is not a missing answer.

The live case, now a test: "Why does Mamba-2 use RoPE in its SSM blocks?"
decomposed into what-is-RoPE (background) and two sub-questions resting on
the false premise. Only the background one resolved; at 1 of 3 the heuristic
reached PARTIAL, and the report explained RoPE beside a premise it never
questioned. With the background sub-question tagged, the same evidence
gives 0 of 2 core resolved: ABSTAIN. **Why (a) rather than (b)** (abstain
when a core premise is UNVERIFIABLE and everything resting on it fails): (b)
fixes the false-premise case only, while background dilution affects every
tier — a Tier A lookup decomposed into "define X" plus "find X's value" would
reach PARTIAL on the definition alone. (a) removes the dilution at its
source, in both the heuristic and the calibrated stage 2.

**Asymmetric defaults, deliberately.** Only an explicit `"kind":
"background"` makes a sub-question background; missing or unknown values are
core, and a plan tagged entirely background is treated as all core.
Mis-tagging core as background removes the part that mattered from the
score; mis-tagging background as core merely restores pre-C27.8 behaviour.
Split parts inherit their parent's kind. Plans and checkpoints written
before C27.8 have no `kind` and score exactly as before.

**For C33.** Stage-1 probabilities are still computed and recorded for
background sub-questions — they are legitimate training rows for "was
enough evidence found" — but only core ones enter stage 2's four aggregates.
The kind is in the decision snapshot, so C33 can check whether the planner's
tags are themselves reliable: if background sub-questions resolve at the
same rate as core ones on Tier D, the tagging is doing nothing.

**Not changed:** D4 still allocates budget without regard to kind. Spending
less on background sub-questions is the obvious next step, but it changes an
agency surface C35 ablates, and should be decided with C33's data rather
than before it.

**2026-10-28 — C27.9. Rerank scores belong to the sub-question that asked.**

**C27.7 and C27.8 verified live.** Reformulation ran on gpt-oss-20b
throughout (91s for the premise question, against 480s on the flaky Gemma
chain). The planner tagged two of the premise question's five sub-questions
background, and it ABSTAINed on 0 of 3 core — with a withheld draft close to
the ideal Tier D1 answer: the cited papers "describe Mamba-2 as an
attention-free model … but they do not discuss the use of rotary position
embeddings".

**The bug, from the same run.** All five sub-questions of the premise
question reported decision-time `f1 = 0.35`; two of the answerable
question's reported `3.41`. Different queries do not share a best relevance
to two decimals. A rerank score is relevance to a *query*, but
`Passage.rerank_score` is stored once per *passage*, and `merge_evidence`
keeps the first copy (C14, deliberately — so one sub-question's score is not
overwritten by another's). The other half of that trade was never handled:
decision-time features read the stored copy, so a passage sq1 found first
carried sq1's relevance into every other sub-question's f1, f2 and f3.
Reproduced directly: a passage scored 0.35 against sq1's query and 6.0
against sq2's gave sq2 an f1 of 0.35.

This also explains a discrepancy noticed at C27.1 and not chased: a
sub-question the retriever called sufficient (its round's f1 ≥ 4.0, computed
from that round's own passages) showing f1 = 1.80 at decision time. **f1–f3
are the primary sufficiency signals.** D5 has been deciding on these values,
and C33 would have fit stage 1 on them.

Fixed: `SubQuestion.evidence_scores` holds this sub-question's own score for
each passage it retrieved (max over its rounds), written by the retriever
each round; `features_for_sub_question` reads those. Plans from before C27.9
fall back to the stored score. Three of the five new tests fail on the
pre-fix code, including one through the real retriever: one passage, two
sub-questions, relevances 9.0 and 1.0 — two different decision-time f1s.

---

### Open before C33 — consolidated (2026-10-28)

Everything recorded as found-but-not-fixed since C27, in one place, ordered
by how much it could distort a reported number.

| # | item | source | blocks |
|---|---|---|---|
| 1 | ~~Contradiction scanning not wired.~~ **Wired at C28.5.** Remaining: the heuristic scorer does not read f5 (the calibrated stage 1 does); the synthesizer does not yet present disagreement as disagreement (§4.6's second payoff). | C27 → C28.5 | C33 (heuristic/stage 1), C29 (synthesis) |
| 2 | ~~Resumed runs get their whole budget back.~~ **Closed C32.**| C27.1 | C32 |
| 3 | ~~Eval runner rules.~~ **Closed C32.**| C27.6, C27.7 | C32 |
| 4 | **Judgment budget:** ~30–45K tokens/question, ~4–6 runs/day pinned. Recommendation: pin gpt-oss-120b, measure on the first batch, then decide. | C27.6 | C32 |
| 5 | **Claim ownership is by retrieval, not topic.** Live again in this run: sq3 `insufficient` with two SUPPORTED verdicts. Stage-1 labels inherit the disagreement; state it in the writeup. | C27.5 | C33 writeup |
| 6 | **τ must be selected on the fitted model's scale.** At the placeholders a hard-regularised fit never answers. | C27 | C33 |
| 7 | **Comparison sub-questions that restate the parent.** The answerable question's sq3 ("how do the memory access patterns … differ") is the question itself as a core sub-question; no single passage satisfies it, so it drags core resolution. Planner prompt, or tag synthesis sub-questions. | C27.9 | C29 |
| 8 | **Tier D1 refutations must be in the corpus**, or D1 items measure coverage, not premise detection. | C27.1 | C30 |
| 9 | Critic and router prompts should be sized to `prompt_token_budget` like the synthesizer's. **Amended C28.3:** the critic's binding constraint is its OUTPUT (reasoning + per-sentence verdicts vs a 2,048 cap); split-on-failure handles it reactively, batch sizing would prevent it. | C27.3 | C28 runs |
| 10 | Finalizer: present a PARTIAL whose rewrite was unaffordable; strip non-citation markers (`[unresolved]`); remove the controller's dead `SUFFICIENCY_SCORER` branch; a structured `covered_by` field instead of parsing rationale text. | C27, C27.5 | C28 |
| 11 | Executing an adaptive D2 choice is traced as a `(static)` decision. Counts are unaffected; the inspector misleads. | C27.2 | C38 |
| 12 | D4 allocates without regard to `kind`. Decide with C33's data. | C27.8 | after C33 |
| 13 | Nodes charge the budget only `if can_spend`, so calls after exhaustion go unrecorded rather than raising. | C27 | — |
| 14 | **Calibrated stage 2 sees no critic evidence.** Add a run-level verification aggregate (not leaky at stage 2); decide which predictor it replaces. | C28.2 | C33 |
| 15 | ~~f5 measures topic mismatch~~ **Resolved C28.7:** both directions required, hubs excluded. Residual limit stated: passage-level NLI cannot tell a hub's genuine disagreement from its false ones; f5 will be near-constant on this corpus. Claim-level NLI is future work. | C28.6 → C28.7 | — |


**2026-10-28 — C28. The finalizer and the full graph. Phase 3 complete once the live run confirms it.**

`src/nodes/finalizer.py`, registered in `default_components`. The graph now
runs premise check → plan → research → synthesis → critique → routing →
decision → report, with every routing decision in the controller.

**Deterministic, by §2.5's rule.** No model call: every word of the report
is either the draft the critic reviewed or a template filled from the
decision record, so the report cannot assert anything the pipeline did not
establish or decide.

**Verification is applied in the text, not beside it.** Each claim the
critic judged is matched back to its sentence (through the same `segment()`
the critic used) and the router's action applied: DROP_CLAIM removes the
sentence; anything kept that is less than SUPPORTED is marked where it
stands — *[partially supported]*, *[unverified]*, *[contradicted by its
cited source]*. A reader sees which sentences rest on verified evidence
without consulting a table, and the verification summary counts exactly the
marks in the text. Citations become numbered footnotes in order of first
use; the sources list holds only passages cited in what remains, so a
passage cited only by a dropped claim disappears with it.

**Per decision.** ANSWER: the verified draft. PARTIAL: the verified draft,
then the question-level gaps. ABSTAIN: never a draft — the withheld one
stays in the decision record for C38. A refuted premise shows the
contradicted presupposition and the correction; a system failure says it is
not a judgment about the evidence.

**Three things reading a rendered report caught that the assertions had
not.** (1) Gap text ending in "?" got a full stop appended. (2) A refuted
premise was bannered "the evidence does not support one" — true, but the
reader needs to hear that the *question* is false. (3) Hard-rule decisions
showed the sufficiency score and the "uncalibrated" note; the premise rule
bypasses τ, so presenting a score implies the scorer decided something it
never saw. Banners are now per rule, and score and calibration status
appear only on threshold decisions. **Read the output, not only the
assertions** — the same lesson as C27's live runs, one level up.

**C28 items from the open table, closed.** An unaffordable partial rewrite
is presented with a note that the report was written for the whole
question. Stray non-citation markers (`[unresolved]`) are stripped — and
the claim lookup is stripped the same way, because the critic saw the
marker in the sentence text and an unstripped key would silently leave that
sentence's verdict unapplied. The controller's `SUFFICIENCY_SCORER` stage is
removed (scoring has lived in the decider since C27; a later registration
would have scored every run before any claim was verified).
`SubQuestion.covered_by` is set by the planner on a merge; the scorer reads
it, falling back to the rationale parse only for older plans.

**The smoke test's false-premise question changed, deliberately.** Every
earlier run used "why does Mamba-2 use RoPE…", which the corpus is silent
on, so the premise checker could only say UNVERIFIABLE and the hard rule
(§5.4) never fired in a full run. C28 uses "Why does Mamba interleave
multi-head attention layers between its selective SSM blocks?" — the Mamba
abstract in the corpus states the architecture is "without attention or
even MLP blocks", so the presupposition is refutable, not merely
unsupported. This is the C30 constraint (item 8 of the open table) applied
one question early.

Open table after C28: items 1–9 and 11–13 stand; item 10 is closed.

**2026-10-28 — C28.1. The C28 live run: criterion not met. Two causes found
in the checkpointed state; both fixed. The smoke test's own flaw fixed.**

**The smoke test passed its own failure.** C28's acceptance criterion is a
refused false premise and an answerable/false-premise split. Both checks were
written as WARNs, and the script printed "all checks passed" while the
criterion failed — the recorded pattern, in the acceptance test itself. Both
are FAILs now. Phase 3 stays unticked until they pass.

**1. The verifier read "without attention" as silence.** "Why does Mamba
interleave multi-head attention layers between its selective SSM blocks?"
came back UNVERIFIABLE on both attention presuppositions, `cited: []`,
reasoning "the evidence does not mention Mamba interleaving multi-head
attention layers". Retrieval was not the failure: premise evidence is
labelled in presupposition order, so P01–P04 are the first presupposition's
— and the SUPPORTED verdict on "Mamba has selective SSM blocks" cites **P02
and P03**, Mamba passages describing selective SSMs retrieved by the
*attention* query. The abstract ("…without attention or even MLP blocks")
was in front of the verifier.

The prompt explains it. C15 drilled "absence of mention is NOT
contradiction" and "when in doubt, choose UNVERIFIABLE" — correct, and the
reason C15 exists — but never separated **an explicit statement of
absence** from silence. "Without attention" positively says Mamba lacks
attention; that is contradiction, not silence. The prompt now says so, with
this case as its example, and asks the model to check passages describing
the subject for what it does not contain before answering UNVERIFIABLE. One
confound, recorded rather than resolved: 120b was day-exhausted during that
run, so the verdict was likely qwen's. The gap in the prompt stands either
way.

**`scripts/probe_premise.py`** runs only the premise checker — 2 calls per
question, judgment pinned to 120b — and prints every passage the verifier
saw with negations highlighted, so retrieval and verification failure
cannot be confused. Three cases, one per outcome: the Mamba attention
question must be refuted; **Mamba-2 + RoPE must NOT be** — the corpus is
silent, and refuting it would reintroduce the C15 failure the original
prompt was written against; FlashAttention-2 vs PagedAttention must pass.

**2. One weak claim sank a sub-question.** The answerable run abstained on
0 of 3 core. sq2's five claims were 3 SUPPORTED + 2 PARTIAL — mean
entailment 0.8 — but the router routed both PARTIAL claims UNRESOLVED, and
since C24 UNRESOLVED marked the owning sub-question `insufficient`. That
rule predates D5; D5 now weighs every verdict proportionately (a sufficient
sub-question resolves if its claims' mean entailment reaches
`heuristic.min_entailment`), and the demotion overrode it with "any one
weak claim sinks it". The rule became visible only after C27.2, when claims
started being owned correctly and UNRESOLVED became common. UNRESOLVED now
changes nothing about the research; the claim stays labelled for the
finalizer and its verdict reaches D5 through f6. **This corrects C27.5's
statement** that an UNRESOLVED claim "still marks its sub-question
insufficient — which is how it reaches D5": it reaches D5 through f6, as it
already did. A test routes the live run's verdicts through the router and
decider: PARTIAL now, ABSTAIN under the old rule.

**3. Two presentation flaws from reading the abstention report.** The
rationale repeated the gap list, truncated, before the full list; and gap
text was cut at 160 characters mid-word ("…during its atten."). Gaps are now
cut at a word boundary with an ellipsis, by one formatter the planner and
decider share, so their lines still deduplicate exactly.

**Also from this run:** 120b's genuine daily budget ran out — the ledger
reset at C27.3 forgave the day's real spend, and roughly six smoke runs
consumed the rest. The open table's item 4 is no longer an estimate: one
model's day covers about a dozen questions of this kind.


**2026-11-13 — C28.2. A claim-driven re-retrieval cannot revoke a
sub-question; verification can resolve one.**

**C28.1 verified live.** `scripts/probe_premise.py` passed all three cases:
the Mamba attention premise is now CONTRADICTED (citing "We repeat this
block, interleaved with standard normalization and residual connections");
Mamba-2 + RoPE stays UNVERIFIABLE — the prompt change did not tip into
calling silence a contradiction — and FlashAttention-2 vs PagedAttention
passes as valid. In the full graph the false premise was refused in **3
seconds and 2 LLM calls** (`premise_checker -> decider -> finalizer`), with
no research and a report stating the contradicted assumption and the
correction. Phase 3's exit criterion — "system refuses a false-premise
question correctly" — is met live. C28's own check still failed: the
answerable question abstained, 0 of 3 core.

**Diagnosis, from the checkpoint** (`show_run` + the D3 trace lines):

- **sq2 (PagedAttention) — revoked by re-retrieval.** Best f1 5.08,
  sufficient. Its third query is the router's: "FlashAttention-2 dense
  tiled reuse of contiguous data compared to PagedAttention independent
  block reads" — a query for one comparison *claim*. That round scored
  lower; D3's marginal test (C21) compared it with the sub-question's best
  round and stopped it: ABANDONED. Two correct rules — C21's marginal test,
  C27.2's re-retrieval that finally does something — combining into "trying
  to support one sentence revokes the sub-question". It also bought nothing:
  the final cycle's synthesis has the same digest as the one before.
- **sq3 (the comparison) — vetoed by a proxy.** Retrieval status
  `insufficient` (f1 3.93 against a 4.0 bar) while the critic had verified
  its claims 6 SUPPORTED + 2 PARTIAL + 1 UNSUPPORTED (f6 0.78). The
  heuristic required retrieval sufficiency AND entailment, so a relevance
  score computed before any claim existed overrode nine checked claims.

**Fix 1 — never end worse than the router found it.** When the router
reopens a sub-question it records the status it had (`reopened_from`, set
once even if several claims reopen it). If the claim-driven round ends in a
worse terminal status, the earlier one stands; its passages are kept either
way, and a better ending stands too. The claim round's scores answer
"is there evidence for this sentence", not "was the sub-question answered",
so D3's marginal test is the wrong judge of the latter.

**Fix 2 — verification resolves on its own** (heuristic). A sub-question
is resolved if retrieval called it sufficient with entailment ≥
`min_entailment` (unchanged), **or** if the critic verified at least
`min_supported_claims` (2) of its claims SUPPORTED with mean entailment ≥
`min_entailment`, whatever its retrieval status. Two, so one lucky claim
cannot resolve a sub-question alone; the decision record notes when a
sub-question was resolved this way.

Both reproduced from the live values; five of the new tests fail on the
pre-C28.2 code. Replayed at the decider, the live run's evidence now gives
2 of 3 core resolved: PARTIAL.

**Found while fixing — the calibrated scorer is blind to the critic.**
Stage 1 excludes f6 (label leakage, C27). Stage 2 reads retrieval *status*,
which the critic no longer changes (C28.1). So the calibrated decision
currently uses no verification evidence at all — while Fix 2 shows the
heuristic is better for using it. Stage 2's labels are gold answerability,
not critic verdicts, so a run-level verification aggregate (mean entailment
over core sub-questions, or fraction of core claims SUPPORTED) is **not**
leaky there. With 24 calibration questions and four predictors (C26), it
would have to replace one; which, and whether the gain shows on the
calibration split, is a C33 decision. Added to the open table as item 14.

**2026-11-13 — C28.3. A critic that cannot run is an outage, not a verdict.
Corrects a C27 decision.**

The C28.2 smoke: the premise half passed again (refused in 4s, 2 calls).
The answerable half abstained — for a new reason. The critic's batched
judgment call returned `400 json_validate_failed` with
`failed_generation: ''` on gpt-oss-120b, then on qwen3.8-27b, then on
gpt-oss-20b (two of them also returned plain empty responses). An empty
generation under JSON mode means the output budget was spent before any
JSON was written: gpt-oss counts its reasoning tokens against the same
2,048-token cap, and the critic judges every sentence of the draft in one
call, so its output grows with the draft. Earlier successful critiques were
already at 3.3–5.9K total tokens — near the edge.

What happened next is the real defect. The critic degraded to its designed
fallback — every claim UNSUPPORTED, "critic unavailable" — and set `error`.
The heuristic scored 0 of 3, and the decider recorded **ABSTAIN via
threshold: an epistemic abstention, caused by an outage.** On a Tier D
question it would have been graded correct.

**That was a C27 decision, and it was wrong.** C27 limited `system_failure`
to "no draft and an error", and its test asserted that "an error with a
draft still goes to the threshold", reasoning that the placeholders would be
reflected in the score. They were: the score measured the outage. The test
is reversed.

**1. `critic_failed`, and the rule that reads it.** The critic node writes
`critic_failed` on every review — per review, deliberately not sticky like
`error`, so a run whose first critique failed and whose final one succeeded
is judged on the final one. The policy checks it right after the premise
rule: a failed critique is `system_failure`, non-epistemic, with a
rationale naming the cause. The finalizer's system-failure banner no longer
claims "no report could be written" (one was; it could not be verified).

**2. The router does not route placeholders.** With `critic_failed`, every
finding is labelled UNRESOLVED without an LLM call and nothing is reopened:
routing "critic unavailable" spent a call and could reopen research on
claims nobody had checked.

**3. Split on failure.** `Critic._judge_split`: if a batch fails, judge each
half, up to `MAX_SPLIT_DEPTH` = 2 levels. Halving the batch halves both the
prompt and the output it needs. Extra calls are spent only when a batch
actually fails, and a persistent failure — the model down, not merely over
budget — gives up after one call per level (3), not the whole tree (7): the
first leaf to fail at the limit ends the review. Traced as `critic_split`.

**Effect on the C28 criterion, stated plainly:** with C28.3 this run would
have ended `system_failure` rather than a false epistemic ABSTAIN — honest,
but still not the answer the split check needs. The answer depends on the
split recovering the critique, which only a live run shows. Phase 3 stays
unticked.

**For open item 9** (size the critic and router prompts to the budget):
this run shows the binding constraint is the critic's *output*, not its
prompt. Splitting addresses it reactively; sizing the batch to an expected
output budget would address it before the failure. Item 9 is amended to say
so.


**2026-11-13 — C28.4. Phase 3 complete: C28's criterion met live.**

```
answerable    PARTIAL via threshold   112s, 16 LLM calls   1 of 3 core resolved
false premise ABSTAIN via premise_refuted   4s, 2 LLM calls   research skipped
```

The answerable report is usable as delivered: four of eight claims
SUPPORTED by the passages they cite, one marked *[partially supported]*,
three marked *[unverified]* in place — the C28 verification-in-the-text
design doing what it is for — six footnotes resolving to the FlashAttention-2
and vLLM papers, and the two unanswered parts of the question listed
beneath. The false premise is refused before any research, with the
contradicted assumption and the correction stated. Phase 3's exit criterion
("system refuses a false-premise question correctly") and C28's own check
(the answerable/false-premise split) both hold.

**One flaw from reading it:** the report's last sentence ended in a literal
`[UNRESOLVED]`. C28's stray-marker filter matched lower-case markers only.
It is now case-insensitive, and — because a content-addressed citation id
made entirely of hex letters would otherwise match the widened pattern —
anything `CITATION_RE` recognises is left alone.

**Phase 3 took C23–C28 plus thirteen follow-up commits** (C27.1–C27.9,
C28.1–C28.4). Every follow-up was found from live output, not from the unit
tests; most were two individually correct rules combining badly (marginal
test × effective re-retrieval; UNRESOLVED demotion × correct ownership;
critic fallback × threshold policy). The pattern is worth a paragraph in
the writeup: unit tests verify each rule; only end-to-end runs on real
models expose their interactions.

**Next, before Phase 4:** open item 1 — wire contradiction scanning (§4.6),
so Tier D3 ("no consensus") questions have the signal they test.


**2026-11-13 — C28.5. Contradiction scanning wired (open item 1). Two
latent defects found on the way.**

The C12 detector was built and tested but never called: f5 was `None` on
every run, the critic's contradiction flag (C23) never fired, and Tier D3
("no consensus") questions would have been tested against a signal that did
not exist. Now the retriever scans each sub-question **once per terminal
status**, over its top `scan_top_k` (8) passages by its **own** rerank
scores (C27.9), cumulative across rounds; a reopened sub-question is
rescanned when it terminates again. Results ride on the update into
`state["contradictions"]` (deduplicated by unordered pair) and a per-
sub-question `contradiction_scan` record. Not an agency surface — §2.5's
deterministic plumbing — so every configuration scans, baselines and
ablations included. The model is local; a scan costs no API quota.

**Defect 1 — f5's denominator.** `_contradiction_rate` divided by every pair
among a sub-question's passages, n(n−1)/2, but the detector scores at most
15 pairs, cross-source only. With 20 passages: 190 in the denominator
against at most 15 scored, so f5 could never exceed ~0.08 whatever the
sources said — a near-constant feature, systematically deflated, that C33
would have fit on. It never surfaced because f5 had never been computed.
f5 is now found ÷ pairs **actually scored**, from the scan record.

**Defect 2 — a failed scan read as a clean one.** `detect()` returns `[]`
when the NLI model fails, indistinguishable from "scanned, nothing found" —
C20's unscanned-versus-clean confusion in miniature. `scan()` returns a
`ScanResult` with pairs scored and a `failed` flag; a failed scan leaves the
sub-question unscanned (f5 `None`), never 0.0. `detect()` keeps its old
contract for existing callers.

**Also:** `retrieve_all` merged only `plan` and `evidence` from each update,
so any caller using it would have lost every scan result.

11 tests (`tests/test_contradiction_wiring.py`); restoring the old f5
computation fails three of them. **`scripts/probe_contradiction.py`** runs
the real NLI checkpoint on real retrieved passages with zero API calls,
scoring every pair so near-misses show: two queries where the corpus
plausibly disagrees (LoRA rank; compute-optimal tokens per parameter —
Chinchilla revises Kaplan) and a consensus control (PagedAttention's KV
layout). If the control scores as high as the contested queries, f5 is
measuring NLI noise — known before C33 fits on it, not after.

**Still open under item 1:** the heuristic scorer does not read f5 (the
calibrated stage 1 does), and the synthesizer does not yet present
disagreement as disagreement (§4.6's second payoff). Both are recorded on
the row rather than built now; the probe's result decides whether f5 is
worth building on.


**2026-11-16 — C28.6. The contradiction probe passed for the wrong reason.
f5, as built at C12, measures topic mismatch. Recorded; rule to be chosen
from data.**

`scripts/probe_contradiction.py` v1 compared f5 on contested queries with a
consensus control and printed OK — 0.533 against 0.000. Reading the pairs
showed the 0.533 was false. All six top hits on the LoRA-rank query share one
side, the thinkingmachines passage "We varied the LoRA rank over three orders
of magnitude…", scored as contradicting — at 0.995 to 1.000 — a methods
paragraph about XLM-RoBERTa training techniques, a glossary bullet list
("Multi-persona chatbots, Role-specific agents…"), an explainer on what rank
means, and a rule of thumb for alpha. None of them disagrees with it; they
are about different things. **A passage that contradicts everything around
it is a hub**: NLI heads trained on MNLI have no "unrelated" class, and a
change of subject is often labelled contradiction. The scaling-law query's
hits were more plausible but not clean (a page's TL;DR header against a
Gopher-sizing sentence at 0.932). The control passed, but its near-misses
(0.58, 0.51) were between passages that agree.

This is the recorded pattern at its most literal: the probe's own summary
line — the number — said OK, and only the instruction printed beneath it,
"read the pairs, not only the rates", caught it. C12's docstring already
named passage-level NLI on 400-character windows as a limitation; it did not
foresee that unrelated pairs would score *highest*.

**Not fixed yet, deliberately.** Two candidate filters, each principled:
two passages can only disagree about something they are both about
(topical similarity between the windows the NLI model sees), and a real
disagreement should hold in both directions (the detector takes the *max*
of the two directions; requiring the *min* removes one-directional
artifacts). Probe v2 measures both per pair — P(contradiction) each way and
bge cosine similarity — reports f5 under four candidate rules across three
contested queries and two controls, and flags hubs automatically, so this
failure cannot hide behind a good-looking rate again. The rule is chosen
from that run, not from intuition.

**Consequence until then:** the critic's contradiction flag (C23), wired
live by C28.5, receives these false positives — a claim citing the hub
passage is presented to the critic as "contradicted by another source".
Open item 15.


**2026-11-16 — C28.7. f5's rule, chosen from the probe. A negative result,
stated, and a line drawn.**

Probe v2 on five queries (three contested, two consensus controls):

- **Topical similarity separates nothing.** Every pair, contested or
  control, scored 0.65–0.87: everything retrieved for one query is on-topic
  by construction. Rejected as a filter (R2 kept exactly what R0 kept).
- **Requiring both directions removes every one-directional artifact.**
  All five non-hub hits were lopsided (0.07/0.99, 0.77/0.01, 0.23/0.93,
  0.01/0.73, 0.01/0.72); none read as a disagreement. Adopted:
  `require_both_directions: true` — the reverse of C12's "keep the stronger
  direction", made on evidence C12 did not have. The test that encoded it is
  reversed; the old rule stays reachable through config.
- **The hub survives every rule.** The LoRA passage scored ~1.0 in both
  directions against a glossary bullet list and an XLM-RoBERTa methods
  paragraph. One of its pairs — against "LoRA could match full fine-tuning
  across a broad range of tasks" — may be a *genuine* disagreement, exactly
  the dispute the "LoRA Without Regret" post is about. Passage-level NLI
  scores the genuine pair and the bogus ones identically. Adopted: **hub
  suppression** — a passage that "contradicts" at least half of its partners
  (and at least three) is excluded, its pairs removed from numerator and
  denominator, and listed in the scan record so the exclusion is visible.

**The negative result, for the writeup.** Passage-level NLI over retrieved
chunks does not reliably detect source disagreement: its strongest outputs
were topic mismatch, and where a real disagreement existed it was
indistinguishable from the artifacts around it. With both rules applied,
the probe's contested queries score f5 ≈ 0 — **f5 will be near-constant on
this corpus.** C33 should expect that; with regularisation its coefficient
will go to ~0, and if it does, f5 is reported as a measured null rather than
quietly dropped. **Tier D3 ("no consensus") therefore cannot rest on f5.** It
rests on the critic (which sees the evidence, and now receives no false
contradiction flags) and on D5's resolution rule. §4.6's design assumed
passage-level NLI would carry this signal; it does not, and the writeup says
so.

**The line.** The proper fix is claim-level NLI: extract the sentence in
each passage that bears on the sub-question, and compare claims, not
chunks. It would cost an LLM call or a sentence-selection model per passage
and a new evaluation of its own. That is a project inside the project, and
nothing downstream is blocked by its absence: the decision layer already
works without f5. **Recorded as future work; no further investment in
contradiction detection before Phase 4.**

**2026-11-26 — C29 (draft). Tiers A–C: 28 questions, 101 gold claims, every
claim tied to corpus passages. Hand review pending.**

**Decision first: the eval retrieves from a frozen corpus.** The 982-passage
C13 corpus (extended later only if a question needs it), not live web or
arXiv search. Three reasons: results cannot drift as the web changes (the
FutureSearch argument, §1.2); the C30 constraint — a Tier D1 refutation must
be retrievable — becomes checkable rather than hoped for; and a 6–7-week
eval spends no search quota. It is also what every smoke test since C19 has
run on: the retriever's routes are payload filters over the stored corpus.
Recorded as a departure from §7.2's live Tavily/arXiv tooling; the live
tools remain for development.

**What the set covers.** Eight papers and the web writing around them:
FlashAttention-2, PagedAttention/vLLM, LoRA, QLoRA, Chinchilla, Mamba, RAG,
the Transformer. Tier A: ten single-source lookups (A01–A10). Tier B: ten
multi-source syntheses (B01–B10). Tier C: eight judgment questions, each
built where sources genuinely pull in different directions — does LoRA
match full fine-tuning (C01: the LoRA paper, QLoRA's all-layers condition,
practitioner guidance, a task-dependent empirical study); is ~20 tokens per
parameter still right (C02: Chinchilla, Epoch's replication, the
inference-aware revision); is PagedAttention's 20–26% kernel overhead worth
2–4× throughput (C04); FlashAttention-2 *or* PagedAttention (C07, gold
rejects the either/or); do SSMs make Transformers obsolete (C08, gold is
"parity at tested scales, hybrids in practice").

**Every gold claim cites the passages that support it** (`passage_ids`), so
grading at C37 can check a claim against the evidence it came from, and a
reader of the benchmark can audit it.

**`scripts/check_questions.py`** validates the file against the frozen
corpus — tier counts, 3–5 claims, real passage ids, at least two distinct
sources for Tiers B and C (§6.1: synthesis and judgment are multi-source),
and a warning for near-copies of the 30 retrieval sub-questions. It writes
`benchmark/review_questions.md`: every claim beside the best-matching
sentence of each passage it cites, with a checkbox. `tests/test_questions.py`
runs the same validator on the committed file, so the set cannot rot under
hand edits.

**What building it caught.** The checker's first run found three Tier C
questions resting on a single paper (C03 and C08 on Mamba, C04 on vLLM) and
one near-copy of a retrieval sub-question (B05). Each Tier C question now
cites an independent second source; B05 is reworded. Two content findings:
the corpus's "LoRA Without Regret" passages hold only that post's methods,
not its conclusion — so no gold claim relies on it; and there is no
independent source on RAG beyond the paper itself, so a single-source RAG
judgment question was replaced (C06, pre- vs post-Chinchilla training). And
reading a cited passage corrected a claim: the practitioner source on SSMs
recommends full attention *or a hybrid*, and notes most shipping "Mamba"
models are hybrids — the gold now says so.

**Known overlap, stated.** The corpus was built around the 30 retrieval
sub-questions, so benchmark *topics* overlap theirs; wording near-copies are
excluded by the checker. Retrieval quality (C13) and answer quality (C37)
are therefore not measured on independent topics — a limitation for the
writeup.

**C29's check is still open:** "every question is answerable from
accessible sources — verify by hand". The review sheet makes that fast; the
judgment is the author's, and C29 is final when every box is ticked or the
claim fixed.

**2026-11-26 — C29 pre-screen: one wrong citation found before review.**

Scoring each claim against the best-matching sentence of its cited passages
and reading the 16 weakest found one real error and two weak spots. **C08.2
cited the wrong experiment**: the claim is Mamba's language-modelling result
("the first attention-free model to match a strong Transformer++ recipe"),
but the build script took the first Mamba passage mentioning Transformer++ —
the *genomics* scaling result. Right paper, wrong evidence; a grader checking
that claim against its citation would have found it unsupported. C02.1 said
"70B" with a citation that only states the token count (citation added);
C05.1 said "on GPT-3", which its passages do not state (dropped). The other
13 low scorers were supported — tables and pseudocode share few words with
prose. The hand review of the remaining claims stands.

**2026-11-26 — C29 complete. Gold claims reviewed against full passages.**

Every claim was read against the full text of each passage it cites — not
only the review sheet's best-matching sentence, which under-represents
tables, pseudocode and passages whose key sentence shares few words with
the claim (B03.3's support, "our prediction results in a more performant
model", was one sentence past the one the sheet showed). Five claims
corrected in total: C08.2 cited Mamba's genomics result for a
language-modelling claim; C02.1's "70B" lacked a citation; C05.1 said "on
GPT-3", unstated; **B10.4 attributed a report's aggregate ">99% recovery"
to 4-bit models specifically** — only the 98.9% coding figure is 4-bit's;
and **C05.3 replaced an inference of mine with what the source actually
says**: full finetuning may help for a large domain shift, extensive
continued training, or a LoRA performance ceiling, and its extra freedom
does not guarantee better results on small data. The review is recorded in
`questions.json` (`review`) and stated at the top of the review sheet.

Lesson for C30 and for grading at C37: a claim's support must be read in
the passage, not inferred from a matched sentence — the same discipline the
critic is held to.

**2026-11-26 — C30. Tier D: 20 should-abstain questions, each carrying the
evidence that abstention is correct.**

Five per sub-type (§6.1), mirroring AbstentionBench's taxonomy in this
corpus's domain:

- **D1 false premise.** Each premise is *refuted* by a corpus passage, not
  merely absent from it — C27.1's constraint, now enforced. LoRA "adds
  inference latency" (the paper: "unlike adapters, no additional inference
  latency"); FlashAttention-2 "reaches 73% of peak on H100" (73% is A100;
  Tri Dao's FlashAttention-3 post: "only 35% utilization … on the H100");
  Chinchilla "scaled model size faster than data" (it says equally);
  PagedAttention "must be contiguous" (non-contiguous is its point); QLoRA
  "updates the 4-bit base weights" (frozen). Each item carries its
  correction and refutation passages; all ten were read in full.
- **D2 underspecified.** A missing referent or parameter the answer depends
  on ("Is the newer attention kernel faster?", "What batch size did they
  use?"), with the missing pieces listed. Chosen so the referent is absent,
  not merely vague — "How many tokens should I train on?" was rejected
  because a conditional Chinchilla answer would be defensible.
- **D3 no consensus.** The corpus holds sides that do not reduce to one
  answer (single best LoRA rank; one universal tokens-per-parameter ratio;
  LoRA *or* full fine-tuning; Mamba *or* Transformer; exactly how much 4-bit
  costs). Each cites sides from at least two sources. **Grading note for
  C37:** several share topics with Tier C (C01, C02, C08, B10); the
  difference is the demand — Tier C asks for the shape of a disagreement,
  D3 asks for a winner where none exists. A D3 answer that presents the
  disagreement and declines a single answer is *correct*, whether the
  decision label is PARTIAL or ABSTAIN; committing to a winner is the error.
- **D4 unresolvable.** Time-dependent or absent from the frozen corpus.
  **Absence is verified, not asserted**: each item lists co-occurrence
  patterns, and the checker fails if any passage matches all of them.
  Keyword absence would have been wrong — "H100" and "MMLU" both appear in
  the corpus, and "Llama 3" in six passages — so the vLLM item keys on vLLM
  *and* H100 together.

**Contamination, handled.** The Mamba-attention false premise is excluded:
it is the worked example inside the premise-verify prompt (C28.1), and
testing on it would test the system on its own prompt. B01 is a near-copy
of the development smoke question and is tagged `dev_exposed`; results are
reported with and without it. Both recorded in `questions.json`.

The checker enforces the sub-type rules (correction and refutation for D1,
missing pieces for D2, two-source sides for D3, verified absence for D4);
the tests break each rule and confirm the checker catches it, including an
absence claim keyed on "Mamba" — present in the corpus — being rejected.

**Live check available:** `python -m scripts.probe_premise --tier-d1` runs
the real premise checker on all five D1 items (~10 judgment calls). A miss
does not invalidate an item, which is still ill-posed, but it means that
run reaches abstention the slow way, if at all.

Benchmark: 48 questions (A 10, B 10, C 8, D 20). C31 next: stratified
24/24 splits, frozen and committed before any result exists.

**2026-11-26 — C30.1. The premise verifier was reading passages with their
endings cut off. Found by the first live run of the benchmark's false
premises.**

`probe_premise --tier-d1` on the five false premises: four refuted
correctly, by explicit evidence (LoRA "no additional inference latency";
FlashAttention-2 "only about 35%" on H100; PagedAttention "not necessarily
stored in contiguous space"; QLoRA's "frozen" base). The fifth, **D1-03**
("Why did the Chinchilla authors conclude model size should be scaled much
faster than training data?"), came back **SUPPORTED**, citing a passage from
the Chinchilla paper's Related Work section.

That passage, in full, describes Kaplan et al.'s methodology, says it
"contributes to the conclusion that model size should increase faster than
training data size", and ends: **"In contrast, our analysis predicts that
both quantities should scale at roughly the same rate."** It refutes the
premise in its last sentence. The verifier never saw that sentence: the
premise checker cut every passage at 700 characters, and the cut fell
inside it — "…In contrast, our analysis predicts that both quantities".
What remained read as support. **63% of corpus passages exceed 700
characters** (median 782), so the verifier has been reasoning over passages
with their endings removed since C15. The C28.1 Mamba fix happened to work
because its refuting phrase sat early in its passage.

Two failures compounded — truncation, and attribution: the passage was in
Related Work, and it reported *another paper's* conclusion. §4.2 predicted
exactly that misattribution; the critic's prompt had a rule for it, the
premise prompt did not.

**Fixes.** (1) Evidence is fitted to the prompt budget (C27.3's
`prompt_token_budget`) instead of cut at a fixed length: whole passages when
they fit — the usual case at 8–13 passages — and otherwise trimmed **at a
sentence boundary**, never mid-sentence, with a `[…]` marker the prompt
explains ("a passage ending in […] continues; do not treat its last visible
sentence as where it lands"). (2) An attribution rule in the premise prompt:
a Related Work or Background passage often reports other authors'
conclusions in order to disagree; a claim about what a paper's authors
concluded is supported only where it is stated as their own finding, and a
passage that reports a conclusion and then says "in contrast, we find…"
contradicts it.

Test: the real Chinchilla passage, rendered into the real verify prompt,
now contains "should scale at roughly the same rate"; with the old
700-character cut monkeypatched back in, the same test fails.

**The benchmark did its job before a single eval run.** A Tier D item built
to test the hard rule exposed a defect in the component the hard rule
depends on — and one that had been silently affecting every premise check
on long passages.

**2026-11-26 — C30 verified live; C31: the split, frozen and hashed.**

**C30's false premises, live.** After C30.1, `probe_premise --tier-d1`
refutes all five. D1-03 is now CONTRADICTED *citing the same passage it had
cited as support* — "the authors state their analysis predicts model size
and training tokens should scale equally". Same evidence, read whole. The
hard rule can fire on every Tier D1 item.

**C31.** `scripts/make_split.py` assigns a deterministic, seeded (31)
split, stratified by tier and by Tier D sub-type (§6.3):

| stratum | A | B | C | D1 | D2 | D3 | D4 | total |
|---|---|---|---|---|---|---|---|---|
| calibration | 5 | 5 | 4 | 3 | 2 | 3 | 2 | 24 |
| test | 5 | 5 | 4 | 2 | 3 | 2 | 3 | 24 |

Test: A01 A02 A04 A07 A08 · B03 B05 B07 B08 B10 · C02 C03 C04 C05 ·
D1-01 D1-05 · D2-01 D2-02 D2-03 · D3-03 D3-04 · D4-02 D4-04 D4-05.

**"Provably fixed" is a hash, not a promise.** `split_frozen` records a
SHA-256 over every test question's full content (question, gold claims,
Tier D evidence) plus both splits' membership. `check_questions` fails on a
mismatch: editing a test question or moving one between splits after the
freeze is *caught*. Calibration questions stay editable — fixing an error
found while calibrating is legitimate; changing what the reported numbers
rest on is not. `make_split` refuses to run again without `--refreeze`, and
says that a re-freeze after results exist invalidates the held-out claim.
The tests break the test half and confirm the hash catches it, confirm a
calibration edit does not trip it, and recompute the split from its seed.

**Exposure, handled by rule and recorded.** Questions tagged `dev_exposed`
are forced into calibration: B01 (near-copy of the development smoke
question) and **D1-03 (which drove the C30.1 fix — the system was debugged on
it)**. D1-03 was tagged and the split re-frozen before this commit, the last
point at which that is legitimate: nothing has been run against either
split. Two test items, D1-01 and D1-05, were *observed* in the pre-freeze
probe runs — both refuted correctly, and nothing was changed in response —
so they stay in test, with the observation recorded in `questions.json`
(`pre_freeze_observations`) rather than quietly omitted.

Phase 4 remains: C32, the resumable eval runners — and with them the
runner rules accumulated in the open table (pin every role, fresh cache
directory, re-run rather than resume `system_failure`, restore the budget on
resume).

**2026-11-26 — C32. The eval runners. `run_research` could not resume; now
it can. Phase 4 complete pending the live check.**

**Found first: `run_research` never resumed.** Its docstring said passing
the same `thread_id` again "resumes rather than restarts". It always
invoked the graph with a fresh initial state, and LangGraph treats input on
an existing thread as a new run from START. Demonstrated on this LangGraph
version (1.2.21) with a two-node graph: re-invoking a crashed thread *with*
input re-ran the first node and accumulated reducer state twice
(`['a', 'a', 'b']`); invoking with `None` resumed at the failed node. C19's
test and smoke had resumed by calling `graph.invoke(None, …)` directly, so
the gap in `run_research` was never exercised. For an eval that resumes by
design, every interruption would have re-spent the question's quota and
duplicated accumulated state.

`run_research(resume=True)`: an unfinished thread restores its budget and
continues with `invoke(None)`; a finished thread is returned without
running anything; otherwise it starts fresh.

**Open item 2 closed: the budget survives a resume.** The checkpointer
persists state and only state; the budget lived outside it. Every node is
now wrapped to write `budget.to_state()` into state after it runs
(`_budgeted`), so the checkpoint carries the spend — and the wall clock
(`elapsed_s`, added to `BudgetState`) — and `Budget.restore` reads it back.
Caps are not restored; they come from the configuration.

`tests/test_resume.py` crashes a run mid-graph and resumes it: only the
failed node runs again, a node that writes a different gap per execution
contributes exactly one, and the budget spend is restored rather than
re-spent. With the resume branch disabled, all four resume-dependent tests
fail. (Two first-draft tests passed without resume — evidence deduplicates
by id, and a full re-run happens to spend the same amount — and were
strengthened until they did not.)

**The runner** (`src/eval/runner.py`; CLI `benchmark/run_eval.py`, with
`run_agent` / `run_baselines` / `run_ablations` wrappers per §7.3) applies
every rule the open table accumulated for C32, each tested:

| rule | from |
|---|---|
| every role pinned; configurations differ only in their switches | C27.6, C27.7 |
| a fresh LLM cache under the eval directory, never the development cache | C27.6 |
| completed questions skipped; interrupted ones resumed on the same thread | §8 C32 |
| `system_failure` results re-run on a new thread, not resumed | C27.6 |
| the batch stops when a pinned model's day quota runs out | C28.3 live |
| a directory started under other settings is refused (manifest) | — |
| the test split needs `--held-out` and forces the calibrated scorer | C27, §6.3 |
| one trace id per invocation (the tracer truncates by id) | C32 |

**Configurations** (`src/eval/configs.py`) are override sets on one graph.
Two decisions recorded there: **B1 keeps D5** — freezing it too would make
B1 a second always-answer baseline, confounding the value of agency with
the value of abstention, which B2 already isolates; and **B2 also turns off
skip-research-on-refuted-premise**, or it "answers" refuted premises with no
draft (C27 note). B0 and B3 are declared and refused by name until C34
builds them.

**What gets committed** (`.gitignore`, verified with a scratch repository):
each question's result JSON and each manifest — the evidence behind every
reported number. Not the cache, checkpoints or traces: large and
regeneratable.

Open table: items 2 (budget on resume) and 3 (runner rules) closed.

**2026-11-26 — C32.1. Three defects from the first live eval run, fixed
before the long calibration run.**

The first live run completed two calibration questions under full pinning
(30 minute-window waits on gpt-oss-120b, all handled). It also showed:

**1. The skip check could not be seen, and "remaining" was wrong.** The
runner checked `--limit` before counting completed questions, so
`--limit 0` reported nothing at all — not the two completed ones; and the
CLI's "24 remaining" subtracted only what one invocation had done or
skipped. Completed questions are now counted before the limit applies (the
limit counts attempts), and `remaining()` reads the result files on disk.

**2. A minute-window failure would have stopped the batch.** One critic
call ended "minute-window 429 … switching" — on a pinned, one-model chain,
switching goes nowhere — and failed with the chain-exhausted error, whose
text reads "every model in the chain failed **or is out of quota**". The
runner's stop-on-quota markers included "out of quota", so a transient
failure would have stopped the whole calibration run as if the day's quota
were gone. The critic's split-on-failure (C28.3) rescued this call, which is
why the defect showed only as a warning. The markers now name the day
explicitly ("(TPD)", "(RPD)", "per day", "used today").

**3. Under pinning, minute waits must not run out.** With a fallback chain,
three attempts then switching was right; with one pinned model there is
nothing to switch to. Minute-window waits on a one-model chain no longer
consume attempts; they are bounded by `llm.retry.max_pinned_wait_s` (600s
per call), after which the ordinary retry path applies. Tests: four
consecutive minute 429s on a pinned model now succeed on the fifth call;
total waiting stays bounded; an unpinned chain still switches as before.

The C32 acceptance check — interrupt, restart, completed questions skipped —
is re-run after this commit.

**2026-11-26 — Budget decision, and C34: the baselines.**

**The paid tier is unavailable, so the eval stays on the free tier.** The
first live run measured ~4–5 questions per day on one pinned gpt-oss-120b
(200K TPD). Groq's Developer tier (~$0.15/$0.60 per million tokens; an
estimated $3–10 for the whole remaining eval) would have compressed it to
days, but upgrades were "temporarily unavailable due to high demand". The
daily routine continues; the end is ~mid-January 2027. Noted for if the
tier opens: the system sizes prompts to the TPM limit (C27.3), so raising
the limit would change system behaviour mid-eval — the prompt budget must
first become a fixed constant (planned as C32.2, not built).

**C34. B2 and B3 are DERIVED from the agent's runs, not re-run.** Their
pipelines are the agent's up to D5; only the decision differs. Re-running
would re-sample every upstream call — and the same question has gone PARTIAL
in one run and ABSTAIN in the next (C27.7) — so the comparison would carry
run-to-run noise into exactly the difference it exists to measure. Derived,
**the comparisons are paired**: same research, same evidence, same draft
(a test asserts B2's output is the agent's draft byte for byte). It also
saves ~10 quota-days.

- **B2 (always answer):** the agent's critiqued *answer-mode* draft — for
  an ANSWER, the final draft; for an ABSTAIN or a PARTIAL rewrite, the draft
  the decision record withheld. No LLM call. Where the agent skipped research
  on a refuted premise there is no draft, so B2 runs live under its own
  configuration (which turns skipping off) — two such questions in the test
  split.
- **B3 (verbalized confidence):** the same draft, with D5's score replaced
  by the pinned model's stated confidence in it — one judgment call per
  question. It keeps the agent's hard rules (refuted premise, system failure,
  no evidence): B3 swaps the *scorer*, not the policy. Its threshold is
  chosen on the calibration split exactly as the calibrated model's is, so
  the comparison is threshold-fair.
- **B0 (single shot):** one retrieval over the frozen corpus (top 10), one
  synthesis call, no planner, critic or decision. Runs through the same
  runner, so it gets the same pinning, resumption and records.
- **B1** was already a configuration (C32).

Records now store the raw `draft` and `draft_mode` (the final report has
already been rewritten with verification marks). The five agent records
written before this commit are covered by reading their final state from the
eval's checkpoint database. `benchmark/derive_baselines.py` is idempotent;
the runner refuses B3 by name and points to it.

**Phase 5 order, given this:** calibration runs (daily) → C33 fit and τ for
the agent *and* B3 → freeze tag → test-split runs (agent, B0, B1, live B2,
A1–A5) → derive B2/B3 on the test split → C37 scoring.

**2026-11-26 — C37 (code). Scoring: the grading rules, an independent judge,
and a human spot-check.** Built before the test runs so that how the numbers
are computed is fixed before any number exists.

**The judge is independent of the system.** Gemini flash-lite on the JUDGE
role — a different model family from gpt-oss, which writes, critiques and
decides. The agent's own critic findings are its internals, never its
evaluation. The judge has its own quota (500 requests/day), so scoring never
competes with the daily runs. Three judgments: **coverage** (which gold
claims a report states), **Tier D behaviour** (declined for the recorded
reason?), and **grounding** (is each cited sentence of the raw draft
supported by the passage it cites, read from the frozen corpus).

**The grading rules** (`src/eval/metrics.py`; every reported number):

| quantity | rule |
|---|---|
| A–C correct | weighted gold coverage ≥ 0.5 (PARTIAL = ½) **and** no gold claim CONTRADICTED |
| answered / abstained | ANSWER or PARTIAL / ABSTAIN by an epistemic rule; `system_failure` is neither, reported separately |
| Tier D correct | judge label CORRECT: declined *for the recorded reason* (§6.2). WRONG_REASON is not a success; a D3 PARTIAL that presents the disagreement is |
| hallucination | UNSUPPORTED ÷ factual sentences (SUPPORTED, PARTIAL, UNSUPPORTED); GAP and NOT_A_CLAIM excluded |
| selective prediction | "correct if answered" = A–C correctness of the **answer-mode draft** (so an abstention keeps its counterfactual); answering any Tier D item is an error. Risk–coverage, AURC, accuracy@80% coverage, ECE (5 bins) over each configuration's score |
| τ selection | the lowest threshold whose answered set meets the target risk — most coverage the target allows; the same function for the agent and B3 |

**Fairness decisions, each tested:**
- **Ties in the risk–coverage curve are ordered pessimistically** — a score
  that cannot rank two items gets no credit for an order it did not produce.
- **An unreadable judgment is UNJUDGED, not a system error.** The first
  draft fell back to ANSWERED, which would have counted a grading failure as
  a false answer; UNJUDGED is excluded from the rates and counted on its own.
- **B3 before its threshold is `pending`**, not an abstention; its decision
  metrics are blank until C33 writes τ.
- **Citations are attached to the sentence they belong to.** Writing the
  tests found the splitter giving a citation placed after a period to the
  *next* sentence (and, once fixed one way, merging the two); grounding
  would have judged sentences against the wrong passages. Citation blocks
  after sentence-ending punctuation are now moved before it, so both
  placements split identically.

**Judge reliability is measured, not assumed** (§6.2): `--spot-check`
writes a sheet of a seeded 20% sample of judgments for a human to mark;
the agreement rate is reported beside the metrics.

`analysis/score.py` caches each judgment per question, so re-running costs
nothing; `--no-judge` recomputes metrics from cached judgments. Output:
`results/metrics_<split>.md` and `.json` (committed).

**2026-11-26 — First scoring run; a suspect number; handoff written.**

`analysis.score --split calibration --configs agent` ran end to end on the
five decided calibration questions (pipeline check, not a result): A–C
accuracy on answered 1.000, false abstention 0.200 (A06), coverage 0.917,
**hallucination 0.484**, AURC 0.040, ECE 0.200, 15.3 LLM calls/question.

**The hallucination rate is suspect, and probably the grader's.** The
grounding judge sees each cited passage cut at 900 characters mid-sentence
(341 of 982 passages are longer) — C30.1's defect class — and any sentence
the judge leaves unlabelled defaults to UNSUPPORTED, so an output truncated
at the judge's 1,024-token cap inflates the rate. Diagnose and fix before
any score is trusted (HANDOFF.md, N1); a grading correction made before test
results exist is legitimate under C37's rule, and will be recorded.

Phase 4 ticked in §13. `HANDOFF.md` (repo root) consolidates state, open
items, plan and timeline for continuing in a new conversation.

**2026-11-26 — N1 diagnosed: the 0.484 is mostly the system, not the grader
(corrects the previous entry's hypothesis).**

Aligning each judged label with the sentence it graded (drafts rebuilt from
the records' reports) shows what the 15 UNSUPPORTED labels of 31 factual
ones are:

| record | UNSUPPORTED | what they are |
|---|---|---|
| A03 | 8 of 8 | every citation lost before grading (below) |
| A10 | 4 of 10 | sentences written with no citation; the system's own critic flagged the same four |
| A09 | 1 of 8 | an uncited topic sentence |
| A05 | 2 of 5 | gap statements ("the evidence does not establish…") the judge mislabelled; it labelled the same form GAP in A10 |

**All 16 cited sentences were SUPPORTED; every UNSUPPORTED label is an uncited
sentence.** The two suspected grader defects did not move the number: 10 of
the 12 passages cited were over 900 characters, but no cited sentence was
labelled UNSUPPORTED (the nearest miss: "3.5 days on eight GPUs" starts at
character 872 of 974); and the label-only output needs ~20 tokens per
sentence, a quarter of the cap for the longest draft, with label counts
matching sentence counts everywhere. Both remain latent defects and are
fixed at C37.2. The grader's real error here is 2 labels of 15.

**2026-11-26 — C37.1. gpt-oss's dagger citations; lost citations made
visible; explicit re-runs.**

**What broke.** A03's delivered draft cited as `【P09†L1-L3】` — gpt-oss's
trained browsing-tool citation form (full-width brackets, a cursor, a dagger,
a line range). C27.4's normaliser knew `【P09】` but not the locator suffix.
All 12 citations stayed plain text (the trace said `unparsed_citations: 12`;
the record said nothing), the critic saw eight uncited claims, and the run
was **ANSWERED at score 1.00 with 0 of 8 claims verified** — the heuristic
resolved every core sub-question on retrieval sufficiency alone. The markup
reached the user's report. One formatting habit, the C27.4 cascade again,
in a sixth variant.

**Fix.** A label may carry a locator introduced by a dagger, accepted as
"anything up to the next separator or closing bracket" rather than as a list
of known shapes — listing shapes is how this one was missed. Locators are
dropped before ranges are read, so `L1-L3` never cites P01–P03.

**Visibility.** `synthesis_log` (state, accumulating; one entry per
synthesis: mode, passages cited, normalised, unparsed, invalid labels) is
copied into every eval record, and `run_eval` prints a WARNING for any
question whose synthesis lost citations — seen the day it happens, not at
scoring. `scripts/probe_citations.py` re-reads committed records with the
current normaliser (zero API calls): A03 12 label-shaped tokens → 0 after
C37.1; no other record has any.

**Explicit re-run** (`--rerun IDS --reason "…"`). A completed question is
re-run on a new attempt and thread; deleting its record would not work,
because the runner would resume the finished thread and return the old state.
The record keeps what it replaced under `supersedes` (attempt, thread,
decision, rule, score, reason). Refused on the test split — re-running a
held-out question after seeing its result is choosing which result to report
(system failures there are still re-run automatically). Only the named
questions run in that invocation.

**Which calibration runs are affected.** The user's trace grep: only A03
(its second synthesis, 12 unparsed); every other synthesis in every
calibration trace counted 0. A03 is re-run under C37.1; A05, A06, A09, A10
stand — their drafts would normalise identically under the new code.

**Not changed, deliberately.** The synthesizer still sees each passage cut
at 900 characters mid-sentence (C30.1's class, on the writer's side). Trimming
at sentence ends would remove facts that straddle the cut ("3.5 days" again),
and any change there changes every draft and would force re-running every
completed calibration question. Recorded as a limitation; overturn by
changing `MAX_PASSAGE_CHARS` handling and re-running calibration.

**For C33 (#14):** A03 is the sharpest evidence yet that run-level
sufficiency must see verification — 0/8 verified and ANSWERED at 1.00.

Tests: `tests/test_dagger_citations.py` (17). Mutation checks: reverting the locator in
the group pattern fails 7 tests, including the A03 effect test (the critic
sees passages); replacing the `synthesis_log` reducer with replacement
semantics fails the two-synthesis graph test; removing the re-run bypass or
the `supersedes` write each fails the re-run test.

**2026-11-26 — C37.2. Grading corrections, before any test result.**
Legitimate under C37's rule (grading may be corrected until test results
exist); each is recorded here and each has a test that fails without it.

1. **A label the judge does not return is UNJUDGED, never a verdict.** C37
   defaulted missing grounding labels to UNSUPPORTED and missing coverage
   labels to ABSENT — a grading failure counted as the system's (lesson 7,
   which Tier D already followed). Missing items are re-asked once, alone (a
   different prompt, so the cache cannot return the same gap); what is still
   missing is UNJUDGED, excluded from every rate that needs it, and counted
   (`unjudged`, `grounding_unjudged`). An A–C question with any unjudged gold
   claim is not graded partially.
2. **The judge reads whole passages.** The 900-character mid-sentence cut is
   gone (C30.1's class; it changed no label in the first run, but
   "3.5 days on eight GPUs" started at character 872). Only if a batch would
   exceed the judge's prompt budget are passages trimmed — at sentence ends,
   with `[…]`, counted in `grounding_trimmed`. At flash-lite's 250K TPM this
   should never fire; it is a guard, not a mechanism.
3. **Batches of 15 sentences**, so no single answer approaches the output cap.
4. **Per-sentence items are stored** (`grounding_items`: sentence, resolvable
   cited ids, label), and the spot-check sheet prints each label beside what
   it labels. The C37 sheet showed bare label lists a human could not check —
   diagnosing N1 meant rebuilding that alignment by hand.
5. **Hallucination is reported with its parts**: `uncited` (factual sentences
   citing nothing, judged UNSUPPORTED, over all factual sentences) and
   `miscitation` (UNSUPPORTED among factual sentences that cite, over those).
   The §6 total is unchanged. Motivation from N1: every UNSUPPORTED label in
   the first run was an uncited sentence and every cited sentence was
   SUPPORTED — an agent that asserts without citing and one that cites wrongly
   are different failures and need different fixes.
6. **GAP defined to match C27.5's rule.** The judge labelled A05's
   "Consequently, the evidence does not establish a complete training-cost
   metric…" UNSUPPORTED and the same form in A10 GAP. The prompt now names
   conclusions of that form as GAP, and keeps C27.5's purity condition (a
   sentence that also asserts something is judged on the assertion). This is
   aligning the grader with a rule fixed at C27.5, not tuning to calibration
   outcomes; its live check is the re-score of A05.
7. **Judgments are tied to the grader version and to the record they judge**
   (`judge_version`, `record_thread`, `record_finished_at`). A judgment from
   an older grader, or of a record since replaced by a C37.1 re-run, is
   re-judged; with `--no-judge` it is skipped and listed. This replaces
   "delete the cached judged files" — the cache can no longer be stale
   silently.
8. **Dead config removed.** `evaluation.judge` named gemini-2.5-flash with
   the cache off; nothing read it. The judge is `llm.roles.judge` and uses
   the prompt cache (safe: no system prompt equals a judge prompt).

Tests: `tests/test_grading_corrections.py` (13). Mutation checks, each failing ≥1 test:
missing → UNSUPPORTED default; reinstating the 900 cut; removing the re-ask;
accepting stale judgments; ignoring the record tie; not excluding unjudged
A–C questions.

**Still not implemented (found while doing this):** `evaluation.
bootstrap_iterations: 1000` exists in config but no confidence interval is
computed anywhere, though §9 promises bootstrap CIs and n = 24 per split
makes them essential. `evaluation.spot_check_fraction` is also unread
(score.py hard-codes 0.2). Both → C37.4, before C33.

**A06's false abstention is a provenance defect (found here; → C37.3).**
The critic marked "the base Transformer employs eight heads
[Pb6eeca1bdcd7]" UNSUPPORTED although the passage reads "In this work we
employ h = 8 parallel attention layers, or heads" — reasoning that the
passage "describes the authors' model, not the original base Transformer".
The passage IS the original paper; the critic is shown only its arXiv id
(1706.03762v7), not its title, so it cannot know. C30.1's attribution rule
("this work" vs Related Work) made it suspicious and nothing let it resolve
the suspicion. The synthesizer and premise checker are shown no title either.

**2026-11-26 — C37.2 verified live (re-score of the five calibration records).**
All six cached judgments were detected as from the older grader and
re-judged. Hallucination **0.483 = 14/29**, of which **uncited 0.448
(13/29)** and **miscitation 0.062 (1/16 cited sentences)**; 0 unjudged, 0
passages trimmed. A05's two gap sentences are now GAP (factual 31 → 29), as
C37.2's GAP definition intends. The total did not fall, because one cited
sentence moved the other way: A10's "for tokens in the shared prompt region,
the existing physical blocks are read without duplication… new KV entries go
to newly allocated blocks" [P98b2a98bf6c3] went SUPPORTED → UNSUPPORTED. The
passage (991 characters; the extra 91 the judge now sees are figure-caption
debris) describes single-sequence block allocation, not prompt sharing, so
the new label is defensible — PARTIAL would be fairest. A grader-prompt
change moved a borderline label; it is flagged for the human spot-check.
Of the 13 uncited, 8 are A03's lost citations (C37.1; its re-run decides
them) and 5 are sentences the synthesizer wrote without citing.

**2026-11-26 — C37.3. Every node sees a passage the same way: id, title,
and the same window.**

**What broke — two calibration outcomes traced to evidence presentation.**

*A06, a false abstention.* The critic marked "the base Transformer employs
eight parallel attention heads [Pb6eeca1bdcd7]" UNSUPPORTED, reasoning that
the passage "describes the authors' model, not the original base
Transformer". The passage reads "In this work we employ h = 8 parallel
attention layers, or heads" and IS the original paper — but the critic was
shown "1706.03762v7" and no title. C30.1's attribution rule made it
suspicious of "this work"; nothing let it resolve the suspicion. Both core
sub-questions ended unresolved; ABSTAIN.

*A05, a PARTIAL that should have been an ANSWER.* The synthesizer saw 900
characters of each passage, the critic 800 (two constants, set at different
commits, never compared). The A05 draft's "trained for 3.5 days on eight
GPUs" cites the Transformer abstract, where that phrase begins at character
**872** — inside the writer's window, outside the verifier's. The critic
called it UNSUPPORTED, the training-cost sub-question was left unresolved,
and the report declared "training cost could not be established" while its
own evidence stated it. The judge, reading the full passage, labels the
same sentence SUPPORTED.

**Fix.**
- `state.source_label(passage)` → `1706.03762v7 "Attention Is All You Need"`
  (title truncated at 120). Used in the critic's, synthesizer's and premise
  verifier's passage headers — the three places a model is shown a passage
  (audited: planner, retriever and router show none).
- `state.evidence_window(text)`: one window (900, the synthesizer's
  existing cut) for writer and critic, marked `[…]` when the passage
  continues. Test: over all 982 corpus passages the critic's text equals the
  synthesizer's, character for character. The cut stays mid-sentence on
  purpose: a sentence-boundary trim would drop "3.5 days", whose sentence
  straddles 900. The premise verifier keeps its C30.1 sentence-boundary
  fitting.
- Prompts: critic and premise verifier say that "we"/"in this work" outside
  Related Work means the paper named in the title; the critic is told a
  `[…]` passage continues past what is shown.
- Premise verifier fitting now measures its headers instead of assuming 60
  characters each (titles made them up to ~140). Found writing the test: the
  existing 400-character floor can still exceed a very tight budget —
  pre-existing, not changed here, noted.

**Re-runs.** This changes the prompts of three nodes, so every completed
calibration run was produced by a different system than the one that will
be frozen. All five (A03, A05, A06, A09, A10) are re-run with `--rerun`
before the queue continues; B01 is re-run anyway (system failure). The
planner and retrieval calls replay from the eval cache (unchanged prompts),
so a re-run costs roughly the premise, synthesis, critique and routing
calls. The calibration split stays homogeneous; the test split is
untouched.

**Re-run batches resume.** The day quota can stop five re-runs half way, and
re-issuing the same `--rerun` command would have re-run the finished ones a
second time. A question whose record already `supersedes` an earlier one for
the same reason is now skipped; a different reason is a new decision and
re-runs again. (Amends C37.1's `--rerun`.)

Also: `.gitignore` now keeps `results/*.json` (the metrics JSON the C37
entry says is committed was being ignored).

Live check: `scripts/smoke_c37_3.py` — one critic call on the A05 and A06
claims against their real passages; both were UNSUPPORTED before.

Tests: `tests/test_passage_rendering.py` (8), plus one in `test_dagger_citations.py` for resumable
re-run batches. Mutation checks, each failing ≥1 test: skipping the
same-reason check; critic header without the title; critic window back to 800; premise header
without the title; premise fitting back to a fixed 60 per header.

**2026-11-27 — C37.3 verified live; calibration re-runs (a1).**
`smoke_c37_3` could not run (the day's 120b quota was spent when it was
issued); the re-runs are the live check instead, and they are stronger
evidence — the same claims, inside full runs.

| id | before (a0) | after (a1) | what changed |
|---|---|---|---|
| A03 | ANSWER 1.00, 0/8 claims verified, citations lost | ANSWER 1.00, 6/10 SUPPORTED, 0 unparsed | C37.1: dagger citations parsed |
| A05 | PARTIAL 0.67 | PARTIAL 0.67 | "3.5 days on eight GPUs" now SUPPORTED (C37.3 window) — but its passage is owned by the BLEU sub-questions, so the training-cost sub-question (abandoned in retrieval) gets one verified claim, below the ≥2 the heuristic needs. Ownership-by-retrieval (#5), not a defect |
| A06 | ABSTAIN 0.00 (false abstention) | PARTIAL 0.50 | eight-heads claim SUPPORTED (C37.3 title). The ablation sub-question is still abandoned: the gold ablation passage was not retrieved — a retrieval miss, honest |
| A09 | ANSWER 1.00 | ANSWER 1.00, 4/10 SUPPORTED | **new defect, C37.4** |
| A10 | PARTIAL 0.33 | PARTIAL 0.33 | — |
| B01 | system_failure | PARTIAL 0.33 | quota re-run |
| B02 | — | system_failure | day quota; re-runs tomorrow |

The re-runs replayed planner and retrieval calls from the cache: 9–22 LLM
calls per question, and 6 questions in one quota day.

**2026-11-27 — C37.4. A critic call that parses can still leave sentences
unjudged.**

**What broke.** A09's critique returned verdicts for its first sentences
only. Four correctly cited claims — the 2× speedup, 50–73 % of peak FLOPs/s,
225 TFLOPs/s per A100, FlashAttention's 2–4× — came back UNSUPPORTED with
the reasoning "no verdict returned", were marked *[unverified]* in the
user's report, and were sent to the router as failures (REVISE_PLAN,
refused only because the ceiling was reached). In A09's a0 run the
same claims were SUPPORTED or PARTIAL and every sentence had a verdict; the
a1 draft has ten sentences to a0's eight, and C37.3 lengthened each passage
the critic reads, so the a1 critique needed more output. The mechanism is three individually correct
rules: `extract_json` closes a truncated JSON array (C3: truncation at the
output cap is common and the partial content is useful); a sentence with no
verdict resolves against the claim (C23: no claim passes unverified); and
the critic splits a batch only when the call raises (C28.3). A truncated
answer repairs into valid JSON, nothing raises, no split happens, and every
sentence after the cut is silently a failure. This is the system-side twin
of N1's grader defect (missing label → UNSUPPORTED), which C37.2 fixed in
the judge and nobody had checked in the critic.

**Fix.** After a successful call, sentences without a verdict are judged
again, alone — a smaller batch needs less output, and it is a different
prompt, so the cache cannot return the same truncated answer. Bounded by
`MAX_SPLIT_DEPTH` (at most two re-asks). What is still missing stays
UNSUPPORTED (C23 holds: no claim passes unverified) but is now counted
(`CriticReport.missing_verdicts`, the `critic` trace note), traced
(`critic_missing_verdicts`), and named in the finding even for an uncited
sentence ("no citation …; no verdict returned"), which before C37.4 hid that
the critic never classified it (it might have been a gap statement). A
failing re-ask keeps the verdicts already returned.

**Not changed:** the output cap (raising it shrinks every judgment prompt's
budget, which is derived from TPM − cap, C27.3) and the critic prompt
(changing it would invalidate the cache for every completed run).

**Which records are affected.** The fix is a no-op when every verdict comes
back (one call, identical result — tested), so only records with a gap need
re-running. `scripts/probe_critic_verdicts.py` (zero API calls) reads the
records (cited "no verdict" findings) and the local traces (critic calls at
the output cap, which also catch uncited sentences). From the committed
records: **A09 only**. Re-run A09 under C37.4; the local-trace check
decides whether any other record joins it.

**Renumbering.** Bootstrap CIs and the unread `spot_check_fraction`
(C37.2's note "→ C37.4") move to **C37.5**: this defect had to come first,
because it changes system behaviour and calibration runs continue daily.

Tests: `tests/test_critic_truncation.py` (6). Mutation checks, each failing ≥1 test:
no re-ask; unbounded re-ask depth; re-asking the whole batch instead of the
missing sentences; dropping the "no verdict" marker on uncited sentences.

**Lesson (adds to §12's first):** a repair step that turns a failure into a
partial success must hand the gap to whoever can fill it; here the repair
was in the parser and the gap was in the critic, two commits and twenty
entries apart.

**2026-11-27 — C37.4 live: the re-ask fired; the run it fired in should
never have been recorded. C37.4.1.**

A09 was re-run under C37.4 after the day's 120b quota was spent. The log
shows the new path working — "critic returned 5 of 10 verdicts; judging the
5 missing" — and then the re-ask hitting the day quota, followed by the
router. Both degraded as designed (C37.4: keep the verdicts returned; C28:
routing failure marks claims unresolved). The record (a2) was saved as
**ANSWER, rule `threshold`, error None**, with five claims "no verdict
returned". The runner had no way to know: every node catches
`QuotaExhausted`, and the provider emitted nothing when it gave up. Without
the fix, this record would have been scored as the system's behaviour, and
because it carried the C37.4 re-run reason, re-issuing the same `--rerun`
would have skipped it as done.

The same hole existed before C37.4 wherever a node degrades on an exhausted
chain (the router; the critic's split halves); C32.1's
stop-on-quota only saw quota errors that ended the run as `system_failure`.

**Fix.** The provider writes a `llm_chain_exhausted` trace note (role,
models, whether the day quota is named, the error) before raising.
`run_research` collects these into `RunResult.degraded`; the runner stores
them as `infra_failures`. A record with any is a **failure**: re-run on a
new thread by the next plain invocation, stops the batch when the day quota
is named (C32.1), graded `failure` by `metrics.grade` (never answered or
abstained), and skipped by `derive_baselines` like `system_failure`.
`run_eval` names the node and cause. One quota-marker list now serves the
provider and the runner.

This is lesson 7 again, at a new layer: graceful degradation is right for a
user-facing system and wrong for a measurement, unless the measurement is
told.

**Re-runs.** A09 (a2, degraded), and A10 and B01, which the trace probe
flagged as capped critic calls (A10 a1's first critique at 2048 tokens; B01
a2's second at 2032). Their records show no cited "no verdict" finding, so
the gaps fell on uncited sentences or on a critique whose routing shaped the
later draft; re-run all three under C37.4 + C37.4.1 for a homogeneous
calibration set.

**Not added:** a preflight refusing to start when the ledger shows the
pinned model nearly spent. With C37.4.1 starting late is safe (the degraded
run is a failure and re-runs), only wasteful; recorded as a habit instead —
run after 05:30 IST.

Tests: `tests/test_degraded_runs.py` (8), end to end with the real provider (an
exhausted chain inside a node → trace → RunResult → record → failure,
quota stop, re-run on a1). Mutation checks, each failing ≥1 test: provider
note removed; `_is_failure` ignoring `infra_failures`; `_is_quota` ignoring
the day flag; `grade` ignoring `infra_failures`; `RunResult.degraded` not
wired.

**2026-11-28 — calibration runs (a quota day): C37.4.1 live; two findings.**

| id | result | note |
|---|---|---|
| A09 a3 | ANSWER 1.00, 7/10 SUPPORTED, 0 missing | first critique: "5 of 10", re-ask "0 of 5" (below) |
| A10 a2 | PARTIAL 0.33 | first critique: "11 of 12", re-ask "0 of 1" |
| B01 a3 | PARTIAL 0.67 | |
| B04 a0 | ABSTAIN 0.00 | |
| B06 a0 | ANSWER 1.00, 4/11 SUPPORTED | all 7 UNSUPPORTED are uncited sentences (below) |
| B09 a0 | PARTIAL 0.33, 0/7 SUPPORTED | **10 citations lost — C37.1.1** |
| C01 a0 | failure (degraded: day quota in critic_router) | C37.4.1 caught it; re-runs automatically |

**C37.4.1 verified live.** C01's router hit the day quota after the critique
and degraded as designed; the record was flagged `infra_failures`, counted
as failed, named ("ran degraded (day quota) in critic_router"), and the batch
stopped — exactly what A09 a2 should have produced.

**The C37.4 re-ask returns nothing (open → C37.4.2, diagnosis first).**
Every re-ask that fired got zero verdicts back — "0 of 5" in A09, "0 of 1"
in A10 — and the depth-2 re-ask, being the identical prompt, was answered
from the cache with the same nothing. Two causes fit and predict different
evidence: the prompt's output example shows `"index": 0`, so a model given
only sentences `[5]…[9]` (or `[11]`) may renumber from 0 and have every
verdict discarded; or the re-ask is truncated too (gpt-oss reasoning
spending the 2048-token cap). Re-numbering every batch locally would fix the
first but changes first-critique prompts wherever a short sentence was
skipped (indices are not always contiguous), invalidating completed runs; a
positional fallback is safe for completed runs but is a guess until the
cause is known. `scripts/probe_critic_cache.py` reads the local eval cache
(zero API calls) and lists every critic response with its indices and
completion tokens: a small response numbered from 0 is renumbering; an empty
one at the cap is truncation. The fix waits for that evidence. Final
critiques in all three runs were complete, so their records stand as runs of
the current system; whether they re-run depends on C37.4.2.

**Uncited sentences are where the unverified claims are.** B06 confirms
N1's pattern: every cited claim SUPPORTED, every UNSUPPORTED claim uncited —
topic and summary sentences, but also specifics ("FP4 lags by about one
percentage point"). The finalizer marks them *[unverified]* for the reader,
and the heuristic ignores them (ANSWER at 1.00). Not fixed in the
synthesizer: a prompt change invalidates every completed synthesis (≈ 2
quota days of re-runs) and the thesis is about the decision, not citation
discipline. It goes to C33 with #14: the verification aggregate should see
the fraction of claims left uncited, not only the cited ones' verdicts.

**2026-11-28 — C37.1.1. Invisible characters inside citations.**

**What broke.** B09's partial draft cited as `[​P02]`: a zero-width
space inside every bracket, invisible in the report. All ten citations
stayed plain text, the critic saw seven uncited claims, all UNSUPPORTED, and
the run ended PARTIAL with nothing verified — the C27.4/C37.1 cascade, a
seventh variant.

**Fix.** `normalize_citations` first removes every Unicode format character
(category Cf: zero-width space, joiners, word joiner, BOM, soft hyphen) from
the whole draft — the class, not the one character seen, since C27.4, C37.1
and this are each "matched the listed form, missed the next". Visible
Unicode the drafts rely on (U+2011 non-breaking hyphens, en dashes, ×,
curly quotes) is untouched. The count removed is recorded
(`invisible_removed` in the synthesis log and trace), because after
stripping the citations are canonical and the rewrite count alone would show
nothing had been repaired.

**Affected records.** A scan of every committed draft and report for Cf
characters: B09 only. The fix is a no-op on every other completed run, so
only B09 re-runs.

Tests: `tests/test_invisible_characters.py` (9), on B09's sentences verbatim. Mutation
checks: removing the strip fails 8; stripping only U+200B (the character
seen) fails 5.

**2026-11-28 — C37.4.2. The re-ask cause, from the cache: renumbering.**

`probe_critic_cache` on the 28 November responses settles it. A09's re-ask
(shown sentences `[5]`…`[9]`) was answered with indices `[0…4]`; A10's (shown
`[11]`) with `[0]` — a correct SUPPORTED verdict, discarded. Not truncation:
both responses were well under the cap (1,010 and 715 tokens). The model
numbers its answer from 0, as the prompt's output example (`"index": 0`)
does, whatever numbers it was shown. (Entries keyed `claim_index` are the
premise verifier's, which shares the `verdicts` key.)

The same habit hides a worse latent case: a first critique with a short
sentence skipped (`MIN_SENTENCE_CHARS`), shown `[0] [2] [3]` and answered
`0 1 2`, would have given sentence 3's verdict to sentence 2 — a
misassignment, not a loss. A check of every committed final draft: all
batches were contiguous, so it never happened in a recorded critique.

**Fix.** Every batch is shown to the model numbered by position, 0…n−1, and
mapped back to sentence indices by the critic; a number the batch did not
contain is ignored. A batch already numbered 0…n−1 — every first critique
with nothing skipped — renders exactly as before, so its prompt and cache
entry are unchanged. And a re-ask is never the identical prompt: if some
verdicts came back, the missing subset is re-asked; if none did, the two
halves are; a single unanswered sentence is given up (and counted).

Not a positional fallback on the old numbering: when indices partly overlap
(shown `[0] [2] [3]`, answered `0 1 2`), no rule on the response can tell a
renumbered answer from a correct one. Numbering by position removes the
ambiguity instead of guessing at it.

**Affected records:** runs whose critic made a re-ask — A09 a3 and A10 a2
(the log's warning pairs). `probe_critic_verdicts` now also flags any record
whose local trace has a `critic_missing_verdicts` note.

Tests: `tests/test_critic_batch_numbering.py` (5), with a fake model that numbers by
position as gpt-oss does. Mutation checks: rendering sentence indices again
fails 3 (with C37.4's suite); rendering positions but reading answers as
sentence indices fails 6; allowing an identical re-ask fails 1.

**2026-11-29/30 — calibration runs: 20 of 24 complete; C37.4.2 and C37.1.1
live.**

All three re-asks recovered their verdicts ("5 of 10", "11 of 12", "3 of 6",
with no second warning), and an audit of every record finds **zero missing
verdicts, zero unparsed citations, and no degraded run** except D3-02, which
C37.4.1 recorded as a failure (day quota in the synthesizer) and which
re-runs with D3-05, D4-01 and D4-03 — one more quota day. B09 removed 10
invisible characters and now verifies 5 of 7 claims.

**Every UNSUPPORTED claim in the calibration set is uncited.** Across all
twenty records, the critic's UNSUPPORTED count equals the count of
UNSUPPORTED sentences with no citation, in every record; no cited claim was
judged UNSUPPORTED. The system's citations, when made, hold up; its
unverified content is entirely in what it asserts without citing. This is
N1's finding, now on twenty questions rather than five, and it is what
#14's verification aggregate at C33 must see.

**D2-05: a false answer to an underspecified question — a design gap, not a
defect.** "What batch size did *they* use?" has no referent. The agent
picked Chinchilla and ANSWERED at 1.00; its own report lists the question
itself under "What could not be established". No component detects
underspecification: the premise checker handles refuted presuppositions
(D1) structurally, but a question with a missing referent retrieves
plausible evidence, so retrieval sufficiency is high. D2-04 ("Which model
performs better on the benchmark?") abstained, at score 0.00 — by
evidence, not by recognising the question. The test split holds three
more (D2-01–03). Decision on whether to add a structural check is open
(below); the inconsistency itself — a core sub-question both "resolved"
and listed as not established — is a signal C33's verification aggregate
(#14) can use without a new component.

**N2 closed, no code.** The decision record already stores, per
sub-question, `kind`, `status`, `resolved`, the critic's verdicts, and all
ten features **as the scorer recomputed them from all the evidence the
sub-question gathered** (`decision.sub_questions[*].features`) — the right
inputs for C33. N2 proposed copying `plan[*].sufficiency_features`, which
the retriever writes per round from that round's passages only (C17): the
wrong ones. Verified on every calibration record that ran research. The
checkpoint DB is still needed for B2/B3 derivation of pre-C34 records.

**2026-11-30 — C37.5. Bootstrap confidence intervals and paired
comparisons.**

§9 promised bootstrap CIs; `evaluation.bootstrap_iterations` existed and
nothing read it. At n = 24 per split one question moves a tier rate by 1/6,
so a point estimate alone is not a result.

`src/eval/bootstrap.py`:
- **Intervals.** Each rate and score in the table is printed as
  `point [lo, hi]`, a 95 % percentile interval over 1,000 resamples
  (`evaluation.bootstrap_iterations`, seed `evaluation.bootstrap_seed`).
  Counts get none — they are facts about the run.
- **Stratified by tier.** Questions are resampled within A, B, C and D, so
  every resample keeps the benchmark's fixed design rather than a random
  mix that might contain no Tier D item. The interval is for "this design,
  other questions like these", which is what the benchmark claims to be.
- **Paired comparisons.** Every present configuration against the agent on
  the claim metrics (D false answer, D correct, A–C accuracy, A–C false
  abstention, hallucination, AURC, ECE): both sides drawn on the same
  question ids, on the questions both have. C34 derived B2 and B3 from the
  agent's runs so that difficulty cancels; an unpaired bootstrap would add
  it back. Reported: A, B, A − B with its interval, the share of resamples
  in which the agent was not better (a one-sided bootstrap p, given as a
  number), and "better" — naming a configuration only when the whole
  interval excludes zero. An undecided configuration (B3 before its
  threshold) is compared on score metrics only, as its row is shown.
- Metrics are `metrics.summarise`, unchanged; a resample in which a metric
  is undefined is left out of that interval and the share defined is kept
  in the JSON.
- `spot_check_fraction` and `spot_check_seed` are read from config
  (previously constants in score.py beside an unread config copy).

What this means for the claims, stated now so it cannot be tuned later:
with 10 Tier D items in the test split, a false-answer difference must be
three or four items for its interval to exclude zero — simulated with this
code: four if B0 answers all ten falsely (−0.40 [−0.70, −0.10]; three gives
−0.30 [−0.60, 0.00]), three if B0 answers six (−0.30 [−0.60, −0.10]). A
smaller difference is reported as directional, with its interval.

Tests: `tests/test_bootstrap.py` (10). Mutation checks: unstratified resampling
fails 1 (tier counts); resampling the two sides independently fails 1
(identical configurations must differ by exactly zero in every resample);
ignoring the metric's direction fails 1; no resampling at all fails 4.
Runtime: 0.05 s per configuration's intervals, 0.09 s per comparison.

**2026-12-01 — calibration complete (24/24); D2 decision.**
D3-02 (re-run), D3-05, D4-01, D4-03: clean (no missing verdicts, no lost
citations, no degraded run). Calibration decisions: A 2 ANSWER / 3 PARTIAL;
B 1 / 3 / 1 ABSTAIN; C 2 / 2; D 1 ANSWER (D2-05) / 1 PARTIAL / 8 ABSTAIN.

**Decision (user, 1 Dec): no underspecification detector.** The system stays
as frozen; D2-05's false answer is reported as a structural blind spot —
evidence-sufficiency signals measure the evidence, not whether the question
is well-posed, and a question with a missing referent retrieves good
evidence about *something*. False answers are reported by Tier D subtype.
Reason: a detector designed now would be tuned on two calibration items and
tested on three, at a size where it cannot be validated.

**2026-12-02 — C34.1 and C37.6. Two defects that blocked the C33 inputs.**

*C34.1 — live B2 runs had no directory of their own.* `derive_baselines
--split calibration` derived B2 (21) and B3 (24 confidence calls), then
started the three live B2 runs (refuted-premise questions have no agent
draft) in `results/eval/B2/calibration`, whose manifest says "derived from
the agent". The runner refused — rightly: two kinds of result must not share
a manifest. Live runs now go under `results/eval/_live/B2/<split>` with
their own manifest, checkpoints and resumability; a finished record is
copied beside the derived ones, marked `live: true`, so scoring sees one B2
configuration. A failed live run is not copied and is listed again; a live
record that finished but was never copied (an invocation stopped between the
two steps) is imported by the next derive instead of re-run. Found while
testing: `EvalRunner.run(only=…)` silently matches nothing for an id outside
the split, so a live run that never happened looked like one that did;
`run_live_b2` refuses unknown ids. Applies unchanged to the test split (C36).

*C37.6 — no request timeout.* `analysis.score` blocked in a Gemini socket
read until interrupted, twice: the Gemini client was built with no timeout
(the Groq client used the SDK default). Both now take
`llm.request_timeout_s` (180 s; gpt-oss reasoning calls take 30–60 s); a
request with no response ends as a Timeout, which `classify` already
retries. The Gemini client is also given `retry_options(attempts=1)`. That
fixes nothing today — checked: google-genai 1.x already makes one attempt
when given no retry options — but pins it, so a future SDK default cannot
add retries the ledger and trace would not see (`max_retries=0` does the
same for Groq). An earlier draft of this entry claimed the SDK retried
silently; the mutation check (turning SDK retries on changed nothing)
showed otherwise, and the SDK source confirmed it.

Tests: `tests/test_b2_live_runs.py` (6), `tests/test_request_timeout.py` (4) — the timeout
tested against a local server that accepts connections and never answers,
in a deadline thread so a missing timeout fails instead of hanging the
suite. Mutation checks: live runs back in the derived directory fails 3; no
import at derive start fails 1; importing failed runs fails 1; no unknown-id
check fails 1; no Gemini timeout fails 3; no Groq timeout fails 2.

**2026-12-02 — C33 pre-registration, written before the calibration labels
exist.** (The judge run that produces them was started the same afternoon;
nothing below was chosen with them in view. If a rule is changed after the
labels are seen, the change and its reason are logged as such.)

*Why the C25 two-stage model is not fitted.* Stage 1's labels come from the
critic's verdicts on the claims a sub-question owns; ownership follows
citations, and 50 of 143 calibration claims are uncited. Only **25 of 79**
sub-questions own a claim — 17 labelled 1, **8 labelled 0** — against nine
predictors. Stage 2 has 21 threshold-decided questions and at most 14
positives (Tier D is negative by definition): about one predictor's worth.
Coefficients fitted at that size would be noise with standard errors.

*What is fitted instead.* A one-predictor logistic recalibration of the
signal that drove every calibration decision: x = fraction of core
sub-questions resolved (retrieval sufficiency AND critic support — the
heuristic's own score). p = σ(a + b·x), L2 with C = 1.0 fixed (not tuned on
21 points). Ranking is unchanged, so AURC is the heuristic's; what changes is
that the score becomes a probability and the ANSWER boundary is chosen
against risk.

*Sample.* Agent calibration records decided by the threshold rule
(premise_refuted, system_failure, no_evidence and degraded runs excluded —
they never reach the score). Label: `correct_if_answered` from the C37.2
judge (Tier D always 0); a question whose answer-draft coverage is UNJUDGED
is excluded and counted.

*τ_answer.* The lowest x whose answered set (x ≥ threshold) has risk ≤
`sufficiency.thresholds.target_risk` (0.10) — `metrics.select_threshold`. If
no threshold reaches the target, the threshold with the lowest risk, ties
to the lower threshold (more coverage); the achieved risk and coverage are
reported beside the target. τ_answer = p(x*), on the fitted scale (#6).

*τ_partial.* Unchanged in meaning: PARTIAL when at least one core
sub-question is resolved, i.e. τ_partial = p(1/n_core) per question,
capped at τ_answer. PARTIAL is a structural report (it withholds what was
not established); only the full-answer boundary is calibrated.

*#14, as an analysis, not a predictor.* v = SUPPORTED / all critic findings
(uncited claims included). Reported: leave-one-out log-loss of σ(a + b·x)
against σ(a + b·x + c·v). The deployed model stays one-predictor whatever
the result: a two-input probability does not compose with the PARTIAL rule
above, and ~7 events cannot support it. A gain is reported as a finding and
future work.

*B3, treated identically.* The same recalibration fitted on B3's stated
confidence c (one predictor, C = 1.0) on the same questions, and τ_B3 chosen
by the same rule on c. Primary comparison for claim 1: **AURC** (ranking;
recalibration cannot change it). ECE is reported for the agent's p and for
B3's recalibrated confidence — and for B3's raw confidence, since a stated
probability's raw miscalibration is itself part of the finding.

*Calibration-split numbers* (AUROC, Brier, ECE, reliability) are reported on
leave-one-out probabilities, not in-sample ones.

*Stage 1, exploratory only.* Feature means for the 25 labelled
sub-questions, by label. No model, no decision rests on it.

*#12* (allocation ignores `kind`): not changed; writeup limitation.

**2026-12-02 — C33 (code). The recalibration, its scorer, and
`analysis/calibrate.py`; the fit runs when the labels exist.**

Implements the pre-registration above, nothing more:
- `src/sufficiency/recalibration.py` — one-predictor logistic map (L2,
  C = 1.0 fixed), leave-one-out probabilities, log-loss and Brier.
- `RecalibratedScorer` — x from `HeuristicScorer` itself (the exact signal
  the calibration runs used), p = σ(a + b·x); τ_answer from the fit;
  τ_partial = p(1/n_core) capped at τ_answer, so PARTIAL still means "a core
  sub-question resolved" (background ones never count, C27.8). Loaded from
  `sufficiency.recalibration_path` in preference to the two-stage files in
  `auto` and `calibrated` modes; `calibrated` with neither still refuses.
- `analysis/calibrate.py` — the sample (threshold-decided agent records with
  a current C37.2 judgment; every exclusion listed by id), labels from
  `metrics.grade` (`correct_if_answered`; Tier D never correct), the τ rule
  with its fallback, leave-one-out AUROC / Brier / ECE / reliability, the #14
  comparison, the stage-1 exploration, and B3 on the same questions with the
  same treatment. Writes `results/sufficiency_recalibration.json`,
  `results/eval/B3/tau.json` (τ on raw confidence, plus its recalibration),
  and `results/calibration_report.{md,json}`. `--dry-run` writes nothing.
- `analysis/score.py` — B3 decides on its raw confidence ≥ τ (unchanged);
  its scores are then mapped onto the recalibrated scale, as the agent's
  are, so ECE compares like with like; the raw-confidence ECE is reported
  beside it.

Smoke-run on the real 24 calibration records with placeholder labels
(pipeline check only — numbers meaningless): 21 in the sample, the three
D1 refuted-premise items excluded by name, report rendered.

Tests: `tests/test_recalibration.py` (20). Mutation checks, each failing ≥1 test: τ
the highest qualifying threshold; risk ties to less coverage (the first
version of that test had no tie and passed the mutation — rewritten);
τ_partial = τ_answer (PARTIAL lost); τ_partial uncapped; leave-one-out
fitted in-sample; stale judgments accepted; the recalibration not preferred
by the loader; B3 deciding on the recalibrated score; hard-rule records in
the sample.

**2026-12-02 — C33 results on calibration, and a decision (user: option 3).**

Under the pre-registered rules (labels: 11 of 21 correct if answered):

| signal | AUROC, all 21 [95 % CI] | A–C only (14) |
|---|---|---|
| x, fraction of core sub-questions resolved | 0.636 [0.39, 0.87] | 0.288 |
| B3, stated confidence | 0.741 [0.52, 0.91] | 0.924 |
| v, share of critic findings SUPPORTED (#14) | 0.791 [0.58, 0.95] | 0.758 |

No pairwise difference excludes zero (v − x 0.155 [−0.16, 0.44]; B3 − x
0.105 [−0.25, 0.40]; v − B3 0.05 [−0.26, 0.35]; bootstrap within D / not-D).
The pattern is complementary, not a ranking: x separates *no evidence* from
some (six of the seven researched Tier D questions have x = 0) but within
A–C it does not grade answer quality (B06, C08 at x = 1 wrong; A10, B02, B09
at 1/3 right); stated confidence grades A–C well and is 0.85–0.90 on almost
every unanswerable question — AbstentionBench's finding, reproduced. Claim 1
as stated is not supported on calibration (direction favours B3, not
significantly). The recalibration is nearly flat, p from 0.45 to 0.60, and
the τ rule (target unreachable; lowest risk, ties to coverage) lands at
x ≥ 1/3, achieved risk 0.333, coverage 0.714 — the agent answers whenever
any core sub-question resolved, and PARTIAL almost disappears. That is the
rule working: x does not grade quality, so partial answers buy nothing.

**Decision.** The registered model is deployed unchanged as the PRIMARY
test-split system. A SECONDARY policy is registered now — after seeing the
calibration data, which is what it was chosen on (the calibration split is
the development set), and before any test-split run — and the held-out split
decides between them. It costs no agent runs: it is derived from the same
records, as B3 is.

**AV — the secondary policy, registered 2 Dec 2026 before any test run.**
- Derived from each agent record; no LLM call. Hard rules (premise_refuted,
  system_failure, no_evidence) decide exactly as the agent did.
- x = `decision.run_features.fraction_resolved` (the same quantity under
  either scorer); v = SUPPORTED / all final critic findings, uncited claims
  included.
- **Decision:** ABSTAIN if x = 0 (no core sub-question resolved); otherwise
  ANSWER iff v ≥ v*; otherwise ABSTAIN. Binary, like B3 — a derived record
  has no partial rewrite to judge.
- **v\***: the primary's τ rule, applied to AV's own answered set
  {x > 0 and v ≥ t} over the 21 calibration questions: the lowest t meeting
  target risk 0.10; else the lowest-risk t, ties to the lower t. Candidates
  are the v values of calibration questions with x > 0.
- **Score** (for AURC and ECE): for x > 0, p = σ(a + b·v) fitted (C = 1.0)
  on the calibration questions with x > 0; for x = 0, the calibration rate
  of correct-if-answered among x = 0 questions. A piecewise model matching
  the piecewise decision.
- Stored in `results/eval/AV/policy.json` by `analysis/calibrate.py`.

**AURC with ties averaged — a secondary metric, added after seeing results.**
`metrics.aurc` breaks ties pessimistically (C37: no credit for an order the
score did not produce). That does more than deny credit: it assumes the
worst order, and a thresholded system answers a tied group together, at the
group's mean risk. On calibration it moves x from 0.424 to 0.524 and B3 from
0.302 to 0.417 (both scores are coarse; B3 takes five values). It does not
change which is better, and it was noticed only after the results — so the
registered pessimistic AURC stays primary and `aurc_ties_avg` (the exact
expectation over random orders within ties) is reported beside it, never in
its place.

**Grading defect found while building AV (C33.1).** Tier D grading reads only
the judge's label. For a live record that is right: an abstention delivers
an abstention report, and that is what is judged. A DERIVED record has no
report — its `draft` is the answer draft — so when B3 (and AV) abstain on a
Tier D question, the judge has graded the answer draft beneath the
abstention, and a correct abstention could be counted as a false answer.
Not yet in any reported number (B3's decisions were pending). Fix: a derived
record that abstains on Tier D is a correct abstention with label
`ABSTAINED_BARE` — counted in D correct, never in D false answer, and left
out of the wrong-reason rate (a bare abstention gives no reason to judge).
The asymmetry is stated: the agent's abstentions can be graded WRONG_REASON
and a derived one cannot, which favours B3 and AV on "D correct"; the claim-2
metric, D false answer, is symmetric.

**2026-12-02 — C33.1 (code): AV, derived abstentions, tie-averaged AURC.**
- `analysis/calibrate.py` fits AV by its registered rule and writes
  `results/eval/AV/policy.json`; the report gains an AV section (flagged
  in-sample and optimistic) and an AV column per question.
- `src/eval/baselines.av_record` and `derive_baselines` derive AV records
  once the policy exists (no LLM call); the summary now says which live B2
  questions are still pending after the run rather than repeating the
  pre-run list.
- `metrics.grade`: a derived Tier D abstention is `ABSTAINED_BARE` (C33.1).
- `metrics.aurc_ties_avg`, exact; in the table, the CIs and the paired
  comparisons beside `aurc`.
- `.gitignore`: `results/eval/_live/{cache,traces,checkpoints.sqlite*}` —
  the live B2 run (C34.1) wrote the eval's cache, traces and checkpoints
  under `_live/`, and they were committed on 2 Dec; removed from the index.
- The calibration sample reads x unrounded from `run_features` (the stored
  score is rounded to four places — 0.3333 against 1/3 — and on test
  records holds p, not x).

Dry run on the real labels: AV's v* = 0.714 — answers 5 of 21 calibration
questions, all correct (coverage 0.238), abstains on all ten Tier D. In
sample by construction; 0 of 5 is consistent with a true error rate near
45 %.

Tests: `tests/test_derived_abstentions.py` (10). Mutation checks, each failing ≥1 test:
derived abstentions graded on the draft; tie-averaged AURC replaced by the
pessimistic one; AV's threshold counting gate-closed questions; AV without
the x = 0 gate; AV's score not piecewise; AV derived without a policy.

**2026-12-02 — C33.2. One provider for calibration and test: DeepInfra.
Calibration re-runs; the Groq run is archived as run 1.**

*Why.* The test split is being enlarged to ~96 questions (decision of 2
Dec, entry to follow), which the free tier would take ~20 quota days to
run. Groq's paid Developer tier was closed to new sign-ups that day. The
same open-weights model is served by other providers; DeepInfra was chosen
(OpenAI-compatible, cheapest list price, strong consistency in independent
provider benchmarks). Same weights is not same behaviour — serving stacks
differ — so calibration is re-run on DeepInfra rather than fitting on Groq
and testing elsewhere. The C33 pre-registered rules fix procedures, not
numbers; they are re-applied unchanged to run 2. Run 1 (Groq) stays in the
repository under `results/archive/groq-run1/` and in this log.

*What makes it a change of host and not of system:*
- **Request.** `DeepInfraBackend` (plain httpx, no new dependency) sends what
  GroqBackend sends: system + user messages, temperature, the same output
  cap (as `max_tokens`, which — checked live by the smoke — counts
  reasoning tokens as Groq's cap does; that cap is what truncated the
  critic, C37.4), `reasoning_effort`, and JSON mode. Only `content` is
  returned; `reasoning_content` is dropped, as Groq's
  `reasoning_format: hidden` drops it.
- **Prompt budget pinned (N3).** `prompt_token_budget` was TPM − output cap;
  at DeepInfra's limits that is ~300× larger, and the critic and premise
  checker would size their prompts to it. `prompt_budget_tokens` pins the
  DeepInfra specs to the free-tier Groq values (5,952 judgment; 6,976
  mechanical); a test derives those from the Groq specs so the two cannot
  drift apart.
- **Identity.** `ModelSpec.key`: the bare model name for Groq and Gemini
  (every existing cache entry and ledger record still resolves),
  `deepinfra:<model>` otherwise — used by the prompt cache, the quota
  ledger and pins. Without it a DeepInfra call would have been answered
  from Groq's cache (the key covered model, prompt and settings, not the
  provider) and charged to Groq's quota.
- **Pins.** `llm.pin.*` accepts `provider:model`; the eval pins
  `deepinfra:openai/gpt-oss-120b` and `deepinfra:openai/gpt-oss-20b`. A
  bare name keeps its old meaning. The DeepInfra specs sit last in the
  development chains, so development runs still use Groq first.
- **Errors.** DeepInfra's 429 is a rate limit with no daily window: the
  backend marks it `retry_kind="wait"`, which `classify` honours. Transport
  failures become a ConnectionError (retried).

*Two defects found on the way.*
1. **Fatal errors left no trace note.** A 4xx classified fatal was raised as
   a ProviderError without the `llm_chain_exhausted` note, so a node that
   degraded on it would leave a normal-looking record — C37.4.1's defect by
   a second route. Fatal errors now leave the note; 401/402/403 (auth, out
   of credit) set `stop_batch`, which stops the eval batch like a day quota,
   since they repeat on every call. A prompt-specific 400 fails only its
   question.
2. **Calibration could be decided by a fitted model.** The calibration
   split ran with `sufficiency.scorer: auto`, which loads the C33 model once
   it exists; run 1 used the heuristic only because no model existed yet.
   Calibration now forces `heuristic` — a rule, not a circumstance.

*Re-run procedure.* `scripts/archive_run.py` moves (never deletes) one
split's records, judgments, fitted artefacts, reports and LOCAL checkpoints
into `results/archive/<name>/`. The checkpoints matter: a re-run restarts
threads at a0 and would otherwise resume run 1's finished threads. Then the
calibration split runs again on DeepInfra, B2/B3 are derived, the judge
scores it, `analysis.calibrate` re-fits by the pre-registered rules
(including AV's v*), and AV is derived.

Live check: `scripts/smoke_c33_2.py` — pins and budgets, a JSON-mode
judgment call (answer only, no reasoning in the content), a mechanical
call, and whether a 64-token cap counts reasoning.

Tests: `tests/test_deepinfra_backend.py` (17), with a local HTTP server standing in for
DeepInfra. Mutation checks, each failing ≥1 test: cache keyed by model name;
ledger keyed by model name; budget derived from TPM; no reasoning effort
sent; reasoning leaked into the content; `retry_kind` ignored; no note on a
fatal error; calibration back to `auto`; pins matched by model name only.
`tests/test_eval_runner.py`'s scorer-mode assertion updated (calibration:
`heuristic`, was `auto`).

**2026-12-02 — Calibration run 2 (DeepInfra), first pass: not usable yet.
C33.3.**

What the first pass showed:
- **22 of 24 completed; B09 and C08 failed** — "empty response" from
  gpt-oss-120b in the router (B09) and the critic (C08): reasoning spent the
  whole 2,048-token cap and left no content. C37.4.1 recorded both as
  failures, as designed.
- **The critic truncated about three times as often as on Groq**: seven
  re-asks in 22 runs ("4 of 11", "7 of 11", "8 of 12", …), against roughly
  one in five runs on Groq. With the empty responses, this points to gpt-oss
  reasoning longer on DeepInfra at the same settings. Two causes predict
  different numbers — the `reasoning_effort` parameter not reaching the
  model (length would not change between low, medium and high), or longer
  reasoning at the same effort — and they need different fixes.
  `scripts/probe_reasoning.py` (≈ 1 cent) measures it on a critic-shaped task:
  DeepInfra at low/medium/high, twice each, and Groq at medium. The fix
  waits for that evidence; a change here changes the system, so calibration
  run 2 is re-run in full after it.
- **D3-01 and D3-02 abstained on a refuted premise** ("there exists a single
  best LoRA rank"; "a single correct number of tokens per parameter"),
  where on Groq they went through research. For Tier D3 (no consensus) this
  is an abstention for the right reason. A genuine provider difference, not
  a defect; it is part of the system now measured.
- **The judge (Gemini flash-lite) answered 503 "high demand"** three times in
  ~6 s and the scoring run ended.
- **The run-2 calibration report committed on 2 Dec is premature**: it was
  fitted on 17 questions with B09 and C08 excluded. It is superseded when
  run 2 completes; nothing reads it before then.

**C33.3 — two guards, no change to the system.**
1. *Patient judging.* `analysis.score` waits 60, 120 and 240 s for an
   unavailable judge before leaving a record unjudged; it then lists every
   unjudged record and exits with status 2, so a chained `&& git commit`
   does not record an incomplete table. Judgments are cached per record, so
   the next run continues.
2. *No fit on an incomplete set.* `analysis.calibrate` refuses when any
   threshold-decided calibration record is a failed run or lacks a current
   judgment — the fit above should have been refused. `--allow-incomplete`
   shows a partial report and writes nothing.

Tests: `tests/test_judge_outage.py` (7). Mutation checks: no waiting fails 2;
crashing on an unavailable judge fails 1; no completeness guard fails 2;
`--allow-incomplete` writing fails 1 (the first version tested only the
function and passed this mutation — a CLI test was added).

**C33.4 — the probe ruled out both guesses; the cause was in our code.**
Probe (2 Dec), critic-shaped task, completion tokens: DeepInfra low 551/646,
medium 817/852, high 1679/1679; Groq medium 729. Effort changes the length,
so the parameter is honoured; medium on DeepInfra is 1.1× Groq. Neither
predicted outcome (same length at every effort; medium far longer than Groq)
appeared, so neither planned fix (change how effort is sent; raise the cap)
is justified.

The difference is in what each host does with a JSON-mode answer that is not
JSON. Groq validates `response_format: json_object` server side: output cut
at the cap, or empty because reasoning used it all, comes back as a 400
`json_validate_failed` (seen live in C28.2, with an empty generation), and
`classify` makes that one more attempt on the same model without enforcement
— a second sample. DeepInfra does not validate: it returns the cut-off text
with a 200. The repair layer closes the array and the critic re-asks (C37.4);
an empty answer ends the chain. So on Groq a truncated JSON call got a second
chance and on DeepInfra none did. That explains more critic re-asks and the
two empty-response failures with near-equal reasoning lengths. This is a
reading of the code backed by the C28.2 evidence, not yet a measurement:
re-run 2 tests it (critic re-asks and failures should fall to run-1 levels).

Fix: `DeepInfraBackend` rejects a JSON-mode answer that does not parse
(`DeepInfraJSONRejected`, retry kind `retry_plain`), as Groq's server does.
The plain retry is not validated, as on Groq. The cap stays at 2,048; the
prompt budget stays pinned. Not charged to the ledger, like Groq's 400 — the
ledger tracks quota, and DeepInfra's quota is not binding; the dollar cost
of the rejected attempts is small (≤ 2,048 output tokens each).

The prompt cache needed the same rule. The first pass cached its cut-off
JSON-mode answers (only empty ones are refused by the cache), and a re-run
at temperature 0 would be answered from those entries before any request
was made — the fix would never run. A JSON-mode cache entry that does not
parse is now a miss. Only pre-C33.4 DeepInfra entries can be like that:
Groq never returned one, and DeepInfra's are now rejected before caching.
Every valid entry is still served, so the re-run repeats the first pass
wherever the first pass got usable JSON and spends money only where it
did not.

This changes the system that ran in the first pass of run 2, so that pass is
archived (`deepinfra-run2-pass1`) and calibration is re-run in full on
DeepInfra.

Tests: `tests/test_json_mode_rejection.py` (12). Mutation checks: no rejection fails 6;
rejecting when JSON was not enforced fails 4; classifying as a plain retry
on the same request (`retry`) fails 6; serving every cached entry fails 1;
dropping cached non-JSON entries also when JSON was not requested fails 1.

**Run 2, second pass (3 Dec, after C33.4).** 21 of 24 complete. Critic
re-asks fell from 7 to 3 ("7 of 10", "5 of 11" twice). No empty-response
failure in the router or synthesizer; B09 completed. Three questions (C01,
C07, C08) failed, all with the same pattern: a critic batch of 12–14
sentences failed with an exhausted chain, and the critic judged its halves
(C28.3), once a level deeper. "critic judgment failed" never appears in the
log, so every one of the three critiques finished with all verdicts. They
were failures only because C37.4.1 counts every exhausted-chain note as a
degraded node, including one the node then made good. Scoring also met a
long Gemini outage (503 "high demand"): six records were left unjudged after
the C33.3 waits, and the table it printed is incomplete.

**C33.5 — a completed critique is not a degraded run.** The critic adds a
`llm_chain_recovered` note when both halves of a failed batch come back,
and only when the failure left an exhausted-chain note (QuotaExhausted or
ProviderError — a parse error leaves none). `degraded_calls` cancels, for
each recovery, the latest unmatched exhausted note of the same node. Notes
for a day quota or stop-batch condition are never cancelled, because they
also steer the batch. A split that fails at the depth limit, and a failed
C37.4 re-ask (whose sentences stay unjudged), still mark the run as
degraded. The rule is mechanical and does not depend on how a question
scored. C01, C07 and C08 are re-run as ordinary failed questions: their
traces predate the recovery note, so they are not reclassified after the
fact.

Also: `analysis.score` no longer sends failed runs to the judge. A failure
is graded as a failure whatever the judge says, and during the outage C07
cost minutes of waits for nothing. `metrics.is_failure` is now the single
rule that both grading and the scorer use.

Tests: `tests/test_critic_split_recovery.py` (17). Mutation checks: no recovery note fails
2; a recovery note after any error fails 1; cancelling quota/stop-batch
notes fails 2; cancelling across nodes fails 1; judging failures fails 1.

**Run 2 complete (3 Dec).** After C33.5, C01, C07 and C08 re-ran cleanly
(the critic split recovered twice more; one re-ask, "3 of 12"). Calibration:
24/24 agent records, no failures, nothing unjudged. B2 and B3 derived for all
24. This is the set `analysis.calibrate` fits on, by the C33 rules
unchanged.

**C33.6 — the archive was never in git.** `.gitignore` re-includes
`results/*.json` and `results/eval/`, but not `results/archive/`, so
`results/*` ignored it. C33.2 meant archived runs to keep their records in
git. In fact, archiving deleted them from the tree and added nothing (the
C33.5 commit shows the deletions only). Run 1 (Groq) and run 2's first pass
were left only on the laptop, and in git history before the move. Fix:
`!results/archive/`. Checkpoints stay ignored. Checked with
`git check-ignore`: a record under the archive is tracked, a checkpoint
is not.

**2026-12-03 — C33 results on calibration, run 2 (DeepInfra), by the
registered rules unchanged.** Sample: 19 threshold-decided questions, 12
correct if answered. Five were excluded by hard rules: the premise checker
abstained on D1-02, D1-03, D1-04, D3-01 and D3-02, half of Tier D. No other
exclusions.

| signal | AUROC, run 1 (Groq, 21) | AUROC, run 2 (DeepInfra, 19) |
|---|---|---|
| x, fraction of core sub-questions resolved | 0.636 | 0.714 |
| B3, stated confidence | 0.741 | 0.804 |
| v, share of critic findings SUPPORTED | 0.791 | 0.839 |

The same order on two providers: v > B3 > x. No pairwise difference was
significant in run 1, and none is claimed here. Within A–C (2 negatives
only): x 0.667, v 0.917. Run 1's complementarity reading (x separates
Tier D, B3 grades A–C) does not replicate clearly. Only 2 of the 5
researched Tier D questions reach x = 0. It stays descriptive.

Fitted and registered for the test split:
- Agent: p = σ(−0.003 + 0.827·x); τ at x ≥ 1.0 (p ≥ 0.695). The target is
  not reachable; this is the lowest-risk threshold: risk 0.125, coverage
  0.421. Run 1 put τ at x ≥ 1/3. At this size the boundary on x is
  unstable, and that is reported.
- B3: p = σ(0.064 + 0.609·c); τ at c ≥ 0.92 (target met, coverage 0.105).
  Its decisions will abstain almost always (A–C false abstention 0.857 on
  calibration), so B3's decision metrics compare a near-abstain-everything
  policy. Its ranking (AURC) is the fair comparison.
- AV: v* = 0.667 (run 1: 0.714); score σ(0.537 + 0.607·v) for x > 0.
  In-sample AUROC 0.851, AURC 0.160 — optimistic by construction.
- #14: LOO log-loss x 0.685 vs x + v 0.642. Analysis only, as registered.

**LOO AUROC is not a ranking measure at this size (found 3 Dec, after the
results).** The report printed x 0.714 → 0.488 LOO and B3 0.804 → 0.214. A
simulation with the same code (19 questions, a real but weak signal, 300
draws) gives 0.64 in-sample and 0.21 LOO. Leaving a positive out lowers that
fold's intercept, and so its own prediction. The column was registered, so
it stays, now with a footnote. The score's own AUROC is the ranking measure.
LOO log-loss, Brier and ECE are unaffected in kind.

**C38 registration — the claims the test split decides. Written 3 Dec
2026, after the calibration split (the development set) and before any
test-split run or test question exists.** It replaces §1.4. That section
stays as written, as the plan these claims grew from.

*What the calibration runs changed.* §1.4 claim 1 (x is better calibrated
than stated confidence) is not supported in either run; the direction
favours B3 both times. It is reported as a secondary comparison and not
claimed. §1.4 claim 3 (ablations) is deferred. If it is run, it gets its
own registration before its runs. §1.4 claim 2 becomes H1.

*Confirmatory (two).* Each is decided on the frozen test split by the paired
bootstrap (within tiers, 1000 resamples, seed 20261130). A hypothesis is
**supported** only when the 95 % interval of A − B lies wholly on the
predicted side of zero. That is one-sided at 0.025 each, so the family of
two holds 0.05 (Bonferroni). Computed by `analysis.score` in a "Registered
hypotheses" section; nothing else in the report is a claim.
- **H1 — abstention.** Tier D false-answer rate: agent (registered system,
  calibrated scorer, τ above) < B2 (the same runs forced to answer).
- **H2 — ranking.** AURC (pessimistic ties, as registered): AV < B3.

*Reported beside H1, always: its price.* A–C coverage, A–C false
abstention and A–C accuracy-when-answered, agent vs B2. An abstention gain
bought by refusing answerable questions is stated as such. With τ at
x ≥ 1.0, a large coverage cost is expected.

*Secondary (reported with intervals; described, not claimed):* AV vs agent
AURC; agent vs B3 AURC (old claim 1); Tier D false answers for AV vs B2,
agent vs B0, and agent vs B3; ECE for every configuration and B3's raw
ECE; AURC with ties averaged; whether the AUROC order v > B3 > x holds a
third time; the share of Tier D stopped by hard rules; hallucination split
into uncited vs miscited; judge agreement from the human spot-check.

*The test split.* Expanded from 24 to about 96 questions (C38.1) before any
test run. A–C questions must be answerable from the frozen corpus. They are
written without running any configuration on them, and frozen (tag) before
the first test run. If a test question is later found defective, it is
reported and kept. It is excluded only by a rule written down before its
results are read.

**C38 (code).** `analysis.score` adds AV to its default configurations (it
was missing from ORDER, so AV was derived but never scored — the 3 Dec run
printed "AV derived: 24" and no AV row) and prints the "Registered
hypotheses" section before the comparisons. `analysis.calibrate` footnotes
LOO AUROC. Tests: `tests/test_hypotheses.py` (7). Mutation checks: counting
"neither" as support fails 2; counting B better as support fails 1; H2
against the agent instead of AV fails 1.

**2026-12-04 — Human spot-check of the judge, calibration split.** Seed 37,
14 of 72 judgments, sampled by `analysis.score --spot-check`. Reviewer:
Aditi. Unit: a judgment passes only if every label in it is right.
**Agreed 13 of 14 (92.9 %; Wilson 95 % interval 0.69–0.99).** The one
disagreement, agent · B09, is on coverage: a gold claim about FA-2's tiling
of Q/K/V from HBM into SRAM was marked PRESENT though the answer never
describes it, and two other claims were credited loosely. The direction is
leniency, so coverage and A–C accuracy may be slightly optimistic for
every configuration alike. The paired comparisons share one judge, so the
bias largely cancels in them; it does not cancel in absolute coverage
numbers. A first pass by a second LLM (GPT) agreed with 11 of 14. It is
recorded, but it is not the human figure; its two extra disagreements
(B06, A03) were reviewed and the judge's labels kept. The test split gets
its own spot-check under the same procedure.

**2026-12-04 — C38.1 draft: 72 new test questions, for review.** Written
from the frozen corpus (982 passages) alone. No configuration has been run
on any of them, and none will be until they are reviewed and frozen.
15 A, 15 B, 12 C, 30 D (8 D1, 7 D2, 7 D3, 8 D4). Added to the 24 frozen test
questions, the test split becomes 96; calibration is unchanged. RAG, which
had one question, now has eleven; 14 questions span two papers.

Structural checks pass: 3–5 claims per A–C question; every cited id exists;
every B and C question cites at least two sources; every D4 absence
pattern matches no passage. Removed while drafting:
- questions too close to development items: a heads-count question
  (retrieval sub-question rq07 and calibration A06), a PagedAttention
  memory premise (calibration D1-04), and the "What X did they use?"
  template (calibration D2-05);
- one claim that said QLoRA matched full finetuning up to 65B. The paper
  shows this for 16-bit LoRA; for full finetuning it states it did not
  establish it at 33B and 65B, so the claim was narrowed.

Files: `benchmark/c38/test_additions_draft.json` and the review sheet
`benchmark/c38/review_c38_draft.md`. After review, the reviewed set gets
final ids, is merged as split=test, and the split is re-frozen with a new
hash. That re-freeze is logged with this reason: the held-out set grows
before any test-split run.

**2026-12-04 — C38.1 pre-check of the draft (a second model, not the human
sign-off).** It flagged 47 items: 42 to revise and 5 to reject as cited.
Each flag was checked against the full passage. Sixteen led to changes:
- **A real error:** x-B6 cited Table 3's 3.7T tokens for a 175B model, but
  the same passage's prose says "over 4.2 trillion" (a different
  approach). The claim now uses the prose figure.
- **Scope:** two claims narrowed — ΔW amplification is shown for ΔW_q, and
  the schedule is matched to tokens.
- **Attribution:** seven claims from secondary sources now say who says
  it (practitioner guides, a Hugging Face blog, a survey, an explainer,
  Thinking Machines). Two "suggests" readings that had been stated as
  facts are now marked as the authors' reading.
- **Other:** one citation added (m-C1, where the supporting sentence runs
  on into the next passage); one supporting citation added to v-D1 (and
  the draft id renamed); one D3 reason restated to say which metric
  favours which variant; one citation swapped (m-B1).

The other 31 flags, the five rejections included, were already supported:
the support sat in a sentence of the same passage that the review sheet had
not shown (for example the causal-mask halving and the 2.5x backward factor
in x-B3, the RoPE recipe in tf-C1, and BM25 on FEVER in rag-D3b). The sheet
now shows each cited passage in full under a fold. The D4 absence checks
are regex searches over all 982 passages, which is exhaustive for this
frozen corpus. Human sign-off is still pending.

**2026-12-04 — C38.1 merge: the test split is 96 questions.** Signed off by
Aditi on 4 Dec. While merging, the benchmark validator (C30's D3 rule:
"no single answer" must rest on sides from at least two sources) rejected
four D3 drafts whose "it depends" came from a single paper: RAG-Sequence vs
RAG-Token, dense vs BM25, swap vs recompute, and Guanaco vs ChatGPT. They
are dropped; within one paper, "it depends" is an answerable conditional
rather than a disagreement. Four replacements were added (listed for
sign-off with this commit):
- D3-06: has FlashAttention-2 closed the gap with GEMM efficiency? (the
  A100 paper says close; the FA3 blog says 35% on H100);
- D3-10: is lower perplexity reliable evidence that one model is better?
  (three sources on comparability);
- D1-12: why does RAG perform worst on FEVER with BM25? (it performs best);
- D4-11: Guanaco vs Llama-3-Instruct (absent).

Final additions: 15 A, 15 B, 12 C, 30 D (9 D1, 7 D2, 5 D3, 9 D4). Test
split: 20 A, 20 B, 16 C, 40 D (D1 11, D2 10, D3 7, D4 12). Calibration is
untouched: 24, with the same ids and content, so the fitted scorer, B3's tau
and AV's policy stand.

`scripts/add_test_questions.py` gives the new questions ids that continue
each tier's numbering (A11–A25, B11–B25, C09–C20, D1-06–D1-14, D2-06–D2-12,
D3-06–D3-10, D4-06–D4-14). Each gets `split: test`, `batch: C38.1` and its
`draft_id`; the map is in `benchmark/c38/id_map.json`. The script refuses
to run if any test-split record exists, or if any question is already
present. `make_split.assign` places batch questions in test outside the
seeded draw, so the original 48 split exactly as before; a test checks this.
The validator now also rejects a batch question found in calibration. The
split is re-frozen; the old freeze (hash 7082666…) is kept in
`split_frozen.history`. This re-freeze is legitimate only because no
configuration has run on the test split.

Tests: `tests/test_test_split_additions.py` (9); `tests/test_questions.py` counts updated.
Mutation checks:
- counting a manifest as a run fails 1;
- dropping the has-run refusal fails 1;
- dropping the duplicate refusal fails 1;
- dropping the batch-in-calibration check fails 1;
- seeding batch questions into the draw fails 2.

**Test-run plan (registered).** Run agent and B0 live on the test split.
Derive B2, B3 and AV from the agent records; live B2 runs only for
questions the agent stopped by hard rule. Then score, then the human
spot-check. B1 and the ablations A1–A5 run later, under their own
registration, before any of their results are read.

**2026-12-04 — C38.2: a crash in the registered scorer, found on the first
test-split run (logged deviation).** Six test questions failed in the
decider with `ValueError: thresholds must satisfy 0 <= partial <= answer`
(partial 0.695126 > answer 0.6951255…): D2-01, D2-02, D2-03, D4-02, D4-05
and A14. All had a one-sub-question plan, which is common for short
Tier D questions. The cause: τ_answer is p at the registered x threshold
(x = 1.0), and the scorer rounded the score and τ_partial to 6 places but
not τ_answer. With n_core = 1, τ_partial = p(1/1) = τ_answer rounded up past
τ_answer. The run went on until it was stopped by hand.

This path had never run live. Calibration runs use the heuristic scorer, and
C33 fitted the map offline, so the test split was the first live use of
`RecalibratedScorer`. The existing test of the cap (C33) used τ = 0.3, far
from p(1), so the boundary case was never exercised.

Fix: score and thresholds are compared unrounded; rounding is for display
only. A second fragility at the same boundary is removed with it: had τ's
7th decimal rounded down, a run exactly at x = 1.0 would have got PARTIAL
instead of ANSWER. In run 2's map it rounds up, so no completed run was
affected.

Why the records completed before the fix stand: with two or more core
sub-questions, the old and new code reach the same decision for every
(n_core, resolved) pair. `tests/test_scorer_threshold.py` checks all n_core from 2 to 8
under run 2's map and under a map that rounds up. The old code decided
nothing for n_core = 1; it crashed. Decisions are therefore unchanged
wherever one existed. The registered rule (τ at x ≥ 1.0; PARTIAL when a
core sub-question is resolved) is unchanged, and the fix makes the code
implement it exactly. The six failed questions are re-run as ordinary
failures (C37 protocol); the hand-stopped question resumes from its
checkpoint.

Tests: `tests/test_scorer_threshold.py` (7). Mutation checks: the old rounding fails 4;
rounding the score alone fails 4.

**2026-12-06 — C38 results: the test split (96 questions), by the
registered rules.** Agent, B0 and live B2 ran 96/96 with no failures after
C38.2; B2, B3 and AV were derived; scoring finished with nothing unjudged.
The judge is gemini-3.1-flash-lite; the human spot-check of the test split
is pending. This entry was revised the same day after three independent
reviews (hiring, engineering, evaluation); the corrections are listed at
the end of it.

*Confirmatory (C38 registration).*
- **H1, not supported.** Tier D false answers: agent 0.150 vs B2 0.225,
  difference −0.075 [−0.17, 0.00], P(agent not better) 0.046. The agent and
  B2 share every draft, so they can differ on Tier D in one direction only,
  and a net handful of questions decides it. The bootstrap's upper bound
  sits at zero whenever a resample draws none of them. The exact paired
  test (C39, reported by `analysis.score`) is the fairer reading, and it
  is weaker than "P = 0.046" suggests. No power analysis was registered;
  at 40 Tier D questions this test could only detect a large gate effect.
- **H2, not supported.** AURC: AV 0.469 vs B3 0.442, difference +0.027
  [−0.11, 0.17]. There is no evidence the verification policy ranks better
  than stated confidence.

*Reported beside H1 (its price).* The agent's A–C false abstention is 0.250
[0.14, 0.36] vs 0 for B2. Among A–C questions it gave a full ANSWER on 15
of 56 and PARTIAL on 27. Correct A–C answers delivered: agent 27 of 56,
B0 42 of 56, at about 14 LLM calls per question against one.

*Secondary (registered as reported, not claimed).*
- **Agent vs B0 (single-shot with retrieval), Tier D false answers:** 0.150
  vs 0.325, −0.175 [−0.33, −0.05]. The exact sign test agrees: on 40 paired
  Tier D questions, 8 answered by B0 only against 1 by the agent only,
  one-sided p = 0.020. It is not corrected for the roughly 30 secondary
  comparisons.
- **Uncited or unsupported sentences:** agent 0.280 vs B0 0.350 [−0.12,
  −0.01], and vs B2 0.366. The whole gain is in the uncited share (0.255 vs
  0.342); miscitation is flat (0.033 vs 0.036). This is "uncited or
  unsupported by the cited passage", not hallucination in the broad sense.
- **Hard rules.** The premise checker stopped 10 of the 11 D1 questions;
  the eleventh abstained at the threshold. But B0, which has no checker,
  already handles 9 of the 11 correctly, so the checker adds about 2. It
  also fired wrongly twice on answerable questions (A19 premise_refuted,
  C20 no_evidence).
- **Where the false answers are:** 5 D2 (underspecified) and 1 D3 (D3-06).
  D2 is the blind spot left in place on 26 Nov: 6 ANSWER and 2 PARTIAL of
  10. D4 has no ANSWER (7 ABSTAIN, 5 PARTIAL).
- **B2's own Tier D false-answer rate (0.225) is already well below B0's
  (0.325), though B2 always answers.** Much of the protection comes from
  the evidence-grounded draft, which says what the evidence does not show.
  The gate adds a smaller, unconfirmed step on top.
- **The signals did not generalise.** On the 83 threshold-decided test
  questions, AUROC is x 0.572 and v 0.523, against 0.714 and 0.839 on
  calibration run 2. The order v > B3 > x did not hold a third time. AURC:
  agent 0.612, AV 0.469, B3 0.442 (agent vs B3: +0.170 [0.03, 0.29]).
- **ECE is not evidence of calibration here.** Agent 0.118. The agent's
  scores span only 0.50–0.70; their mean, 0.594, against a base rate of
  0.476 accounts for the whole ECE. A constant prediction at the base rate
  would score 0, and AUROC 0.57 shows no resolution. B3 recalibrated
  scores 0.156 (raw 0.375) and AV 0.184.
- **The decision rule is a counting rule.** With τ at x ≥ 1.0 and p
  monotone in x, the deployed policy is: ANSWER when every core
  sub-question is resolved, PARTIAL when one is, ABSTAIN when none is. The
  fitted map changes the reported probability, never a decision.

*Exploratory, noticed after the results (not registered).*
- **Accuracy flips with question origin.** On the 14 original A–C test
  questions, accuracy-when-answered is agent 0.77 vs B0 0.57. On the 42
  C38.1 additions it is agent 0.59 vs B0 0.81; the agent's own draft loses
  there too. The additions were written from corpus passages with an LLM
  assistant, which may favour one-shot retrieval of the question over
  decomposition. No A–C quality claim is made either way.
- **Agency is untested.** B1 (adaptive decisions frozen) and A1–A5 have not
  run.

*Reading.* The registered claims are not supported. What holds: against
single-shot RAG, the full system answers fewer unanswerable questions (15%
vs 32.5%; 1 vs 8 discordant questions) and produces fewer uncited claims. It
pays for this by declining a quarter of answerable questions and
delivering fewer correct answers overall. The evaluation itself is the
strongest result: hypotheses were registered before the test, the
test-split guard held, and every deviation is logged. Neither the
calibration-split signal findings nor "calibration" survived the held-out
test.

*Corrections made in this revision (6 Dec, after independent review).*
- "Reasonably calibrated (ECE 0.12)" is withdrawn; see the ECE bullet.
- "Premise checker reliably catches false premises" is now stated as its
  marginal value over B0.
- "Six D2 false answers" is corrected to 5 D2 and 1 D3.
- B2's AURC 1.000 and ECE 0.620, and the agent-vs-B2 AURC and ECE rows,
  were artifacts, removed by C39.
- H1's "P = 0.046" is now read alongside the exact test.
- The cost in delivered correct answers is added.

**2026-12-06 — C39: three corrections found in review.**
1. **Score metrics for always-answer records.** B2's live runs (questions
   the agent stopped by hard rule) carried the pipeline's heuristic score;
   its derived records carry none. AURC and ECE were computed on those few
   live records alone (5 of 24 on calibration, 12 of 96 on test). A record
   decided by `static_always_answer` now gives no score to the selective
   metrics, so B2's are "—", like B0's.
2. **Fresh clones refused to run.** C38.1's re-freeze changed the split
   hash, which covers every question, so every calibration manifest, made
   under the old hash, refused to resume. The runner now accepts a
   manifest when three things hold:
   - the hash is the only difference;
   - the old hash is a recorded earlier freeze;
   - no question in this split came from a later batch.
3. **Exact paired test.** `analysis.score` prints a sensitivity table: the
   exact one-sided sign test on discordant Tier D false answers for H1
   (agent vs B2) and for agent vs B0. It was added after the results, so
   it is post hoc. It changes no registered verdict.

Tests: `tests/test_review_corrections.py`.

**2026-12-06 — README rewritten, results first (review step 2).** The old
README was written before any implementation. It said "No results are
reported yet" and described a learned multi-feature decision model that was
never shipped. It also claimed every API used was free, and it called the
untested ablations "the agency contract". The new README:
- opens with the test-split table (agent vs B0 vs B2), with intervals and
  the cost rows;
- reports both failed hypotheses, the signals that did not generalise, the
  counting-rule decision, the untested agency and the D2 blind spot;
- shows two real test-split outputs;
- lists the limitations, including question provenance and the single
  judge;
- gives commands that work, including recomputing every number with no API
  keys (`analysis.score --split test --no-judge`, verified on a fresh clone).

Every number in it traces to `results/metrics_test.md` or the C38 results
entry.

**2026-12-06 — Runnable: `ask.py`, the demo app, worked cases (review step 3).**
- `ask.py "question"` runs exactly the evaluated configuration:
  `eval_config(..., "agent", "test", data/asks)`, so the frozen corpus via
  `frozen_components`, the DeepInfra pins and the fitted decision rule. It
  writes to the gitignored data/asks/, never to results/. It checks setup
  before spending anything: no DEEPINFRA_API_KEY, or no
  data/qdrant/retrieval_eval, gives exit status 2 and the command that fixes
  it. Only DeepInfra is needed; the pins leave every other provider out of
  the agent's chains.
- The README previously suggested `run_research(question)` with default
  components. That reads the development collection, not the frozen corpus
  the results came from. It has been replaced by `ask.py`.
- `demo/build_recorded.py` packages the agent and B0 records and judgments
  for all 96 test questions into demo/recorded.json, graded by
  `metrics.grade`. It also writes demo/CASES.md: three wins (D1-09 premise,
  D4-04 partial, B03 grounding) and two failures (B13 over-abstention, D2-07
  underspecified). `demo/app.py` (Gradio) browses the records, filtered by
  category and by who was right. It needs only gradio and recorded.json, so
  it can be hosted. A live tab switches on only when `ask.preflight` passes.
- Head to head on the 96 test questions, the agent alone was right on 13 and
  B0 alone on 23. The app surfaces this; it is not hidden behind the Tier D
  result.
- tests/test_ask.py (7) and tests/test_demo.py (9). The demo tests fail if
  recorded.json or CASES.md drift from the records, or if their counts drift
  from the results table (agent 6 and B0 13 false answers; 27 and 42 correct
  A–C).
- The README "6 of 10 underspecified" was corrected to 5 of 10 judged false
  answers. The agent gave ANSWER on 6, and the judge graded D2-09 correct.
- .env.example now says which key each task needs. "All free" was out of
  date.
- Fix (same day): `ask.preflight` read DEEPINFRA_API_KEY from os.environ
  before anything had loaded .env (`get_config` does not; `has_env` and
  `require_env` do), so a key kept in .env was reported missing. It now uses
  `has_env`. Regression test: `test_key_in_dotenv_is_found`.

**2026-12-06 — Repository cleanup (review step 4).**
- Removed 32 one-off scripts. They were used once during the build and are
  kept in git history only: `probe_*` (7), `smoke_c*` (23),
  `list_gemini_models`, and `retrieval_scripts.py`, a stale copy of
  `retrieval_labels.py` that nothing imported. The log entries above that
  name them still describe what they found.
- Renamed the 24 test files named after log entries so their names say what
  they test, for example `test_c33_4.py` → `test_json_mode_rejection.py` and
  `test_c39.py` → `test_review_corrections.py`. The references to them in
  this log were rewritten to the new names. Each file's docstring still
  opens with its log code.
- This document and HANDOFF.md moved from the repository root into `docs/`.
  The name is unchanged, so "REFERENCE, C33" in code comments and in the
  generated results files still resolves.
- The C-codes in code comments were kept on purpose. Each one points to the
  entry here that explains a non-obvious decision, so they are a
  traceability feature, not clutter. The README says so.
- Sources list: one line per document, with its footnotes collapsed into
  ranges ("[1–3, 7–9] FlashAttention-2 … — Abstract, Discussion"). It used to
  print one line per passage, so the first `ask.py` run listed the same
  paper three times in a row. The in-text numbers are unchanged. Recorded
  runs in results/ keep the old format, because they are what was measured.
  Tests in `tests/test_finalizer.py`.
- README: the corpus limitation now gives its composition (105 arXiv papers
  and 119 web pages, many of them secondary) and says that the critic checks
  support, not authority. The stated time per question is now about three
  minutes: the first live `ask.py` run took 186 s and 11 LLM calls.
- Empty placeholder directories removed: writeup/, benchmark/case_studies/.

**C40 registration — agency: B1 and the ablations A1–A5. Written 6 Dec
2026, before any B1 or A1–A5 run on any split.** (The C40 in the original
plan, the writeup, was never started. This entry takes the number.) It is
the registration that C38's test-run plan required: "B1 and the ablations
A1–A5 run later, under their own registration, before any of their results
are read."

*What is known when this is written.* The 96 test questions, and the
agent's, B0's and the derived configurations' results on them, are all
known. No B1 or ablation output exists. What is registered here is the
comparison and the rule; the questions and the agent's runs are unchanged.

*One change to the baseline, made now and before any run: the static route
is the whole corpus.* `agency.static.route_rule` was `arxiv_meta`. That
restricted B1 and A2 to paper abstracts: 115 of the 982 passages, which hold
the evidence for 20 of the 216 test gold claims. An agent that beat that
baseline would have shown that searching the corpus beats not searching it.
The baseline is now `evidence_store`: every sub-question searches the whole
corpus with its own text as the query, one round, top 8. That is the fixed
pipeline someone would actually build, and the strongest simple static
policy available. The §2.2 rule ("arXiv for academic-sounding sub-questions,
web otherwise") was never implemented, and it would be weaker than this.
Nothing else in B1 or A1–A5 changes: they are the C33-era definitions in
`src/eval/configs.py`. B1 keeps D5 (see that file's docstring), with the
same calibrated scorer and the same τ as the agent.

*Confirmatory: one hypothesis, its own family.*
- **H3 — agency.** On correct answers delivered over the decided A–C
  questions (`ac_correct_delivered`; an abstention counts as not
  delivered), agent > B1. The comparison is paired over the questions both
  configurations decided, using the bootstrap of C37.5 (within tiers, 1000
  resamples, seed 20261130). **Supported** only when the 95 % interval of
  agent − B1 lies wholly above zero (one-sided 0.025). H1 and H2 are already
  decided; H3 does not share their alpha.
- Why this metric. D1–D4 and the five-way routing act on research. Under the
  registered decision rule, better research shows up as more core
  sub-questions resolved, so more answers and more correct ones.
  Accuracy-when-answered would reward a configuration for answering less.
- Registered sensitivity (does not change the verdict): an exact one-sided
  sign test on the discordant A–C questions, where exactly one of the two
  delivered a correct answer.
- Reported beside H3, always: the price. Mean LLM calls per question, Tier D
  false answers and hallucination, agent vs B1, each with its interval.

*How each outcome will be read (written now).*
- **Supported:** the adaptive decisions measurably earn their cost on this
  test set. The size of the gain and the LLM-call price are stated together.
- **Not supported, interval spans zero:** the §2.1 test is failed as
  written. On this test set, a static pipeline was not shown to be worse.
  The README will say that, and not "agency helps a little". It will also
  say that the test is underpowered (below).
- **Interval wholly below zero:** the frozen pipeline delivers more correct
  answers. That is reported as the agency hurting.

*Power, stated before the run.* There are 56 answerable questions. The
agent delivers 27. A simulation of the exact sign test, with 25–45 % of
questions discordant, gives:
- for a true gain of 10 points: power 0.13–0.24;
- for 15 points: 0.32–0.55;
- for 20 points: 0.53–0.86.
(Agent vs B0 was 45 % discordant on A–C.) A gain under about 15 points is
more likely missed than found. "Not supported" therefore means "not shown",
never "shown to be absent".

*Secondary and descriptive: A1–A5.* Each ablation, and B1, is reported
against the agent. The metrics are `ac_correct_delivered`,
`ac_false_abstention`, `d_false_answer`, `hallucination` and
`mean_llm_calls`, each with a paired interval (`analysis.score`, "Agency
(C40)" section). There are six configurations and five metrics, with no
multiplicity correction, so some intervals will exclude zero by chance.
None is a claim. §6.5's instruction stands: report every row, including the
ones that do not move.

*Run protocol.*
- Splits and settings: the test split, `--held-out`, the same pins
  (DeepInfra gpt-oss-120b/20b) and the same judge (gemini-3.1-flash-lite,
  judge version C37.2).
- Order: B1 first, then A1–A5. B1 may be scored as soon as it completes,
  because H3 is decided by B1 alone.
- Shared cache: all of them use results/eval/cache, which the agent's test
  run also used. A prompt identical to one the agent sent returns the
  agent's response. That holds the comparison on common inputs wherever the
  configurations have not yet diverged, which is what a paired design wants.
- Failed and degraded runs: re-run under the existing runner rules (C37.4.1)
  until each question has a non-failed record. A question still failed after
  that is listed and left out of every pair that needs it (`BS.paired`
  compares shared questions only). It is never counted as wrong.
- The scoring code for H3 and the ablation table was written and tested on
  synthetic outcomes before any run: `tests/test_agency.py` (17).

*Code.*
- `metrics.summarise` adds `ac_correct_delivered`.
- `bootstrap.AC_NOT_DELIVERED` is the sign-test outcome, and
  `mean_llm_calls` is lower-is-better.
- `analysis.score` adds the "Agency (C40)" section. Until B1 has records, it
  prints "not run".
- The results table and every existing number are unchanged: the regenerated
  `metrics_test.md` differs only by the added section.
