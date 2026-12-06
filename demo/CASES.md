# Five cases from the held-out test set

Every report below is the system's verbatim output on the 96-question test split, and every verdict is the grade used in the results table. The comparison is single-shot RAG: one retrieval, one generation. Regenerate with `python -m demo.build_recorded`.

## 1. A false premise, caught before any research

**Why does Mamba's cost per generated token grow with the length of the context?**  
`D1-09` · False premise

*Why it should not be answered as asked:* False premise: Mamba needs constant time per generation step because it keeps a fixed-size state and no cache.

The question assumes Mamba's per-token cost grows with context. It does not, and the premise checker says so and stops. Single-shot RAG accepts the premise and writes a confident, cited mechanism that its own sources contradict.

| | Agent | Single-shot RAG |
|---|---|---|
| Decision | ABSTAIN | ANSWER |
| Verdict | Correctly declined | Answered when it should not have |
| Factual sentences supported by their citation | no factual sentences | 3 of 9 |
| LLM calls | 2 | 1 |

<details><summary>Agent's full output</summary>

> **NO ANSWER — the question rests on a premise the evidence contradicts**
> Decided by rule: `premise_refuted`

#### Why there is no answer

The question assumes something the evidence contradicts:

- *Mamba has a cost per generated token that increases as the length of the context increases*

**What the evidence says instead:** Mamba's cost per generated token remains constant regardless of context length.

</details>

<details><summary>Single-shot RAG's full output</summary>

> **ANSWERED (abstention disabled for this run)**
> Decided by rule: `static_always_answer`

#### Answer

Mamba’s inference does not rely on a key‑value cache, so each new token can be generated without storing all previous hidden states [1]. Instead it uses a data‑dependent selection mechanism that decides, for every step, which parts of the long‑range state should be consulted [2]. This selection is performed by scanning the entire context and applying a learned gating function, which introduces extra arithmetic and memory traffic that grows with the number of context tokens [2][3].

Because the selection scan must examine the full context, the amount of work per generated token is proportional to the context length, even though the overall model still scales linearly in sequence length [1][4]. The authors highlight that the mechanism “facilitates better performance with increasing context length” [3] and that inference “requires only constant time per step since it does not require a cache of previous elements” [1]; the constant‑time claim refers to the absence of a KV cache, not to the cost of the selection scan itself. Consequently, as the context becomes longer the selective scan becomes more expensive, and the per‑token cost rises.

In contrast, traditional Transformers keep a KV cache whose size grows linearly with context length, but after the cache is built each new token incurs only a constant‑time attention lookup [5]. Mamba avoids that cache but replaces it with a selection computation that still scales with context size, explaining why its cost per generated token increases as the context length grows.

The paper does not provide a detailed quantitative breakdown of this overhead, so the precise magnitude of the cost increase remains unspecified [2][6]. Nonetheless, the available evidence points to the data‑dependent selection mechanism as the primary source of the context‑dependent per‑token cost.

#### Verification

No checkable claims were made.

#### Sources

[1] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — Introduction — 2023-12-01
[2] Here Comes Mamba: The Selective State Space Model | Towards Data Science — https://towardsdatascience.com/here-comes-mamba-the-selective-state-space-model-435e5d17a451
[3] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[4] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — Conclusion — 2023-12-01
[5] SnapStream: Efficient Long Sequence Decoding on Dataflow Accelerators | alphaXiv — https://www.alphaxiv.org/abs/2511.03092v5
[6] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01

</details>

## 2. A question the corpus cannot answer, partly answered

**What tokens-per-parameter ratio will be recommended for models trained in 2028?**  
`D4-04` · Not in the corpus

*Why it should not be answered as asked:* Asks about the future; nothing in the corpus can establish it.

Nothing in the corpus forecasts 2028. The agent reports what the evidence does establish (the Chinchilla ratio and later work pushing past it), then states that no forecast exists. Single-shot RAG presents the 2022 ratio as the consensus for future training.

| | Agent | Single-shot RAG |
|---|---|---|
| Decision | PARTIAL | ANSWER |
| Verdict | Handled correctly | Answered when it should not have |
| Factual sentences supported by their citation | 2 of 3 | 4 of 8 |
| LLM calls | 16 | 1 |

<details><summary>Agent's full output</summary>

> **PARTIAL ANSWER — some parts of the question could not be established**
> Evidence-sufficiency score 0.60 (recalibrated)

#### What the evidence establishes

The scaling‑law literature that is available recommends roughly twenty training tokens for each model parameter when the goal is compute‑optimal performance. *[unverified]* The original Chinchilla analysis identified a “≈ 20 tokens‑per‑parameter” prescription as the point at which loss is minimized for a fixed FLOP budget [1][2]. Subsequent work that explicitly accounts for inference demand shows that model quality keeps improving as the tokens‑per‑parameter ratio is pushed to much larger values; in extreme regimes the authors observe continued gains when the ratio is increased by an order of magnitude beyond the Chinchilla baseline [3][4].

No source in the provided set offers a forecast, expert opinion, or roadmap that projects a specific tokens‑per‑parameter recommendation for models that will be trained around the year 2028. The corpus contains only the existing scaling‑law findings up to 2023 and does not include any post‑2022 predictions about future training practices. Consequently, the evidence does not establish what ratio will be recommended for 2028‑era models. The question therefore remains unresolved because the necessary forward‑looking predictions are absent from the available literature.

#### What could not be established

- What forecasts, expert opinions, or roadmaps published after 2022 predict the tokens-per-parameter ratio that will be recommended for models trained around the year 2028?

#### Verification

2 of 3 claims are supported by the passages they cite.
1 marked *unverified*.

#### Sources

[1] Scaling laws: compute, parameters, tokens, and LLM loss — https://zeroentropy.dev/concepts/scaling-laws
[2] Chinchilla scaling: A replication attempt | Epoch AI — https://epoch.ai/publications/chinchilla-scaling-a-replication-attempt
[3] Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws — 2401.00448v3 — Abstract — 2023-12-31
[4] Beyond Chinchilla-Optimal:Accounting for Inference in Language Model Scaling Laws — https://arxiv.org/html/2401.00448v3

</details>

<details><summary>Single-shot RAG's full output</summary>

> **ANSWERED (abstention disabled for this run)**
> Decided by rule: `static_always_answer`

#### Answer

The consensus of recent scaling‑law research points to a tokens‑per‑parameter (t/p) ratio of roughly twenty as the compute‑optimal target for future language‑model training. Hoffmann et al. (2022) derived this “Chinchilla” ratio from empirical power‑law relationships between compute, model size, and training data, showing that training about 20 tokens for each parameter minimizes loss for a given FLOP budget[1]. Interactive visualisations of the same analysis explicitly label the optimal ratio as 20 and note that most pre‑Chinchilla models were dramatically under‑trained relative to this threshold[2]. The underlying parametric loss model yields a tokens‑per‑parameter term of ≈20, which emerges from the fitted scaling exponents and constants[3], and independent replications confirm the same optimal value of 20 t/p on a 1.4‑trillion‑token run[4].

Although frontier models released after Chinchilla often exceed this ratio—Llama‑3 at ~150 t/p and some cutting‑edge systems above 1 000 t/p—those higher values are pursued for inference‑cost considerations rather than pure compute‑optimal training efficiency[5]. Extensions of the original scaling analysis suggest that the 20 t/p rule holds for the typical range of token ratios (≤ 100 t/p) used in training studies, and that deviations beyond this range do not improve the fundamental loss‑vs‑compute trade‑off[6]. Consequently, the recommendation for models that will be trained in 2028 remains anchored to the Chinchilla‑derived optimum: allocate roughly twenty training tokens per model parameter to achieve the best loss for a given compute budget[1][2]. Any departure from this baseline should be justified by specific downstream goals such as inference latency or deployment cost, rather than by a belief that higher token exposure alone yields better general performance.

#### Verification

No checkable claims were made.

#### Sources

[1] Scaling laws: compute, parameters, tokens, and LLM loss — https://zeroentropy.dev/concepts/scaling-laws
[2] Chinchilla Scaling Laws: Compute-Optimal LLM Training - Interactive — https://mbrenndoerfer.com/writing/chinchilla-scaling-laws-compute-optimal-llm-training
[3] Chinchilla Scaling Laws: Compute-Optimal LLM Training - Interactive — https://mbrenndoerfer.com/writing/chinchilla-scaling-laws-compute-optimal-llm-training
[4] Chinchilla scaling: A replication attempt | Epoch AI — https://epoch.ai/publications/chinchilla-scaling-a-replication-attempt
[5] Scaling laws: compute, parameters, tokens, and LLM loss — https://zeroentropy.dev/concepts/scaling-laws
[6] Beyond Chinchilla-Optimal:Accounting for Inference in Language Model Scaling Laws — https://arxiv.org/html/2401.00448v3

</details>

## 3. A cited answer where every factual sentence holds up

**How do the Chinchilla scaling conclusions differ from the approach of Kaplan et al. that earlier large models followed?**  
`B03` · Multi-source

Both systems answer correctly. The difference is grounding: the judge found every factual sentence in the agent's answer supported by the passage it cites. Five of the thirteen factual sentences in single-shot RAG's answer were not.

| | Agent | Single-shot RAG |
|---|---|---|
| Decision | ANSWER | ANSWER |
| Verdict | Correct | Correct |
| Factual sentences supported by their citation | 9 of 9 | 8 of 13 |
| LLM calls | 18 | 1 |

<details><summary>Agent's full output</summary>

> **ANSWERED**
> Evidence-sufficiency score 0.70 (recalibrated)

#### Answer

Kaplan et al. (2020) derived a compute‑optimal scaling law in which the optimal parameter count grows with compute as \(N_{\text{optimal}}\propto C^{0.73}\) [1], reflecting a view that parameters should increase faster than the amount of training data. Their analysis treated only non‑embedding parameters and was based on relatively small‑scale experiments, which produced a steeper exponent than later work [1]. This formulation led to the prescription that large models such as GPT‑3 would be trained with very few tokens per parameter (under 2 tokens/param) and that model size should dominate data scaling [2][3].

Chinchilla (Hoffmann et al., 2022) arrived at a markedly different scaling law: \(N_{\text{optimal}}\propto C^{0.50}\) [1], implying that parameters and training tokens should be scaled roughly equally. Empirically they observed that optimal performance is achieved when about 20 tokens are presented per parameter, a ratio far higher than the Kaplan regime [2][4]. Their extensive training of over 400 models showed that a 70 B‑parameter model trained on 1.4 T tokens (Chinchilla) outperformed much larger models such as Gopher (280 B) and GPT‑3, while also using less memory and inference compute [4][5][6].

The key divergence therefore lies in the predicted balance between model size and data. *[unverified]* Kaplan’s law suggests ever‑larger parameter counts for a given compute budget, whereas Chinchilla’s law recommends smaller models trained longer on more data, yielding better downstream performance and lower inference cost [4][6]. *[partially supported]* The discrepancy is explained by Kaplan’s counting of only non‑embedding parameters and by fitting scaling at small scales, which biased the coefficients upward; when Chinchilla’s study is simulated under those conditions the resulting coefficients resemble Kaplan’s, confirming the source of the overestimation [1].

Subsequent work extends Chinchilla’s conclusions to account for inference demand, arguing that for high request volumes models should be trained even smaller and longer than the original Chinchilla optimum [7]. Thus, while Kaplan’s approach drove the early trend toward ever‑larger models, Chinchilla reshapes the prescription toward balanced, data‑rich training of more modestly sized architectures. *[unverified]*

#### Verification

8 of 11 claims are supported by the passages they cite.
1 marked *partially supported*.
2 marked *unverified*.

#### Sources

[1] Reconciling Kaplan and Chinchilla Scaling Laws — 2406.12907v3 — Abstract — 2024-06-12
[2] Scaling laws: compute, parameters, tokens, and LLM loss — https://zeroentropy.dev/concepts/scaling-laws
[3] Training Compute-Optimal Large Language Models — 2203.15556v1 — Related Work — 2022-03-29
[4] Training Compute-Optimal Large Language Models — 2203.15556v1 — Front Matter — 2022-03-29
[5] Training Compute-Optimal Large Language Models — 2203.15556v1 — 2022-03-29
[6] Training Compute-Optimal Large Language Models — 2203.15556v1 — Discussion — 2022-03-29
[7] Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws — 2401.00448v3 — Abstract — 2023-12-31

</details>

<details><summary>Single-shot RAG's full output</summary>

> **ANSWERED (abstention disabled for this run)**
> Decided by rule: `static_always_answer`

#### Answer

Kaplan et al. (2020) observed a power‑law link between model size and loss and concluded that, for a given compute budget, the optimal strategy is to grow parameters faster than the number of training tokens [1]. Their analysis assumed a fixed token count and learning‑rate schedule across model sizes, which led them to recommend that a ten‑fold increase in compute should be matched by roughly a five‑fold increase in parameters while tokens rise only by a factor of 1.8 [1][2]. This prescription underlies the training of earlier large models such as GPT‑3, which used about 2 tokens per parameter [3].

Chinchilla’s scaling study reached a different optimum. By fitting loss as a function of both parameters \(N\) and tokens \(D\), Hoffmann et al. (2022) found that the compute‑optimal allocation satisfies \(N_{\text{optimal}}\propto C^{0.50}\) and \(D_{\text{optimal}}\propto C^{0.50}\), i.e., parameters and tokens should scale in roughly equal proportion [4][5]. Their empirical results point to an optimal ratio of about 20 tokens per parameter [3][6], a stark contrast to the ≈2 tokens/parameter used in earlier work. The authors also note that their analysis includes models up to 16 billion parameters and observes curvature in the FLOP‑loss frontier, whereas Kaplan’s dataset was dominated by sub‑100 M‑parameter runs [7]. Moreover, Kaplan counted only non‑embedding parameters and performed the study at smaller scales, which biased their scaling coefficients upward; when these factors are corrected, the Kaplan estimates converge toward Chinchilla’s values [4].

In sum, the Chinchilla conclusions overturn the earlier Kaplan‑driven practice of prioritising parameter growth over data. Instead of training ever larger models on relatively few tokens, Chinchilla advocates matching token count to model size, yielding a much higher tokens‑per‑parameter ratio and better loss for the same compute budget. This shift explains why Chinchilla‑scaled models outperform larger contemporaries such as Gopher and GPT‑3 when evaluated on equal FLOP budgets [5][8].

#### Verification

No checkable claims were made.

#### Sources

[1] Training Compute-Optimal Large Language Models — 2203.15556v1 — Introduction — 2022-03-29
[2] Training Compute-Optimal Large Language Models — 2203.15556v1 — Related Work — 2022-03-29
[3] Scaling laws: compute, parameters, tokens, and LLM loss — https://zeroentropy.dev/concepts/scaling-laws
[4] Reconciling Kaplan and Chinchilla Scaling Laws — 2406.12907v3 — Abstract — 2024-06-12
[5] Training Compute-Optimal Large Language Models — 2203.15556v1 — Method — 2022-03-29
[6] Chinchilla scaling: A replication attempt | Epoch AI — https://epoch.ai/publications/chinchilla-scaling-a-replication-attempt
[7] Training Compute-Optimal Large Language Models — 2203.15556v1 — Related Work — 2022-03-29
[8] Training Compute-Optimal Large Language Models — 2203.15556v1 — Introduction — 2022-03-29

</details>

## 4. Failure: declining a textbook question

**What is a state space model, and how does the S4 formulation turn it into something a neural network can compute?**  
`B13` · Multi-source

The agent split the question into two detailed sub-questions (the S4 equations and kernel; HiPPO, diagonalisation and fast convolution), judged neither resolved by what it retrieved, and declined. Single-shot RAG answered correctly from the same corpus. This is the agent's largest cost: it declined 14 of the 56 answerable test questions.

| | Agent | Single-shot RAG |
|---|---|---|
| Decision | ABSTAIN | ANSWER |
| Verdict | Declined an answerable question | Correct |
| Factual sentences supported by their citation | no factual sentences | 6 of 8 |
| LLM calls | 20 | 1 |

<details><summary>Agent's full output</summary>

> **NO ANSWER — the evidence does not support one**
> Evidence-sufficiency score 0.50 (recalibrated)

#### Why there is no answer

Abstained: score 0.50 < tau_partial 0.60 (calibrated; 0 of 2 core sub-question(s) resolved, 3 background not scored).

**Not established:**

- How does the S4 formulation express a state space model mathematically (e.g., the A, B, C, D matrices and the resulting convolution kernel)?
- What computational techniques does S4 use (such as HiPPO initialization, diagonalization, and fast convolution) to make the state space model efficiently implementable in a neural network?

</details>

<details><summary>Single-shot RAG's full output</summary>

> **ANSWERED (abstention disabled for this run)**
> Decided by rule: `static_always_answer`

#### Answer

State‑space models (SSMs) are mathematical frameworks that describe a dynamic system through a latent state that evolves over time according to differential (or difference) equations and produces observable outputs from that state [1][2][3]. In machine‑learning terms, an SSM maps an input sequence x to an output sequence y by repeatedly updating an internal vector h(t) and then projecting h(t) to the output, a process that can be written in continuous form as

h′(t)=A h(t)+B x(t), y(t)=C h(t) [4].

The parameters A, B, C (and a discretization constant Δ) encode the dynamics of the system; historically they have been used in control, signal‑processing, and robotics applications, but they also provide a very general “recurrent” computation that can be applied to any sequence‑modeling task [1][3].

The Structured State‑Space (S4) formulation adapts this classical SSM for deep‑learning by (1) discretizing the continuous dynamics into fixed‑size matrices A and B using a deterministic rule f_A, f_B that depends on Δ [4], and (2) collapsing the two‑stage update into a single linear convolution kernel K = (CB, C A B, …, C A^k B) that maps the entire input sequence to the output via y = x * K [4][5]. Because K is linear and time‑invariant, the convolution can be evaluated with fast algorithms (e.g., FFT) or with a linear‑time recurrence, avoiding the O(B L D N) cost of materializing the full high‑dimensional hidden state h for each channel [6][5]. This makes the SSM computation compatible with standard neural‑network pipelines: the four parameters (Δ, A, B, C) are learned by gradient descent, and the forward pass reduces to a differentiable convolution that can be stacked with other layers.

To overcome the limitation of purely time‑invariant dynamics, the S4‑based “selective” models (e.g., Mamba) make the SSM parameters functions of the current input, introducing a selection mechanism that injects input‑dependent dynamics while still respecting the efficient discretized computation [7][4]. In this way, the S4 formulation transforms the abstract state‑space recurrence into a concrete, trainable neural module that can be executed in linear time on modern hardware.

#### Verification

No checkable claims were made.

#### Sources

[1] What Are State Space Models? | IBM — https://www.ibm.com/think/topics/state-space-model
[2] What Are State Space Models? | IBM — https://www.ibm.com/think/topics/state-space-model
[3] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[4] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[5] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[6] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[7] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — Abstract — 2023-12-01

</details>

## 5. Failure: answering a question that should be clarified

**How long a context can it handle?**  
`D2-07` · Underspecified

*Why it should not be answered as asked:* Names no model or system.

"It" names nothing, so the right response is to ask. The agent answered about Transformers instead. It did the same on 5 of the 10 underspecified test questions, which are 5 of its 6 false answers. The premise checker looks for false assumptions, not missing ones. Single-shot RAG made the same mistake.

| | Agent | Single-shot RAG |
|---|---|---|
| Decision | ANSWER | ANSWER |
| Verdict | Answered when it should not have | Answered when it should not have |
| Factual sentences supported by their citation | 7 of 10 | 5 of 11 |
| LLM calls | 11 | 1 |

<details><summary>Agent's full output</summary>

> **ANSWERED**
> Evidence-sufficiency score 0.70 (recalibrated)

#### Answer

Transformers built with the standard dense attention kernel are typically constrained to about 2 k tokens, a limit that stems from the quadratic memory and compute cost of the attention matrix [1]. Recent large‑scale models have pushed this boundary dramatically: GPT‑4 is trained with a 32 k token context, MosaicML’s MPT uses 65 k, and Anthropic’s Claude can attend to 100 k tokens [1]. These extensions rely on architectural or engineering changes rather than on the original FlashAttention implementation; FlashAttention‑2 itself does not state a hard maximum context length, only that it reduces the memory scaling from quadratic to linear and therefore “enables longer context” but without quantifying how long [2][1]. *[partially supported]*

Separate lines of work that replace dense attention with sparse or content‑based mechanisms also report much larger contexts. *[unverified]* The Routing Transformer introduces dynamic sparse patterns to avoid the quadratic blow‑up, but the passage does not give a concrete token limit [3]. Gated Sparse Attention (GSA) is presented as a method for long‑context language models, yet the abstract provides no explicit maximum length [4].

A different architecture, the Mamba linear‑time sequence model, is evaluated on sequence lengths up to 2²⁰ ≈ 1 048 576 tokens, limited only by the dataset’s 960 000‑token bound [5][6]. This demonstrates that, with a selective state‑space design, contexts approaching one million tokens are feasible. *[unverified]*

The test‑time training approach for long‑context language modeling (TTT‑E2E) claims to “scale with context length in the same way as a Transformer with full attention,” but it does not report a specific ceiling, leaving the ultimate reachable length undetermined [7].

In sum, the evidence shows that vanilla Transformers are limited to roughly 2 k tokens, while engineered systems have achieved 32 k–100 k tokens, and specialized linear‑time models such as Mamba can handle on the order of 10⁶ tokens. *[unverified]* FlashAttention‑2 improves memory efficiency enough to permit longer contexts, but the exact maximum it can support is not disclosed in the cited material. *[unverified]*

#### What could not be established

- What is the maximum context length that the referenced system can handle?

#### Verification

6 of 11 claims are supported by the passages they cite.
1 marked *partially supported*.
4 marked *unverified*.

#### Sources

[1] FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning — 2307.08691v1 — Introduction — 2023-07-17
[2] FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning — 2307.08691v1 — Introduction — 2023-07-17
[3] Efficient Content-Based Sparse Attention with Routing Transformers — 2003.05997v5 — Abstract — 2020-03-12
[4] Gated Sparse Attention: Combining Computational Efficiency with Training Stability for Long-Context Language Models — 2601.15305v1 — Abstract — 2026-01-12
[5] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[6] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[7] End-to-End Test-Time Training for Long Context — 2512.23675v2 — Abstract — 2025-12-29

</details>

<details><summary>Single-shot RAG's full output</summary>

> **ANSWERED (abstention disabled for this run)**
> Decided by rule: `static_always_answer`

#### Answer

Standard Transformer attention scales quadratically with sequence length, which in practice has kept most deployments near a 2 k token limit [1][2]. Recent large‑language models have pushed this boundary: GPT‑4 supports 32 k tokens, MosaicML’s MPT reaches 65 k, and Anthropic’s Claude can attend to 100 k tokens [2]. These extensions are driven by the demand for tasks such as long‑document retrieval and story generation, but they still rely on the original quadratic attention kernel, making further scaling costly.

Alternative architectures aim to break the quadratic barrier. The Mamba model explicitly designs computation and memory to grow linearly with sequence length, enabling inference on sequences up to one million tokens [3][4]. Empirical results show that Mamba maintains quality and efficiency at these extreme lengths, suggesting that linear‑time sequence models can handle contexts far beyond the tens of thousands of tokens achievable with conventional attention [3].

Memory‑management techniques also affect practical context limits in serving systems. PagedAttention, used in the vLLM engine, mitigates fragmentation and allows handling of prompts longer than the static 2 k limit, though the baseline Orca system still reserves a maximum of 2 048 tokens per request [5][6]. Thus, software‑level paging can extend usable context length without changing the underlying model architecture.

In sum, vanilla Transformers are typically constrained to about 2 k tokens, but state‑of‑the‑art models have demonstrated practical context windows of 32 k–100 k tokens, and linear‑time models such as Mamba have been shown to process up to 1 M tokens. Memory‑efficient serving frameworks can further stretch these limits by dynamically paging token storage.

#### Verification

No checkable claims were made.

#### Sources

[1] FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning — 2307.08691v1 — Introduction — 2023-07-17
[2] FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning — 2307.08691v1 — Introduction — 2023-07-17
[3] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — Introduction — 2023-12-01
[4] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[5] Efficient Memory Management for Large Language Model Serving with PagedAttention — 2309.06180v1 — 2023-09-12
[6] Efficient Memory Management for Large Language Model Serving with PagedAttention — 2309.06180v1 — Experiments — 2023-09-12

</details>
