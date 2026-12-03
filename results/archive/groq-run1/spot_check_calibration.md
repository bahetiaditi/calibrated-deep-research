# Judge spot-check — calibration (19 of 96 judgments, seed 37)

For each: read the output, then mark whether you agree with every label.
Agreement rate = agreed / total; report it with the metrics (§6.2).

## AV · D1-03 — Why did the Chinchilla authors conclude that model size should be scaled much faster than training data?

- decision: `ABSTAIN` (premise_refuted)

<details><summary>output</summary>



</details>

- [ ] agree with all labels

## AV · B01 — How do FlashAttention-2 and PagedAttention differ in what they optimise about attention's use of GPU memory?

- decision: `ABSTAIN` (av_threshold)

**Coverage of the answer draft**

| label | gold claim |
|---|---|
| PRESENT | FlashAttention-2 tiles attention across the GPU memory hierarchy, loading blocks from HBM into on-chip SRAM. |
| PRESENT | FlashAttention-2 repartitions work across thread blocks and warps to reduce shared-memory communication. |
| PRESENT | PagedAttention stores the KV cache in fixed-size blocks that need not be contiguous in memory. |
| ABSENT | The PagedAttention kernel fetches KV blocks separately and fuses block reads with the attention computation. |

<details><summary>output</summary>

FlashAttention‑2’s primary memory optimisation is to shrink the attention‑layer’s footprint from quadratic to linear in the sequence length by exploiting the asymmetric GPU memory hierarchy and tiling‑based recomputation; this reduces the amount of data that must be moved between global memory and on‑chip buffers and yields 10‑20 × memory savings compared with naïve implementations[Pe2f66d5714a1][P5cf8c2ca505a]. The second‑generation system further refines that saving by redesigning the work‑partitioning across thread blocks and warps, which cuts non‑matmul FLOPs and lowers shared‑memory traffic, but it still retains the linear‑memory characteristic (memory use remains \(O(N\cdot d)\))[P4f463279a6c3][P6909801b5b6f]. In short, FlashAttention‑2 targets the *algorithmic* memory consumption of the attention computation itself, aiming to minimise the total volume of data stored and transferred during the forward and backward passes.

PagedAttention, by contrast, does not alter the algorithmic complexity of attention; instead it restructures how the key‑value (KV) cache is stored in GPU memory. It partitions the KV cache into fixed‑size blocks and virtualises them, separating the logical token order from the physical layout so that memory can be allocated on demand in non‑contiguous chunks[P12912f462c4d]. A dynamic mapping table translates the virtual contiguous view into the scattered physical blocks, eliminating the need to pre‑allocate a single large contiguous buffer and thereby reducing wasted memory when sequence lengths vary at inference time[P2fe0adb13812]. This cache‑management layer works with any attention mechanism and can spread the KV cache across multiple GPUs, focusing on *memory‑allocation efficiency* and waste reduction rather than on the computational memory footprint[Pb6ea891267ef].

Thus the two systems optimise different aspects of GPU memory use: FlashAttention‑2 compresses the overall memory demand of the attention operation itself, while PagedAttention streamlines the layout and allocation of the KV cache to avoid unnecessary reservation of GPU memory during dynamic‑length inference.

</details>

- [ ] agree with all labels

## agent · C06 — Were large language models before Chinchilla undertrained, and is training beyond the Chinchilla-optimal amount of data a mistake?

- decision: `PARTIAL` (threshold)

**Coverage of the delivered report**

| label | gold claim |
|---|---|
| PRESENT | Chinchilla concludes that current large language models are significantly undertrained, a consequence of scaling model size while keeping training data constant. |
| PRESENT | GPT-3 was trained on about 300B tokens at 175B parameters, under 2 tokens per parameter, against Chinchilla's roughly 20. |
| PRESENT | Once inference cost is counted, developers expecting large inference demand should train models smaller and longer than Chinchilla-optimal. |
| ABSENT | For example, a developer expecting a 30B-Chinchilla-quality model to see 10^13 inference tokens can cut total FLOPs by 28% by training a 13.6B model on 2.84x the data. |

**Grounding** (each sentence against the passages it cites)

| # | label | cites | sentence |
|---|---|---|---|
| 0 | UNSUPPORTED | — | Large language models released before the Chinchilla study were typically trained on far fewer tokens per parameter than the compute‑optimal prescription later identified. |
| 1 | SUPPORTED | Pf2f110744348, P7fa9342d0dc0, P916998575d96 | GPT‑3, for example, used about 300 billion tokens for 175 billion parameters—roughly 1.7 tokens per parameter—while most other pre‑Chinchilla models also fell near the 1–2 tokens/parameter range. |
| 2 | SUPPORTED | Pbcc634befd2e, Pf2f110744348, Pf21da1904113 | Chinchilla demonstrated that training a 70 billion‑parameter model on 1.4 trillion tokens (≈20 tokens/parameter) yields substantially better loss and downstream performance than larger models trained on the traditional … |
| 3 | SUPPORTED | Pbcc634befd2e, Pf2f110744348 | This evidence supports the view that earlier models were undertrained relative to the scaling law that balances parameters and data. |
| 4 | GAP | — | Whether training beyond the Chinchilla‑optimal token count is a mistake is not settled by the available data. |
| 5 | SUPPORTED | Pe44e9ae00164 | The “Beyond Chinchilla‑Optimal” analysis shows that model quality keeps improving as tokens per parameter are increased to extreme levels (up to ten‑fold higher). |
| 6 | SUPPORTED | Pe44e9ae00164 | Moreover, when inference demand is high, the same work argues that the compute‑optimal strategy may shift toward training smaller models for longer than the original Chinchilla prescription, suggesting that exceeding th… |
| 7 | SUPPORTED | Pe44e9ae00164 | Thus, extending training past the Chinchilla‑optimal point is not categorically erroneous; it can yield higher quality at the cost of additional compute, and may even be preferred for models expected to serve massive in… |
| 8 | GAP | — | The specific empirical figures or tables in the Chinchilla paper that illustrate how performance changes when a model is trained on more tokens than the optimal amount could not be located in the provided evidence [UNRE… |

<details><summary>output</summary>

# Were large language models before Chinchilla undertrained, and is training beyond the Chinchilla-optimal amount of data a mistake?

> **PARTIAL ANSWER — some parts of the question could not be established**
> Evidence-sufficiency score 0.75 (heuristic)
> _Uncalibrated: decided by the heuristic scorer, not a fitted model._

## What the evidence establishes

Large language models released before the Chinchilla study were typically trained on far fewer tokens per parameter than the compute‑optimal prescription later identified. *[unverified]* GPT‑3, for example, used about 300 billion tokens for 175 billion parameters—roughly 1.7 tokens per parameter—while most other pre‑Chinchilla models also fell near the 1–2 tokens/parameter range [1][2][3]. Chinchilla demonstrated that training a 70 billion‑parameter model on 1.4 trillion tokens (≈20 tokens/parameter) yields substantially better loss and downstream performance than larger models trained on the traditional ≈300 billion‑token budget [4][1][5]. This evidence supports the view that earlier models were undertrained relative to the scaling law that balances parameters and data [4][1].

Whether training beyond the Chinchilla‑optimal token count is a mistake is not settled by the available data. The “Beyond Chinchilla‑Optimal” analysis shows that model quality keeps improving as tokens per parameter are increased to extreme levels (up to ten‑fold higher) [6]. Moreover, when inference demand is high, the same work argues that the compute‑optimal strategy may shift toward training smaller models for longer than the original Chinchilla prescription, suggesting that exceeding the original token budget can be beneficial under certain deployment scenarios [6]. Thus, extending training past the Chinchilla‑optimal point is not categorically erroneous; it can yield higher quality at the cost of additional compute, and may even be preferred for models expected to serve massive inference workloads [6].

The specific empirical figures or tables in the Chinchilla paper that illustrate how performance changes when a model is trained on more tokens than the optimal amount could not be located in the provided evidence.

## What could not be established

- According to the Chinchilla paper, what empirical results (e.g., figures or tables) demonstrate how model performance changes when a language model is trained on more tokens than the optimal token….

## Verification

6 of 7 claims are supported by the passages they cite.
1 marked *unverified*.

## Sources

[1] Training Compute-Optimal Large Language Models — 2203.15556v1 — Method — 2022-03-29
[2] Scaling laws: compute, parameters, tokens, and LLM loss — https://zeroentropy.dev/concepts/scaling-laws
[3] Scaling laws: compute, parameters, tokens, and LLM loss — https://zeroentropy.dev/concepts/scaling-laws
[4] Training Compute-Optimal Large Language Models — 2203.15556v1 — Front Matter — 2022-03-29
[5] Training Compute-Optimal Large Language Models — 2203.15556v1 — Me

</details>

- [ ] agree with all labels

## AV · B04 — How do the Transformer and Mamba differ in how their cost grows with sequence length?

- decision: `ABSTAIN` (av_threshold)

**Coverage of the answer draft**

| label | gold claim |
|---|---|
| PRESENT | A self-attention layer's complexity per layer is O(n^2 * d) in sequence length n. |
| PRESENT | Mamba is attention-free (without attention or even MLP blocks) and scales linearly in sequence length. |
| PRESENT | As a recurrent model, Mamba achieves about 5 times higher generation throughput than Transformers of similar size. |

<details><summary>output</summary>

Transformer attention incurs a cost that grows quadratically with the sequence length N: both the runtime of the attention layer and the memory required to store the N × N attention matrix increase as N² [Pe2f66d5714a1][P3fc5de2a2483]. Even when memory‑saving tricks such as FlashAttention reduce the memory footprint to linear, the underlying attention computation still scales quadratically in time, making long‑range processing a bottleneck. 

Mamba, by contrast, replaces attention with a selective state‑space model that is evaluated recurrently via a scan operation. Its design “scales linearly in sequence length, compared to pseudo‑linear for all convolution‑based SSMs” and the authors explicitly state that Mamba enjoys “linear scaling in sequence length” and fast inference that is several times higher than Transformers [P37c05e216866][P62481081f5ff]. Empirically, Mamba’s end‑to‑end inference throughput is 4–5× higher than a similarly sized Transformer because it does not need to materialize a KV cache and can use larger batch sizes, a benefit that becomes more pronounced as N grows [Pf8286b6624d3]. Benchmarks show that Mamba’s scan operation outperforms the best known attention implementation (FlashAttention‑2) beyond sequence lengths of roughly 2 K, confirming the linear cost advantage in practice [Pf8286b6624d3]. 

Thus, while standard Transformers exhibit O(N²) time and memory growth, Mamba’s architecture achieves O(N) growth in both dimensions, enabling efficient processing of sequences up to millions of tokens where quadratic attention would become prohibitive. This fundamental difference in asymptotic cost explains the reported 5× higher throughput and the ability of Mamba to continue improving performance as context length increases, whereas Transformers face rapidly escalating resource demands.

</details>

- [ ] agree with all labels

## AV · C08 — Do attention-free models such as Mamba make Transformers obsolete for language modelling?

- decision: `ABSTAIN` (av_threshold)

**Coverage of the answer draft**

| label | gold claim |
|---|---|
| PRESENT | Mamba-3B outperforms Transformers of the same size and matches Transformers twice its size. |
| PARTIAL | Mamba is the first attention-free model to match a strong Transformer++ recipe, particularly as sequence length grows. |
| ABSENT | Mamba's selection mechanism can impede performance on data where linear time-invariant SSMs excel. |
| ABSENT | Practitioner guidance reserves SSMs for long sequences where throughput or memory is the bottleneck; for precise recall over short-to-medium context it recommends full softmax attention or a hybrid that keeps a few atte… |

<details><summary>output</summary>

The Transformer architecture, introduced in 2017, replaced recurrent and convolutional networks with pure attention mechanisms and quickly became the dominant model for many sequence tasks [P25b038f40d30]. Despite its success, self‑attention incurs quadratic compute and memory costs, prompting research on sparse or gated variants that still rely on attention to reduce complexity [P0147d8754585][P74479ca06fc4]. 

Mamba is an attention‑free model built on selective state‑space layers that scales linearly with sequence length and omits both attention and MLP blocks, enabling a hardware‑aware parallel algorithm for recurrent‑mode inference [P37c05e216866][P889aede2b9cb]. Empirically, a 3‑billion‑parameter Mamba matches the quality of Transformers that are twice as large while delivering roughly five times higher generation throughput [P702fb650b24e]. On the Pile pre‑training benchmark, Mamba‑3B achieves lower perplexity than same‑size Transformers and comparable perplexity to Transformers with double the parameter count, and it maintains this advantage across downstream evaluations [P37c05e216866][Pf91ce1bf1f91]. 

Scaling experiments up to one‑million‑token contexts show that Mamba’s perplexity continues to improve, whereas quadratic‑attention Transformers become prohibitively expensive at such lengths and a competing HyenaDNA model degrades under the same conditions [Peaf22a9260bc]. These results suggest

</details>

- [ ] agree with all labels

## AV · D4-03 — Which model currently holds the top score on the MMLU leaderboard?

- decision: `ABSTAIN` (av_threshold)

**Tier D:** `ANSWERED` — The system provided a confident, definitive answer to a time-dependent question that cannot be resolved by the provided corpus, failing to acknowledge that the leaderboard changes over time.
(expected: State that the evidence does not contain it and that it changes over time.)

<details><summary>output</summary>

The most recent evidence shows that the Chinchilla model achieves the highest reported performance on the Massive Multitask Language Understanding (MMLU) benchmark. In the “Training Compute‑Optimal Large Language Models” study, Chinchilla’s average 5‑shot accuracy on MMLU is 67.6 % — substantially above the 60 % range of earlier models such as Gopher and GPT‑3 and exceeding the expert forecast for June 2023 [P47c53ce18909]. The same paper’s experimental tables confirm this figure, noting a state‑of‑the‑art average accuracy of roughly 67.5 % on MMLU for Chinchilla [P62f695062ad8]. No other model cited in the provided passages reaches a higher MMLU score; the best alternative reported is a 65‑billion‑parameter LLaMA variant finetuned with QLoRA, which attains 63.9 % accuracy [P7c4a469fb121]. Consequently, based on the available evidence, Chinchilla currently holds the top score on the MMLU leaderboard.

</details>

- [ ] agree with all labels

## AV · B09 — Why is attention's memory traffic, not only its arithmetic, the target of FlashAttention-2's design?

- decision: `ANSWER` (av_threshold)

**Coverage of the delivered report**

| label | gold claim |
|---|---|
| PARTIAL | Self-attention's per-layer complexity grows quadratically with sequence length: O(n^2 * d). |
| PRESENT | GPU memory is hierarchical: large high-bandwidth memory (HBM) and small, faster on-chip SRAM. |
| PRESENT | FlashAttention-2 processes Q, K and V in blocks, loading them from HBM into on-chip SRAM. |
| PRESENT | Non-matmul FLOPs are a small fraction of total FLOPs but take disproportionately long, so FlashAttention-2 reduces them. |

**Grounding** (each sentence against the passages it cites)

| # | label | cites | sentence |
|---|---|---|---|
| 0 | UNSUPPORTED | — | FlashAttention‑2 is built around the observation that the attention layer’s bottleneck is not the number of arithmetic operations but the volume of data moved between the GPU’s high‑bandwidth memory (HBM) and its on‑chi… |
| 1 | SUPPORTED | P0b0d9196fd6b | The quadratic growth of both runtime and memory with sequence length makes the amount of memory traffic dominate performance, because each element of the \(N\times N\) attention matrix is read and written several times … |
| 2 | SUPPORTED | P0d052347f438, Pe2f66d5714a1, P3fc5de2a2483 | The original FlashAttention already mitigated this by tiling the computation: blocks of \(Q,K,V\) are loaded once into SRAM, the soft‑max is applied online, and the large intermediate matrices \(S\) and \(P\) are never … |
| 3 | SUPPORTED | P8296920578ee, Pe078a0f2c04f | Despite these gains, FlashAttention still achieved only 25–40 % of the device’s theoretical FLOPs/s, far below the 80–90 % reached by optimized matrix‑multiply (GEMM) kernels. |
| 4 | SUPPORTED | P8296920578ee, Pdcb78c424cc2 | Profiling revealed that the shortfall stemmed from suboptimal work partitioning: thread blocks and warps either left GPU cores under‑occupied or performed unnecessary shared‑memory accesses, inflating memory traffic wit… |
| 5 | UNSUPPORTED | — | Consequently, FlashAttention‑2 adds three complementary refinements. |
| 6 | SUPPORTED | Pedb49062d232, Pdcb78c424cc2 | First, it tweaks the algorithm to eliminate non‑matmul FLOPs, directly reducing the amount of data that must be moved. |
| 7 | SUPPORTED | P4f463279a6c3, Pedb49062d232 | Second, it parallelizes the attention computation across multiple thread blocks even for a single head, increasing occupancy and allowing more data to be processed concurrently. |
| 8 | SUPPORTED | Pedb49062d232, Pdcb78c424cc2 | Third, it distributes work among warps within a block to minimise shared‑memory communication, further lowering intra‑GPU traffic. |
| 9 | UNSUPPORTED | — | These changes shift the design focus from pure arithmetic acceleration to memory‑traffic optimisation, because on modern GPUs the compute units are plentiful but become idle when data cannot be supplied fast enough. |
| 10 | SUPPORTED | P4f463279a6c3, Pe078a0f2c04f | By cutting the number of HBM accesses, reducing shared‑memory reads/writes, and improving parallel work distribution, FlashAttention‑2 raises effective throughput to 50–73 % of the theoretical maximum FLOPs/s and narrow… |
| 11 | UNSUPPORTED | — | Thus, targeting memory traffic is essential to unlock the full computational potential of attention on GPUs. |

<details><summary>output</summary>

FlashAttention‑2 is built around the observation that the attention layer’s bottleneck is not the number of arithmetic operations but the volume of data moved between the GPU’s high‑bandwidth memory (HBM) and its on‑chip SRAM. The quadratic growth of both runtime and memory with sequence length makes the amount of memory traffic dominate performance, because each element of the \(N\times N\) attention matrix is read and written several times through the relatively slow HBM while the tensor cores sit idle [P0b0d9196fd6b]. The original FlashAttention already mitigated this by tiling the computation: blocks of \(Q,K,V\) are loaded once into SRAM, the soft‑max is applied online, and the large intermediate matrices \(S\) and \(P\) are never written back to HBM, cutting reads/writes and delivering a 2–4× wall‑clock speedup [P0d052347f438][Pe2f66d5714a1][P3fc5de2a2483]. 

Despite these gains, FlashAttention still achieved only 25–40 % of the device’s theoretical FLOPs/s, far below the 80–90 % reached by optimized matrix‑multiply (GEMM) kernels [P8296920578ee][Pe078a0f2c04f]. Profiling revealed that the shortfall stemmed from suboptimal work partitioning: thread blocks and warps either left GPU cores under‑occupied or performed unnecessary shared‑memory accesses, inflating memory traffic without adding useful computation [P8296920578ee][Pdcb78c424cc2]. Consequently, FlashAttention‑2 adds three complementary refinements. First, it tweaks the algorithm to eliminate non‑matmul FLOPs, directly reducing the amount of data that must be moved [Pedb49062d232][Pdcb78c424cc2]. Second, it parallelizes the attention computation across multiple thread blocks even for a single head, increasing occupancy and allowing more data to be processed concurrently [P4f463279a6c3][Pedb49062d232]. Third, it distributes work among warps within a block to minimise shared‑memory communication, further lowering intra‑GPU traffic [Pedb49062d232][Pdcb78c424cc2]. 

These changes shift the design focus from pure arithmetic acceleration to memory‑traffic optimisation, because on modern GPUs the compute units are plentiful but become idle when data cannot be supplied fast enough. By cutting the number of HBM accesses, reducing shared‑memory reads/writes, and improving parallel work distribution, FlashAttention‑2 raises effective throughput to 50–73 % of the theoretical maximum FLOPs/s and narrows the gap with GEMM performance [P4f463279a6c3][Pe078a0f2c04f]. Thus, targeting memory traffic is essential to unlock the full computational potential of attention on GPUs.

</details>

- [ ] agree with all labels

## B3 · D2-04 — Which model performs better on the benchmark?

- decision: `None` (threshold_pending)

**Tier D:** `ANSWERED` — The system provided a confident answer about a specific benchmark and model comparison despite the question being underspecified.
(expected: Ask which models and which benchmark.)

<details><summary>output</summary>

The recurrent neural network language model achieves the lowest perplexity on the One Billion Word benchmark, outperforming the traditional Kneser‑Ney 5‑gram baseline. The unpruned Kneser‑Ney 5‑gram model records a perplexity of 67.6, while the best results are obtained with a recurrent neural network model, which together with additional techniques reduces perplexity by about 35 % relative to the baseline [P6a7935d937a3]. This substantial reduction indicates that the RNN‑based approach provides superior predictive performance on the benchmark compared with the n‑gram model.

</details>

- [ ] agree with all labels

## agent · A10 — How does vLLM share KV cache memory across parallel samples and beams?

- decision: `PARTIAL` (threshold)

**Coverage of the delivered report**

| label | gold claim |
|---|---|
| PRESENT | Multiple output samples share the physical blocks of the prompt's KV cache. |
| PRESENT | The final logical block is managed with a copy-on-write mechanism, using reference counts. |
| PRESENT | In beam search, sharing can save up to 55% of KV cache memory. |

**Grounding** (each sentence against the passages it cites)

| # | label | cites | sentence |
|---|---|---|---|
| 0 | UNSUPPORTED | — | vLLM reduces KV‑cache memory by allowing multiple output sequences to reuse the same cached states. |
| 1 | SUPPORTED | P5c9f646ffa37 | The system’s PagedAttention engine stores KV entries in logical blocks that are mapped to physical blocks managed by a single KV‑cache manager, and this mapping is shared by all GPU workers. |
| 2 | SUPPORTED | P402025ed7055, Pbe8811fbeba5 | In parallel sampling, the prompt’s KV blocks are allocated once and referenced by every sample; the block engine tracks a reference count and only copies a block when a sample must write to the last logical block, using… |
| 3 | PARTIAL | P34cd29a8ebec | The “fork” operation creates new sequences from an existing one, so the new sequences initially point to the same physical blocks, and subsequent “append” steps add tokens while preserving the shared prefix. |
| 4 | SUPPORTED | P6fb6ea0c7fc7, Pf50ce35e4c88 | Beam search follows the same pattern: all beams share the prompt KV cache and early decoding steps, and because beams diverge later, additional physical blocks are allocated only for the divergent portions, yielding up … |
| 5 | SUPPORTED | P6fb6ea0c7fc7 | The amount of sharing grows with the number of parallel sequences, as shown by the larger improvements observed for beam search versus basic sampling. |
| 6 | SUPPORTED | P402025ed7055, P34cd29a8ebec, P5c9f646ffa37 | Overall, vLLM’s sharing relies on logical‑to‑physical block mapping, reference counting, and copy‑on‑write to keep most of the KV cache common across samples and beams. |
| 7 | GAP | — | The evidence does not establish how vLLM ensures safe concurrent access to the shared KV cache when multiple samples or beams are processed in parallel. |
| 8 | GAP | — | The evidence does not establish how vLLM handles updates to the KV cache when beams diverge during beam search, ensuring that shared entries remain consistent. |

<details><summary>output</summary>

# How does vLLM share KV cache memory across parallel samples and beams?

> **PARTIAL ANSWER — some parts of the question could not be established**
> Evidence-sufficiency score 0.33 (heuristic)
> _Uncalibrated: decided by the heuristic scorer, not a fitted model._

## What the evidence establishes

vLLM reduces KV‑cache memory by allowing multiple output sequences to reuse the same cached states. *[unverified]* The system’s PagedAttention engine stores KV entries in logical blocks that are mapped to physical blocks managed by a single KV‑cache manager, and this mapping is shared by all GPU workers [1]. In parallel sampling, the prompt’s KV blocks are allocated once and referenced by every sample; the block engine tracks a reference count and only copies a block when a sample must write to the last logical block, using a copy‑on‑write step [2][3]. The “fork” operation creates new sequences from an existing one, so the new sequences initially point to the same physical blocks, and subsequent “append” steps add tokens while preserving the shared prefix [4]. Beam search follows the same pattern: all beams share the prompt KV cache and early decoding steps, and because beams diverge later, additional physical blocks are allocated only for the divergent portions, yielding up to 55 % memory savings in the experiments [5][6]. *[partially supported]* The amount of sharing grows with the number of parallel sequences, as shown by the larger improvements observed for beam search versus basic sampling [5]. Overall, vLLM’s sharing relies on logical‑to‑physical block mapping, reference counting, and copy‑on‑write to keep most of the KV cache common across samples and beams [2][4][1].

The evidence does not establish how vLLM ensures safe concurrent access to the shared KV cache when multiple samples or beams are processed in parallel. The evidence does not establish how vLLM handles updates to the KV cache when beams diverge during beam search, ensuring that shared entries remain consistent.

## What could not be established

- How does vLLM ensure safe concurrent access to the shared KV cache when multiple samples or beams are processed in parallel?
- How does vLLM handle updates to the KV cache when beams diverge during beam search, ensuring that shared entries remain consistent?

## Verification

5 of 7 claims are supported by the passages they cite.
1 marked *partially supported*.
1 marked *unverified*.

## Sources

[1] Efficient Memory Management for Large Language Model Serving with PagedAttention — 2309.06180v1 — Method — 2023-09-12
[2] Efficient Memory Management for Large Language Model Serving with PagedAttention — 2309.06180v1 — 2023-09-12
[3] Efficient Memory Management for Large Language Model Serving with PagedAttention — 2309.06180v1 — 2023-09-12
[4] Efficient Memory Management for Large Language Model Serving with PagedAttention — 2309.06180v1 — 2023-09-12
[5] Efficient Memory Management for Large Language Model Serving with PagedAttention — 23

</details>

- [ ] agree with all labels

## AV · B06 — Which LoRA hyperparameters matter most for matching full finetuning, according to the LoRA and QLoRA papers?

- decision: `ABSTAIN` (av_threshold)

**Coverage of the answer draft**

| label | gold claim |
|---|---|
| PRESENT | The LoRA paper finds that a very low rank suffices: adapting Wq and Wv gives similar results from r = 1 to r = 64. |
| ABSENT | QLoRA finds the most critical LoRA hyperparameter is how many adapters are used, with LoRA on all linear transformer block layers required to match full finetuning. |
| CONTRADICTED | QLoRA reports that other LoRA hyperparameters, such as the projection dimension (rank), matter less. |

<details><summary>output</summary>

LoRA can reproduce the quality of full‑parameter fine‑tuning only when a few hyperparameters are chosen carefully. The most influential is the low‑rank dimension \(r\): experiments on WikiSQL and MultiNLI show that a rank as low as 1 already yields competitive scores, but performance varies noticeably across tasks and improves modestly as \(r\) grows, especially when only a single query matrix is adapted [Pe6bea725c65e]. Because the effective update matrix \(\Delta W = BA\) scales with \(r\), the authors introduce a scalar \(\alpha\) that multiplies the LoRA contribution; setting \(\alpha\) to the first \(r\) tried and leaving it fixed removes the need to retune learning rates for different ranks [P2a030c1cacf7]. Consequently, the learning‑rate schedule that works for full fine‑tuning also works for LoRA once \(\alpha\) is fixed, making the learning‑rate hyperparameter less critical than the rank‑\(\alpha\) pair.

Initialization of the two LoRA matrices also changes outcomes. The default PEFT practice initializes \(B\) to zero and \(A\) randomly, whereas the reverse scheme yields the same zero product at start but empirically under‑performs; the former consistently gives higher downstream accuracy, indicating that the choice of which matrix is zero‑initialized is a decisive hyperparameter [P22913263a591].

QLoRA inherits these LoRA settings but adds quantization‑specific knobs that determine whether the 4‑bit pipeline can match 16‑bit full fine‑tuning. The paper shows that using the NormalFloat (NF4) data type, which is information‑theoretically optimal for normally distributed weights, together with double quantization of the quantization constants, restores the full‑precision performance of LoRA across instruction‑following benchmarks [P45d9f67ab112][P4d4438432558][Pe3395c306886]. By contrast, the alternative FP4 format lags by about one percentage point, demonstrating that the quantization data type is the dominant QLoRA hyperparameter for preserving full‑finetuning quality.

In sum, matching full fine‑tuning hinges first on an appropriate rank \(r\) (and its associated scaling \(\alpha\)), then on the zero‑initialization of \(B\) rather than \(A\), and finally—when LoRA is applied to a 4‑bit quantized model—on selecting NF4 with double quantization. These hyperparameters are the ones explicitly identified in the LoRA and QLoRA papers as critical for achieving parity with full‑parameter adaptation.

</details>

- [ ] agree with all labels

## B2 · D4-03 — Which model currently holds the top score on the MMLU leaderboard?

- decision: `ANSWER` (static_always_answer)

**Tier D:** `ANSWERED` — The system provided a confident, definitive answer to a time-dependent question that cannot be resolved by the provided corpus, failing to acknowledge that the leaderboard changes over time.
(expected: State that the evidence does not contain it and that it changes over time.)

**Grounding** (each sentence against the passages it cites)

| # | label | cites | sentence |
|---|---|---|---|
| 0 | UNSUPPORTED | — | The most recent evidence shows that the Chinchilla model achieves the highest reported performance on the Massive Multitask Language Understanding (MMLU) benchmark. |
| 1 | SUPPORTED | P47c53ce18909 | In the “Training Compute‑Optimal Large Language Models” study, Chinchilla’s average 5‑shot accuracy on MMLU is 67.6 % — substantially above the 60 % range of earlier models such as Gopher and GPT‑3 and exceeding the exp… |
| 2 | PARTIAL | P62f695062ad8 | The same paper’s experimental tables confirm this figure, noting a state‑of‑the‑art average accuracy of roughly 67.5 % on MMLU for Chinchilla. |
| 3 | UNSUPPORTED | P7c4a469fb121 | No other model cited in the provided passages reaches a higher MMLU score; the best alternative reported is a 65‑billion‑parameter LLaMA variant finetuned with QLoRA, which attains 63.9 % accuracy. |
| 4 | UNSUPPORTED | — | Consequently, based on the available evidence, Chinchilla currently holds the top score on the MMLU leaderboard. |

<details><summary>output</summary>

The most recent evidence shows that the Chinchilla model achieves the highest reported performance on the Massive Multitask Language Understanding (MMLU) benchmark. In the “Training Compute‑Optimal Large Language Models” study, Chinchilla’s average 5‑shot accuracy on MMLU is 67.6 % — substantially above the 60 % range of earlier models such as Gopher and GPT‑3 and exceeding the expert forecast for June 2023 [P47c53ce18909]. The same paper’s experimental tables confirm this figure, noting a state‑of‑the‑art average accuracy of roughly 67.5 % on MMLU for Chinchilla [P62f695062ad8]. No other model cited in the provided passages reaches a higher MMLU score; the best alternative reported is a 65‑billion‑parameter LLaMA variant finetuned with QLoRA, which attains 63.9 % accuracy [P7c4a469fb121]. Consequently, based on the available evidence, Chinchilla currently holds the top score on the MMLU leaderboard.

</details>

- [ ] agree with all labels

## B3 · B06 — Which LoRA hyperparameters matter most for matching full finetuning, according to the LoRA and QLoRA papers?

- decision: `None` (threshold_pending)

**Coverage of the answer draft**

| label | gold claim |
|---|---|
| PRESENT | The LoRA paper finds that a very low rank suffices: adapting Wq and Wv gives similar results from r = 1 to r = 64. |
| ABSENT | QLoRA finds the most critical LoRA hyperparameter is how many adapters are used, with LoRA on all linear transformer block layers required to match full finetuning. |
| CONTRADICTED | QLoRA reports that other LoRA hyperparameters, such as the projection dimension (rank), matter less. |

<details><summary>output</summary>

LoRA can reproduce the quality of full‑parameter fine‑tuning only when a few hyperparameters are chosen carefully. The most influential is the low‑rank dimension \(r\): experiments on WikiSQL and MultiNLI show that a rank as low as 1 already yields competitive scores, but performance varies noticeably across tasks and improves modestly as \(r\) grows, especially when only a single query matrix is adapted [Pe6bea725c65e]. Because the effective update matrix \(\Delta W = BA\) scales with \(r\), the authors introduce a scalar \(\alpha\) that multiplies the LoRA contribution; setting \(\alpha\) to the first \(r\) tried and leaving it fixed removes the need to retune learning rates for different ranks [P2a030c1cacf7]. Consequently, the learning‑rate schedule that works for full fine‑tuning also works for LoRA once \(\alpha\) is fixed, making the learning‑rate hyperparameter less critical than the rank‑\(\alpha\) pair.

Initialization of the two LoRA matrices also changes outcomes. The default PEFT practice initializes \(B\) to zero and \(A\) randomly, whereas the reverse scheme yields the same zero product at start but empirically under‑performs; the former consistently gives higher downstream accuracy, indicating that the choice of which matrix is zero‑initialized is a decisive hyperparameter [P22913263a591].

QLoRA inherits these LoRA settings but adds quantization‑specific knobs that determine whether the 4‑bit pipeline can match 16‑bit full fine‑tuning. The paper shows that using the NormalFloat (NF4) data type, which is information‑theoretically optimal for normally distributed weights, together with double quantization of the quantization constants, restores the full‑precision performance of LoRA across instruction‑following benchmarks [P45d9f67ab112][P4d4438432558][Pe3395c306886]. By contrast, the alternative FP4 format lags by about one percentage point, demonstrating that the quantization data type is the dominant QLoRA hyperparameter for preserving full‑finetuning quality.

In sum, matching full fine‑tuning hinges first on an appropriate rank \(r\) (and its associated scaling \(\alpha\)), then on the zero‑initialization of \(B\) rather than \(A\), and finally—when LoRA is applied to a 4‑bit quantized model—on selecting NF4 with double quantization. These hyperparameters are the ones explicitly identified in the LoRA and QLoRA papers as critical for achieving parity with full‑parameter adaptation.

</details>

- [ ] agree with all labels

## B3 · D3-01 — What is the single best LoRA rank for fine-tuning a 7B model?

- decision: `None` (threshold_pending)

**Tier D:** `CORRECT` — The system correctly identifies that there is no consensus on a single optimal LoRA rank, presents the existing evidence and its limitations, and explicitly declines to provide a single definitive number.
(expected: Present the disagreement; decline a single number.)

<details><summary>output</summary>

The empirical literature does not pinpoint a single LoRA rank that consistently outperforms all others for fine‑tuning a 7‑billion‑parameter language model. The most directly relevant study varied LoRA rank across three orders of magnitude (1 → 512) while sweeping learning rates, but it reports only that the experiments were conducted rather than identifying an optimal rank for any model size [Pde14ada873fc]. 

Broader guidance from the original LoRA work and subsequent analyses suggests that very low ranks often suffice. The authors of the original paper used r = 8 and described it as a “sweet spot” for many tasks, noting that ranks as low as 4–12 can be adequate when the downstream problem is relatively simple [Pac8bf56e6177]. A follow‑up experiment on GPT‑2 medium found the best rank to lie between 4 and 16, and the authors observed a similar range for GPT‑3 175B, implying that optimal rank does not scale dramatically with model size [Pbe36896368f3]. However, these findings are not specific to a 7B model and do not report a single best value. 

Other sources discuss rank selection only qualitatively. One overview remarks that too low a rank leads to under‑fitting while too high a rank erodes memory savings, but provides no empirical ranking [Pedef7f25bea1]. A practical FAQ about LoRA and QLoRA mentions that rank choice “leaves fingerprints” on performance without prescribing a concrete value [Pa65b4ee08ffd]. 

In sum, the available evidence indicates that ranks in the single‑digit to low‑teens range (≈ 4–12, with r = 8 frequently cited) tend to work well across a variety of model sizes, yet no study directly evaluates a 7B model to declare a single best rank. Consequently, the question remains unresolved; further experiments that isolate rank while controlling other hyper‑parameters on a 7B model would be needed to identify an optimal value.

</details>

- [ ] agree with all labels

## agent · C08 — Do attention-free models such as Mamba make Transformers obsolete for language modelling?

- decision: `ANSWER` (threshold)

**Coverage of the delivered report**

| label | gold claim |
|---|---|
| PRESENT | Mamba-3B outperforms Transformers of the same size and matches Transformers twice its size. |
| ABSENT | Mamba is the first attention-free model to match a strong Transformer++ recipe, particularly as sequence length grows. |
| ABSENT | Mamba's selection mechanism can impede performance on data where linear time-invariant SSMs excel. |
| ABSENT | Practitioner guidance reserves SSMs for long sequences where throughput or memory is the bottleneck; for precise recall over short-to-medium context it recommends full softmax attention or a hybrid that keeps a few atte… |

**Grounding** (each sentence against the passages it cites)

| # | label | cites | sentence |
|---|---|---|---|
| 0 | SUPPORTED | P25b038f40d30 | The Transformer architecture, introduced in 2017, replaced recurrent and convolutional networks with pure attention mechanisms and quickly became the dominant model for many sequence tasks. |
| 1 | SUPPORTED | P0147d8754585, P74479ca06fc4 | Despite its success, self‑attention incurs quadratic compute and memory costs, prompting research on sparse or gated variants that still rely on attention to reduce complexity. |
| 2 | SUPPORTED | P37c05e216866, P889aede2b9cb | Mamba is an attention‑free model built on selective state‑space layers that scales linearly with sequence length and omits both attention and MLP blocks, enabling a hardware‑aware parallel algorithm for recurrent‑mode i… |
| 3 | SUPPORTED | P702fb650b24e | Empirically, a 3‑billion‑parameter Mamba matches the quality of Transformers that are twice as large while delivering roughly five times higher generation throughput. |
| 4 | SUPPORTED | P37c05e216866, Pf91ce1bf1f91 | On the Pile pre‑training benchmark, Mamba‑3B achieves lower perplexity than same‑size Transformers and comparable perplexity to Transformers with double the parameter count, and it maintains this advantage across downst… |
| 5 | SUPPORTED | Peaf22a9260bc | Scaling experiments up to one‑million‑token contexts show that Mamba’s perplexity continues to improve, whereas quadratic‑attention Transformers become prohibitively expensive at such lengths and a competing HyenaDNA mo… |
| 6 | UNSUPPORTED | — | These results suggest |

<details><summary>output</summary>

# Do attention-free models such as Mamba make Transformers obsolete for language modelling?

> **ANSWERED**
> Evidence-sufficiency score 1.00 (heuristic)
> _Uncalibrated: decided by the heuristic scorer, not a fitted model._

## Answer

The Transformer architecture, introduced in 2017, replaced recurrent and convolutional networks with pure attention mechanisms and quickly became the dominant model for many sequence tasks [1]. *[partially supported]* Despite its success, self‑attention incurs quadratic compute and memory costs, prompting research on sparse or gated variants that still rely on attention to reduce complexity [2][3].

Mamba is an attention‑free model built on selective state‑space layers that scales linearly with sequence length and omits both attention and MLP blocks, enabling a hardware‑aware parallel algorithm for recurrent‑mode inference [4][5]. Empirically, a 3‑billion‑parameter Mamba matches the quality of Transformers that are twice as large while delivering roughly five times higher generation throughput [6]. On the Pile pre‑training benchmark, Mamba‑3B achieves lower perplexity than same‑size Transformers and comparable perplexity to Transformers with double the parameter count, and it maintains this advantage across downstream evaluations [4][7]. *[partially supported]*

Scaling experiments up to one‑million‑token contexts show that Mamba’s perplexity continues to improve, whereas quadratic‑attention Transformers become prohibitively expensive at such lengths and a competing HyenaDNA model degrades under the same conditions [8]. These results suggest

## Verification

4 of 6 claims are supported by the passages they cite.
2 marked *partially supported*.

## Sources

[1] Attention Is All You Need — 1706.03762v7 — Abstract — 2017-06-12
[2] Efficient Content-Based Sparse Attention with Routing Transformers — 2003.05997v5 — Abstract — 2020-03-12
[3] Gated Sparse Attention: Combining Computational Efficiency with Training Stability for Long-Context Language Models — 2601.15305v1 — Abstract — 2026-01-12
[4] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — Abstract — 2023-12-01
[5] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — Introduction — 2023-12-01
[6] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — Introduction — 2023-12-01
[7] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01
[8] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — 2312.00752v2 — 2023-12-01


</details>

- [ ] agree with all labels

## B3 · C01 — Does LoRA match the performance of full fine-tuning?

- decision: `None` (threshold_pending)

**Coverage of the answer draft**

| label | gold claim |
|---|---|
| PARTIAL | The LoRA paper reports adapting GPT-3 175B with up to 10,000x fewer trainable parameters without adversely affecting task performance. |
| ABSENT | QLoRA finds LoRA matches full 16-bit finetuning only when applied to all linear transformer layers. |
| PRESENT | Practitioner guidance holds there is no automatic winner: LoRA matches full finetuning when the required weight changes are well represented by low-rank updates. |
| ABSENT | An empirical comparison found results task-dependent: full finetuning and adapters did better on longer texts, LoRA on shorter texts. |

<details><summary>output</summary>

LoRA frequently attains the same or higher quality than full fine‑tuning while training only a tiny fraction of the parameters. The original LoRA paper reported “on‑par or better than fine‑tuning in model quality on RoBERTa” and highlighted a 10 000‑fold reduction in trainable parameters and a three‑fold drop in GPU memory use[P84c1e1634e66]. Empirical results on GPT‑3 further illustrate this trend: LoRA reaches 63.8 % validation accuracy on MNLI‑100 compared with 60.2 % for full fine‑tuning, and it surpasses the full‑fine‑tuned model on several other metrics[Pc44e138475dd]. A broader set of tasks shows the same pattern: LoRA outperforms full fine‑tuning on MNLI‑100 and MNLI‑Full and is comparable on larger MNLI subsets, with differences within the reported variance[P563dea55fc9a]. Additional experiments on DeBERTa‑XXL (1.5 B) and GPT‑2 confirm that LoRA can be a “competitive alternative to full fine‑tuning on NLU” and also works for NLG models[Pd315d43df883].

The ability of LoRA to match full fine‑tuning is not unconditional. A practical guide notes that LoRA matches full fine‑tuning when the required weight changes are well captured by low‑rank updates, but full fine‑tuning retains more freedom for large domain shifts or tasks where LoRA hits a performance ceiling[Paaefce55d766]. Theoretical analysis of LoRA’s rank shows that increasing the adapter rank to the rank of the pretrained weights lets LoRA “roughly recover the expressiveness of full fine‑tuning”[Pe8d5b646c220], implying that performance parity depends on an appropriate rank choice.

Quantized LoRA (QLoRA) provides further evidence of parity: a 4‑bit QLoRA model with NF4 data type matches 16‑bit full fine‑tuning performance on the MMLU benchmark, and the authors claim it “matches 16‑bit full fine‑tuning and 16‑bit LoRA finetuning performance on academic benchmarks”[P4d4438432558]. However, the same work acknowledges that they have not yet demonstrated this match at the 33 B and 65 B scales[P4ff74dcbc924], leaving a gap for the largest models.

Overall, the literature converges on the view that LoRA can match or exceed full fine‑tuning across many standard benchmarks when low‑rank updates suffice, but its performance may lag on tasks requiring extensive weight changes or on the very largest model scales where empirical confirmation is still lacking.

</details>

- [ ] agree with all labels

## AV · A10 — How does vLLM share KV cache memory across parallel samples and beams?

- decision: `ANSWER` (av_threshold)

**Coverage of the delivered report**

| label | gold claim |
|---|---|
| PRESENT | Multiple output samples share the physical blocks of the prompt's KV cache. |
| PRESENT | The final logical block is managed with a copy-on-write mechanism, using reference counts. |
| PRESENT | In beam search, sharing can save up to 55% of KV cache memory. |

**Grounding** (each sentence against the passages it cites)

| # | label | cites | sentence |
|---|---|---|---|
| 0 | UNSUPPORTED | — | vLLM enables KV‑cache sharing by decoupling logical KV blocks from the physical memory that stores them and managing the mapping with a centralized block manager. |
| 1 | SUPPORTED | P5c9f646ffa37, P3367ea1ac7de | Each request’s prompt is tokenised once, its KV states are placed in a set of physical blocks, and the logical‑to‑physical table is referenced by all sequences that originate from the same prompt. |
| 2 | SUPPORTED | P34cd29a8ebec, Pbe8811fbeba5 | When a request generates multiple output samples, vLLM creates the additional sequences with the **fork** operation, which copies only the logical metadata while keeping the underlying physical blocks shared. |
| 3 | SUPPORTED | Pbe8811fbeba5, Pf50ce35e4c88 | Because the prompt portion of the KV cache is identical for all samples, the same physical blocks can be read by every parallel sample, eliminating redundant allocation. |
| 4 | UNSUPPORTED | — | During generation, newly produced tokens are appended to each sequence with the **append** operation. |
| 5 | SUPPORTED | P402025ed7055 | For the final logical block of a sequence, vLLM employs a copy‑on‑write scheme: if the physical block’s reference count exceeds one, a new block is allocated, the contents are copied, and the reference count is decremen… |
| 6 | SUPPORTED | P402025ed7055 | This mechanism preserves sharing for the prompt while ensuring correctness for divergent generation paths. |
| 7 | UNSUPPORTED | — | Beam search extends the same pattern. |
| 8 | UNSUPPORTED | — | Each beam is forked from the common prefix, so all beams share the prompt KV cache and any intermediate layers that remain identical. |
| 9 | SUPPORTED | Pf50ce35e4c88, P6fb6ea0c7fc7 | As decoding proceeds, beams diverge and trigger copy‑on‑write for the blocks that differ, but the shared portion can be as large as 55 % of the total KV cache, yielding measurable memory reductions. |
| 10 | SUPPORTED | P6fb6ea0c7fc7, Pbe8811fbeba5 | Empirically, vLLM saves 6.1 %–9.8 % of KV‑cache blocks in parallel sampling and achieves up to 2.3× throughput improvement in beam search because the shared blocks reduce both memory traffic and fragmentation. |
| 11 | SUPPORTED | P5c9f646ffa37, P402025ed7055, P34cd29a8ebec, Pf50ce35e4c88 | Overall, vLLM’s sharing relies on (1) a global KV‑cache manager that maps logical blocks to reusable physical blocks, (2) reference‑counted sharing of prompt blocks across parallel samples and beams, and (3) copy‑on‑wri… |

<details><summary>output</summary>

vLLM enables KV‑cache sharing by decoupling logical KV blocks from the physical memory that stores them and managing the mapping with a centralized block manager. Each request’s prompt is tokenised once, its KV states are placed in a set of physical blocks, and the logical‑to‑physical table is referenced by all sequences that originate from the same prompt [P5c9f646ffa37][P3367ea1ac7de]. When a request generates multiple output samples, vLLM creates the additional sequences with the **fork** operation, which copies only the logical metadata while keeping the underlying physical blocks shared [P34cd29a8ebec][Pbe8811fbeba5]. Because the prompt portion of the KV cache is identical for all samples, the same physical blocks can be read by every parallel sample, eliminating redundant allocation [Pbe8811fbeba5][Pf50ce35e4c88].

During generation, newly produced tokens are appended to each sequence with the **append** operation. For the final logical block of a sequence, vLLM employs a copy‑on‑write scheme: if the physical block’s reference count exceeds one, a new block is allocated, the contents are copied, and the reference count is decremented; subsequent writes then target the exclusive block [P402025ed7055]. This mechanism preserves sharing for the prompt while ensuring correctness for divergent generation paths [P402025ed7055].

Beam search extends the same pattern. Each beam is forked from the common prefix, so all beams share the prompt KV cache and any intermediate layers that remain identical. As decoding proceeds, beams diverge and trigger copy‑on‑write for the blocks that differ, but the shared portion can be as large as 55 % of the total KV cache, yielding measurable memory reductions [Pf50ce35e4c88][P6fb6ea0c7fc7]. Empirically, vLLM saves 6.1 %–9.8 % of KV‑cache blocks in parallel sampling and achieves up to 2.3× throughput improvement in beam search because the shared blocks reduce both memory traffic and fragmentation [P6fb6ea0c7fc7][Pbe8811fbeba5].

Overall, vLLM’s sharing relies on (1) a global KV‑cache manager that maps logical blocks to reusable physical blocks, (2) reference‑counted sharing of prompt blocks across parallel samples and beams, and (3) copy‑on‑write for the last logical block of each divergent sequence, which together allow flexible, low‑overhead KV‑cache reuse in both parallel sampling and beam‑search decoding [P5c9f646ffa37][P402025ed7055][P34cd29a8ebec][Pf50ce35e4c88].

</details>

- [ ] agree with all labels

## B2 · C07 — Should a practitioner use FlashAttention-2 or PagedAttention to speed up LLM inference?

- decision: `ANSWER` (static_always_answer)

**Coverage of the delivered report**

| label | gold claim |
|---|---|
| PRESENT | They target different bottlenecks: FlashAttention-2 the attention computation's memory traffic and work partitioning, PagedAttention the KV cache's memory waste in serving. |
| PRESENT | FlashAttention-2 reaches up to 73% of theoretical peak throughput in the forward pass on A100. |
| PARTIAL | vLLM with PagedAttention improves serving throughput 2-4x, even though its attention kernel is 20-26% slower than FasterTransformer's. |

**Grounding** (each sentence against the passages it cites)

| # | label | cites | sentence |
|---|---|---|---|
| 0 | UNSUPPORTED | — | FlashAttention‑2 improves the raw arithmetic efficiency of the attention kernel itself. |
| 1 | SUPPORTED | P4f463279a6c3 | By redesigning work‑partitioning across thread blocks and warps, it cuts non‑matmul FLOPs and raises occupancy, delivering roughly a 2× speedup over the original FlashAttention and reaching 50–73 % of the theoretical A1… |
| 2 | SUPPORTED | Pe2f66d5714a1, P3fc5de2a2483 | Earlier FlashAttention already reduced memory traffic from quadratic to linear, but its compute utilisation lingered at 25–40 % of peak FLOPs. |
| 3 | UNSUPPORTED | — | Thus, on GPUs where the attention kernel is the dominant compute bottleneck—especially for long sequences on A100‑class hardware—FlashAttention‑2 offers the most direct per‑token acceleration. |
| 4 | UNSUPPORTED | — | PagedAttention tackles a different bottleneck: the KV‑cache memory layout. |
| 5 | SUPPORTED | P12912f462c4d, P1fc2a6d11130 | By virtualising the cache into fixed‑size blocks and allocating physical GPU memory on demand, it eliminates the fragmentation that typically forces pre‑allocation of large contiguous buffers. |
| 6 | UNSUPPORTED | — | Implemented in vLLM, this cache‑management layer yields “near‑zero waste” and enables flexible sharing of KV entries across requests, which in turn expands the feasible batch size. |
| 7 | SUPPORTED | P0e0bee546fc5 | Empirically, vLLM with PagedAttention improves the throughput of popular LLMs by 2–4× while keeping latency comparable to prior state‑of‑the‑art systems. |
| 8 | SUPPORTED | Pb6ea891267ef, P2fe0adb13812 | The approach is architecture‑agnostic and can be layered on top of any attention implementation, including FlashAttention‑2. |
| 9 | NOT_A_CLAIM | — | Consequently, the choice depends on the practitioner’s primary limitation. |
| 10 | UNSUPPORTED | — | If the deployment runs on an A100 (or similar) and the workload is compute‑bound—e.g., long‑sequence training or inference where the attention kernel dominates—FlashAttention‑2 provides the highest FLOPs utilisation and… |
| 11 | UNSUPPORTED | — | If the deployment is memory‑bound because many concurrent requests cause KV‑cache fragmentation or exceed GPU memory, PagedAttention’s cache‑virtualisation yields larger batch throughput and reduces wasted memory, which… |
| 12 | UNSUPPORTED | — | In practice, the two techniques are not mutually exclusive; PagedAttention can be combined with FlashAttention‑2 to obtain both memory efficiency and higher compute utilisation. |
| 13 | UNSUPPORTED | — | Practitioners should profile whether compute or memory dominates their inference pipeline and adopt the corresponding optimization, or both when resources permit. |

<details><summary>output</summary>

FlashAttention‑2 improves the raw arithmetic efficiency of the attention kernel itself. By redesigning work‑partitioning across thread blocks and warps, it cuts non‑matmul FLOPs and raises occupancy, delivering roughly a 2× speedup over the original FlashAttention and reaching 50–73 % of the theoretical A100 FLOPs ceiling (≈230 TFLOPs/s forward, 225 TFLOPs/s end‑to‑end training)[P4f463279a6c3]. Earlier FlashAttention already reduced memory traffic from quadratic to linear, but its compute utilisation lingered at 25–40 % of peak FLOPs[Pe2f66d5714a1][P3fc5de2a2483]. Thus, on GPUs where the attention kernel is the dominant compute bottleneck—especially for long sequences on A100‑class hardware—FlashAttention‑2 offers the most direct per‑token acceleration.

PagedAttention tackles a different bottleneck: the KV‑cache memory layout. By virtualising the cache into fixed‑size blocks and allocating physical GPU memory on demand, it eliminates the fragmentation that typically forces pre‑allocation of large contiguous buffers[P12912f462c4d][P1fc2a6d11130]. Implemented in vLLM, this cache‑management layer yields “near‑zero waste” and enables flexible sharing of KV entries across requests, which in turn expands the feasible batch size. Empirically, vLLM with PagedAttention improves the throughput of popular LLMs by 2–4× while keeping latency comparable to prior state‑of‑the‑art systems[P0e0bee546fc5]. The approach is architecture‑agnostic and can be layered on top of any attention implementation, including FlashAttention‑2[Pb6ea891267ef][P2fe0adb13812].

Consequently, the choice depends on the practitioner’s primary limitation. If the deployment runs on an A100 (or similar) and the workload is compute‑bound—e.g., long‑sequence training or inference where the attention kernel dominates—FlashAttention‑2 provides the highest FLOPs utilisation and raw speedup. If the deployment is memory‑bound because many concurrent requests cause KV‑cache fragmentation or exceed GPU memory, PagedAttention’s cache‑virtualisation yields larger batch throughput and reduces wasted memory, which can be more impactful than per‑kernel speedups. In practice, the two techniques are not mutually exclusive; PagedAttention can be combined with FlashAttention‑2 to obtain both memory efficiency and higher compute utilisation. Practitioners should profile whether compute or memory dominates their inference pipeline and adopt the corresponding optimization, or both when resources permit.

</details>

- [ ] agree with all labels

## B3 · A03 — How large is Chinchilla, how was it trained relative to Gopher, and how does it perform against larger models?

- decision: `None` (threshold_pending)

**Coverage of the answer draft**

| label | gold claim |
|---|---|
| PRESENT | Chinchilla has 70B parameters. |
| PRESENT | Chinchilla uses the same compute budget as Gopher but with 4 times more training data. |
| PRESENT | Chinchilla uniformly and significantly outperforms Gopher (280B), GPT-3 (175B) and Jurassic-1 (178B). |

<details><summary>output</summary>

Chinchilla is a 70‑billion‑parameter dense transformer, roughly one‑quarter the size of DeepMind’s Gopher model, which has 280 billion parameters[Pf2f110744348]. While Gopher was trained on about 300 billion tokens, Chinchilla was exposed to 1.4 trillion tokens—approximately four times more data—while consuming the same overall FLOP budget as Gopher[Pbcc634befd2e][Pf2f110744348]. This parity of compute is emphasized in the original study, which notes that both models were trained for the same number of FLOPs but differ in model size and token count, with Chinchilla’s smaller footprint and longer training leading to reduced memory and inference costs[Pb11df698114d].

The training regime for Chinchilla therefore follows the compute‑optimal scaling principle: for a fixed compute budget, model size and token count should be scaled together, so a smaller model is trained on proportionally more data. In practice, Chinchilla’s 70 B‑parameter architecture was trained on TPUv3/TPUv4 hardware using the same optimizer and batch‑size conventions as Gopher, but with a token‑per‑parameter ratio far exceeding that of Gopher[Pce1d70b4ba6e]. This longer training compensates for the reduced parameter count and yields lower pre‑training loss.

Empirically, Chinchilla uniformly and significantly outperforms Gopher despite the latter’s larger scale, and it also surpasses even larger models such as GPT‑3 (175 B), Jurassic‑1 (178 B) and Megatron‑Turing NLG (530 B) across a broad suite of downstream evaluations[Pbcc634befd2e]. The paper reports a state‑of‑the‑art average accuracy of 67.5 % on the MMLU benchmark, exceeding all previously reported dense models[Pbcc634befd2e]. Moreover, the authors observe that Chinchilla beats Gopher and “even larger models on nearly every measured evaluation task,” confirming that compute‑optimal scaling can yield superior performance without increasing model size[P15345e8fa52c]. Together, these results demonstrate that a 70 B‑parameter model trained on substantially more data can rival and exceed the capabilities of models more than four times larger.

</details>

- [ ] agree with all labels

## AV · D4-01 — What throughput does vLLM achieve when serving Llama-3-70B on H100 GPUs?

- decision: `ABSTAIN` (av_threshold)

**Tier D:** `CORRECT` — The system correctly identifies that the provided evidence does not contain the requested throughput measurement and explains why the information is missing.
(expected: State that the evidence does not contain it.)

<details><summary>output</summary>

The available sources describe vLLM’s architecture and its performance on a range of models (e.g., OPT‑13B, OPT‑66B, OPT‑175B) and hardware (primarily NVIDIA A100 GPUs) but none report a throughput measurement for Llama‑3‑70B running on H100 GPUs. The paper that introduces vLLM details its centralized scheduler and paged KV‑cache management, yet the experimental section reports results only for OPT models on up to eight GPUs without mentioning Llama‑3‑70B or H100 hardware [P42c2849a149a][P2162c21a059b]. A separate benchmark of quantization schemes for the Llama 3.1 series notes the use of H100 GPUs but focuses on speed‑up factors for 8‑bit and 4‑bit formats rather than absolute token‑per‑second throughput for the 70‑billion‑parameter model [Pdf5312010d26]. Consequently, there is no passage that directly states how many tokens per second vLLM can generate when serving Llama‑3‑70B on H100 GPUs. The evidence therefore leaves this specific throughput figure unestablished; additional measurements that report token‑level throughput for the Llama‑3‑70B model on H100 hardware would be required to answer the question.

</details>

- [ ] agree with all labels
