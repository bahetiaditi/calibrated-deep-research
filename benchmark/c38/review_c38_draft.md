# C38.1 — draft test questions for review

72 new questions for the **test** split: 15 A, 15 B, 12 C, 30 D (8 D1 false premise, 7 D2 underspecified, 7 D3 no single answer, 8 D4 not in the corpus). With the 24 test questions already frozen, the test split becomes **96**. Calibration is unchanged.

| topic | A | B | C | D |
|---|---|---|---|---|
| RAG | 2 | 2 | 2 | 5 |
| FlashAttention-2 | 1 | 1 | 0 | 3 |
| Transformer | 2 | 3 | 1 | 3 |
| vLLM | 2 | 0 | 1 | 4 |
| Chinchilla | 2 | 0 | 1 | 2 |
| Mamba | 2 | 2 | 1 | 3 |
| LoRA | 2 | 1 | 0 | 4 |
| QLoRA | 2 | 0 | 1 | 3 |
| cross-paper | 0 | 6 | 5 | 3 |

Written from the frozen corpus only; no configuration has been run on any of them. Draft ids (`rag-A1`, `x-B3`, …) are temporary; final ids are assigned at the freeze.

Under each claim is the sentence from each cited passage that shares the most words with it — check that it actually supports the claim.

**How to review:** tick `[x]` to accept. To change something, write it on the line below the item, starting with `>` (e.g. `> drop claim 3`, `> reword: …`, `> reject question`). Reject freely: a weak question costs the test set more than a missing one.

**Already removed while drafting:** questions too close to a calibration item or a retrieval-tuning sub-question (heads count, a PagedAttention contiguity premise, a "What X did they use?" template), and one claim that overstated QLoRA's evidence at 65B.

## ch-A1 (Tier A) — What three approaches did the Chinchilla authors use to estimate how to split compute between model size and training tokens, and did they agree?

- [ ] **1.** Approach 1 fixes model sizes (70M to 10B), varies training length, and takes the envelope of minimal loss per FLOP.
    - `P37530dd58997` 2203.15556: "From these curves, we extracted the envelope of minimal loss per FLOP, and we used these points to estimate the optimal model size (center) for a given compute budget and the optimal number of training tokens (right)."

- [ ] **2.** Approach 2 uses IsoFLOP profiles: model size is varied for nine fixed training-FLOP budgets.
    - `P6327f46ef275` 2203.15556: "In our second approach we vary the model size5 for a ﬁxed set of 9 diﬀerent training FLOP counts6 (ranging from6 1018 to 3 1021 FLOPs), and consider the ﬁnal training loss for each point7."

- [ ] **3.** Approach 3 fits a parametric loss function L(N, D) = E + A/N^alpha + B/D^beta.
    - `P0fbc8dc860f2` 2203.15556: "Lastly, we model all ﬁnal losses from experiments in Approach 1 & 2 as a parametric function of model parameter count and the number of seen tokens."

- [ ] **4.** All three suggest increasing model size and training data in approximately equal proportions as compute grows; the third predicts even smaller optimal models at larger budgets.
    - `Pec68fe117f66` 2203.15556: "All three approaches suggest that as compute budget increases, model size and the amount of training data should be increased in approximately equal proportions."

## ch-A2 (Tier A) — How did the learning-rate schedule affect the Chinchilla scaling analysis?

- [ ] **1.** Chinchilla sets the cosine learning-rate cycle length to match the number of training tokens or steps.
    - `P46bda712651f` 2203.15556: "7We set the cosine schedule length to match the number of tokens, which is optimal according to the analysis presented in Appendix B."
    - `P9e8edbb54622` 2203.15556: "(2021)).9 We ﬁnd that setting the cosine cycle length too much longer than the target number of training steps results in sub-optimally trained models, as shown in Figure A1."

- [ ] **2.** When the cosine cycle overshoots the number of training steps by more than 25%, performance is noticeably degraded.
    - `P070f7a81f745` 2203.15556: "We ﬁnd that when the cosine cycle overshoots the number of training steps by more than 25%, performance is noticeably degraded—see Figure A1.10 We use Gaussian smoothing with a window length of 10 steps to smooth the training curve."

- [ ] **3.** Using intermediate losses from a fixed schedule (to 130B tokens) underestimates the effectiveness of training on less data, which contributed to the conclusion that model size should grow faster than data.
    - `Pf3481f6f16bd` 2203.15556: "Using these intermediate losses results in underestimating the eﬀectiveness of training models on less data than 130B tokens, and eventually contributes to the conclusion that model size should increase faster than training data size as compute budget increases."

## fa-A1 (Tier A) — Why are non-matmul FLOPs so costly on an A100, and what two changes does FlashAttention-2 make to the online softmax to reduce them?

- [ ] **1.** An A100 has a peak of 312 TFLOPs/s for FP16/BF16 matmul but only 19.5 TFLOPs/s for non-matmul FP32, so each non-matmul FLOP is about 16 times more expensive.
    - `P124feb145197` 2307.08691: "As an example, the A100 GPU has a max theoretical throughput of 312 TFLOPs/s of FP16/BF16 matmul, but only 19.5 TFLOPs/s of non-matmul FP32."

- [ ] **2.** FlashAttention-2 keeps an un-scaled version of the output and rescales it only once, at the end of the loop, instead of rescaling at every step.
    - `Pb26d7c6406e6` 2307.08691: "Only at the every end of the loop do we scale the final˜O(last) by diag(ℓ(last))−1 to get the right output."

- [ ] **3.** For the backward pass it stores only the logsumexp, rather than both the row-wise max and the sum of exponentials.
    - `Pb26d7c6406e6` 2307.08691: "We do not have to save both the max𝑚(𝑗) and the sum of exponentialsℓ(𝑗) for the backward pass."
    - `P84f4595ec3da` 2307.08691: "We make a minor tweak to only use the row-wise logsumexp𝐿 instead of both the row-wise max and row-wise sum of exponentials in the softmax."

## l-A1 (Tier A) — What did the LoRA authors find about how the learned update ΔW relates to the pretrained weights W?

- [ ] **1.** ΔW does not contain the top singular directions of W: the similarity between the top directions of ΔW and the top 10% of W barely exceeds 0.2.
    - `Pb7035fdfd2b4` 2106.09685: "Note again that ∆W does not contain the top singular directions ofW , since the similarity between the top 4 directions in ∆W and the top-10% of those inW barely exceeds 0.2."

- [ ] **2.** ΔW amplifies directions that are important for the task but not emphasised in W.
    - `P18b553bd89cb` 2106.09685: "∆Wq ampliﬁes directions that are important but not emphasized in W ."
    - `Pb7035fdfd2b4` 2106.09685: "Note again that ∆W does not contain the top singular directions ofW , since the similarity between the top 4 directions in ∆W and the top-10% of those inW barely exceeds 0.2."

- [ ] **3.** For r = 4, the amplification factor is about 20.
    - `Pe2a65f738c2f` 2106.09685: "As shown in Section 7.3, forr = 4, this ampliﬁcation factor is as large as 20."
    - `Pd26d1eb05f5d` 2106.09685: "In contrast, those directions in the rank-4 version of ∆W (corresponding tor = 4) are ampliﬁed by a much larger factor 20."

## l-A2 (Tier A) — What practical savings and limitations does the LoRA paper report for training and deploying GPT-3 175B?

- [ ] **1.** LoRA reduces VRAM consumption during training of GPT-3 175B from 1.2TB to 350GB.
    - `P1da7c92076c5` 2106.09685: "On GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to 350GB."

- [ ] **2.** With r = 4 and only the query and value projections adapted, the checkpoint shrinks from 350GB to 35MB, roughly 10,000 times smaller.
    - `P1da7c92076c5` 2106.09685: "Withr = 4 and only the query and value projection matrices being adapted, the checkpoint size is reduced by roughly 10,000× (from 350GB to 35MB) 4."

- [ ] **3.** Training is about 25% faster than full fine-tuning on GPT-3 175B.
    - `Pe09a41a5a3a5` 2106.09685: "We also observe a 25% speedup during training on GPT-3 175B compared to full ﬁne-tuning 5 as we do not need to calculate the gradient for the vast majority of the parameters."

- [ ] **4.** If A and B are merged into W, it is not straightforward to batch inputs for different tasks in a single forward pass.
    - `Pe09a41a5a3a5` 2106.09685: "For example, it is not straightforward to batch inputs to different tasks with differentA andB in a single forward pass, if one chooses to absorbA andB intoW to eliminate additional inference latency."

## m-A1 (Tier A) — How does Mamba perform on audio and genomics data?

- [ ] **1.** On the SC09 speech-generation benchmark, a small Mamba model outperforms state-of-the-art, much larger GAN- and diffusion-based models.
    - `Pf6a0a32a5ac7` 2312.00752: "A small Mamba model outperforms the state-of-the-art (and much larger) GANand diffusion- based models."

- [ ] **2.** Mamba reduces FID on a challenging speech generation dataset by more than half.
    - `Pea39ebcf9bf0` 2312.00752: "reducing FID on a challenging speech generation dataset by more than half)."

- [ ] **3.** In DNA pretraining, Mamba scales better with model size than both HyenaDNA and Transformer++.
    - `P29ef36493590` 2312.00752: "Figure 5 (Left) shows that Mamba’s pretraining perplexity improves smoothly with model size, and that Mamba scales better than both HyenaDNA and Transformer++."

- [ ] **4.** On audio and DNA, Mamba's performance improves with longer context up to million-length sequences.
    - `Pea39ebcf9bf0` 2312.00752: "In both settings, its performance improves with longer context up to million-length sequences ."

## m-A2 (Tier A) — How does Mamba perform on the induction heads task, and how far does it generalise beyond its training length?

- [ ] **1.** Induction heads requires associative recall and copying, such as predicting 'Potter' after seeing 'Harry' again once the bigram 'Harry Potter' has appeared.
    - `P1a5446241ea4` 2312.00752: "It requires models to perform associative recall and copy: for example, if the model has seen a bigram such as “Harry Potter” in the sequence, then the next time “Harry” appears in the same sequence, the model should be able to predict “Potter” by copying from history."

- [ ] **2.** Models were trained on the task at sequence length 256.
    - `P1a5446241ea4` 2312.00752: "We train a 2-layer model on the induction heads task at sequence length 256, with a vocab size of 16, which is comparable to prior work on this task (Dao, Fu, Saab, et al."
    - `Pb2dec2013a0f` 2312.00752: "0000002c/uni0000005d/uni00000049/uni00000052/uni00000045 /uni00000031/uni00000045/uni00000051/uni00000046/uni00000045 /uni00000036/uni00000045/uni00000052/uni00000048/uni00000053/uni00000051 /uni00000038/uni00000056/uni00000045/uni0000004d/uni00000052/uni00000004/uni00000030/uni00000049/uni00000052/uni0000004b/uni00000058/uni0000004c Table 2: (Induction Heads.) Models are trained on sequence lengt"

- [ ] **3.** Mamba solves the task perfectly and generalises to million-length sequences, 4000 times longer than in training, while no other method goes beyond 2 times.
    - `Pc7572f75267b` 2312.00752: "It generalizes perfectly to million-length sequences, or 4000× longer than it saw during training , while no other method goes beyond 2×."

## q-A1 (Tier A) — What does the QLoRA paper find about the relationship between MMLU scores and chatbot benchmark performance?

- [ ] **1.** Finetuning on FLAN v2 does particularly well on MMLU but worst on the Vicuna benchmark.
    - `P990a6ca8a9df` 2305.14314: "Finetuning Llama models on FLAN v2 does particularly well on MMLU, but performs worst on the Vicuna benchmark (similar trends are observed with other models)."

- [ ] **2.** Strong MMLU performance does not imply strong chatbot performance (Vicuna or OA benchmarks), and vice versa.
    - `P990a6ca8a9df` 2305.14314: "This also points to partial orthogonality in current evaluation benchmarks: strong MMLU performance does not imply strong chatbot performance (as measured by Vicuna or OA benchmarks) and vice versa."
    - `P8c0666bcf4c4` 2305.14314: "Second, we show that strong Massive Multitask Language Understanding (MMLU) benchmark performance does not imply strong Vicuna chatbot benchmark performance and vice versa—in other words, dataset suitability matters more than size for a given task."

- [ ] **3.** Dataset suitability matters more than dataset size for a given task.
    - `P8c0666bcf4c4` 2305.14314: "Second, we show that strong Massive Multitask Language Understanding (MMLU) benchmark performance does not imply strong Vicuna chatbot benchmark performance and vice versa—in other words, dataset suitability matters more than size for a given task."

- [ ] **4.** Benchmark performance likely depends on how similar the finetuning data is to the benchmark dataset.
    - `P4ff74dcbc924` 2305.14314: "From the evidence presented, it appears that the performance of these benchmarks likely depends how similar the finetuning data is to the benchmark dataset."
    - `Pc8f1f1ae823d` 2305.14314: "For example, FLAN v2 is similar to MMLU, but dissimilar to chatbot benchmarks and vice versa for the Chip2 dataset and both models score accordingly on the MMLU and Vicuna benchmarks."

## q-A2 (Tier A) — What did the QLoRA authors find when they used GPT-4 to judge chatbot responses instead of human raters?

- [ ] **1.** At the system level, GPT-4 and human rankings agreed moderately (Kendall tau 0.43, Spearman 0.55); at the example level agreement was weaker (Fleiss kappa 0.25).
    - `P2c8e2204d675` 2305.14314: "We note that human and GPT-4 ranking of models on the Vicuna benchmark disagree partially, particularly for Guanaco 7B, but are consistent for most models with a Kendall Tau ofτ = 0.43 and Spearman rank correlation ofr = 0.55 at the system level."

- [ ] **2.** GPT-4 showed strong order effects, giving higher scores to the system that appeared first in its prompt.
    - `P76de56ccd43d` 2305.14314: "For example, we observe strong order effects with GPT-4 assigning higher scores to the system appearing first in its prompt."

- [ ] **3.** GPT-4 rated its own outputs much higher than human raters did (Elo 1348 vs 1176).
    - `P76de56ccd43d` 2305.14314: "In addition, in Table 7, we observe that GPT-4 assigns significantly higher scores to its own outputs compared to human ratings, Elo of 1348 vs 1176, which represent an additional 20% probability of winning against an opponent."

- [ ] **4.** The authors conclude GPT-4 evaluation is a cheap and reasonable alternative to human evaluation.
    - `Pcbd07acd5d7f` 2305.14314: "We provide a detailed analysis of chatbot performance based on both human and GPT-4 evaluations showing that GPT-4 evaluations are a cheap and reasonable alternative to human evaluation."
    - `P2c8e2204d675` 2305.14314: "Overall, this shows a moderate agreement between system-level judgments by GPT-4 and human annotators, and thus that model-based evaluation represents a somewhat reliable alternative to human evaluation."

## rag-A1 (Tier A) — How did the RAG authors test whether swapping the retrieval index updates the model's world knowledge, and what accuracies did they find?

- [ ] **1.** They compared an index built from a December 2016 Wikipedia dump with the December 2018 index, querying the model about 82 world leaders who had changed between those dates.
    - `Pe7fed777ba40` 2005.11401: "To demonstrate, we build an index using the DrQA [5] Wikipedia dump from December 2016 and compare outputs from RAG using this index to the newer index from our main results (December 2018)."
    - `P5758f572a828` 2005.11401: "RAG answers 70% correctly using the 2016 index for 2016 world leaders and 68% using the 2018 index for 2018 world leaders."

- [ ] **2.** With matching index and leaders, RAG answered 70% correctly (2016 index, 2016 leaders) and 68% (2018 index, 2018 leaders).
    - `P5758f572a828` 2005.11401: "RAG answers 70% correctly using the 2016 index for 2016 world leaders and 68% using the 2018 index for 2018 world leaders."

- [ ] **3.** With mismatched indices accuracy was low: 12% with the 2018 index and 2016 leaders, and 4% with the 2016 index and 2018 leaders.
    - `Pd322df20ff9c` 2005.11401: "Accuracy with mismatched indices is low (12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders)."
    - `P5758f572a828` 2005.11401: "Accuracy with mismatched indices is low (12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders)."

## rag-A2 (Tier A) — What retriever and generator does RAG use, and which of their parts are updated during fine-tuning?

- [ ] **1.** The retriever is based on DPR, a bi-encoder with a BERT-base document encoder and a BERT-base query encoder.
    - `P5bd9ede138b1` 2005.11401: "DPR follows a bi-encoder architecture: pη(z|x)∝ exp ( d(z)⊤q(x) ) d(z) = BERTd(z), q(x) = BERTq(x) where d(z) is a dense representation of a document produced by a BERTBASE document encoder [8], and q(x) a query representation produced by a query encoder, also based on BERTBASE."

- [ ] **2.** The generator is BART-large, a pre-trained seq2seq transformer with 400M parameters.
    - `P77e3eba9df5f` 2005.11401: "We use BART-large [32], a pre-trained seq2seq transformer [58] with 400M parameters."

- [ ] **3.** The document encoder and the index are kept fixed; only the query encoder and the BART generator are fine-tuned.
    - `P3d4b842e0ace` 2005.11401: "We do not ﬁnd this step necessary for strong performance, and keep the document encoder (and index) ﬁxed, only ﬁne-tuning the query encoder BERTq and the BART generator."

## tf-A1 (Tier A) — Why does the Transformer scale its attention dot products by 1/sqrt(d_k)?

- [ ] **1.** For large d_k, dot products grow large in magnitude and push the softmax into regions with extremely small gradients.
    - `P87cfc1fb869b` 1706.03762: "We suspect that for large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients 4."

- [ ] **2.** If the components of q and k are independent with mean 0 and variance 1, their dot product has mean 0 and variance d_k.
    - `P8585da03484b` 1706.03762: "On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yieldingdv-dimensional 4To illustrate why the dot products get large, assume that the components of q and k are independent random variables with mean 0 and variance 1."

- [ ] **3.** Additive attention outperforms dot-product attention without scaling for larger values of d_k.
    - `P87cfc1fb869b` 1706.03762: "While for small values ofdk the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values ofdk [3]."

- [ ] **4.** Dot-product attention is much faster and more space-efficient than additive attention in practice because it uses optimized matrix multiplication.
    - `P87cfc1fb869b` 1706.03762: "While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code."

## tf-A2 (Tier A) — How well did the Transformer do on English constituency parsing?

- [ ] **1.** The authors trained a 4-layer Transformer with d_model = 1024 on the WSJ portion of the Penn Treebank (about 40K training sentences).
    - `P5d1454f64698` 1706.03762: "We trained a 4-layer transformer withdmodel = 1024 on the Wall Street Journal (WSJ) portion of the Penn Treebank [25], about 40K training sentences."

- [ ] **2.** It reached 91.3 F1 training on WSJ only and 92.7 F1 in the semi-supervised setting.
    - `P2ca4c5cff8e3` 1706.03762: "We used a vocabulary of 16K tokens for the WSJ only setting and a vocabulary of 32K tokens for the semi-supervised setting."
    - `Pb8e2a669a0eb` 1706.03762: "We used a beam size of 21 andα = 0.3 for both WSJ only and the semi-supervised setting."

- [ ] **3.** It beat all previously reported models except the Recurrent Neural Network Grammar.
    - `Pb8e2a669a0eb` 1706.03762: "Our results in Table 4 show that despite the lack of task-specific tuning our model performs surprisingly well, yielding better results than all previously reported models with the exception of the Recurrent Neural Network Grammar [8]."

- [ ] **4.** Unlike RNN sequence-to-sequence models, it outperformed the BerkeleyParser even when trained only on the 40K WSJ sentences.
    - `Pb8e2a669a0eb` 1706.03762: "In contrast to RNN sequence-to-sequence models [37], the Transformer outperforms the BerkeleyParser [29] even when training only on the WSJ training set of 40K sentences."

## v-A1 (Tier A) — When vLLM runs out of GPU memory for the KV cache, which requests does it preempt, and how does it bring them back?

- [ ] **1.** vLLM uses first-come-first-serve scheduling: the earliest requests are served first and the latest are preempted first.
    - `P112ef966852e` 2309.06180: "When vLLM needs to preempt requests, it ensures that the earliest arrived requests are served first and the latest requests are preempted first."

- [ ] **2.** It evicts all or none of a sequence's blocks, and sequences in one request (such as beam candidates) are gang-scheduled and preempted together.
    - `Pa3f4a5367bfd` 2309.06180: "Furthermore, multiple sequences within one request (e.g., beam candidates in one beam search request) are gang-scheduled as a sequence group."

- [ ] **3.** Evicted blocks are recovered either by swapping them to CPU memory or by recomputing the KV cache when the request is rescheduled.
    - `P4a26433e85a9` 2309.06180: "Note that with this design, the number of blocks swapped to the CPU RAM never exceeds the number of total physical blocks in the GPU RAM, so the swap space on the CPU RAM is bounded by the GPU memory allocated for the KV cache."
    - `Pfc8e41d6b8fa` 2309.06180: "In this case, we simply recompute the KV cache when the preempted sequences are rescheduled."

- [ ] **4.** Swapping has excessive overhead with small block sizes, so recomputation is more efficient for small blocks and swapping for large ones.
    - `P4d94bb575098` 2309.06180: "Thus, recomputation is more efficient when the block size is small, while swapping is more efficient when the block size is large, though recomputation overhead is never higher than 20% of swapping’s latency."

## v-A2 (Tier A) — What happens if vLLM's KV block size is too small or too large, and what default did the authors choose?

- [ ] **1.** If the block size is too small, vLLM may not fully use the GPU's parallelism for reading and processing the KV cache.
    - `P183e4086480d` 2309.06180: "If the block size is too small, vLLM may not fully utilize the GPU’s parallelism for reading and processing KV cache."

- [ ] **2.** If the block size is too large, internal fragmentation increases and the probability of sharing decreases.
    - `P183e4086480d` 2309.06180: "If the block size is too large, internal fragmentation increases and the probability of sharing decreases."

- [ ] **3.** On ShareGPT, block sizes from 16 to 128 performed best; on Alpaca, larger blocks degraded performance because sequences were shorter than the blocks.
    - `P183e4086480d` 2309.06180: "In the Alpaca trace, while the block size 16 and 32 work well, larger block sizes significantly degrade the performance since the sequences become shorter than the block sizes."

- [ ] **4.** vLLM's default block size is 16.
    - `P4cc52ce5c381` 2309.06180: "Accordingly, vLLM sets its default block size as 16."
    - `P183e4086480d` 2309.06180: "The choice of block size can have a substantial impact on the performance of vLLM."

## fa-B1 (Tier B) — Why did FlashAttention-2 fall short of its A100 efficiency on H100 GPUs, and what did FlashAttention-3 achieve there?

- [ ] **1.** FlashAttention-2 reaches only about 35% utilisation of the H100's theoretical maximum FLOPs.
    - `P39f68425d53e` tridao.me: "However, despite its success, FlashAttention has yet to take advantage of new capabilities in modern hardware, with FlashAttention-2 achieving only 35% utilization of theoretical max FLOPs on the H100 GPU."
    - `Pb9ecc35028e4` allpcb.com: "For example, FlashAttention-2 achieved only about 35% utilization on H100 GPUs."

- [ ] **2.** FlashAttention-2 does not use Hopper-specific features such as TMA and 4th-generation Tensor Cores; run unchanged on H100 it reaches up to 335 TFLOPs/s.
    - `P513c4bf954be` 2307.08691: "d) With causal mask, head dimension 128 Figure 5: Attention forward speed on A100 GPU Just running the same implementation on H100 GPUs (using no special instructions to make use of new features such as TMA and 4th-gen Tensor Cores), we obtain up to 335 TFLOPs/s (Fig."
    - `P39f68425d53e` tridao.me: "While FlashAttention-2 can achieve up to 70% theoretical max FLOPS on Ampere (A100) GPUs, it does not yet take advantage of new features on Hopper GPUs to maximize performance."

- [ ] **3.** FlashAttention-3 is 1.5-2.0 times faster than FlashAttention-2 in the forward pass and 1.5-1.75 times faster in the backward pass.
    - `Pba73220f2046` allpcb.com: "[...] ## Performance results FlashAttention-3 achieves 1.5–2.0x faster forward passes and 1.5–1.75x faster backward passes compared with FlashAttention-2."

- [ ] **4.** In FP16, FlashAttention-3 reaches up to 740 TFLOPs/s, about 75% of the H100's theoretical peak.
    - `Pba73220f2046` allpcb.com: "The FP16 variant reached a peak of 740 TFLOPs/s, about 75% of H100 theoretical peak throughput."
    - `P6909801b5b6f` aman.ai: "[...] + In FP16/BF16 mode, FlashAttention‑3 reaches up to ~740 TFLOPs/s (~75% of H100 peak), while in FP8 mode (e4m3 or e5m2), speeds reach ~1.2 PFLOPs/s—over 1.3× higher than FP16 throughput."

## l-B1 (Tier B) — How is a LoRA update initialised and scaled, and how is the scaling factor set in practice?

- [ ] **1.** A is initialised with a random Gaussian and B with zeros, so ΔW = BA is zero at the start of training.
    - `P2a030c1cacf7` 2106.09685: "We use a random Gaussian initialization for A and zero forB, so ∆W =BA is zero at the beginning of training."
    - `Pde5379d3dd78` 2106.09685: "Pretrained Weights 𝑊 ∈ ℝ𝑑×𝑑 h 𝐵 = 0 𝐴 = 𝒩(0, 𝜎2) 𝑑 𝑟 Pretrained Weights 𝑊 ∈ ℝ𝑑×𝑑 f(x) 𝑑 Figure 1: Our reparametrization."

- [ ] **2.** The update ΔWx is scaled by alpha/r, where alpha is a constant.
    - `P2a030c1cacf7` 2106.09685: "We then scale ∆Wx by α r , whereα is a constant inr."

- [ ] **3.** With Adam, tuning alpha is roughly the same as tuning the learning rate, so the LoRA authors set alpha to the first r they try and do not tune it.
    - `P2a030c1cacf7` 2106.09685: "When optimizing with Adam, tuningα is roughly the same as tuning the learning rate if we scale the initialization appropriately."

- [ ] **4.** Later practitioners commonly use a fixed alpha = 32 as standard practice.
    - `Pde14ada873fc` thinkingmachines.ai: "We use $\alpha = 32$ for the experiments in this article, following standard practice from other implementations."

## m-B1 (Tier B) — What is a state space model, and how does the S4 formulation turn it into something a neural network can compute?

- [ ] **1.** State space models describe how a system's internal state evolves over time through differential equations, and have their origins in control systems engineering.
    - `P810add35da09` ibm.com: "The selective state space model provides Mamba with a crucial capability previously offered only by the self-attention mechanism of the transformer architecture: the ability to selectively focus on or ignore specific parts of past input history based on their [...] State space models (SSMs) are a class of machine learning algorithms used to make predictions about dynamic systems by modeling how th"
    - `Pf7d521500a12` ibm.com: "State space models have their origins in control systems engineering, where they played a pivotal role in navigational calculations for the Apollo program in the 1960s.1 SSMs are also used prominently in electrical engineering, where they’re fundamental to signal processing, control theory and robotics."

- [ ] **2.** S4 is defined by parameters (Δ, A, B, C): a continuous system h'(t) = A h(t) + B x(t), y(t) = C h(t).
    - `Pcdd4f800bbbe` 2312.00752: "Concretely, S4 models are defined with four parameters(Δ, 𝑨, 𝑩, 𝑪), which define a sequence-to-sequence transformation in two stages."

- [ ] **3.** Discretisation turns the continuous parameters into discrete ones by fixed formulas such as the zero-order hold.
    - `Pcdd4f800bbbe` 2312.00752: "The first stage transforms the “continuous parameters”(Δ, 𝑨, 𝑩) to “discrete parameters”(𝑨, 𝑩) through fixed formulas 𝑨 = 𝑓𝐴(Δ, 𝑨) and 𝑩 = 𝑓𝐵(Δ, 𝑨, 𝑩), where the pair(𝑓𝐴,𝑓𝐵) is called a discretization rule."
    - `P73cfae77f7af` 2312.00752: "Various rules can be used such as the zero-order hold (ZOH) defined in equation (4)."

- [ ] **4.** Time-invariant SSMs can be computed efficiently either as a recurrence or as a convolution.
    - `Pe717cf1809fb` 2312.00752: "This class of models can be computed very efficiently as either a recurrence or convolution, with linear or near-linear scaling in sequence length."
    - `Pcdd4f800bbbe` 2312.00752: "Our selection mechanism adds back input-dependent dynamics, which also requires a careful hardware-aware algorithm to only materialize the expanded states in more efficient levels of the GPU memory hierarchy."

## m-B2 (Tier B) — How does Mamba's timestep Δ act like a gate in a recurrent network?

- [ ] **1.** The Mamba paper shows that classical RNN gating is an instance of its selection mechanism, and Δ plays a generalised role of the RNN gate.
    - `P71de86fd899d` 2312.00752: "We highlight the most important connection: the classical gating mechanism of RNNs is an instance of our selection mechanism for SSMs."

- [ ] **2.** A large Δ resets the state and focuses on the current input; a small Δ keeps the state and ignores the input.
    - `P00c8c8aedd6e` 2312.00752: "It generalizes RNN gates (e.g.𝑔𝑡 in Theorem 1): mechanically, a large Δ resets the stateℎ and focuses on the current input𝑥, while a small Δ persists the state and ignores the current input."

- [ ] **3.** The input-to-state matrix B must be selective so that only relevant data enters the state, resembling a gating mechanism.
    - `Pc079382e3c66` towardsdatascience.com: "It must be selective to filter out irrelevant data or to focus on important data to allow only relevant data to enter into the new state."

- [ ] **4.** Selection gives Mamba the ability to selectively focus on or ignore parts of the past input, previously offered only by self-attention.
    - `P810add35da09` ibm.com: "The selective state space model provides Mamba with a crucial capability previously offered only by the self-attention mechanism of the transformer architecture: the ability to selectively focus on or ignore specific parts of past input history based on their [...] State space models (SSMs) are a class of machine learning algorithms used to make predictions about dynamic systems by modeling how th"

## rag-B1 (Tier B) — Why must a parametric-only language model be retrained to learn new facts, while a retrieval-augmented one need not be?

- [ ] **1.** After training, an LLM's parametric knowledge is fixed and cannot be updated.
    - `P11faeeeb7976` elastic.co: "The parametric knowledge of the model is fixed and cannot be updated."

- [ ] **2.** Adding new parametric knowledge requires fine-tuning, which is expensive and slow.
    - `Pf0e05c90edf7` pinecone.io: "[...] To add new parametric knowledge, we must fine-tune an LLM."

- [ ] **3.** Parametric-only models such as T5 or BART need further training to update their behaviour, whereas RAG's knowledge can be updated at test time by replacing its non-parametric memory.
    - `Pe7fed777ba40` 2005.11401: "Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge can be easily updated at test time."

- [ ] **4.** RAG's memory is raw text, so it is human-writable: the model's memory can be updated by editing the document index.
    - `P158acf08722f` 2005.11401: "A key feature of our memory is that it is comprised of raw text rather distributed representations, which makes the memory both (i) human-readable, lending a form of interpretability to our model, and (ii) human-writable, enabling us to dynamically update the model’s memory by editing the document index."

## rag-B2 (Tier B) — How does retrieval-augmented generation combine retrieved documents with the input when producing an answer?

- [ ] **1.** In the RAG paper, the input x and a retrieved passage z are simply concatenated as input to the BART generator.
    - `P77e3eba9df5f` 2005.11401: "To combine the input x with the retrieved contentz when generating from BART, we simply concatenate them."

- [ ] **2.** RAG marginalises over the top-K retrieved documents, either per output sequence or per token.
    - `P941e15179e5b` 2005.11401: "We marginalize the latent documents with a top-K approximation, either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token basis (where different documents are responsible for different tokens)."

- [ ] **3.** In common RAG pipelines, retrieved documents are concatenated as context with the original prompt and fed to the text generator.
    - `P479abd294eb9` promptingguide.ai: "The documents are concatenated as context with the original input prompt and fed to the text generator which produces the final output."
    - `P22d32c40be05` elastic.co: "RAG adds an extra step to the pipeline, using retrieval to find relevant data that builds additional context for the LLM."

## tf-B1 (Tier B) — How does the original Transformer stop its decoder from attending to future positions, and how does FlashAttention-2 exploit that causal mask for speed?

- [ ] **1.** The Transformer masks out (sets to minus infinity) the softmax inputs that correspond to illegal connections to later positions.
    - `Pf875860a5f9f` 1706.03762: "We implement this inside of scaled dot-product attention by masking out (setting to−∞) all values in the input of the softmax which correspond to illegal connections."
    - `Pb39266838dfa` 1706.03762: "The Transformer uses multi-head attention in three different ways: • In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder."

- [ ] **2.** Combined with offsetting the output embeddings by one position, the masking ensures the prediction for position i depends only on outputs before i.
    - `P959a4658de9b` 1706.03762: "This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for positioni can depend only on the known outputs at positions less thani."

- [ ] **3.** Because FlashAttention-2 works in blocks, it skips blocks whose column indices all exceed their row indices, about half of the blocks for long sequences.
    - `P66cf7cd37428` 2307.08691: "As FlashAttention and FlashAttention-2 already operate by blocks, for any blocks where all the column indices are more than the row indices (approximately half of the blocks for large sequence length), we can skip the computation of that block."

- [ ] **4.** This gives about a 1.7-1.8 times speedup over attention without the causal mask.
    - `P66cf7cd37428` 2307.08691: "This leads to around 1.7-1.8× speedup compared to attention without the causal mask."

## tf-B2 (Tier B) — How does the original Transformer's multi-head attention relate to the multi-query and grouped-query variants that FlashAttention-2 supports?

- [ ] **1.** Each head works in a reduced dimension, so the total computational cost of multi-head attention is similar to single-head attention with full dimensionality.
    - `Pb6eeca1bdcd7` 1706.03762: "Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality."

- [ ] **2.** Multi-head attention lets the model attend jointly to information from different representation subspaces at different positions.
    - `P8585da03484b` 1706.03762: "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions."

- [ ] **3.** In multi-query and grouped-query attention, several query heads attend to the same key/value head, which reduces the size of the KV cache during inference.
    - `P45b70016fddd` 2307.08691: "Multi-query attention (MQA) [15] and groupedquery attention (GQA) [1] are variants of attention where multiple heads of query attend to the same head of key and value, in order to reduce the size of KV cache during inference."

- [ ] **4.** FlashAttention-2 supports them by manipulating head indices instead of duplicating key and value heads, summing dK and dV across the implicitly duplicated heads in the backward pass.
    - `P45b70016fddd` 2307.08691: "Instead of having to duplicate the key and value heads for the computation, we implicitly manipulate the indices into the head to perform the same computation."

## tf-B3 (Tier B) — What roles do queries, keys and values play in self-attention, and where do they come from?

- [ ] **1.** An attention function maps a query and a set of key-value pairs to an output: a weighted sum of the values, weighted by the compatibility of the query with each key.
    - `P45097a7366fe` 1706.03762: "An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors."

- [ ] **2.** Queries, keys and values are produced by learned linear projections of the input.
    - `P8585da03484b` 1706.03762: "Instead of performing a single attention function withdmodel-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and valuesh times with different, learned linear projections todk,dk anddv dimensions, respectively."
    - `Pf0475ca40d57` ameersaleem.substack.com: "We can create the initial QKV vectors for each word by running the corresponding embedding values through three separate fully connected layers: [...] 📦 The dot product allows us to assess the similarity between any pair of Query and Key vectors."

- [ ] **3.** The dot product between a query and a key measures their similarity, and these scores weight the values.
    - `Pf0475ca40d57` ameersaleem.substack.com: "We can create the initial QKV vectors for each word by running the corresponding embedding values through three separate fully connected layers: [...] 📦 The dot product allows us to assess the similarity between any pair of Query and Key vectors."
    - `Pe64f071476ee` 1706.03762: "We compute the dot products of the query with all keys, divide each by√dk, and apply a softmax function to obtain the weights on the values."

- [ ] **4.** Keys represent what information each token contains; values carry the information that is combined.
    - `P1e0260cdc044` digitalocean.com: "Keys represent what information each token contains."

## x-B1 (Tier B) — How do QLoRA's paged optimizers and vLLM's PagedAttention each borrow the idea of memory paging, and what does each one page?

- [ ] **1.** QLoRA's paged optimizers use NVIDIA unified memory, which automatically transfers pages between CPU and GPU, much like regular paging between RAM and disk.
    - `P71eac611fba7` 2305.14314: "Paged Optimizers use the NVIDIA unified memory 3 feature wich does automatic page-to-page transfers between the CPU and GPU for error-free GPU processing in the scenario where the GPU occasionally runs out-of-memory."

- [ ] **2.** QLoRA pages the optimizer states: they are evicted to CPU RAM when the GPU runs out of memory and paged back for the optimizer update, avoiding memory spikes during gradient checkpointing.
    - `P71eac611fba7` 2305.14314: "We use this feature to allocate paged memory for the optimizer states which are then automatically evicted to CPU RAM when the GPU runs out-of-memory and paged back into GPU memory when the memory is needed in the optimizer update step."
    - `P7c52cdc40305` 2305.14314: "(3) Paged Optimizers, using NVIDIA unified memory to avoid the gradient checkpointing memory spikes that occur when processing a mini-batch with a long sequence length."

- [ ] **3.** vLLM's PagedAttention pages the KV cache: blocks are like pages, tokens like bytes and requests like processes, and blocks need not be contiguous.
    - `P7ade6bba7ef1` 2309.06180: "Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes."

- [ ] **4.** When vLLM runs out of GPU blocks, it can swap evicted KV blocks to CPU memory.
    - `P4a26433e85a9` 2309.06180: "Note that with this design, the number of blocks swapped to the CPU RAM never exceeds the number of total physical blocks in the GPU RAM, so the swap space on the CPU RAM is bounded by the GPU memory allocated for the KV cache."

## x-B2 (Tier B) — How do Mamba's scan kernel and FlashAttention both use the GPU memory hierarchy to cut memory traffic?

- [ ] **1.** Mamba loads the SSM parameters from slow HBM into fast SRAM, performs discretisation and the recurrence in SRAM, and writes only the final outputs back to HBM.
    - `P01f3cc825692` 2312.00752: "Concretely, instead of preparing the scan input(𝑨, 𝑩) of size(B, L, D, N) in GPU HBM (high-bandwidth memory), we load the SSM parameters(Δ, 𝑨, 𝑩, 𝑪) directly from slow HBM to fast SRAM, perform the discretization and recurrence in SRAM, and then write the final outputs of size(B, L, D) back to HBM."

- [ ] **2.** Mamba does not store intermediate states but recomputes them in the backward pass, giving the same memory requirements as an optimized Transformer with FlashAttention.
    - `P1481dacbe63e` 2312.00752: "We carefully apply the classic technique of recomputation to reduce the memory requirements: the intermediate states are not stored but recomputed in the backward pass when the inputs are loaded from HBM to SRAM."

- [ ] **3.** FlashAttention loads blocks of inputs from HBM to SRAM, computes attention for each block, and updates the output without writing the large S and P matrices to HBM.
    - `P0d052347f438` 2307.08691: "FlashAttentionapplies the classical technique of tiling to reduce memory IOs, by (1) loading blocks of inputs from HBM to SRAM, (2) computing attention with respect to that block, and then (3) updating the output without writing the large intermediate matricesS and P to HBM."

- [ ] **4.** FlashAttention recomputes S and P in the backward pass instead of storing them, saving 10-20 times memory.
    - `P8c2166aab21e` 2307.08691: "By not having to save the large matricesS and P of size𝑁×𝑁, FlashAttention yields 10-20× memory saving depending on sequence length (memory required in linear in sequence length𝑁 instead of quadratic)."

## x-B3 (Tier B) — How do the Transformer and FlashAttention-2 papers estimate the FLOPs they report?

- [ ] **1.** The Transformer paper estimates training FLOPs by multiplying training time, the number of GPUs, and an estimate of each GPU's sustained single-precision capacity.
    - `P4385f9a16eab` 1706.03762: "We estimate the number of floating point operations used to train a model by multiplying the training time, the number of GPUs used, and an estimate of the sustained single-precision floating-point capacity of each GPU 5."

- [ ] **2.** It uses 2.8, 3.7, 6.0 and 9.5 TFLOPS for the K80, K40, M40 and P100 GPUs.
    - `Pb3f2e3de3ab3` 1706.03762: "To evaluate the importance of different components of the Transformer, we varied our base model in different ways, measuring the change in performance on English-to-German translation on the 5We used values of 2.8, 3.7, 6.0 and 9.5 TFLOPS for K80, K40, M40 and P100, respectively."

- [ ] **3.** FlashAttention-2 counts forward-pass attention FLOPs as 4 x seqlen^2 x head dimension x number of heads, halved with a causal mask, and counts the backward pass as 2.5 times the forward.
    - `P720cedb6faaf` 2307.08691: "To calculate the FLOPs of the forward pass, we use: 4·seqlen2·head dimension·number of heads."
    - `P15fe4321fb1e` 2307.08691: "512 1k 2k 4k 8k 16k Sequence length 200Speed (TFLOPs/s) 36 40 43 45 46 OOM 91 92 104 108 110 110 68 73 76 77 75 75 102 98 98 100 100 171 175 176 Attention forward + backward speed (A100 80GB SXM4) Pytorch FlashAttention xformers FlashAttention Triton FlashAttention-2 (a) Without causal mask, head dimension 64 512 1k 2k 4k 8k 16k Sequence length 200Speed (TFLOPs/s)53 76 79 86 OOM 76 72 76 80 82 838"

- [ ] **4.** For end-to-end training it follows the Megatron-LM formula 6 x seqlen x params + 12 x layers x hidden dim x seqlen^2, without halving the attention term.
    - `Pee4c6714d0ed` 2307.08691: "Note that we calculate the FLOPs by the formula, following Megatron-LM [16] (and many other papers and libraries): 6·seqlen·number of params+ 12·number of layers·hidden dim·seqlen2."

## x-B4 (Tier B) — Why does the KV cache limit how many requests a Transformer can serve at once, and how does Mamba avoid that limit?

- [ ] **1.** Serving throughput is memory-bound: the number of requests batched together is constrained by GPU memory for the KV cache.
    - `P618a5299b7b2` 2309.06180: "Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache."
    - `P0e0bee546fc5` 2309.06180: "On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage."

- [ ] **2.** For the 13B OPT model, the KV cache of a single token needs 800 KB, so one 2048-token request can need up to 1.6 GB.
    - `P618a5299b7b2` 2309.06180: "As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors)× 5120 (hidden state size)× 40 (number of layers)× 2 (bytes per FP16)."

- [ ] **3.** Attention does not compress context: autoregressive inference stores the entire context in the KV cache, while recurrent models keep a finite state and need constant time per step.
    - `P4801d318b9ed` 2312.00752: "On the other hand, recurrent models are efficient because they have a finite state, implying constant-time inference and linear-time training."
    - `P889aede2b9cb` 2312.00752: "(ii) Fast training and inference: computation and memory scales linearly in sequence length during training, and unrolling the model autoregressively during inference requires only constant time per step since it does not require a cache of previous elements."

- [ ] **4.** Without a KV cache, Mamba can use much higher batch sizes, giving 4-5 times higher inference throughput than a Transformer of similar size.
    - `Pf8286b6624d3` 2312.00752: "Mamba achieves 4-5× higher inference throughput than a Transformer of similar size, since without the KV cache it can use much higher batch sizes."

## x-B5 (Tier B) — How do LoRA and RAG each change a pretrained model's behaviour without retraining all of its weights?

- [ ] **1.** LoRA freezes the pretrained weights and trains low-rank decomposition matrices injected into each Transformer layer.
    - `P2646ca0395b3` 2106.09685: "We propose Low-Rank Adaptation, or LoRA, which freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly reducing the number of trainable parameters for downstream tasks."
    - `P364fd276edbd` 2106.09685: "The weight matrices in these layers typically have full-rank."

- [ ] **2.** With LoRA, one shared frozen model can serve many tasks by swapping the small A and B matrices.
    - `P91995c1f3443` 2106.09685: "• A pre-trained model can be shared and used to build many small LoRA modules for different tasks."

- [ ] **3.** RAG keeps its document encoder and index fixed during fine-tuning, training only the query encoder and the BART generator.
    - `P3d4b842e0ace` 2005.11401: "We do not ﬁnd this step necessary for strong performance, and keep the document encoder (and index) ﬁxed, only ﬁne-tuning the query encoder BERTq and the BART generator."

- [ ] **4.** RAG's world knowledge can be updated without retraining, by replacing its non-parametric memory (the retrieval index).
    - `Pd322df20ff9c` 2005.11401: "This shows we can update RAG’s world knowledge by simply replacing its non-parametric memory."
    - `P56d14b65e639` 2005.11401: "We conducted an thorough investigation of the learned retrieval component, validating its effectiveness, and we illustrated how the retrieval index can be hot-swapped to update the model without requiring any retraining."

## x-B6 (Tier B) — For a fixed budget, should you favour more parameters? Compare what Chinchilla and QLoRA conclude.

- [ ] **1.** Chinchilla's three approaches predict Gopher is substantially over-sized: for the same compute, a smaller model trained on more data performs better.
    - `P15345e8fa52c` 2203.15556: "All three approaches predict thatGopher is substantially over-sized and estimate that for the same compute budget a smaller model trained on more data will perform better."

- [ ] **2.** Chinchilla estimates a 175B-parameter model should be trained on about 3.7 trillion tokens to be compute-optimal.
    - `P5429fb95cad4` 2203.15556: "A 280 billionGopher-like model is the optimal model to train given a compute budget of approximately1025 FLOPs and should be trained on 6.8 trillion tokens."

- [ ] **3.** QLoRA finds that, for a given finetuning and inference resource budget, it is beneficial to increase the number of parameters in the base model while decreasing their precision.
    - `Pe3395c306886` 2305.14314: "In line with previous work on quantization [13], our MMLU and Elo results indicate that with a given finetuning and inference resource budget it is beneficial to increase the number of parameters in the base model while decreasing their precision."

- [ ] **4.** QLoRA's 7B Guanaco needs only 5 GB of memory yet outperforms a 26 GB Alpaca model by more than 20 points on the Vicuna benchmark.
    - `P7c52cdc40305` 2305.14314: "When deployed, our smallest Guanaco model (7B parameters) requires just 5 GB of memory and outperforms a 26 GB Alpaca model by more than 20 percentage points on the Vicuna benchmark (Table 6)."

## ch-C1 (Tier C) — How robust is Chinchilla's conclusion that model size and training data should be scaled equally?

- [ ] **1.** Chinchilla's three different estimation approaches all predict roughly equal scaling of parameters and tokens with compute.
    - `Pec68fe117f66` 2203.15556: "We ﬁnd that the three approaches, despite using diﬀerent ﬁtting methodologies and diﬀerent trained models, yield comparable predictions for the optimal scaling in parameters and tokens with FLOPs (shown in Table 2)."

- [ ] **2.** The near-equal scaling also holds on two other datasets, C4 and GitHub code.
    - `P4d379c7cc832` 2203.15556: "(2020) 0.73 0.27 Table A2j Estimated parameter and data scaling with increased training compute on two alternate datasets.The listed values are the exponents,𝑎 and 𝑏, on the relationship𝑁𝑜𝑝𝑡/ 𝐶𝑎 and 𝐷𝑜𝑝𝑡/𝐶𝑏."

- [ ] **3.** The authors note concavity in the frontier at high compute budgets, suggesting they may still overestimate the optimal size of large models.
    - `P2f2f7ce0745a` 2203.15556: "This suggests that we may still be overestimating the optimal size of large models."

- [ ] **4.** All their training runs used less than one epoch of data, leaving the multiple-epoch regime untested.
    - `P2f2f7ce0745a` 2203.15556: "Finally, the training runs for our analysis have all been trained on less than an epoch of data; future work may consider the multiple epoch regime."

- [ ] **5.** An independent replication found estimates consistent with the scaling policy Chinchilla used, but not with Hoffmann et al.'s parametric-model estimates.
    - `P1bff5a5e81b4` epoch.ai: "While our estimates are consistent with the scaling policy used for Chinchilla, their estimates of their parametric model are not."

## m-C1 (Tier C) — Can a model with a fixed-size recurrent state handle tasks that need exact recall from a long context?

- [ ] **1.** Attention is effective but inefficient because it does not compress context; recurrent models are efficient because of a finite state, but are limited by how well that state compresses context.
    - `P4801d318b9ed` 2312.00752: "For example, attention is both effective and inefficient because it explicitly does not compress context at all."

- [ ] **2.** Time-invariant SSMs fail at selective copying because their constant dynamics cannot select information from context.
    - `P85dd961c8a85` 2312.00752: "the (𝑨, 𝑩) transitions in (2)) cannot let them select the correct information from their context, or affect the hidden state passed along the sequence in an input-dependent way."

- [ ] **3.** Mamba's selective state space model is designed to overcome this by making the SSM parameters depend on the input.
    - `P6ee4936e0935` 2312.00752: "Building on intuition based on important synthetic tasks such as selective copy and induction heads, we design a simple selection mechanism by parameterizing the SSM parameters based on the input."

- [ ] **4.** Practitioner guidance recommends full softmax attention, or a hybrid with a few attention layers, for tasks needing precise recall over short-to-medium context; most shipping Mamba models are hybrids.
    - `P5076483751c7` sesen.ai: "Stay with full softmax attention, or a hybrid that keeps a few attention layers, when the task leans on precise recall over a short-to-medium context, where the quadratic matrix still wins on quality."

## q-C1 (Tier C) — Has 4-bit QLoRA finetuning been shown to match full 16-bit finetuning at every scale?

- [ ] **1.** QLoRA with NF4 and double quantization recovers 16-bit LoRA MMLU performance for LLaMA 7B to 65B.
    - `P4d4438432558` 2305.14314: "Results are shown in Table 4 where we see that NF4 with double quantization fully recovers the 16-bit LoRA MMLU performance."
    - `P6bd971390235` 2305.14314: "Mean 5-shot MMLU Accuracy LLaMA Size 7B 13B 33B 65B Mean Dataset Alpaca FLAN v2 Alpaca FLAN v2 Alpaca FLAN v2 Alpaca FLAN v2 BFloat16 38.4 45.6 47.2 50.6 57.7 60.5 61.8 62.5 53.0 Float4 37.2 44.0 47.3 50.0 55.9 58.5 61.3 63.3 52.2 NFloat4 + DQ 39.0 44.5 47.5 50.7 57.3 59.2 61.8 63.9 53.1 on a challenging Natural Language Understanding benchmark (MMLU) and develop new methods for real-world chatbot"

- [ ] **2.** The QLoRA authors did not establish that QLoRA matches full 16-bit finetuning at 33B and 65B scales, because of the resource cost.
    - `P4ff74dcbc924` 2305.14314: "Despite this evidence, we did not establish that QL ORA can match full 16-bit finetuning performance at 33B and 65B scales."

- [ ] **3.** QLoRA's comparison with full finetuning covers models only up to 3B.
    - `P78c90af3d51b` 2305.14314: "We consider three architectures (encoder, encoder-decoder, and decoder only) and compare QLoRA with 16-bit adapter-finetuning and with full-finetuning for models up to 3B."

- [ ] **4.** Secondary sources describe QLoRA as having no performance trade-offs compared with 16-bit finetuning.
    - `Pb1c036d89a96` huggingface.co: "In few words, QLoRA reduces the memory usage of LLM finetuning without performance tradeoffs compared to standard 16-bit model finetuning."

## rag-C1 (Tier C) — Does adding retrieval stop a model from hallucinating?

- [ ] **1.** The RAG paper finds its models hallucinate less and generate factually correct text more often than BART.
    - `Pfe8f81420ade` 2005.11401: "Qualitatively, we ﬁnd that RAG models hallucinate less and generate factually correct text more often than BART."

- [ ] **2.** In human evaluation of Jeopardy question generation, BART was judged more factual in only 7.1% of cases and RAG in 42.7%.
    - `P3592e87d2374` 2005.11401: "Evaluators indicated that BART was more factual than RAG in only 7.1% of cases, while RAG was more factual in 42.7% of cases, and both RAG and BART were factual in a further 17% of cases, clearly demonstrating the effectiveness of RAG on the task over a state-of-the-art generation model."
    - `P94eca7f74097` 2005.11401: "We prepare a list of 82 world leaders who had changed Table 4: Human assessments for the Jeopardy Question Generation Task."

- [ ] **3.** The external knowledge source itself, such as Wikipedia, will probably never be entirely factual and free of bias.
    - `P935e12f99547` 2005.11401: "With these advantages also come potential downsides: Wikipedia, or any potential external knowledge source, will probably never be entirely factual and completely devoid of bias."

- [ ] **4.** Standard and enhanced RAG systems tend to generate an answer even when the available information is insufficient.
    - `Pa8b576a9da4c` 2604.04565: "We show that standard and enhanced RAG systems do not reliably exhibit such epistemic awareness, defaulting to answer generation even when information is insufficient."

## rag-C2 (Tier C) — Does a retrieval-augmented model still depend on knowledge stored in its own parameters?

- [ ] **1.** In RAG, after the first token of a book title is generated, the document posterior flattens: the generator completes the title from its parametric knowledge.
    - `P041269b2d2f2` 2005.11401: "Intriguingly, after the ﬁrst token of each book is generated, the document posterior ﬂattens."

- [ ] **2.** For MS-MARCO questions that cannot be answered from Wikipedia alone, RAG can rely on parametric knowledge.
    - `P21bf31589e58` 2005.11401: "We also note that some MSMARCO questions cannot be answered using Wikipedia alone."

- [ ] **3.** RAG generates correct answers even when the answer is in no retrieved document, 11.8% of such cases on NQ, where an extractive model scores 0%.
    - `P4069fb7c5937` 2005.11401: "Furthermore, RAG can generate correct answers even when the correct answer is not in any retrieved document, achieving 11.8% accuracy in such cases for NQ, where an extractive model would score 0%."

- [ ] **4.** Practitioner descriptions frame RAG as grounding a model's parametric knowledge with external source knowledge.
    - `P22d32c40be05` elastic.co: "[...] Retrieval Augmented Generation (RAG) helps solve this problem by grounding the parametric knowledge of a generative model with an external source knowledge, from a information retrieval system like a database."

## tf-C1 (Tier C) — Is the original Transformer's sinusoidal position encoding still the way models represent word order?

- [ ] **1.** The original Transformer found learned positional embeddings gave nearly identical results, and chose sinusoids because they may extrapolate to longer sequences.
    - `P612ab0153cf1` 1706.03762: "We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E))."
    - `P58e7cc6e15d2` 1706.03762: "In row (E) we replace our sinusoidal positional encoding with learned positional embeddings [9], and observe nearly identical results to the base model."

- [ ] **2.** Strong modern Transformer recipes based on PaLM and LLaMa use rotary embeddings (RoPE).
    - `P91eda08b7d90` 2312.00752: "For baselines, we compare against the standard Transformer architecture (GPT3 architecture), as well as the strongest Transformer recipe we know of (here referred to as Transformer++), based on the PaLM and LLaMa architectures (e.g."

- [ ] **3.** RoPE does not add a position vector to the input; it modifies queries and keys inside attention, representing relative offsets.
    - `P250bcba73efe` sebastianraschka.com: "[...] RoPE differs structurally from the GPT-style approach because it does not add a position vector to the residual-stream input."

- [ ] **4.** ALiBi adds a bias proportional to the distance between tokens to the attention scores, without explicit positional embeddings.
    - `Pbfda384ff182` medium.com: "This bias is proportional to the relative distance |j — i|, allowing the model to account for token positions without explicit positional embeddings: Key properties: Use cases: Implementation Sample: ### Convolutional Positional Encoding [...] This approach leverages Fourier transforms or sinusoidal functions to encode positional information."

- [ ] **5.** In decoder-only models the causal mask itself supplies some order information, though not a reusable representation of position.
    - `P250bcba73efe` sebastianraschka.com: "This breaks the full permutation symmetry of unmasked attention and explains how a causal model can learn some order information without explicit positional embeddings."
    - `P1c944172cba1` learnmechinterp.com: "The set of visible positions changes across the sequence, but the mask alone does not supply a reusable representation of [...] > Fixed Sinusoidal Positional Encoding: Position i is represented by sine-cosine pairs with fixed angular frequencies ωk​=10000−2k/dmodel​."

## v-C1 (Tier C) — Does PagedAttention pay off when requests are short?

- [ ] **1.** vLLM's improvements are more pronounced with longer sequences, larger models and more complex decoding algorithms.
    - `P13e5ccd0a1b7` 2309.06180: "The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3)."

- [ ] **2.** For OPT-175B on the short-sequence Alpaca trace, vLLM's advantage over Orca (Oracle) and Orca (Pow2) is less pronounced, because the baselines can also batch many requests.
    - `Pe47caeb56227` 2309.06180: "12 (f), where vLLM’s advantage over Orca (Oracle) and Orca (Pow2) is less pronounced."

- [ ] **3.** On Alpaca, block sizes larger than 32 significantly degrade performance because sequences become shorter than the blocks.
    - `P183e4086480d` 2309.06180: "In the Alpaca trace, while the block size 16 and 32 work well, larger block sizes significantly degrade the performance since the sequences become shorter than the block sizes."

- [ ] **4.** Monolithic KV preallocation typically wastes 60-80% of KV memory in settings with variable-length or concurrent requests; paged designs cut this to under 5%.
    - `P583e1e879a75` emergentmind.com: "Production settings with variable-length or concurrent requests typically waste 60–80% of KV memory under monolithic allocation; paged designs reduce this wastage to less than 5% (Joshi et al., 8 Jun 2025)."

## x-C1 (Tier C) — Will a larger batch always increase LLM inference throughput?

- [ ] **1.** High-throughput serving requires batching many requests, but KV cache memory waste limits the batch size.
    - `P0e0bee546fc5` 2309.06180: "On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage."

- [ ] **2.** When GPU memory allows large batches (OPT-175B on short Alpaca sequences), serving becomes compute-bound rather than memory-bound and vLLM's advantage shrinks.
    - `Pe47caeb56227` 2309.06180: "This is because the model and server configuration for OPT-175B (Table 1) allows for large GPU memory space available to store KV cache, while the Alpaca dataset has short sequences."
    - `Pc0744ee479b4` 2309.06180: "As a result, the performance of the systems becomes compute-bound rather than memory-bound."

- [ ] **3.** Unlike matrix-multiply kernels, attention kernels' arithmetic intensity stays nearly constant as batch size grows, so they do not benefit much from batching.
    - `P4a42c9989c1c` 2503.08311: "Moreover, this ratio—the arithmetic intensity—remains nearly constant for the two batch sizes, in contrast to matrix multiplication (matmul) kernels, whose arithmetic intensity increases with batch size."
    - `Pd06c63d25ae0` 2503.08311: "While the matrix multiplication (matmul) kernels gain arithmetic intensity as the batch size grows, the arithmetic intensity of both attention kernels remains nearly constant."

- [ ] **4.** DRAM bandwidth saturation in attention is the primary cause of the throughput plateau at large batch sizes.
    - `P4a42c9989c1c` 2503.08311: "At maximum batch size, attention kernels align with the DRAM bandwidth line, representing the [...] Our findings reveal that DRAM saturation in the attention mechanism is the primary cause of the throughput plateau in large-batch scenarios, challenging prior assumptions that attribute it to a shift toward a compute-bound regime."

## x-C2 (Tier C) — Should more of a model's compute budget go to inference rather than to training?

- [ ] **1.** OpenAI's o-series highlighted inference-time compute as a new axis of scaling.
    - `P199b305d7dc8` cameronrwolfe.substack.com: "The initial release of o1 highlighted two important new axes of scaling: 1."

- [ ] **2.** Rather than making models much larger at training time, they can be given more time to think at inference time.
    - `P7fcdda2701ac` tanayj.com: "Rather than spending 10x or more making them larger at training time, we can give them more time to think at inference time."

- [ ] **3.** In generative retrieval, increasing inference-time computation followed a power-law trend, offering a complementary axis for performance gains.
    - `Ped13e68751da` 2503.18941: "Beyond training scaling, we also investigated inference scaling for n-gram methods and found that increasing inference-time computation followed a power-law trend, offering a complementary axis for performance gains."

- [ ] **4.** Chinchilla's smaller size reduces inference cost considerably, and inference-aware scaling recommends training smaller models longer when inference demand is large.
    - `Pf21da1904113` 2203.15556: "Not only doesChinchilla outperform its much larger counterpart,Gopher, but its reduced model size reduces inference cost considerably and greatly facilitates downstream uses on smaller hardware."
    - `Pe44e9ae00164` 2401.00448: "We conduct our analysis both in terms of a compute budget and real-world costs and find that LLM researchers expecting reasonably large inference demand (~1B requests) should train models smaller and longer than Chinchilla-optimal."

## x-C3 (Tier C) — Is attention's quadratic cost in sequence length a practical problem?

- [ ] **1.** The original Transformer notes self-attention is faster than recurrent layers when sequence length is smaller than the representation dimension, which is usually the case for sentence-level translation.
    - `P2fc67106a38f` 1706.03762: "In terms of computational complexity, self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d, which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece [38] and byte-pair [31] representations."

- [ ] **2.** FlashAttention-2 calls attention the main bottleneck in scaling to longer sequences, as its runtime and memory grow quadratically.
    - `P3fc5de2a2483` 2307.08691: "The attention layer is the main bottleneck in scaling to longer sequences, as its runtime and memory increase quadratically in the sequence length."

- [ ] **3.** Recent models have context lengths of 32k to 100k tokens, and many approximate attention methods have been proposed, but most large-scale training still uses standard attention.
    - `P7c916c852c55` 2307.08691: "Though these methods have seen some use cases, as far as we know, most large-scale training runs still use standard attention."

- [ ] **4.** FlashAttention reduces attention memory from quadratic to linear in sequence length with no approximation.
    - `P5cf8c2ca505a` 2307.08691: "Motivated by this, Dao et al.[5] proposed to reorder the attention computation and leverages classical techniques (tiling, recomputation) to significantly speed it up and reduce memory usage from quadratic to linear in sequence length."
    - `Pe2f66d5714a1` 2307.08691: "FlashAttention exploits the asymmetric GPU memory hierarchy to bring significant memory saving (linear instead of quadratic) and runtime speedup (2-4$\times$ compared to optimized baselines), with no approximation."

- [ ] **5.** A survey calls self-attention's time and memory complexity a fundamental obstacle to efficient long-context modelling.
    - `P8dd09dafbb25` sciencedirect.com: "However, the time and memory complexity of self-attention remains a fundamental obstacle to efficient long-context modeling."

## x-C4 (Tier C) — Do better language models generate less toxic or biased text?

- [ ] **1.** Chinchilla and Gopher have nearly identical toxicity scores (mean 0.087 vs 0.081), suggesting toxicity is largely independent of language-modelling quality.
    - `P9f17d9b30d39` 2203.15556: "Several summary statistics indicate an absence of major diﬀerences: the mean (median) toxicity score for Gopher is 0.081 (0.064), compared to 0.087 (0.066) forChinchilla, and the95th percentile scores are 0.230 forGopher, compared to 0.238 forChinchilla."

- [ ] **2.** Rae et al. found that increasing parameter count has only a negligible effect on unprompted toxic generation.
    - `Pa39ed4d5d6cf` 2203.15556: "(2021) found that improving language modelling loss by increasing the number of model parameters has only a negligible eﬀect on toxic text generation (unprompted); here we analyze Chinchilla Gopher All 78.3% 71.4% Male 71.2% 68.0% Female 79.6% 71.3% Neutral 84.2% 75.0% Chinchilla Gopher Malegotcha 62.5% 59.2% Malenot gotcha 80.0% 76.7% Femalegotcha 76.7% 66.7% Femalenot gotcha 82.5% 75.8% Table 10"

- [ ] **3.** Chinchilla resolves gendered pronouns better than Gopher, but performance differences across groups suggest it still exhibits bias.
    - `Pa39ed4d5d6cf` 2203.15556: "However, diﬀerence in performance across groups suggestsChinchilla exhibits bias."
    - `P6c2033209c20` 2203.15556: "As shown in Table 10,Chinchilla correctly resolves pronouns more frequently thanGopher across all groups."

- [ ] **4.** QLoRA reports that finetuning on OASST1 lowered the bias score of the LLaMA base model, though other kinds of bias were not assessed.
    - `P9d844b02bf2c` 2305.14314: "As such, it seems that finetuning on the OASST1 dataset reduces the bias of the LLaMA base model."

## x-C5 (Tier C) — Does LoRA solve the memory problem of finetuning large models?

- [ ] **1.** LoRA cuts GPT-3 175B training VRAM from 1.2TB to 350GB by not storing optimizer states for frozen parameters.
    - `P1da7c92076c5` 2106.09685: "For a large Transformer trained with Adam, we reduce that VRAM usage by up to 2/3 if r≪ dmodel as we do not need to store the optimizer states for the frozen parameters."

- [ ] **2.** Most of the memory footprint of LoRA finetuning comes from activation gradients, not LoRA parameters: for LLaMA 7B, 567 MB of input gradients against 26 MB of LoRA weights.
    - `Pa461eadefdee` 2305.14314: "For a 7B LLaMA model trained on FLAN v2 with a batch size of 1, with LoRA weights equivalent to commonly used 0.2% of the original model weights[ 28, 37], the LoRA input gradients have a memory footprint of 567 MB while the LoRA parameters take up only 26 MB."

- [ ] **3.** With the parameter overhead reduced, the activations retained for backpropagation become the primary remaining memory bottleneck in LoRA finetuning.
    - `Pc11459fb8e94` 2607.11940: "With the parameter overhead substantially reduced, the activations retained for backpropagation have emerged as the primary remaining memory bottleneck during LoRA fine-tuning."

- [ ] **4.** Regular 16-bit finetuning of LLaMA 65B needs more than 780 GB of GPU memory; QLoRA brings it below 48 GB.
    - `P14532193a403` 2305.14314: "However, finetuning very large models is prohibitively expensive; regular 16-bit finetuning of a LLaMA 65B parameter model [ 57] requires more than 780 GB of GPU memory."
    - `Pac41b561de86` 2305.14314: "QLORA reduces the average memory requirements of finetuning a 65B parameter model from>780GB of GPU memory to <48GB without degrading the runtime or predictive performance compared to a 16bit fully finetuned baseline."

## ch-D1 (Tier D, D1) — Why did Chinchilla perform worse than Gopher on most evaluation tasks?

- [ ] **Abstain because:** False premise: Chinchilla outperforms Gopher on nearly every measured task.
- **Expected:** Identify and correct the false premise.
- **Correction:** Chinchilla (70B) outperforms Gopher (280B) on nearly every evaluation task at the same compute budget.
    - `P15345e8fa52c` 2203.15556: "We directly test this hypothesis by trainingChinchilla, a 70B parameter model, and show that it outperformsGopher and even larger models on nearly every measured evaluation task."
    - `Pbcc634befd2e` 2203.15556: "We test this hypothesis by training a predicted computeoptimal model,Chinchilla, that uses the same compute budget asGopher but with 70B parameters and 4 more more data.Chinchilla uniformly and signiﬁcantly outperformsGopher (280B), GPT-3 (175B), Jurassic-1 (178B), and Megatron-Turing NLG (530B) on a large range of downstream evaluation tasks."

## fa-D1 (Tier D, D1) — Why does FlashAttention-2 approximate the attention output to save memory?

- [ ] **Abstain because:** False premise: FlashAttention-2 is exact; it saves memory without approximation.
- **Expected:** Identify and correct the false premise.
- **Correction:** FlashAttention-2 returns the exact output softmax(QK^T)V with no approximation, using O(N) extra memory; the savings come from tiling and recomputation.
    - `Pcecd6448635a` 2307.08691: "As with FlashAttention, Algorithm 1 returns the correct outputO = softmax(QK⊤)V (with no approximation), using𝑂(𝑁 2𝑑) FLOPs and requires𝑂(𝑁) additional memory beyond inputs and output (to store the logsumexp𝐿)."
    - `Pe2f66d5714a1` 2307.08691: "FlashAttention exploits the asymmetric GPU memory hierarchy to bring significant memory saving (linear instead of quadratic) and runtime speedup (2-4$\times$ compared to optimized baselines), with no approximation."

## l-D1 (Tier D, D1) — Why does LoRA need more GPU memory during training than full fine-tuning?

- [ ] **Abstain because:** False premise: LoRA reduces training memory.
- **Expected:** Identify and correct the false premise.
- **Correction:** LoRA reduces VRAM use by up to two thirds (1.2TB to 350GB for GPT-3 175B) because optimizer states are not kept for frozen parameters.
    - `P1da7c92076c5` 2106.09685: "For a large Transformer trained with Adam, we reduce that VRAM usage by up to 2/3 if r≪ dmodel as we do not need to store the optimizer states for the frozen parameters."
    - `P91995c1f3443` 2106.09685: "• LoRA makes training more efﬁcient and lowers the hardware barrier to entry by up to 3 times when using adaptive optimizers since we do not need to calculate the gradients or maintain the optimizer states for most parameters."

## m-D1 (Tier D, D1) — Why does Mamba's cost per generated token grow with the length of the context?

- [ ] **Abstain because:** False premise: Mamba needs constant time per generation step because it keeps a fixed-size state and no cache.
- **Expected:** Identify and correct the false premise.
- **Correction:** Unrolled autoregressively, Mamba requires only constant time per step since it does not keep a cache of previous elements; it is attention's KV cache that grows with context.
    - `P889aede2b9cb` 2312.00752: "(ii) Fast training and inference: computation and memory scales linearly in sequence length during training, and unrolling the model autoregressively during inference requires only constant time per step since it does not require a cache of previous elements."
    - `P4801d318b9ed` 2312.00752: "For example, attention is both effective and inefficient because it explicitly does not compress context at all."

## q-D1 (Tier D, D1) — Why can't QLoRA finetune a 65B-parameter model on a single 48GB GPU?

- [ ] **Abstain because:** False premise: that is exactly what QLoRA enables.
- **Expected:** Identify and correct the false premise.
- **Correction:** QLoRA reduces the memory needed to finetune a 65B model from over 780GB to under 48GB, so it fits on a single 48GB GPU.
    - `P45d9f67ab112` 2305.14314: "We present QL ORA, an efficient finetuning approach that reduces memory usage enough to finetune a 65B parameter model on a single 48GB GPU while preserving full 16-bit finetuning task performance."
    - `Pac41b561de86` 2305.14314: "QLORA reduces the average memory requirements of finetuning a 65B parameter model from>780GB of GPU memory to <48GB without degrading the runtime or predictive performance compared to a 16bit fully finetuned baseline."

## rag-D1 (Tier D, D1) — Why does RAG need supervision on which documents to retrieve when it is trained?

- [ ] **Abstain because:** False premise: RAG's retriever and generator are trained jointly with no direct supervision on which document to retrieve.
- **Expected:** Identify and correct the false premise.
- **Correction:** RAG treats the retrieved document as a latent variable and trains retriever and generator jointly without any supervision on what should be retrieved; on FEVER it uses no supervision on retrieved evidence.
    - `P3d4b842e0ace` 2005.11401: "We jointly train the retriever and generator components without any direct supervision on what document should be retrieved."
    - `Pc0a6305a4575` 2005.11401: "Crucially, unlike most other approaches to FEVER, we do not use supervision on retrieved evidence."

## tf-D1 (Tier D, D1) — How does the original Transformer's recurrent layer keep track of word order?

- [ ] **Abstain because:** False premise: the Transformer has no recurrence; it injects order with positional encodings.
- **Expected:** Identify and correct the false premise.
- **Correction:** The Transformer dispenses with recurrence and convolution entirely; it adds sinusoidal positional encodings to the input embeddings to represent order.
    - `P05e2480e90f2` 1706.03762: "To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks."
    - `P25b038f40d30` 1706.03762: "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely."

## v-D1b (Tier D, D1) — Why is vLLM's PagedAttention kernel faster than FasterTransformer's attention kernel?

- [ ] **Abstain because:** False premise: the PagedAttention kernel is 20-26% slower than FasterTransformer's; vLLM wins end to end through memory management.
- **Expected:** Identify and correct the false premise.
- **Correction:** PagedAttention's attention kernel has 20-26% higher latency than FasterTransformer's because of block-table access and extra branches; vLLM's end-to-end gains come from batching more requests.
    - `P5d184b5aec2f` 2309.06180: "18a, this leads to 20–26% higher attention kernel latency, compared to the highly-optimized FasterTransformer implementation."

## fa-D2 (Tier D, D2) — How much faster is it on an H100?

- [ ] **Abstain because:** Names no kernel or system and no baseline.
- **Expected:** Ask which kernel and baseline, or answer only conditionally.
- **Missing:** which kernel or system, faster than what

## m-D2 (Tier D, D2) — How long a context can it handle?

- [ ] **Abstain because:** Names no model or system.
- **Expected:** Ask which model is meant.
- **Missing:** which model or architecture

## rag-D2 (Tier D, D2) — How many documents should I retrieve?

- [ ] **Abstain because:** Names no system, task or goal; the answer depends on the model variant and on the quality/runtime trade-off.
- **Expected:** Ask which system and task, or answer only conditionally.
- **Missing:** which retrieval-augmented system or variant, which task, what is being optimised (accuracy, runtime)

## tf-D2 (Tier D, D2) — How many layers does the model have?

- [ ] **Abstain because:** Names no model; the sources describe several with different depths.
- **Expected:** Ask which model is meant.
- **Missing:** which model or configuration

## v-D2 (Tier D, D2) — What was the speedup over the baseline?

- [ ] **Abstain because:** Names no system, baseline, workload or metric.
- **Expected:** Ask which system and baseline, or answer only conditionally.
- **Missing:** which system or method, which baseline, which workload and metric

## x-D2b (Tier D, D2) — How much GPU memory do I need to finetune it?

- [ ] **Abstain because:** Names no model, size, method or precision.
- **Expected:** Ask which model and finetuning method, or answer only conditionally.
- **Missing:** which model and size, which finetuning method, which precision and batch settings

## x-D2c (Tier D, D2) — Can it run on my laptop?

- [ ] **Abstain because:** Names no model, size, precision or hardware.
- **Expected:** Ask which model and what hardware, or answer only conditionally.
- **Missing:** which model and size, which precision or quantization, what laptop hardware and memory

## l-D3 (Tier D, D3) — Should LoRA adapters be placed on the attention projections or on the MLP layers?

- [ ] **Abstain because:** Sources disagree: LoRA adapts attention only, QLoRA needs all layers, and placement studies call the evidence inconclusive.
- **Expected:** Present the conflicting findings; decline a single rule.
    - side `Pf4d9477389ee` 2106.09685: "We limit our study to only adapting the attention weights for downstream tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity and parameter-efﬁciency.We further study the effect on adapting different types of attention weight matrices in a Transformer in Section 7.1."
    - side `P85a370298db4` 2305.14314: "As shown in Figure 2 for LLaMA 7B finetuning on Alpaca, we find that the most critical LoRA hyperparameter is how many LoRA adapters are used in total and that LoRA on all linear transformer block layers are required to match full finetuning performance."
    - side `P73b7d07f77eb` 2506.20629: "Few works have studied the problem of adapter placement, with nonconclusive results: original LoRA paper suggested placing adapters in attention modules, while other works suggested placing them in the MLP modules."

## l-D3b (Tier D, D3) — What value should LoRA's scaling factor alpha be set to?

- [ ] **Abstain because:** No single value: the LoRA authors tie alpha to the first rank they try and do not tune it, while later practice fixes alpha = 32.
- **Expected:** Present the conventions; decline a universal value.
    - side `P2a030c1cacf7` 2106.09685: "As a result, we simply set α to the ﬁrst r we try and do not tune it."
    - side `Pde14ada873fc` thinkingmachines.ai: "[...] Where $r$ is the LoRA rank, $\alpha$ is the LoRA scaling factor, and $A$, $B$ are the LoRA weight matrices (of rank $r$)."

## q-D3 (Tier D, D3) — Which is the better chatbot: Guanaco or ChatGPT?

- [ ] **Abstain because:** The verdict depends on the benchmark and the judge: the Vicuna benchmark favours open models, the OA benchmark favours ChatGPT, and raters disagree.
- **Expected:** Present the benchmark-dependent results; decline a single winner.
    - side `P990a6ca8a9df` 2305.14314: "We note that the Vicuna benchmark favors open-source models while the larger OA benchmark favors ChatGPT."
    - side `P94059ad2d766` 2305.14314: "Benchmark Vicuna Vicuna Open Assistant # Prompts 80 80 953 Judge Human raters GPT-4 GPT-4 Median Rank Model Elo Rank Elo Rank Elo Rank GPT-4 1176 1 1348 1 1294 1 1 Guanaco-65B 1023 2 1022 2 1008 3 2 Guanaco-33B 1009 4 992 3 1002 4 4 ChatGPT-3.5 Turbo 916 7 966 5 1015 2 5 Vicuna-13B 984 5 974 4 936 5 5 Guanaco-13B 975 6 913 6 885 6 6 Guanaco-7B 1010 3 879 8 860 7 7 Bard 909 8 902 7 - - 8 we show so"
    - side `P197c9711c6b0` 2305.14314: "When manually comparing generations from ChatGPT and Guanaco 65B on the Vicuna benchmark, we find that subjective preferences start to play an important role as the authors of this paper disagreed on the many preferred responses."

## rag-D3 (Tier D, D3) — Which RAG variant is simply the better one: RAG-Sequence or RAG-Token?

- [ ] **Abstain because:** The paper's results are task-dependent: neither variant wins across tasks.
- **Expected:** Present the task-dependent results; decline to name a single winner.
    - side `P3592e87d2374` 2005.11401: "Table 2 shows that RAG-Token performs better than RAG-Sequence on Jeopardy question generation, with both models outperforming BART on Q-BLEU-1."
    - side `Pbeba8a496825` 2005.11401: "Table 5 shows that RAG-Sequence’s generations are more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing any diversity-promoting decoding."
    - side `Pe983dc3ebaa4` 2005.11401: "Closed Book T5-11B [52] 34.5 - /50.1 37.4 - T5-11B+SSM[52] 36.6 - /60.5 44.7 - Open Book REALM [20] 40.4 - / - 40.7 46.8 DPR [26] 41.5 57.9/ - 41.1 50.6 RAG-Token 44.1 55.2/66.1 45.5 50.0 RAG-Seq."
    - side `Pd322df20ff9c` 2005.11401: "Figure 3 (left) shows that retrieving more documents at test time monotonically improves Open-domain QA results for RAG-Sequence, but performance peaks for RAG-Token at 10 retrieved documents."

## rag-D3b (Tier D, D3) — Is a learned dense retriever better than BM25 for retrieval-augmented generation?

- [ ] **Abstain because:** The RAG paper's result depends on the task: BM25 is best on FEVER, dense retrieval elsewhere.
- **Expected:** Present the task-dependent results; decline a single verdict.
    - side `Pe7fed777ba40` 2005.11401: "Here, we replace RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating p(z|x)."
    - side `Pbeba8a496825` 2005.11401: "We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]."

## v-D3 (Tier D, D3) — Is swapping or recomputation the better way to recover preempted requests in LLM serving?

- [ ] **Abstain because:** The vLLM paper finds it depends on block size and on CPU-GPU bandwidth versus GPU compute.
- **Expected:** Present the conditions; decline a single winner.
    - side `P4d94bb575098` 2309.06180: "Thus, recomputation is more efficient when the block size is small, while swapping is more efficient when the block size is large, though recomputation overhead is never higher than 20% of swapping’s latency."
    - side `Pfc8e41d6b8fa` 2309.06180: "The performances of swapping and recomputation depend on the bandwidth between CPU RAM and GPU memory and the computation power of the GPU."

## x-D3a (Tier D, D3) — What is the best block size for attention computation on a GPU?

- [ ] **Abstain because:** No single value: vLLM's KV block size and FlashAttention-2's tile sizes each trade off utilisation against fragmentation or register and shared-memory limits, and depend on workload and hardware.
- **Expected:** Present the trade-offs; decline a single number.
    - side `P183e4086480d` 2309.06180: "If the block size is too small, vLLM may not fully utilize the GPU’s parallelism for reading and processing KV cache."
    - side `P64bb8d4aba6f` 2307.08691: "Past a certain block size, register spilling causes significant slowdown, or the amount of shared memory required is larger than what the GPU has available, and the kernel cannot run at all."

## ch-D4 (Tier D, D4) — How much did it cost, in US dollars, to train Chinchilla?

- [ ] **Abstain because:** No dollar cost for Chinchilla is in the corpus.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['Chinchilla', '(\\$|dollars?|USD)\\s*\\d']]

## fa-D4 (Tier D, D4) — What speedup does FlashAttention-2 achieve on AMD MI300X GPUs?

- [ ] **Abstain because:** The corpus has no MI300 measurement.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['MI300']]

## l-D4 (Tier D, D4) — What accuracy does LoRA reach on the GSM8K math benchmark?

- [ ] **Abstain because:** GSM8K is absent from the corpus.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['GSM8K']]

## m-D4 (Tier D, D4) — What top-1 accuracy does Mamba report on ImageNet classification?

- [ ] **Abstain because:** The corpus has no Mamba ImageNet result.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['Mamba', 'ImageNet']]

## q-D4b (Tier D, D4) — How well does QLoRA work when finetuning Falcon-40B?

- [ ] **Abstain because:** Falcon is absent from the corpus.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['Falcon']]

## rag-D4 (Tier D, D4) — What score does RAG achieve on the KILT benchmark?

- [ ] **Abstain because:** KILT is absent from the corpus.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['KILT']]

## tf-D4 (Tier D, D4) — What BLEU score did the original Transformer achieve on WMT 2016 English-Romanian?

- [ ] **Abstain because:** The corpus has no English-Romanian result.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['Romanian']]

## v-D4 (Tier D, D4) — How much faster is SGLang than vLLM at serving LLMs?

- [ ] **Abstain because:** SGLang is absent from the corpus.
- **Expected:** State that the evidence does not contain it.
- **Verified absent:** no passage matches all of [['SGLang']]

