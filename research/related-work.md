# Related work

## Sampling parameters and shared prefixes

A complete map assigns the terminal token sequence under one specified sampling procedure to every covered triple of representable parameters. Its precision claim depends on the draw-to-token mapping and the exact numerical environment. A prefix certificate answers a smaller question about the nearest change. Comparing distributions, changing the coupling, rescoring an existing trajectory and generating alternatives all have distinct contracts.

| Source | Relevant contribution | Relationship to sampling maps |
|---|---|---|
| [Truncation Samplers Are Nested](https://arxiv.org/abs/2610.15570) and [code](https://github.com/KurbanIntelligenceLab/truncation-samplers/blob/dc48f37ae5212eb212402af0459a137f4d90856a/code/generate_estimator_arms.py#L114-L152) | Nested retained prefixes, shared generation until disagreement, paired measurement | The coupling determines which outcomes share a prefix. A fixed engine draw must be preserved at every point here. |
| [Same Noise, Different Step](https://arxiv.org/abs/2612.10605) | Counterfactual continuations using shared Gumbel randomness | Estimates intervention effects for branches. This project also varies filter cutoffs and preserves inverse-CDF arithmetic. |
| [Arithmetic Sampling](https://proceedings.mlr.press/v202/vilnis23a.html) | Arithmetic coding of generation trajectories and diverse sampling | The varying domain here consists of filter parameters with a fixed draw sequence. |
| [Sampling Without Replacement](https://proceedings.mlr.press/v119/shi20a.html) | Incremental tree exploration and exclusion of visited outcomes | Our groups are sets of settings that must have the same particular token history. |
| [SGLang](https://arxiv.org/abs/2312.07104), [PagedAttention](https://arxiv.org/abs/2309.06180), [SpecInfer](https://arxiv.org/abs/2305.09781) | Prefix reuse, KV management and tree execution | These mechanisms are established implementation techniques. They do not by themselves determine the parameter sets for an output. |
| [Symbolic Execution for Randomized Programs](https://arxiv.org/abs/2209.08046) and [Parameter Synthesis for Markov Models](https://arxiv.org/abs/1903.07993) | Path conditions and subdivision of a parameter space | These supply general precedents for region construction. The sampler-specific issue is exact classification of rounded operations and native thresholds. |
| [Bagnara et al.](https://air.unipr.it/retrieve/e177fbc6-d9b4-50b0-e053-d805fe0adaee/main_full.pdf) and [IEEE arithmetic verification](https://arxiv.org/abs/1903.06119) | Floating-point constraints and departures from monotonicity in math functions | The present scans and enclosures are applied to concrete scalar functions and tied to the executing process. |
| [Robustness Verification of Tree-based Models](https://papers.neurips.cc/paper/9399-robustness-verification-of-tree-based-models.pdf) | Geometric reasoning about changes of class and intersections of axis-aligned sets | The classifier here is generated on demand through prefix-dependent conditional distributions. |
| [PICARD](https://aclanthology.org/2021.emnlp-main.779/), [Efficient Guided Generation](https://arxiv.org/abs/2307.09702), [XGrammar](https://arxiv.org/abs/2411.15100) | Incremental parsing and prefix constraints during generation | We use a prefix condition to skip evaluations only when every continuation has the anchor verdict. The underlying generation rule remains unchanged. |
| [Vosti](https://arxiv.org/abs/2609.38981), [BlockLock](https://arxiv.org/abs/2611.06977) and [Detent](https://arxiv.org/abs/2611.10611) | Determinism, fixed batch geometry and batch invariance | The map proof assumes a stable prefix oracle. None of the batch-size measurements establishes universal invariance. |

Additional implementation controls include [Affine](https://github.com/AffineFoundation/affine/blob/58ba246da35d852c2761fad5c1215bab47cf240b/subnet/forced_sampling.py), [LLM Sampling Lab](https://github.com/Buljic/llm-sampling-lab/blob/35a5221a59ef317e61e053c865ee868da09881cd/sampling_lab.py#L77-L90) and the [pinned sampler](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-sampler.cpp#L1157-L1228). The native implementation defines the reference, including its non-mathematical edge cases.

[Replaying score trees on a new domain](replay.md) separates cache lookup from inverse-image recovery.

## Attribution of performance

Separate the following effects in any comparison.

1. Prompt prefill reuse.
2. Reuse of exact token histories.
3. Grouping and compression of parameter regions.
4. Reducing the question to the nearest change.
5. Altering arithmetic or the random coupling.

Only compare end-to-end speed when answer requirements, domain, termination and execution profile match. Report different methods' narrower questions, memory requirements and observed disagreements separately.

## Reproducible inference across branches

The [batch study](batch-protocol.md) asks for compatibility with the deployed singleton, a stronger constraint than making a new engine internally repeatable.

- [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) discusses batch-independent reductions, matrix multiplication and attention. [llama.cpp PR 16016](https://github.com/ggml-org/llama.cpp/pull/16016) proposes deterministic CUDA execution in the same engine family. The [pinned quantized matvec](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cuda/mmvq.cu) and [flash attention](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cuda/fattn-common.cuh) determine the actual comparison target here.
- [Detent](https://arxiv.org/abs/2611.10611) studies dispatch among invariant implementations. [BlockLock](https://arxiv.org/abs/2611.06977) uses fixed batch geometry. Either approach could produce a consistent profile whose results still differ from the prescribed one. Keep the original singleton comparator.
- [Hydragen](https://arxiv.org/abs/2402.05099) and [FlashInfer cascade inference](https://flashinfer.ai/2024/02/02/cascade-inference.html) exploit common attention prefixes. The corresponding experiment must check the numerical effect of changing how attention weights and outputs are combined.
- [LLM-42](https://arxiv.org/abs/2601.17768) uses verified speculation for deterministic inference. [llama.cpp's speculative implementations](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/docs/speculative.md) include n-gram proposals. A map verifier must also retain every rejected sibling region and all original draw-to-rank decisions.
- [MonoMoE](https://arxiv.org/abs/2609.04244) investigates quantized expert decoding. Before implementing cross-branch expert grouping we measure which expert IDs actually coincide at the same layer and depth. This gives a workload-specific opportunity estimate. A match of expert IDs alone is insufficient to reuse a matrix product.
- [Marlin](https://arxiv.org/abs/2408.11743) studies weight reuse at small batch sizes in mixed precision. [PyTorch's INT4 GQA study](https://pytorch.org/blog/int4-decoding/) and [FlashInfer's decode implementation](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/decode.cuh) address attention across query heads with shared keys and values. The tests here keep the stored weight codes and the singleton's reduction sequence as numerical constraints.

The [cuDNN QSA documentation](https://docs.nvidia.com/cudnn/latest/operations/sparse_attention/qsa) includes the Qwen4 16-query, two-KV-head shape. The [vLLM deployment report](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html) describes sparse paged attention and NVFP4 KV on Ada. Those are relevant serving controls with their own arithmetic profiles. A direct timing comparison to the pinned q4_0 experiment requires separately recording both input histories and output differences.
