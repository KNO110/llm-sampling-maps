# Qwen4-35B-A3B execution study

## Target and controls

The [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [vLLM implementation notes](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html) describe a hybrid architecture. The actual comparator here is the [b13171 graph](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/qwen4exp.cpp) on one RTX 4090, with the [specified split GGUF](../docs/qwen4.md) and q4_0 KV. We use 40 backbone layers. Thirty have recurrent state. Ten use sparse attention with pooled keys. Each layer routes to eight of 256 experts. The embedding table is mapped on the host.

Preserve the deployed single-sequence arithmetic as the oracle. Compare all common prefix payloads and count any missing prefix on either side. Require identical termination and token IDs everywhere in a complete map before reporting acceleration. Report loading and the shorter timed construction scope separately. Batch layouts and state copies stay experimental.

### Engineering cases

* Repeat the HumanEval/76 seed 137 control with two retained whole-prefix states. The [first full comparison](batch-results.md#first-complete-map-pairs) used 4,102 prefix histories and three distinct terminal labels.
* Try to finish the previously censored HumanEval/154 seed 137 job. Preserve the old 300 s result. This additional study uses a fresh depth-first control with up to 1,850 s, a full record of ordered heads and no prefix-count limit. Check the original partial assignment and 28,570 prefix records before using the longer control. Measure an eight-slot configuration with up to 1,450 s. Any incomplete or numerically different result is ineligible for a speed ratio.
* Distinguish an improvement to a trajectory with a long common prefix from the benefit of avoiding repeated visits to that prefix. One optimization may help even when there is no useful cross-branch concurrency.

## State retention

A recurrent layer may hold only the state at the end of the sequence. A shared suffix of token IDs does not imply a shared state. Every clone must contain the entire retained history, including attention, indexer and recurrent state. At a fork save a whole state while a free slot remains. An earlier [overwrite experiment](state-results.md) changed the ordered scores on a second hybrid architecture. Occupied slots stay untouched in the single-sequence cache policy.

The independent whole-lane experiment keeps a prompt slot. For a lane switch, accept only source histories that are prefixes in their entirety. When none of the active states applies, use the prompt and replay the missing history. Check a rotating sequence of alternative input token IDs to distinguish a state-transfer failure from an arithmetic change. The [CPU probe](data/compute/q4-cpu-lanes.jsonl) checked one prompt and two lanes of eight prescribed steps. Serial physical rows reproduced every prefix. A simultaneous two-row forward changed all 16 non-root payloads. These are execution controls, separate from full-map timings.

## Where the time goes

The [singleton measurements](batch-results.md#operator-costs) show that the quantized matrix-vector products account for 55–57% of recorded activity duration. Expert operations account for only a subset. The [route observer](batch-results.md#measured-qwen4-expert-overlap) measured how often the same depth and layer reuse an expert ID. Duplicate selections made up 1.92–7.88% of all selected-expert requests over the three measured maps. Routing coincidence alone cannot replace two products on different hidden vectors with one.

## Equal-depth CUDA hypotheses

The lab tests three independent interventions in addition to the dense projection controls.

1. For the routed products, use the sample dimension of the original singleton kernel to cover multiple tokens. Keep the singleton warp count, quantized block order, gate and reduction. Each sample has an independent expert index vector and activation stride.
2. Run each column of the floating-point router through the original single-vector dispatch when its shape qualifies. This can trade launch overhead for reproducibility.
3. For each selected sparse-attention pool, compute its rank using warp ballots and integer population counts. The comparator is the pool index followed by the position in the selected list. Write all four cells of the pool using this rank. Tail and padding entries have their own destinations. The mask and the index list follow the same ordering.

The [probe](../experiments/hybrid_probe.py) changes the prescribed tokens and rotates the physical order. The first path is checked against an independent unmodified trajectory. The other paths provide paired ablations within each test build. They do not replace the complete-tree check using original singleton records.

### Padding lemma

In the b13171 implementation a list with r real pools has padded length P(r) = 64 (floor(r/64) + 1). The last slot is always unused. Suppose a batch consists of B equally long text histories, one new token per sequence, with the same r complete pools and no shifting, omitted positions or uneven padding. The concatenated pool list contains Br logical records, including distinct references to any common cells.

For nonnegative integer r and positive integer B,

~~~text
64 ceil(P(Br) / (64 B)) = P(r).
~~~

Write r = 64q + s with 0 ≤ s < 64. Then P(Br)/64 = Bq + floor(Bs/64) + 1. The final two terms form an integer from 1 to B inclusive. Dividing by B and rounding up gives q + 1. This recovers the padded per-query list length without a host read of the scores.

For text-only causal decode each row's visible pools form one consecutive range in the concatenation. Reorder selected visible entries before the masked entries, preserving numerical pool order within each set. Under the additional assumption that the selected live set is the same, this restores the singleton list's valid positions before appending the tail. It does not prove that the sets always agree. Score rounding and ties at the selection boundary remain subject to testing. Unequal lengths are outside this lemma. The pairs (65, 61) and (63, 63) have the same total and different per-row padded lengths. [Arithmetic and layout checks](../tests/test_hybrid_layout.py)

## Locating the first score change

The [first layer traces](data/compute/q4-layers.jsonl) implicated the per-layer BF16 projection. Routing each column through the original single-vector kernel corrected the first step. For three prescribed continuations the first later differences occurred at steps 5, 9 and 2. Their positions survived cyclic permutation and using duplicates. Inspecting every operation in the graph changed fusion and even altered the single-sequence reference. The [trajectory controls](data/compute/q4-bf16-track.jsonl) record this failure.

The next experiment inserted [one named boundary at a time](data/compute/q4-cuts.jsonl). To account for physical cache addresses, the [attention probe](../src/backends/layer_probe.hpp) collected the first query, masks, K and V in selected row order, and attention output. Its single-sequence score payload was unchanged at the diagnostic step. The [first different buffer](data/compute/q4-gather.jsonl) was the second sparse attention query, with 568 changed binary32 words of 4,096. Observing only the first head or final block output had missed this earlier effect.

In the pinned [fused RMSNorm and RoPE implementation](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cuda/rope.cu), the tested 256-element head used 256 threads for one token and 64 for multiple tokens. Four products can enter a thread-local accumulation before the first exchange in the latter case. Floating-point addition need not preserve its value under that regrouping. The [geometry patch](../experiments/cuda/rope.py) keeps the singleton block size for every head of the batched decode. In the repeated [96-step probe](data/compute/q4-rope.jsonl), six configurations of three histories produced zero different payloads over 1,728 observations. These observations contain deliberate repeats.

The diagnostic probes can change graph fusion, and the set of checked histories is finite. The full [map pairs](throughput-extension.md) therefore undergo separate verification against the original single-sequence engine.

## Shared cache capacity

For a unified pool of P rows, a prompt of p tokens, a logical context L and the same output depth d for all active histories, require P ≥ 2L + 256. At positive depth use at most

~~~text
min(configured lanes, floor((P − p − 256) / (p + d)))
~~~

histories. A copy of the common prompt remains available. Even charging the entire prompt against every active history, the total requested cells plus 256 rows of slack fit P. There is capacity for at least one history up to p + d = L. This conservative bound assumes the engine's unified cache can allocate the requested rows. Recurrent-state storage, scratch space and other device allocations still require memory checks.

Form every needed clone before removing unused slots. Keep the remaining histories in the scheduler. Recover an evicted path by replay from a retained whole prefix or from the prompt. Recovery can be expensive. In the [15-lane comparison](data/compute/trials/pool15q129.json) the working set fit in 65,536 unified KV rows with at most five rows in a physical forward. All 22,544 prefixes were evaluated without replay. The measured device peak was 22,826,909,696 bytes.

The host alternative saves the full sequence state at each eligible fork. Budget checks include the byte-for-byte verification buffer. On the [same 15-answer grid](data/compute/trials/gridhost129.json), 14 restores passed verification and removed 3,070 replay tokens. This serial execution used approximately 1.0 GiB for saved states and verification at its peak.

## Eight simultaneous queries

The [profiled window](data/compute/trace47/source.json) started at depth 896 and covered 48 steps of eight teacher-forced histories from HumanEval/129. It matched 6,526 payloads including the earlier steps. [Recorded activity](data/compute/trace47/detail.json) included 422.1 ms in quantized matrix-vector products and 88.5 ms in floating matrix-vector products. The two main expert kernels accounted for about 31% of all summed kernel duration. Two serial float router shapes together accounted for about 9.1%. This motivates testing broadcast weights along an independent CUDA grid dimension. Trace collection and fixed inputs make those figures inappropriate as end-to-end map timings.

## Crossing eight rows

With ten active histories, the original widened implementation changed all ten first steps in a [prescribed continuation probe](data/compute/q4-wide-layers.jsonl). [Single-operation probes](data/compute/q4-wide-cuts.jsonl) left the reference and the candidate unchanged when observing the first layer's routed SwiGLU. The router and selected experts agreed, while the 512 observed SwiGLU elements differed. Placing an observation inside gate/up fusion altered the candidate and moved the first affected block.

The [revised dispatch](../experiments/cuda/expert_fusion.py) allows the original IQ4_XS gate/up fusion on the verified independent-sample path. The kernel still receives one column per sample and each sample keeps its own routing indices. The combined profile also [broadcasts router weights](../experiments/cuda/route_channels.py) along the channel grid. The [ten-lane repeat](data/compute/q4-gate-repair.jsonl) matched every tested step across three permutations and their duplicates. It covered 1,440 observations. The [15-lane map](data/compute/trials/fusion15q129.json) subsequently matched all 22,544 heads and 15 answers. This sequence of interventions identifies a useful combined configuration. It does not isolate a causal effect of each change.

The [shape sweep](data/compute/proj48.jsonl) informed a second set of tile choices, including the 260-row Q8_0 projections. These later trials reduced the 15-lane construction time from 41.95 to 40.80 seconds. The [complete timing table](run-table.md) retains the first mismatched map and the slower baselines.

## After sparse selection becomes active

The first [12-lane trial on the enlarged box](data/compute/trials/fastbox76.json) agreed up to depth 1,857. The next step was at context length 2,064, including the 206-token prompt. Once more than 512 complete four-cell pools are available, even a small change in indexing scores can change which pools survive.

The pinned [lightning indexer](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cuda/lightning-indexer.cu) selects a different path for four heads and at least eight simultaneous tokens. On this same task, [four physical rows per call](data/compute/trials/fourbox76.json) preserved all 17,404 prefix records. Keeping the original vector scoring kernel while restoring 12 simultaneous rows also [matched the whole tree](data/compute/verified/pickervec.json). The additional experiment with individually padded selection lists [also matched](data/compute/verified/pickerboth.json), taking 40.47 seconds compared with 39.41 for the vector change alone. The named wide profile includes the vector choice. The separate list conversion remains an ablation.

Agreement applies to the tested prompt and execution profile. Ties and changes of context, compiler or kernel dispatch can affect pool selection. The [original score mismatch](negative-results.md#longer-runs-and-wider-batches) explains why that timing has no speed ratio.

## Setup cost

For an independent CLI check we used the two [singleton](../examples/qwen4.toml) and [CUDA tree](../examples/qwen4-tree.toml) configurations on the same arithmetic prompt. The earlier adapter staging directory was missing a Python dependency during the first CLI import. The control was rerun with the missing modules present. The [server receipt](data/compute/cli-q4.json) and [offline traversal](data/compute/verified/cli61.json) agree on 514 prefixes and one answer. A single terminal history provides a compatibility check with little useful concurrency.

Each run verifies both parts of the model. The [host hash experiment](data/compute/q4-shards.jsonl) alternated one worker, two workers, two workers and one worker over already staged files. Median SHA-256 time fell from 23.93 to 14.82 s. All part digests matched. The package now hashes separate files concurrently and combines the digests in file order. Rechecking file attributes catches ordinary concurrent modifications. It does not establish immutable storage. Results on a different disk or a cold page cache can differ substantially. No part of this saving is included in the decode speed ratios.
