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

## Setup cost

Each run verifies both parts of the model. The [host hash experiment](data/compute/q4-shards.jsonl) alternated one worker, two workers, two workers and one worker over already staged files. Median SHA-256 time fell from 23.93 to 14.82 s. All part digests matched. The package now hashes separate files concurrently and combines the digests in file order. Rechecking file attributes catches ordinary concurrent modifications. It does not establish immutable storage. Results on a different disk or a cold page cache can differ substantially. No part of this saving is included in the decode speed ratios.
