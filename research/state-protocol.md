# Follow-up on long-prefix execution

This is a post hoc investigation of a measured case. The HumanEval 129 failure, the shape of the complete window and the presence of KV replay are already known. The questions concern real cost and reproducibility on this workload. They cannot establish a typical acceleration or a population failure rate.

## 1. Certified grade search

Use the original Nanbeige4.3-3B deployment, seed 42, prompt template, 16,384-token limit, context 18,432 and the original full binary32 domain. Start from an empty tree and an empty grading spool. Process the pending prefix with the smallest exact distance, breaking ties in favor of a deeper one. Check each first-seen final answer on a separate machine with the pinned HumanEval suite, in a new network-disabled container. Do not send prior labels, counterexample coordinates or any old map to the search.

Include setup of the sampling loop, token selection, KV replay, polling and communication with the checker, grade latency, and checkpointing in the reported search time. Give model load and prior scalar certification separately. Stop at a proved distance, a resource refusal, grading failure or 850 seconds. Keep unresolved areas. Compare the geometry-derived radius to the online result and the earlier wide traversal. Reusing the earlier answer table as a live checker would answer a different cost question.

Under a prefix oracle with a black-box terminal checker, every distinct sequence strictly inside the optimum radius must be certified to have the reference grade. A single opposite witness at the optimum also needs a grade. Without a prefix proof one can alter the checker on any unseen terminal sequence, leaving earlier checker observations unchanged. This gives a lower bound on the number of distinct terminal evaluations, conditioned on a fixed reference verdict and no equivalent decoded inputs. It does not imply a corresponding lower bound on hardware time.

For this case the eight sequences closer than B and B itself have 29,060 distinct nonterminal prefixes. The per-prefix work count is a prediction from the saved labels. It excludes forward passes that restore the active KV state. The online search is measured separately. Verification of one witness does not measure average search cost on coding problems.

## 2. Saving state on path changes

**Question.** Does staging single-sequence KV bytes in host memory avoid enough repeated forward work to justify the transfers? The reference implementation holds the current path. It removes the divergent suffix and regenerates any missing common path one token at a time.

Use [a host cache](../src/backends/sequence_cache.hpp) only in the experimental profile. On a substantial rollback it can save the current sequence before truncation. For a branch change, compare full token histories, select the saved path with the longest useful common prefix and require at least 32 avoided replay tokens. Restore to the original single sequence, verify the maximum position, read back every byte, roll back to the shared prefix, and generate the next head normally. The byte budget includes serialized payload, saved IDs and round-trip scratch. It excludes allocator overhead, the resident model and the live execution context.

A CPU feasibility check on SmolLM2 with CUDA hidden used 45 grid points, a 42-token limit, 32 MiB and a two-token threshold. The host cache restored seven states, avoided 46 replayed tokens, and matched 1,032 ordered candidate lists and head payloads. An early prototype ignored saved states when the requested history extended the current short path. The probe detected zero restores and the lookup was corrected before the GPU trial.

**GPU protocol.** Use the already discovered rectangular window on HumanEval 129. Probe returns to depths 128, 1,024 and 4,096 after truncation to depth 16. Compare an ordinary single path with 4,096 MiB of snapshot storage and byte verification. The acquisition of the first long path is reported separately. Require the exact head, an actual restore and the predicted replay count.

If the probes succeed, build the full window four times in the order strict, snapshot, snapshot, strict. Use the same progressive priority, a 32-token warmup, a fresh checkpoint with recorded heads, no prefix cap and 700 seconds per construction. Compare the measured total to the full window, compare each head to the first run by complete token path, and retain KV transfer cost, extra work, resident memory and any mismatches. Stop the variant on a mismatch. Successful comparisons are specific to these runs. The experimental mode remains separate.

**Baselines.** For a known window intended for complete construction, ordinary DFS is a strong control because it can often avoid replay with no snapshots. Progressive order answers a different question about earlier coverage around an anchor. Report both the benefit over progressive order and the actual cost of DFS.

## 3. Scheduling controls

The [simulation](../experiments/layers.py) compresses unary chains in each completed token trie. It recovers the exact number of unique heads and estimates additional singleton forwards for path restoration. The heap orders only the current domain lower bound and depth. An alternative rounds the integer distance numerator down to one leading bit and zero to three following bits **only for queue priority**. Region geometry, the unknown set and distance evaluation remain exact.

On the 192 earlier arithmetic tasks, measure mean complete centered volume after spending 25%, 50%, 75% and 100% of the unique-prefix count in modeled forward work. Include replay in the work spent. Compare remaining work and full completion costs. Do not treat simulated head counts as measured GPU latency. The original task set was used to develop this comparison.

## 4. Independent processes on one GPU

Conditional on the original allocation leaving at least 1,200 seconds, test whether multiple independent instances can improve throughput while preserving the original single-sequence shapes. Keep up to four workers resident, using the observed allocation of the preceding process to check available memory before loading another. Do not change GPU scheduling services or driver settings.

Take four earlier 1,024-token prefixes from HumanEval 129, HumanEval 115, scheduling and MATH 50. Keep each trajectory's own context length, fixed seed and prompt. Warm each process, then activate 1, 2, 4, 4, 2 and 1 workers in this order on the same four tasks. Skip infeasible widths. Measure wall time including coordination, prompt evaluation and verification against the saved native trace. Record device memory and startup separately. Stop on any token or ordered score mismatch. This is a process-level control on independent trajectories. It does not test a different batched kernel or imply a general bound on concurrent execution. For related work on sharing a device, see [LLMStation](https://www.usenix.org/conference/atc25/presentation/he-yongjun).

## Prior work

The scheduling and cache mechanisms are related to [RadixAttention](https://arxiv.org/abs/2312.07104), [prefix reuse under latency constraints](https://arxiv.org/abs/2502.04677), [queue-informed eviction](https://arxiv.org/abs/2607.02525) and [persistent context structures](https://arxiv.org/abs/2610.16144). The runtime already offers [sequence state serialization](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/include/llama.h). The experimental question here is whether exact parameter-region scheduling with a single active context benefits from saving and restoring serialized states. We make no general cache-management priority claim.

## 5. Whole-sequence copies on hybrid networks

This follow-up was set after inspecting the strict Qwen4 map and the two CPU feasibility checks. The strict deployment reconstructs the recurrent state after branching. On the observed Qwen4 case it repeated 2,208 tokens. We test whether a small number of extra sequence slots can keep the state of a complete prefix alive until a sibling needs it. See [PrefixChain](https://arxiv.org/abs/2611.40264), [recurrent slot management](https://arxiv.org/abs/2612.07603) and [llama.cpp's whole-sequence restriction](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-memory-hybrid-idx.cpp).

Use the already measured local Qwen4-35B-A3B HumanEval 129 domain and 16,384-token limit. Test the reference, the same engine with two extra slots but no prefix retention, and retention in that larger context. The first is strict. Both changed configurations are experimental. Use forward order and then reverse order, a fresh context and a short warm-up per run. Compare all candidate head bytes by complete history and compare all geometric labels. Stop after the first triplet if any result differs. Exclude loading and warm-up from construction time. The unchanged larger geometry serves as a control for the effect of copying. The CPU feasibility tests have already shown non-invariance on another hybrid network. Successful GPU observations do not promote this option to strict.

~~~sh
python experiments/hybrid_state.py runs/branch35 --cpu --alias qwen35hybrid --until "$STOP"
python experiments/hybrid_state.py runs/branch4 --cpu --until "$STOP"
python experiments/hybrid_state.py runs/branch_gpu --source runs/arch-repeat/qwen4_35b --until "$STOP"
~~~

The original CPU replacement trials and the single-fork GPU trial use the branch implementation at `e0d351d`. For the CPU ablation vary `--slots` from 1 to 4, with a different output directory each time. The later variant retains existing slots and skips a save when full. On the GPU target only one fork needs saving, so the capacity of two is sufficient without replacement. Keep the observed execution profile in the results.

The follow-up CPU check for the revised policy uses the same fixed arithmetic prompt and eight previously specified seeds. Run a reference geometry, two extra slots without retention and two slots with retention. Keep all mismatches. Seed 42 was already used to diagnose the original failure. Seven seeds are additional probes on each model, with the same input and the same finite grid of 45 points.

~~~sh
python experiments/hybrid_seeds.py runs/seeds35 qwen35hybrid --until "$STOP"
python experiments/hybrid_seeds.py runs/seeds4 qwen4_35b --until "$STOP"
~~~
