# End-to-end acceleration of complete maps

## Objective

Reduce elapsed time on one RTX 4090 for the same input IDs, weights, single-sequence reference, random draws, stopping rule, axes and terminal labels. Include all branches, including the ones that lead to incorrect programs. The 5× and 10× values are targets to test. Extrapolations from peak hardware rates, counts of paths or a single kernel cannot establish either result.

This is an engineering study on previously measured workloads. The existing observations and the CPU and laptop diagnostics informed its design. It does not provide an independent sample for claims about task quality.

## Controls and timing

Use the original b13171 library as the strict control, with one active sequence and depth-first traversal. For quantitative comparisons, start every run with an empty state store and a fresh model instance. The saved map supplies the target domain. Its labels and archived logits are used for independent comparison only. Sampling and branching in measured runs must depend solely on newly computed logits and the fixed draws. No prefix cutoff. Preserve incomplete, interrupted and numerically inconsistent trials.

- Primary time is measured from the call to build through closing the portable map. It includes prompt processing, traversal, replay, selection, geometric partitioning, checkpointing, decoding and export. The scripts also report validation time, one-time arithmetic setup, model load, warm-up, and their sum through reopening the map. Reference comparison is offline.
- Record all emitted candidate payloads for both variants. Check every ID and score bit of the ordered top 20 for every common nonterminal prefix. Align a prefix by the already matched parent and the next token ID. Require no unmatched prefixes in either tree, full coverage, and the same terminal token IDs and stopping reason at every setting. Include a second comparison against the archived map.
- Failed controls remain in the record. A byte match proves agreement on the tested trees. It does not prove a global numerical invariant. Modified kernels, alternate geometry and runtime switches always run under the experimental profile.
- Profile live singleton decoding at two depths before selecting kernel optimizations. [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) with individual CUDA graph nodes can introduce overhead. Report a separate uninstrumented interval and keep profiler measurements separate from end-to-end trials.
- Use the Nanbeige HumanEval/4 seed 71 window as the integration test. The larger initial targets are the known 14-answer HumanEval/129 box of 149,123,909,877,591,718 settings and the 27-point HumanEval/115 grid. Both have active reasoning and a 16,384-token cap. Include the 45,000-prefix scale even if a shorter diagnostic is faster. Alternate trial order when time permits and report the actual order and repeats. Use the best applicable singleton control. The shape and task count here do not support general confidence intervals.
- Run the Qwen4 route observer separately. Compare the three previously completed windows with two or more answers, retaining numerical failures. Measure how often branches at the same depth select the same feed-forward expert at the same layer. Discard routing IDs after aggregation. Identical routing can permit weight reuse. It does not imply identical activations or permit sharing outputs.

## Cost before new kernels

The [tree analysis](../experiments/tree_cost.py) reconstructs the trie from the complete terminal sequences. A sequence of length L requires the logits at depths 0 through L − 1. In lexicographic order the length of the common prefix with the preceding sequence is the largest common-prefix length with any earlier sequence. This follows because sequences sharing a prefix are contiguous in this order. A common prefix of length j means that the nodes at depths 0 through j have already been evaluated. The remaining contributions start at depth j + 1. We checked the totals against the independent construction counters.

Let w(d) count distinct nonterminal prefixes at depth d, V be their sum and H the longest chain. In a model with no speculative calls, unit-time forwards and at most B independent rows at a time, every schedule requires at least max(H, ceil(V/B)) rounds. No round can process a child before its parent returns the next-token partition. A barrier at each depth gives exactly the sum of ceil(w(d)/B) rounds. This model ignores replay, memory, unequal attention lengths and nonconstant forward time. The table gives ratios of singleton **round counts**, without a hardware speed claim.

| Complete workload | Prefixes | Longest chain | Width 4 | Width 8 | Width 16 | Unlimited |
|---|---:|---:|---:|---:|---:|---:|
| Nanbeige local 129 | 47,792 | 8,845 | 3.16 | 4.49 | 5.40 | 5.40 |
| Qwen4 local 129 | 2,937 | 2,651 | 1.11 | 1.11 | 1.11 | 1.11 |
| Nanbeige grid 115 | 44,940 | 5,017 | 3.40 | 5.63 | 8.00 | 8.96 |
| Nanbeige grid 129 | 93,326 | 15,070 | 2.85 | 4.01 | 5.07 | 6.19 |
| Nanbeige ledger | 334,767 | 16,384 | 3.55 | 6.91 | 10.38 | 20.43 |
| Nanbeige math 50 | 57,256 | 6,259 | 3.30 | 5.21 | 7.24 | 9.15 |
| Nanbeige math 9 | 206,132 | 16,384 | 3.50 | 5.81 | 8.40 | 12.58 |
| Nanbeige schedule | 187,403 | 16,384 | 3.51 | 5.56 | 7.67 | 11.44 |

The six grid runs spent 95.5–95.9% of measured construction time in model decode and 3.1–3.8% in candidate selection. Geometry took about one part in a thousand. At width 16 on grid 115, even a complete elimination of host work would require the average batched forward to cost less than about 1.68 singleton forwards for a 5× total gain. For the Qwen4 window, once redundant replay is eliminated, the unbranched initial segment dominates. This motivates separate tests of per-token cost and strategies that can cross a dependence.

### Causal speculation

A draft can use a previous occurrence of the last n generated IDs. The simulator makes one fixed proposal per round from the most recent indexed occurrence and stops accepting at the first differing token. In the current trajectory it cannot copy beyond the present position. At every split, the first branch in increasing token-ID order is traversed, with all other branches retained. The next verification head after the last accepted token is counted only if it exists. This models the round count under perfect parallel verification of a proposed chain. In real arithmetic, a batched verifier would also have to reproduce all original logits, including causal attention. This simulation grants that property for estimating opportunity only.

A two-token key with three proposed tokens reduced rounds by a factor of 1.50–1.65 across the six grids. It requested 1.97–2.33 times as many forward rows as the original tree. The 4-token and 8-token keys were more selective but saved fewer rounds. These results disfavor using this particular draft alone for a 5× goal. The estimates impose no bound on stronger draft models.

[Machine-readable counts](data/thinking/parallelism.jsonl) · [Earlier state experiments](state-results.md) · [Independent references](related-work.md)

## Engineering extensions

After examining the short width and kernel diagnostics, add three checks that address different failure modes.

* Repeat the high-branching 16-token extended-temperature map. Use the same input, complete binary32 box and integer checker. Compare to a new depth-first singleton, since the archived progressive order required 4,520 extra forwards.
* Run a three-answer Qwen4 HumanEval/76 map at seed 137. Compare fresh single-sequence replay to a pair of whole-prefix slots. Keep its numerical outcome separate from that of the dense model.
* Attempt fresh completion of the previously censored Nanbeige HumanEval/76 job at seed 71. Preserve the original outcome at 300 seconds. Give the new strict traversal up to 900 seconds and retain all failures. Before using it as a new control, check every prefix and every already known setting of the original partial result. A successful expansion is a separate engineering case and does not change the initial cohort's completion rate.

Use the same method for other previously censored targets if resources permit. The additional tasks are selected because their prefix trees or failure cases are informative. They do not form a random sample. The [paired verifier](../benchmarks/throughput.py) reports a speed ratio only when the explicit reference is a fresh complete singleton, the problem settings and model profile match and the counts, bit comparisons and pointwise labels all agree.
