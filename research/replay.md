# Repartitioning a recorded prefix tree

The result concerns a deterministic, causal prefix oracle, the exact [sampling contract](../docs/numerics.md) and a fixed terminal predicate. Model state may depend on the complete token history. It must not depend on sampling settings except through the prompt and the tokens already chosen. For example, an engine that changes its score arithmetic with the number of active sequences needs separate validation.

## Offline label recovery

Let $S$ be the source domain and $D$ a second domain. Keep the prompt, draw stream, arithmetic, ordered top-k rule and termination conditions fixed. A source traversal records an ordered score head at each successfully expanded prefix. Let $Y_S$ be the set of its completed output pairs (token sequence, stop reason), including outputs stopped at the length limit.

Define $R_\epsilon=D$. At each expanded source prefix $u$, run the verified single-step partitioner on $R_u$ with its recorded head and the draw at depth $|u|$. Route all pieces producing token $a$ to $R_{ua}$. Keep the pieces for unavailable child edges unresolved. A terminal source node contributes its recorded output on the incoming set. Ignore empty sets.

**Proposition.** If the arithmetic is compatible and no target split is refused, the resolved set of this procedure is exactly

$$
\lbrace x \in D \mid F(x) \in Y_S \rbrace.
$$

*Proof.* The root relation holds by definition. Suppose the incoming set at $u$ consists precisely of target points with that prefix that have not terminated earlier. The head is a function of $u$ and the fixed prompt. The partition theorem therefore assigns each of these points the actual next token under its own coordinates. It partitions the set without gaps or overlaps. This gives the induction step on every recorded edge. If the source node is terminal, the fixed stopping rule gives the same output pair to every incoming setting.

Conversely, an output in $Y_S$ has a complete recorded path. A target point that produces it follows every recorded edge of that path by the same induction. This establishes both inclusions. The proof does not require the original source domain to have been exhausted. If a target split is refused, only the inclusion of reported labels in the true preimage is guaranteed. $\square$

A recorded answer may have more than one disconnected region, including components disjoint from $S$. An unseen continuation is never assigned a nearest grid label. The theorem characterizes this procedure's exact coverage. It makes no claim that no other evidence could resolve additional points.

## Model-backed extension

For a target query let $V_D$ be its necessary set of nonterminal prefixes and $H$ the source's recorded internal nodes. The reusable key includes the complete model profile, prompt, top-k and full history of token IDs. Every hit has the exact head by the deterministic-oracle assumption. On a miss after a hit the execution context may be on a different path. The provider requests the full history and lets the backend reconstruct that path before allowing an incremental step. Each newly generated label is thus valid under the target seed and target checker.

With an exact index, an unrestricted traversal and no further caching, the number of new **logical head requests** is $|V_D\setminus H|$. A root prefill, KV reconstruction and actual GPU calls must be measured independently. Reusing the scores of a long prefix can save almost no forward work if the first uncached step forces regeneration of its entire state.

The number of stored score bytes for $V$ successfully expanded prefixes of width $K$ is $8KV$. Keeping full token arrays as lookup keys on a chain of length $n$ would require $\Theta(n^2)$ ID bytes. Indexing the edges of the trie takes one parent ID and one token ID per node, plus index overhead. The source reader stores a path of depth at most the length limit. The current offline implementation scans the tree, stores compact arrays of parent IDs, tokens and depths and retains outstanding parameter sets. Its memory includes the geometry of unresolved branches and the final answer table. These can still grow very large.

## Precedents and scope

[RadixAttention in SGLang](https://arxiv.org/abs/2312.07104) reuses KV state across matching prefixes. [SpecInfer](https://arxiv.org/abs/2305.09781) verifies a tree of proposed continuations. [Truncation Samplers Are Nested](https://arxiv.org/abs/2610.15570) exploits common retained prefixes and paired generation. [Megatron Core](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/mcore-inference-user-guide.md) documents the distinction between reproducible sampling and invariant model logits.

The operation studied here takes a partial trie of ordered scores and computes the inverse image of its terminal labels under a fixed seeded sampler on another parameter domain. Prefix tries, memoization and reuse of a shared trajectory are established techniques. The set identity follows from the one-step partition. The contribution to evaluate is its implementation and measured use in extending exact maps. No historical priority is asserted.

[Commands and storage contract](../docs/replay.md) · [Reader](../python/sampling_maps/replay.py) · [Independent target runs](../tests/test_replay.py)

## Measured reconstruction

We rebuilt the largest known numeric rectangle from the [HumanEval 129 case](interaction.md) in a new strict depth-first run. The rectangle was selected after observing the parent. It has 149,123,909,877,591,718 settings, 47,792 distinct nonterminal histories and 14 terminal sequences. A full intersection comparison with the extracted rectangle found no changed token or stop label. The rebuild took 356.89 seconds. Its SQLite file, including the recorded top-20 heads, occupied 14,069,760 bytes.

We then projected the recorded heads onto the original full binary32 domain without calling the model. The replay took 1.97 seconds in an already calibrated process. It recovered 195,531,794,978,878,281 settings, including **46,407,885,101,286,563 outside the original rectangle**. The increase was 31.12% by number of triples and 67.07% by numeric measure in parent coordinates. An intersection check against the original partial run found identical known sets, answers, stopping reasons and unknown complements. The known set still occupied only about 0.00010126% of numeric volume. No new answer was discovered.

For comparison, we supplied the same scores to a live provider on a 27-point grid inside the rectangle. All 28,833 logical requests hit the recorded tree. Model preparation still performed prompt prefill. The grid used the first, middle and last **ordinal** of each axis, so its middle min-p value is very close to zero. This grid checks reuse and differs from the original finite study.

The timing of the offline pass is the incremental cost after acquiring the recording. The experiment is retrospective. The recorded window was chosen by maximizing resolved numeric volume and happened to contain all 14 known labels. It does not show that an arbitrary small initial domain would recover as much extra coverage. [Reconstruction records](data/thinking/reconstruction.json) · [Verification](../benchmarks/state_report.py)

## What survives expansion from an ordinary grid?

We recorded the six thinking-disabled grids of 27 settings each, then used only their ordered heads and terminal labels to replay on the entire original binary32 domain. Every original coordinate matched. The next table measures the parent-domain numeric volume for which the replay recovered a complete token sequence. Fractions use the original rounding cells.

| Task | Recorded heads | Resolved sequences | Known numeric volume |
|---|---:|---:|---:|
| HumanEval 129 | 8,765 | 10 | 0.9652% |
| HumanEval 115 | 1,688 | 7 | 3.6158% |
| Schedule | 15,657 | 12 | 0.3776% |
| MATH 9 | 16,077 | 17 | 0.0964% |
| MATH 50 | 52,466 | 14 | 0.6641% |
| Ledger | 30,041 | 17 | 0.0667% |

The six server replays took 34.27 seconds in total, including the first numerical scans. The median known share was 0.521%. The exact token radius was recoverable in all six cases with pending-prefix evidence. In all six, the nearest **grade** change was still bounded. This is a practical limit of a sparse starting grid. [Per-grid measurements](data/thinking/projections.jsonl)

### A separate host

We transferred the six private grids and the enabled window checkpoint to a Linux environment under WSL. We used the original compiled numerical module with the updated prefix-evidence reader, hiding CUDA and loading no weights. The test required the recorded binary digest and the same RNG profile. The target scalar scan fingerprints on both systems matched.

Across the seven trees, the CPU process consumed 172,486 recorded score heads. In 30.10 seconds after calibration it reconstructed the same terminal labels on the same complete known sets, including identical unknown complements. The seven normalized radius results and 42 one-sided answers, including directions with no change, matched the separate single-trajectory controls. This establishes one compatible transfer. A different operating system or math library can require another profile. Ordinary reading of a saved map has no such numerical module identity requirement. [Evidence](data/thinking/portable.json) · [Separate-host check](../experiments/portable_check.py)
