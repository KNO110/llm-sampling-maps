# Repartitioning a recorded prefix tree

The result concerns a deterministic, causal prefix oracle, the exact [sampling contract](../docs/numerics.md) and a fixed terminal predicate. Model state may depend on the complete token history. It must not depend on sampling settings except through the prompt and the tokens already chosen. For example, an engine that changes its score arithmetic with the number of active sequences needs separate validation.

## Offline label recovery

Let $S$ be the source domain and $D$ a second domain. Keep the prompt, draw stream, arithmetic, ordered top-k rule and termination conditions fixed. A source traversal records an ordered score head at each successfully expanded prefix. Let $Y_S$ be the set of its completed output pairs (token sequence, stop reason), including outputs stopped at the length limit.

Define $R_\epsilon=D$. At each expanded source prefix $u$, run the verified single-step partitioner on $R_u$ with its recorded head and the draw at depth $|u|$. Route all pieces producing token $a$ to $R_{ua}$. Keep the pieces for unavailable child edges unresolved. A terminal source node contributes its recorded output on the incoming set. Ignore empty sets.

**Proposition.** If the arithmetic is compatible and no target split is refused, the resolved set of this procedure is exactly

$$\{x\in D:F(x)\in Y_S\}.$$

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
