# Exact first divergence without completing the other branch

A complete answer at the query point is sufficient for exact **token** stability on a strict partial map produced by the prefix traversal. Other final answers can still be unknown. This result uses a property of the traversal. An arbitrary collection of resolved boxes and a leftover mask need not have this property.

## A partition by histories

Consider a fixed causal oracle and a fixed stopping rule. At any committed step each reachable history is represented once, with the entire set of parameter triples generating it. At a split, group all incoming subregions by the chosen token ID. Complete histories are kept as leaves and unexpanded histories remain pending. A rejected split leaves the original prefix intact.

Initially the root represents the full domain. The [partition proof](proofs.md) propagates the invariant to all children. All active histories are prefix-free. If a sequence $z$ is complete, the map therefore knows its **entire preimage**. Every point in a different leaf or pending region will have a different terminal history. This remains true even if its decoded text or grade eventually matches.

Write $\ell(a,b)$ for the number of common leading IDs of two histories. For each completed history $z$ and pending history $u$ the first differing ID at index $\ell(z,u)$ has already been sampled on both paths. Continuing $u$ cannot change this index.

## Two integers relative to the dictionary of answers

Keeping an independent long token array for every pending prefix in a portable map is unnecessary for this query. Let $Y$ be the nonempty set of completed histories. For each pending history $u$, choose a representative $c$ maximizing $\ell(u,c)$ over $c\in Y$. Save its label and $h=\ell(u,c)$. Then for **every** $z\in Y$,

$$
\ell(u,z)=\min(h,\ell(c,z)).
$$

If $\ell(c,z)<h$, then $u$ and $c$ coincide through the position where $c$ differs from $z$. If $\ell(c,z)\ge h$, then $u$ and $z$ agree for at least $h$ positions, and any longer agreement contradicts maximality. This includes $z=c$.

The maximum can be found from the lexicographic predecessor and successor of $u$ in the completed dictionary. Histories sharing a prefix form a contiguous block. A candidate matching more positions than both neighbors would force one of the neighbors into that same block. In a recorded prefix tree, an alternative is to find the deepest ancestor of $u$ with a completed descendant in the target domain. Any such descendant is a valid representative. These are standard longest-common-prefix facts. See [string processing and LCP arrays](https://www.cs.helsinki.fi/u/tpkarkka/teach/14-15/SPA/all-lectures-2x4.pdf) and [compressed dictionary matching](https://www.ittc.ku.edu/~jsv/Papers/HKL15.DictionaryMatchingSparsification.pdf).

For a query in a known region, compute $\ell(c,z)$ once per completed label. Each pending region then supplies an exact first difference and a distance obtained by clipping the query point to the region. Minimize over all other known or pending regions. Restricting to boxes intersecting an axis line gives all six one-sided distances. A pending witness retains label zero. Neither text, grade nor termination is inferred. A query in an unresolved region still returns an explicit unknown status.

This compression needs one label and one length per pending prefix, in addition to the association with its geometric boxes. The current [portable representation](../docs/file-format.md) uses runs of region indices. It preserves a separately supplied online certificate at its original anchor. A standalone descriptor is evidence from the traversal. Checking bounds and checksums alone cannot establish that the producer assigned the correct history.

## Measured example

On the partial HumanEval 129 map there were 14 completed sequences and 53 pending prefixes containing 47,129 IDs in total. The descriptors occupied **808 bytes of compact JSON** before container compression, including region ranges. Adjacent runs with the same pair coalesced to 44 records.

We independently compared the inferred first difference with direct comparisons of private token arrays for all **742 completed–pending pairs**. Every index matched. For each label, we then queried the ordinal midpoint of its largest region by representable count. Each of the 14 probes supplied one nearest-token question and six one-sided questions. Of these 98 results, the geometry-only representation left 30 bounded. The extra evidence resolved all 30, including two global token distances. Verdict and final-text bounds were unchanged.

[Text-free measurement](data/thinking/frontier.json) · [Verification script](../experiments/frontier_check.py) · [Exhaustive small-domain checks](../tests/test_frontier.py)

~~~sh
python experiments/frontier_check.py runs/long/wide/nanbeige-he129.lsmwork runs/graded/wide/nanbeige-he129.lsmap runs/graded/wide-certified/nanbeige-he129.lsmap research/data/thinking/frontier.json
~~~

These are checks of one real traversal and finite synthetic tests, without a new model generation. The proof depends on exact partitioning, coalescing complete histories and a consistent oracle. It does not imply a bound on the number of distinct branches needed for a full map.
