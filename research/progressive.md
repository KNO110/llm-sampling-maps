# Guaranteed coverage under a finite inference budget

Let the domain be the product of three ordered finite axes, and suppose a map contains terminal boxes and unresolved boxes with known token prefixes. Use the same fixed prefix-oracle assumptions as in [the main proof](proofs.md).

## Progressive traversal

For each pending prefix $P$, let $S(P)$ be its union of boxes. Define $d_P=\min_{x\in S(P)}d(x,c)$ for anchor $c$. The minimum over one box is attained by clipping the anchor independently to each ordinal interval. A split partitions $S(P)$ exactly. Each nonterminal child has a lower bound at least $d_P$. If a minimizing coordinate is still nonterminal, some child has bound exactly $d_P$.

Choose the least $d_P$ and break ties in favor of the deepest prefix. If the minimizer remains nonterminal, the just-generated child with that bound outranks every other previously pending node. This follows from the tie-breaking rule and the increase of depth by one. A trajectory can therefore continue in place without restoring a different parent until the current minimum is resolved. Several settings may attain the minimum. The policy does not guarantee a globally minimum amount of KV replay.

After each fully committed partition, let $u$ be the smallest distance to any unresolved box. The entire open ball $d(x,c)\lt u$ has known final labels, and any larger radius includes a closest unresolved point. This gives a maximal open-ball certificate in the original metric. For a finite domain the endpoints are obtained by integer search with a strict comparison. At $u=0$ no such nonempty ball is certified. With no pending nodes the entire parent domain is complete.

## Maximum rectangular extraction

Allow independent lower and upper faces. Require an axis-aligned box of ordinal intervals containing $c$ and avoiding the unknown set. Objectives are the product of interval cardinalities or the product of exact parent-axis rounding-cell widths. Both are monotone under containment.

For each unknown box $B$, let $q_B$ be the clipped projection of $c$ onto $B$. Every box $A$ containing $c$ intersects $B$ if and only if $q_B\in A$. For the forward direction, take any point in their intersection. In each coordinate the projected coordinate lies between that point and the anchor. An interval contains every coordinate between its endpoints. The reverse direction follows because $q_B$ belongs to $B$.

An unknown box is consequently represented by one forbidden point. If a point differs from the anchor on exactly one axis, it forces the corresponding face in every feasible solution. Apply all such cuts and discard points outside the restricted domain. For a remaining forbidden point $q$ still inside a candidate $A$, a feasible subset must make at least one of the following cuts on an axis where $q_i\ne c_i$.

- For $q_i\lt c_i$, raise the lower face to $q_i+1$.
- For $q_i\gt c_i$, lower the exclusive upper face to $q_i$.

There are at most three children. They may overlap in the search space. Every feasible descendant is contained in at least one child. Monotonicity makes the parent objective an upper bound. Process candidates by decreasing objective, deduplicate identical face tuples and start with the radial certificate as a feasible lower bound. Stop at a feasible candidate with objective at least the maximum remaining bound or when no candidate can improve the incumbent. This proves optimality among anchor-containing boxes in the **already certified** part of the map. Interrupted optimization returns both the incumbent and the remaining bound.

The finite search may still be costly. With $n$ distinct forbidden points a coarse upper bound is $(n+1)^6$ possible face tuples. The base geometric problem has substantial prior art, including [Chan, Faster Algorithms for Largest Empty Rectangles and Boxes](https://drops.dagstuhl.de/storage/00lipics/lipics-vol189-socg2021/LIPIcs.SoCG.2021.24/LIPIcs.SoCG.2021.24.pdf). The use here is the projection and objective for a partially explored sampling partition. No general computational-geometry priority is claimed.

## Uniform depth projection

Let $h$ be the minimum length of any pending prefix, or $L$ when there is none. For every coordinate the map determines the first $h$ sampled IDs or a terminal EOG before that length. Truncate each existing history at $h$ and merge identical results. Fixed tokenization, draw stream, context geometry and termination ensure the same result as a run capped at $h$ tokens. This theorem concerns a fixed prefix oracle. A model that changes arithmetic when the requested length changes needs an independently specified profile. An unfinished root has $h=0$.

## Retrospective experiment

![Certified coverage after partial traversal, grouped over 192 reconstructed maps](../docs/coverage.svg)

We reconstructed the exact prefix trees of 192 Nanbeige maps from the independent arithmetic sample, including the recovered case. For each prefix its domain is the union of all descendant terminal regions. A policy can query the already exposed sets but has no access to future decisions or grades. Children of a visited prefix are then revealed. Freeze after a quarter, half or three quarters of its distinct nonterminal prefixes, rounded up. Give zero certified central volume when the anchor is unresolved.

| Prefix fraction | Anchors resolved / 192 | Mean radial fraction | Mean maximum rectangular fraction |
|---:|---:|---:|---:|
| 25% | 141 | 17.79% | 40.49% |
| 50% | 167 | 38.79% | 63.69% |
| 75% | 181 | 67.97% | 84.41% |

This is a geometry comparison on previously measured trees. The work fractions are not elapsed GPU fractions. A separate simulation orders active prefixes by their largest blocked orthant. The orthant of a point $q$ contains those $x$ for which the rectangle from the anchor to $x$ also contains $q$. At half work this increased mean rectangular coverage from 63.69% to 64.22%, while estimated single-path replay rose from 7,579 to 11,168 tokens. Ordering by raw numeric volume achieved 59.67% and 24,224 replay tokens. A single-face bound gave the same ordering as distance on these cases. No alternate ordering displaced the distance-first default for progressive runs.

[Window records](data/window-study.jsonl) · [Traversal simulation](data/order-study.jsonl) · [Implementation](../python/sampling_maps/window.py)

## Scheduling with restoration charged as work

The earlier coverage analysis stopped after a specified number of distinct heads. A second [simulation](../experiments/layers.py) charges one additional forward for each missing suffix token in a singleton KV path. It contracts consecutive steps with a single child. Along a contracted edge the set of parameters, and hence its minimum distance, stay constant. The tie break in favor of a deeper prefix lets the edge run uninterrupted. For each transition from a previous prefix of length $a$ to one of length $b$ with common length $h$, charge $\max(0,b-h-1)$ extra forwards. The next head computation already accounts for the last token. This model assumes lossless partial KV removal and omits the time cost of shifting or copying state.

For comparison, normalize distances to a common exact integer denominator within a map. Group positive numerator values by their leading one bit and $q$ more bits, discarding lower bits only for queue priority. Every positive distance within a group is less than $1+2^{-q}$ times the minimum in that group. Depth breaks ties before exact distance. Only the order changes. The region partition and the distance used to certify a complete open ball keep all bits.

| Priority | Additional forwards for all 192 arithmetic maps | Mean complete centered volume at half the original prefix budget |
|---|---:|---:|
| Exact distance | 20,300 | 34.21% |
| Grouped, q = 3 | 13,984 | 33.93% |
| Grouped, q = 2 | 10,697 | 33.25% |
| Grouped, q = 1 | 7,582 | 32.74% |
| Grouped, q = 0 | 6,264 | 32.33% |
| Depth first, then distance | 0 | 29.84% |

These maps require 41,235 distinct heads in total. The budget for each map is half of its own distinct head count rounded up, with both useful and repeated work charged to that budget. Coarser grouping reduced total replay here but did not improve mean centered coverage at this budget. On the six long thinking grids the corresponding mean shares were 48.15% with exact distance, 33.33% for the tested grouping variants and 17.28% for depth first. These are replay-model results, not measured GPU timings. Ties use a deterministic order within the compact tree and can differ from live sampler-rank order.

On the known rectangular section of HumanEval 129, exact distance predicts 13,337 replayed tokens. The coarsest grouping increases the estimate to 14,869. The lowest replay cost for a full map comes from depth-first traversal. For earlier exact neighborhoods the evidence favors keeping the original progressive option. [All schedules](data/thinking/priority.jsonl) · [Execution protocol](state-protocol.md)
