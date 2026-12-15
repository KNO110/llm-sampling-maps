# Correctness and cost of finite sampling maps

The goal is to classify a whole range of sampling settings using the predictions made along each distinct token history. The results below assume the [numerical contract](../docs/numerics.md) and a fixed sequence of random draws.

| Question | Argument |
|---|---|
| Which settings keep the same candidates? | [Nested rectangles](#1-threshold-rectangles) |
| When can a whole temperature interval select one token? | [Bounds on rounded weights](#2-temperature-enclosure) |
| How do individual steps yield a complete map? | [Induction over prefixes](#3-complete-answers-and-partial-coverage) |
| How much can the settings change before a token changes? | [Distance and the seven-box bound](#4-nearest-changes-and-a-bounded-representation-for-one-trajectory) |
| Can a partial map prove the closest change in test verdict? | [Lower and upper bounds](#certifying-a-verdict-change) · [Measured example](interaction.md#why-this-minimum-is-exact-despite-incomplete-coverage) |
| How much work is unavoidable? | [Oracle bound and worst-case cost](#6-worst-case-cost) |

## Setting

Fix a nonempty prompt, maximum generation length $L$, deterministic termination predicate, ordered candidate count $1\le k\le128$ and draw sequence $0\le U_i\lt 1$. A prefix oracle supplies the ordered, distinct token IDs and finite binary32 scores $z_1\ge\cdots\ge z_k$ at each reachable, nonterminal token prefix. For a domain with positive temperatures let $t_+$ be the smallest one. Require $|z_i| \leq t_+ M$ for all $i$, where $M$ is the largest finite binary32 number (`FLT_MAX`). Ties follow the actual oracle order.

The oracle must give the same ordered head at the same prefix regardless of the path used to compute it. This is a hypothesis about the forward pass, KV state and arithmetic. A backend that depends on batch composition only defines an observed execution unless a stronger invariance result is available.

Let $F(x)$ be the resulting sequence of token IDs including EOG if sampled, together with the reason for stopping. Its domain $D$ is a product of three ordered finite coordinate sets. Each set is a binary32 range, a strictly increasing list, or a singleton. The first coordinate is a nonnegative finite binary32 value, the second in $(0,1]$ and the third in $[0,1]$. Use one representation of zero. Neither text decoding nor grading enters the definition of $F$.

Operations below follow the b13171 host profile. $R$ denotes round-to-nearest binary32, $D_r$ round-to-nearest binary64. Floating-point operations preserve subnormals. Scalar library functions are the actual functions in the target process. Assume no unreported contraction, reassociation, hidden precision change or asynchronous change of rounding mode. The same draw is consumed at a given depth for every setting, including a one-candidate list.

## 1. Threshold rectangles

Let $C_j$ be the cumulative top-p probability of the first $j$ scores evaluated in the original order, including rounding at each weight, sum, normalization and addition. A list truncated by top-p retains at least $j\gt 1$ tokens if and only if $p=1$ or $C_{j-1}\lt p$. At $p=1$ the filter is bypassed. For $p\lt 1$ the first cumulative value at least $p$ includes its token. Since the summands are nonnegative, the partial sums cannot decrease. Hence the qualifying top-p coordinates form a suffix of the axis.

For $m\gt 0$ the sorted min-p filter retains token $j\gt 1$ if and only if

$$
z_j\ge R(z_1+\operatorname{logf}(m)).
$$

For $m=0$ the filter is bypassed. Split the raw min-p axis immediately before each decrease in its computed logarithm. A complete scan of all positive binary32 values through one suffices for arbitrary subranges. A finite list can instead be scanned directly. Each run has nondecreasing logarithms, and addition with fixed $z_1$ and rounding are monotone. Thus the qualifying coordinates form a prefix **inside each run**. Zero can be prepended to the first run.

The filters are taken in order, and the second sees the same maximum in every nonempty surviving prefix. Inside a run the set $H_j$ that retains at least $j$ tokens is therefore a rectangle. $H_1$ is the whole run and $H_{k+1}$ is empty. The sets are nested. The set for exactly $j$ retained tokens, $H_j\setminus H_{j+1}$, is the disjoint union of at most two rectangles, obtained by cutting the narrower top-p suffix and then the min-p prefix. Intersecting with incoming half-open boxes preserves the disjoint partition.

This argument depends on using thresholds **before** temperature. Changing the filter order generally invalidates it.

## 2. Temperature enclosure

The filter chain never removes the first ranked token. When temperature is zero the pinned temperature operator keeps its score and sets every other score to negative infinity. Ties are resolved by the original order because a strict improvement is required to replace the first candidate. With $\operatorname{expf}(-\infty)=0$ the sampler selects that first candidate for every draw. We handle the zero cell separately and still advance the random stream by one draw.

For positive temperatures the product of two finite binary32 values is representable exactly in binary64, including a product involving a subnormal. This gives a conservative overflow test for all divisions using $t_+$. It may reject a row for a candidate that would have been filtered out. The proof below applies to strictly positive temperatures.

For retained length $m$, define

$$
q_j=R(z_j/T),\qquad w_j=\operatorname{expf}(R(q_j-q_1)).
$$

Accumulate these weights in the original order.

$$
S_0=0,\qquad S_j=D_r(S_{j-1}+w_j).
$$

The reference chooses the first $j$ with $S_j\ge D_r(U S_m)$. All sums are nondecreasing. In particular $j=m$ always reaches the target.

### Division and subtraction

For a temperature interval $[\ell,h]$, division of a fixed signed numerator by a positive denominator is monotone in one direction. Correct rounding preserves order, so the two rounded endpoint quotients bound every quotient. Subtract opposite extrema and round to enclose the subtraction. Cap its upper bound at zero since the order cannot invert under common division. Equal logits give an exact zero difference.

A second bound uses the shared divisor. For $x=R(z/\ell)$, let

$$
e(x)=2^{\max(1,E(|x|))-127-24},
$$

where $E$ is the biased exponent field. The absolute rounding error of any $z/T$ over the interval is at most $e(x)$. The largest rounded magnitude occurs at the smaller denominator. Within a binade, half the upward spacing bounds the rounding error, including at a lower binade boundary. For subnormals the bound is $2^{-150}$. The finite overflow boundary satisfies the same bound under the stated finiteness hypothesis.

Before the final binary32 subtraction rounding, the difference lies in

$$
\left[(z_j-z_1)/\ell-e_j-e_1,\ (z_j-z_1)/h+e_j+e_1\right].
$$

The numerator is nonpositive. Evaluate the difference, division and error adjustments with binary64 rounding and expand each result by one adjacent binary64 number outwards. A single correctly rounded operation differs from its real result by at most the distance to the next value on the error side. The two endpoint expressions therefore contain the real limits. Monotonically round to binary32, then intersect with the first enclosure. This construction keeps narrow intervals even when both absolute logits are large relative to their difference.

### Scalar exponential

Scan all 1,124,073,472 positive magnitude patterns through 128 in reverse order, evaluating the corresponding negative binary32 arguments. Check that results are nonnegative binary32 values no greater than one and both signed zeros yield one. Let $g$ be the maximum decrease of output bit codes over **all** ordered pairs of scanned arguments. Comparing each output with the largest previous output computes that maximum.

For $a\le t\le b$ in the scanned interval, the output code is at least the code at $a$ minus $g$, and at most the code at $b$ plus $g$. Clamp to the allowed range. This follows by applying the definition to $(a,t)$ and $(t,b)$. No global monotonicity of the library is presumed. Constant arguments can be evaluated directly. For a varying interval extending below $-128$ in the original range, the implementation uses $[0,1]$ under the profile assumption that the scalar exponential on nonpositive arguments stays in that range. Unsupported or excessive refinement can exhaust a budget. A single temperature uses the direct operations.

If $0\lt t_+\lt 0.5$, nontrivial enclosures extending below $-128$ use a second exhaustive scan over the remaining 1,015,021,568 argument codes, including negative infinity. Let $w$ be the maximum observed result on this tail. A wholly contained interval is bounded by $[0,w]$. For an interval crossing the split, take zero as the lower bound and the maximum of $w$ and the ordinary upper bound as the upper bound. This uses only the measured bound. No assumption about decay or rounding accuracy in the tail is required. When a real-valued difference bound is below the finite binary32 range, omit that lower refinement or use the most negative finite number as a conservative upper refinement, as appropriate. The direct subtraction can still produce negative infinity, which is covered by the scan.

### Prefix sums and rank

The weights' lower and upper sequences give bounds $l_j,h_j$ on $S_j$ by induction, because nonnegative addition and rounding are monotone. The comparisons

$$
l_j\ge D_r(U h_m),\qquad h_j\lt D_r(U l_m)
$$

respectively prove that boundary $j$ is always reached or always missed. A rank is certified once all earlier boundaries are missed and its own is reached. Otherwise split the ordinal temperature interval. A singleton is decided by the actual sums. This remains valid if a rounding reversal produces isolated temperatures.

There is also a sufficient cancellation test. In exact arithmetic write $P$ for the sum through $j$ and $H$ for the remaining sum. The sign of $(1-U)P-UH$ decides the comparison before rounding. Use $l_j$ and $h_m-h_j$ for the lower bound and $h_j$ and $l_m-l_j$ for the upper bound. These differences come from **the same endpoint chain** for both operands and therefore estimate only the tail of that chain.

Each running sum is in $[0,128]$. Bound a rounding error by $2^{-46}$ for every such addition. A chain of 128 adds has error at most $2^{-39}$. A tail computed by subtracting two rounded sums has error at most $2\cdot 2^{-39}+2^{-46}$. The true rounded comparison can differ from its real counterpart by at most two more chain errors and one multiplication error. The operations used to evaluate the sufficient test add at most $2^{-39}$ more by bounding every intermediate magnitude by 256 and the factor error in $1-U$ by $2^{-53}$. Their combined error is below $8\cdot2^{-39}\lt 2^{-33}$. A value strictly above $2^{-33}$ or below $-2^{-33}$ certifies the corresponding sign. Equality and the uncertain interval fall back to the direct enclosure and subdivision.

### Shared lengths

For a fixed prefix, all retained lengths use the same weight order and the same running sums up to their respective end. Computing enclosures once through the longest active length provides exactly the enclosures needed by every shorter length on that temperature interval. Recurse only for unresolved lengths intersecting the child interval. A certified span may cover gaps in its length's support. It is intersected with the original clipped boxes before emission. Adjacent boxes may be merged only if their other two intervals and labels are identical.

## 3. Complete answers and partial coverage

At the root all settings have the same prompt. Assume an active region has a common generated prefix. Sections 1 and 2 give a disjoint, exhaustive subdivision by the next token ID for that prefix. An EOG or length limit labels a terminal region. Other regions pass to the corresponding child. Equal complete ID prefixes may share an oracle call. Induction on depth proves that each terminal region has the reported answer. The argument does not require connected sets of temperatures.

A budget refusal preserves the entire unresolved parent. Every committed step substitutes a complete partition for exactly one parent. This invariant also applies at a checkpoint boundary. The reader checks that every box is nonempty and inside the domain, that no pair overlaps and that exact integer volumes sum to the domain cardinality. These checks together imply completeness of the partition including explicitly unknown regions. They do not authenticate the labels against a model.

For the default rounded endpoints the sizes are 12,582,913, 1,677,723 and 1,036,831,950. Their product is 21,888,188,677,861,623,013,050 and requires 75 bits. Numeric widths use midpoint rounding cells clipped at the endpoints. Midpoint ties have zero continuous measure. Counting binary32 settings and measuring the original numeric box give distinct quantities.

## 4. Nearest changes and a bounded representation for one trajectory

Define $d(x,c)=\max_j |x_j-c_j|/s_j$ with $s_j$ the numeric axis span. Ignore singleton axes. All coordinates are exact integers in units of $2^{-149}$. Use the LCM of the nonzero integer spans as common denominator. For an ordinal box the minimum distance is attained by clipping each anchor coordinate independently to the box's inclusive ordinal endpoints. Each coordinate displacement is individually minimal and the maximum is monotone. This proof includes nonuniform grids.

Let $P_i$ be the anchor prefix before draw $i$, and $V_i$ the settings that would choose another ID while evaluating **that same** prefix. The settings with an answer different from the anchor are precisely $\bigcup_i V_i$. Indeed, if the answers differ, the first unequal ID is selected at a shared prefix. Conversely take the earliest $i$ with membership in $V_i$. All previous draws agree, so the differing decision is actually reached. Fixed stopping rules imply that agreement through the last anchor draw suffices. Thus the minimum token distance requires only the anchor trajectory.

For compact online search maintain the minimum witnessed distance $r$ so far and the six directional minima $r_{j,\pm}$, with missing minima infinite. Keep the open ball $d\lt r$ and the parts of each directed anchor line strictly closer than its corresponding minimum. The ball is a box. Removing the ball from each line leaves at most one interval because the ball contains the anchor. The six residual intervals are disjoint. Thus at most seven boxes are needed **between steps**, independent of the number of earlier rounding reversals. In $b$ active dimensions the bound is $1+2b$.

Every retained point has matched all earlier tokens. Otherwise it would already supply a closer witness for one of the maintained minima. Every discarded point is unable to improve any minimum. Exact classification inside the retained boxes, updating the witnesses, and rebuilding the open boxes therefore preserves the induction. An earlier witness may win a tie. The proof bounds live input boxes, not the number of fragments produced during a step. It does not determine the changed continuation or its grade.

### Certifying a verdict change

Fix a graded reference $c$. Let $B$ be the nearest known point with the opposite grade. Let $U$ include **every** uncomputed or ungraded point. The distance to the true nearest change is $r$. Define

$$
u = d(c,B), \qquad \ell = \min_{x\in U} d(c,x).
$$

Take $\ell=+\infty$ when $U$ is empty. Every closer alternative must lie in $U$, so

$$
\min(u,\ell) \le r \le u.
$$

If $\ell \ge u$, the bounds coincide. A tie can give another closest point but cannot reduce the distance. Without an opposite grade there is no finite upper bound from a witness. If all settings have been graded and none differ, the verdict is constant on the domain.

Projection gives a lower bound for each unresolved region. The traversal may process the smallest lower bound first or visit siblings by increasing lower bound while descending depth first. Both give the same optimum when all necessary checks finish. Missing grades and grader errors remain unresolved for this query.

## 5. Checker-specific exclusions

Let a deterministic checker return a terminal label $G(y)$. Suppose a text prefix $s$ is guaranteed to remain a prefix of every decoded continuation of a node, and the checker can prove $G(su)=v$ for every possible text suffix $u$. If the anchor verdict is $v$, no setting in the node can be an opposite-verdict witness. Excluding that node cannot change the sought minimum. No sampler probabilities are modified. A branch excluded this way remains unresolved for the full-answer map. The grade search can still return a complete certificate.

The llama.cpp adapter concatenates token-piece bytes and incrementally decodes UTF-8. At a prefix boundary it excludes an incomplete trailing code point from the committed text. This hypothesis can fail for a decoder that retrospectively normalizes or replaces earlier text. Such backends return no stable prefix by default.

For the integer checker the accepted text consists of whitespace, an optional sign, optional leading zeros, the target decimal magnitude and optional trailing whitespace. Zero permits either sign and requires at least one zero. The implementation uses the following necessary conditions on a committed prefix.

1. After removing leading whitespace, the observed sign must allow the target sign. A missing sign cannot be inserted before already emitted digits.
2. The remaining non-whitespace characters must be ASCII decimal digits. Removing leading zeros leaves a prefix of the target magnitude.
3. If whitespace already follows a nonempty numeric part, the part must already pass. Further non-whitespace characters would place whitespace inside the result.

Violation implies failure under every extension. Prefixes containing only whitespace, a compatible sign or only compatible leading zeros need more evidence and remain open. For exact stripped text, a prefix that can neither grow into the target nor already equal it after stripping cannot pass. For substring inclusion, a substring already present inside the stripped prefix cannot disappear through concatenation. The JSON, last-integer and general code checkers use no such rule.

## 6. Worst-case cost

In an unrestricted deterministic prefix-oracle model suppose that each reachable, unqueried nonterminal prefix admits two possible next heads giving different next IDs for at least one setting reaching that prefix. If an algorithm reporting every exact answer skips that query, the oracle can be changed only at this prefix. The transcript of queries is unchanged but at least one required answer differs. No such algorithm is correct for both oracles. It follows that $V$ reachable nonterminal prefixes require at least $V$ oracle results under these assumptions. Batched kernels may return many results per call.

For fixed domain size $M$, $V\le\sum_{d=0}^{L-1}\min(k^d,M)$ and $A\le\min(k^L,M)$ for a prefix-free tree of terminal answers. These are upper bounds. They are not a claim that the particular family of floating-point thresholds attains them. The implementation is output-sensitive in the number of actual prefixes and fragments. Writing an explicit $B$-box partition costs at least $\Omega(B)$ space. A single step can require direct enumeration of temperatures. A fixed GPU, KV cache or precision certificate does not guarantee feasible complete construction at arbitrary lengths.
