# A joint parameter change that a grid missed

![Verdict change near a two-parameter boundary and a close view of binary32 temperature cells](../docs/interaction.svg)

**How close is the nearest change in test verdict?** On HumanEval 129, a minimum path problem, the map located the nearest setting where the generated program went from passing to failing the same tests. The distance was exact before the map was complete. This study checks the geometry, independently regenerates six outputs and tests the generated programs separately.

The model is Nanbeige4.3-3B Q4_K_M. The run used its own thinking-enabled chat template, llama.cpp b13171, q4_0 KV, context 18,432, a 16,384-token output cap, top-k 20 and seed 42. The anchor A rounds (0.6, 0.95, 0) to binary32. All comparisons below use the same rendered input. The [study design](thinking-protocol.md) specifies how we selected the tasks and the finite grid.

## Observation

The finite grid crossed three temperatures (0.55, 0.60, 0.65), three top-p values (0.93, 0.95, 0.97) and three min-p values (0, 0.01, 0.03). The 27 settings produced 19 distinct programs. All passed. Exact traversal of this grid visited 93,326 nonterminal prefixes in 687.21 seconds.

A separate progressive traversal used every binary32 coordinate on the full product $[0.5,1.5]\times[0.9,1]\times[0,0.1]$. It stopped at its 480-second time budget. No prefix-count cutoff was used. Among 14 different completed programs, one failed. The following settings isolate the effect.

| Probe | Temperature | Top-p | Min-p | Sampled IDs | Generated code |
|---|---:|---:|---:|---:|---|
| A, reference | 0.6000000238418579 | 0.949999988079071 | 0 | 4,855 | Pass |
| B, joint change | 0.599550187587738 | 0.9500042796134949 | 0 | 5,584 | Fail |
| Only temperature from B | 0.599550187587738 | 0.949999988079071 | 0 | 3,475 | Pass |
| Only top-p from B | 0.6000000238418579 | 0.9500042796134949 | 0 | 4,503 | Pass |
| B with one temperature step toward A | 0.5995502471923828 | 0.9500042796134949 | 0 | 5,294 | Pass |
| B with one top-p step toward A | 0.599550187587738 | 0.9500042200088501 | 0 | 3,475 | Pass |

A and B differ by −7,547 temperature steps and +72 top-p steps. B is one closest setting under the normalized max norm. There can be ties. The first different sampled ID for this pair occurs at index 346, counting from zero. The closest **token** change has distance $211/8{,}388{,}608$ and occurs at index 1,234. The closest **verdict** change is about 17.88 times farther away. Its first divergence occurs earlier in the response.

All six [fresh native rollouts](data/thinking/witness-controls.jsonl) reached EOG and matched the map on every sampled ID. The 27,186 selections also matched the direct scalar implementation at the recorded score heads. These checks used one independent generation per setting.

The input, seed and output length limit matter. All 32 distinct extracted programs across these two maps were checked in fresh offline containers with the original tests and two additional suites. One suite enumerates all permutations of the 2 × 2 field and all legal walks for lengths one through eight. The other uses 49 deterministic cases on larger fields. The lexicographically minimal path alternates between the unique minimum and its smallest adjacent cell, since returning to the minimum is legal. The failing program loaded successfully and failed all three suites. Both positive and negative checker controls behaved as expected. Test success cannot establish general correctness.

## Why this minimum is exact despite incomplete coverage

The reference metric divides each absolute change by the original rounded axis width. The measured distances satisfy

$$
r_{\mathrm{verdict}} = \frac{7547}{16777216}
\lt  d(A,U) = \frac{1205}{1677722}.
$$

Here $U$ is the union of unresolved boxes. The [certificate proof](proofs.md#certifying-a-verdict-change) explains why these two distances suffice. The left side is approximately 0.0449836% of a normalized axis span. The open ball strictly inside that distance contains **21,488,541,687,741,141 settings**, all assigned a passing label. B is on its boundary and has the opposite verdict. This supplies both bounds. Completing the remote branches of this map cannot reduce the distance under the same checker and inference profile.

Run the independent verifier with the standard Python library.

~~~sh
python benchmarks/verify_witness.py
~~~

The verifier reads [198 resolved boxes](data/thinking/resolved.json). Coordinates are nonnegative binary32 bit patterns in lower-inclusive, upper-exclusive order. Each row gives the two endpoints of temperature, top-p and min-p and a one-based label. The data contain digests in place of token IDs or program text. The verifier checks pairwise disjointness, counts, grades, witness coordinates and complete coverage by summing exact intersections with rational-distance cubes. It also checks that the first unknown distance is attained. This verifies the geometry conditional on the supplied inference and grading evidence.

## Numerical structure and practical scope

At B's fixed top-p and min-p, take 256 adjacent temperatures, indexed from −128 to +127 relative to B. There are 178 passing and 78 failing settings with **53 changes of verdict**. For offsets −75 through zero, failure recurs at every third temperature. A single monotone threshold does not describe this neighborhood. This observation concerns one numerical profile. It does not show that neighboring engines or seeds have the same pattern.

The fresh traces at B and one temperature step inward had identical ordered top-20 IDs and raw score bits through the first different selection at index **1,400**. This compares two neighbors of the boundary. The earlier index 346 compares A to B. The two traces suffice to replay every setting in this strip. A [standalone C++ check](../tests/native_strip.cpp) used the original four host samplers, switched to the corresponding recorded path at the first difference, and checked all later selections through EOG. All **1,377,884** selections agreed. This was numerical replay of two independently generated paths. It did not require 256 fresh model executions.

The shared fork retained seven candidates. With the original rounded expression $R(R(z_i/T)-R(z_1/T))$, the selected rank changed 53 times. An alternative computing $R(R(z_i-z_1)/T)$ gave one change. A binary64 diagnostic with subtraction before division also gave one. These two alternatives were evaluated at the single fork with its original draw. They do not reconstruct the answers under a changed end-to-end sampler. [Native strip data](data/thinking/strip.json)

The full-domain run visited 51,021 different prefixes. It also replayed 14,253 tokens to restore state. The resolved part contains 195,531,794,978,878,281 of 21,888,188,677,861,623,013,050 triples. It occupies about 0.00010126% of numeric volume. The [largest resolved rectangle containing A](progressive.md) by numeric volume covered 149,123,909,877,591,718 settings with 14 answers. Every one-coordinate line through A inside that rectangle passes. This rectangle was extracted after observing the partial map. Its three axes span approximately [0.5991719, 0.6012564], [0.9499282, 0.9501796] and [0, 0.0115625].

The grid and the progressive traversal recover different information. Their elapsed times are descriptive. A coarse grid can miss an interaction, and an adaptive point search could find this failure quickly. Its detection cost and the cost of certifying the nearest possible distance are different questions. One selected prompt supplies no population estimate of missed failures.

## Finding the same verdict change in a live search

We ran the [separate-checker protocol](state-protocol.md) twice. Neither run loaded a precomputed grade table or the previous map. Each started with an empty exchange and generated the anchor from the beginning. Every completed program was sent to a different machine and checked in a fresh container.

| Run | New prefix heads | Replayed tokens | Program checks | Time in grade exchange, s | Total query, s |
|---|---:|---:|---:|---:|---:|
| Initial | 29,060 | 7,734 | 9 | 84.62 | 354.75 |
| Fresh repeat | 29,060 | 7,734 | 9 | 17.95 | 286.78 |

Both searches stopped at exactly $7547/16777216$. They produced identical token histories, stop labels, grades and boxes at 127,667,660,908,802,450 settings. The independently graded wide run agreed on this entire subset. The first eight programs passed. The ninth failed. The geometry of the answer boxes alone certified the bound after the search.

Matching the complete parent path at each node, both live searches had zero ordered-head differences against the separate depth-first window build. Each shared all 29,060 of its prefixes with the larger tree. [Exhaustive shared-path comparison](data/thinking/live-compare.json)

The initial exchange rejected an updated grader whose source digest differed from the inference host's pinned recipe. Restarting with the matching source took most of the first grade's 70.80 s wait. No label was accepted from the mismatched worker. The second run used the pinned pair from the start. Report both times. Query totals include program checks, transport and checkpointing. They exclude loading the model and the process-level function scans. The exchange receipts include time inside the local checking process, which is already included in the query totals.

The 29,060 distinct heads agree with the retrospective count for the eight closer histories and one nearest witness. This is less work than the earlier partial exploration of 51,021 prefixes, whose objective and stopping criterion differed. We have no measurement of the time needed to finish this whole wide map. The experiment demonstrates exact certification under the specified test suite. It cannot establish a typical advantage on other programming tasks.

[Initial run](data/thinking/live.json) · [Initial receipts](data/thinking/live-receipts.jsonl) · [Repeat](data/thinking/live-repeat.json) · [Repeat receipts](data/thinking/live-repeat-receipts.jsonl) · [Verifier](../benchmarks/state_report.py)

[Grid records](data/thinking/longgrid-verified.jsonl) · [Wide run](data/thinking/wide-verified.jsonl) · [Live checkpoint measurements](data/thinking/progressive-live.jsonl) · [Control programs and hashes](data/thinking/witness.json) · [Grading and native control harness](../experiments/witness.py)
