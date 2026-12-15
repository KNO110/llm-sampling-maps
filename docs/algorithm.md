# How to read a sampling map

One run fixes a model, prompt, seed, ordered top-k and execution profile. A coordinate names the three remaining parameters. The map stores regions that select the same complete token sequence, including the stop reason.

## Construction

1. Tokenize the formatted prompt and compute the top-k head of the first output step. Generate a double draw for each possible depth.
2. Within each incoming region find exact top-p and min-p intervals for each retained-list length. The two filters act before temperature in the supported profile.
3. At a shared temperature interval compute bounds for the rounded weights and their sums. Classify all active lengths that can already be decided. Subdivide only unresolved lengths. Continue to direct comparisons at single temperatures if necessary.
4. Intersect classified intervals with the incoming regions. Merge face-adjacent boxes only when both other extents match. Group by selected ID. One prefix can own many disconnected boxes.
5. For each distinct nonterminal child compute its own head. At EOG or the length cap record the IDs, decoded text and optional grade once. Unprocessed nodes retain their exact regions.

Every internal step checks cardinality. An independent index checks all half-open box bounds and overlaps before a map is accepted.

## Three operations

| Operation | Requested information | When it can stop |
|---|---|---|
| `build` | All final answers | Every region is terminal or a budget stops execution |
| `stability` | Nearest different token sequence and first difference | The anchor trajectory terminates |
| `search` | Nearest change of a deterministic pass/fail verdict | All remaining lower bounds exceed or match a witness, or every reachable answer has been checked |

Token stability is available without computing any alternate continuation. The compact path tracks one open box and up to six directional intervals. The single-path result determines where a change occurs. It does not identify the rest of the alternative answer. The saved map from this path is consequently partial unless the entire domain is unchanged.

A verdict generally requires completing alternative continuations. The branch lower bound is the distance from the anchor to its coordinatewise projection on a box. A disconnected region takes the minimum over its boxes. Visiting prefixes in increasing distance gives a global priority search. `bounded_dfs` prioritizes depth first and orders siblings by lower bound, then discards subtrees unable to improve the answer.

## Interpretation

Distances use the largest absolute displacement as a fraction of that axis's numeric span. Fixed axes are ignored. A nearest distance is the distance **at which a change occurs**, so a guaranteed unchanged neighborhood uses a strict inequality. Values are returned as floats for display and exact rational strings for comparison.

- `exact` means a witness was found and no closer unknown region can improve its distance.
- `unchanged` means the whole relevant domain was resolved and agrees.
- `bounded` means unresolved or ungraded regions can still affect the optimum. The lower bound is the closest possible displacement and the upper bound is the distance to a known witness if one exists.
- `unknown_anchor` means that the reference answer is missing. Verdict analysis is absent for ungraded reference answers.

Token positions start at zero. The first changed token need not change the decoded text, and a text change need not change the grade. Results for one seed cannot predict a distribution over seeds without additional evidence.

See [proofs](../research/proofs.md) for the assumptions and the [HumanEval/129 measurements](../research/interaction.md#numerical-structure-and-practical-scope) for an example where increasing temperature repeatedly changes the selected token.

For strict partial maps, [pending prefix descriptors](../research/frontier.md) can establish exact token distances at every resolved setting, even when the nearest change lands in an unresolved box. The missing continuation still cannot be decoded or graded. Use [offline replay](replay.md) to recover answers on another domain from recorded candidate scores.
