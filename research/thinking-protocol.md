# Long-generation extension

This exploratory study follows the initial short-output comparison. The first 12 direct thinking trajectories were inspected for length and termination before allocating the extended runs. Treat the choice of local ranges as adaptive.

## Fixed inputs

Use the pinned Nanbeige4.3-3B Q4_K_M and Qwen3-1.7B Q4_K_M models. Render their own GGUF chat templates on the same six tasks, with and without thinking enabled. The anchor is (0.6, 0.95, 0), top-k 20, seed 42. The first generation limit is 16,384, context 18,432. A separate larger-context run may investigate an unclosed trace. Retain the original truncation in the analysis.

The inputs are HumanEval 129 and 115, level-5 MATH-500 items at indices 9 and 50, weighted interval scheduling with tie counting, and a persistent range-add/range-sum ledger with branching versions. [Prompt construction](../experiments/thinking.py) uses the complete programming specification, including complexity requirements. Model-specific templating and the presence of a thinking block are separate fields. Check the actual content before classifying a run as active reasoning. An empty block is different from a nonempty one. No final answer, EOG, and length exhaustion are separate outcomes.

## Coverage targets

**Cohort amendment, 14 December 2026.** The Qwen3-1.7B comparison was retired after the anchor runs, the six local maps and the first finite grid. Those records remain historical. Later paired grids use Nanbeige. Do not silently include the earlier Qwen3-1.7B rows in the primary paired comparison.

1. Replay each direct trajectory with the original full region and compact token analyses. Check agreement of the nearest change and the six directional distances over all binary32 triples.
2. Build local all-float maps using a closed neighborhood 1.25 times the exact first-change radius in the original normalized metric. The domain is clipped to the original axis bounds. Publish all resulting bounds, including the one-sided min-p axis. This range selection is designed to include at least one change.
3. Build finite maps on the full product of T ∈ {0.55, 0.60, 0.65}, top-p ∈ {0.93, 0.95, 0.97}, min-p ∈ {0, 0.01, 0.03}. Check the anchor against the direct trace. Verify alternative sequences independently on selected cases.
4. For wide maps, expand in order of increasing lower bound on distance to the anchor. Among equal bounds, take the deepest prefix. Track the full original domain and its unknown complement. Export the largest fully resolved open ball in the original metric as a separate exact map. A complete window must never be reported as completion of the parent domain.
5. Score ordinary final outputs separately from raw token instability. Extract only the final part after the closing delimiter, using the prompt to account for a pre-opened block. Keep unfinished responses separate from failed tests. Check generated source outside the rental host in disposable networkless containers.

## Constraints and stopping

No per-run prefix-count limit. Checkpoint the pending partition and end only at natural completion, a recorded time or resource limit, numerical refusal, or explicit interruption. The total allocation deadline remains the original one. Runs that exceed the initial time allocation may continue from the same checkpoint. Classify no missing region by interpolation. The main cost measures are unique prefixes, actual replayed tokens, cumulative time, peak memory observations, counts of complete token sequences, and exact known/unknown coordinate counts. Do not equate distinct token histories with distinct final answers or independent prompts.
