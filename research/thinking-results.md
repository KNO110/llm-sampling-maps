# Long-generation results

This extension uses the exact single-sequence profile, the model's own chat template and seed 42. The anchor is (0.6, 0.95, 0). The default output limit is 16,384 tokens, and the fixed context size is 18,432. [Inputs and protocol](thinking-protocol.md) · [Reproduction](../docs/thinking-study.md) · [Operating guide](../docs/long-runs.md)

The primary model here is Nanbeige4.3-3B Q4_K_M. Earlier Qwen3-1.7B results are [historical records](data/thinking/historical-maps.jsonl). These are six deliberately chosen tasks spanning function completion, two level-5 mathematics questions, weighted interval scheduling and a versioned range-sum data structure. One draw stream per prompt and this task selection do not support general accuracy comparisons.

## Anchor trajectories

Each row counts sampled IDs. The input may already contain the opening delimiter. The close position counts generated tokens through the end of the closing delimiter. The nearest change is measured across the **original** binary32 domain. Its position is zero-based. The first changed token was inside the reasoning phase in all six cases.

| Task | Thinking enabled | Through close | Thinking disabled | Nearest token change, index | Enabled grade | Disabled grade |
|---|---:|---:|---:|---:|---|---|
| HumanEval 129 | 4,855 | 4,493 | 1,349 | 1,234 | Pass | Pass |
| MATH-500 9 | 12,200 | 11,648 | 1,110 | 6,386 | Pass | Pass |
| Schedule | 11,078 | 10,445 | 1,760 | 1,247 | Pass | Fail |
| HumanEval 115 | 2,943 | 2,703 | 509 | 482 | Pass | Fail |
| MATH-500 50 | 4,179 | 3,810 | 14,508 | 2,319 | Pass | Fail |
| Ledger | 16,384 | No closure | 1,307 | 2,248 | Ungraded | Fail |

The enabled runs sampled 51,639 tokens in 402.51 s. Disabled runs sampled 20,543 tokens in 158.60 s. Limits and prompt formatting are part of the treatment. Across the completed sequences the enabled token radii were smaller, but lengths differed substantially. At the same first 64 tokens, the enabled radius was smaller in three of six cases. At 256 tokens it was also smaller in three of six. At 1,024 tokens only five pairs were available and four had a smaller enabled radius. We cannot isolate a general causal effect of reasoning mode from these observations.

[Enabled records](data/thinking/anchors.jsonl) · [Disabled records](data/thinking/plain.jsonl) · [Grades](data/thinking/anchor-grades.jsonl) · [Enabled scans](data/thinking/scan.jsonl) · [Disabled scans](data/thinking/plain-scan.jsonl). Filter these historical anchor files by the exact model alias when reproducing this table.

### Longer ledger control

At a limit of 65,536 with 67,584 context slots, the ledger answer reached EOG after 22,930 sampled tokens. The reasoning delimiter closed at 21,396. The initial 16,384 IDs and their ordered top-20 score bits matched the earlier trace byte-for-byte. The completed program loaded but failed the example from the prompt. An empty-range case and a separate large-index probe passed. The shorter run remains ungraded. [Extended trace summary](data/thinking/extended-ledger.jsonl) · [Nearest change](data/thinking/extended-scan.jsonl) · [Grade](data/thinking/ledger-grade.jsonl)

## Adaptive local domains

For each anchor, compute the closest changed token on the original wide box. Use a smaller box with normalized radius 1.25 times that observed distance, clipped at the original bounds. Min-p starts at zero, so the box is one-sided in that coordinate. All representable values of all three axes inside this box were requested. This is a targeted construction that includes a difference by design.

| Task | Distinct nonterminal prefixes | Terminal sequences | Construction, s | Completed final answers |
|---|---:|---:|---:|---:|
| HumanEval 129 | 7,095 | 2 | 52.21 | 2 |
| MATH-500 9 | 18,246 | 2 | 148.73 | 2 |
| Schedule | 20,715 | 2 | 161.86 | 2 |
| HumanEval 115 | 6,594 | 2 | 46.56 | 2 |
| MATH-500 50 | 6,403 | 2 | 45.60 | 2 |
| Ledger | 30,519 | 2 | 258.50 | 0 |

All six partitions completed without a prefix-count cap. All 51,639 anchor heads matched the independent native traces. The ten completed outputs passed their respective tests. Both ledger leaves ended at the token limit without a complete final answer. Twenty or more trillion settings in a small numerical interval do not imply a broad range of policy behavior. [Exact domains and per-leaf details](data/thinking/thermal-verified.jsonl)

## Finite grids and full-range exploration

The finite grid has 27 settings from three values on each axis. A map is complete when all settings have an exact sequence and a termination reason. An answer that reaches the length limit can have insufficient evidence for grading. Program verdicts are obtained in disposable offline containers. Tests run once on each distinct extracted source, with separate reference and empty-submission controls.

A full wide-domain run is a different task. Its result has an explicit unknown remainder whenever the traversal stops before exhausting the frontier. The largest resolved open ball and the largest resolved rectangular region are also reported as separate objects. See [the geometry proof](progressive.md).

On the three programming grids for HumanEval 129, HumanEval 115 and interval scheduling, 325,669 prefixes produced 56 labeled sequences. Both HumanEval grids passed all 27 settings. Interval scheduling had 17 passing, eight failing and two ungraded settings. One of its 19 distinct sequences exhausted the length limit. A complete answer map can thus still have a bounded verdict radius when the checker lacks a terminal response.

All six enabled grids finished without a prefix-count cap. Each row represents one prompt at a single seed. Grade columns count settings, with every setting carrying the grade of its own terminal sequence.

| Task | Prefixes | Sequences | Pass | Fail | Ungraded | Construction, s |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval 129 | 93,326 | 19 | 27 | 0 | 0 | 687.21 |
| HumanEval 115 | 44,940 | 18 | 27 | 0 | 0 | 314.53 |
| Schedule | 187,403 | 19 | 17 | 8 | 2 | 1,452.70 |
| MATH-500 9 | 206,132 | 19 | 24 | 0 | 3 | 1,629.43 |
| MATH-500 50 | 57,256 | 18 | 27 | 0 | 0 | 403.45 |
| Ledger | 334,767 | 21 | 0 | 2 | 25 | 2,803.30 |
| Total | 923,824 | 114 | 122 | 10 | 30 | 7,290.62 |

Across distinct sequences 84 passed, seven failed and 23 were ungraded. The ledger run completed the mapping at the specified length. Twenty of its 21 outputs still had an open reasoning block. The one available final program failed. Shortening a budget by truncating reasoning can change both coverage of grades and the apparent success rate.

Independent generation at all 162 settings would sample 1,331,030 IDs for these observed lengths. The 114 distinct histories contain 967,804 IDs. Depth-first traversal made 923,824 distinct prefix evaluations and no suffix replay, saving about 30.6% of logical head requests relative to fully independent points. An ideal grid trie can also reach the same prefix count. These figures do not establish an end-to-end speedup over such a control. The measured construction times exclude model loading, prior calibration and isolated program grading. [Full per-label measurements](data/thinking/longgrid-verified.jsonl)

The [HumanEval 129 case study](interaction.md) includes the observed failure location, an independent geometry verifier and a magnified view of the single-precision boundary. The original grid produced only passing programs. The closest failure required a joint perturbation. A projected fully known region included all 14 programs reached by the wide run.

![Joint failure and fine temperature structure](../docs/interaction.svg)

The [prefix evidence experiment](frontier.md) compressed the unfinished histories to 808 bytes of additional metadata. It recovered a further 30 exact token-stability results among 98 geometric queries. The [state management follow-up](state-protocol.md) specifies how we test execution cost.

## Limits

Every interpretation of answer quality depends on the checker and the slice of parameter space. A function can pass the included tests while failing other inputs. A final integer can fail the required format even if the body contains the right number. Exact token changes establish neither a semantic change nor a grade change. Switching the thinking template changes the input tokens. Equal seeds do not force equal outputs across those inputs.
