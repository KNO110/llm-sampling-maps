# Long-generation results

The study asks how far responses diverge, how much prefix work the map shares, and when a different response changes the task outcome. **Map checks** compare recorded tokens and candidate scores with separate model runs. **Grades** come from tests of the generated code or the required mathematical answer. **EOG** means the model emitted an end token.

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

**What was checked?** The first run stopped at 16,384 tokens with reasoning still in progress. We raised the generation cap to 65,536 and the context to 67,584 slots to check whether the longer paths reproduced the earlier map. Both outputs ended naturally. The original 16,384 IDs and ordered top-20 score bits at the reference matched byte for byte. [Explore the two paths](../docs/examples.md#trace-long-responses) · [Extended trace](data/thinking/extended-ledger.jsonl) · [Nearest change](data/thinking/extended-scan.jsonl)

The corresponding [complete extended map](data/thinking/maxlength-verified.jsonl) took 460.51 s for 48,843 distinct nonterminal prefixes. It covered a targeted box of 97 × 9 × 882,638,849 binary32 values (770,543,715,177 triples). The endpoints were selected from a previous stability result. Temperature spans about 0.00000572, top-p about 0.00000048 and min-p only 0.000000291. This is a local stress test of depth with two branches.

| Branch | Sampled IDs | Through close | Settings | Stop | Generated code |
|---|---:|---:|---:|---|---|
| Reference | 22,930 | 21,396 | 746,712,466,254 | EOG | Fail |
| Alternative | 28,162 | 26,582 | 23,831,248,923 | EOG | Fail |

**Map verification.** The first differing ID was at index 2,248. The sequence lengths sum to 51,092. The two paths shared 2,249 nonterminal heads, including the distribution at the divergence itself. An independent native rollout checked the entire alternative. Every reference head matched the separate reference trace.

Across the whole box, truncating both longer histories at 16,384 IDs reproduced the two earlier sequences with exactly the same regions. This was an observed agreement after changing the context capacity from 18,432 to 67,584. It does not certify reuse of KV state across context sizes.

**Generated code.** Both programs loaded and failed the prompt example and a branching-version test. The reference program passed an empty-range case and a separate large-index probe. The short run remains ungraded. [Six probes per program](data/thinking/ledger-checks.json) · [Reference grade](data/thinking/ledger-grade.jsonl)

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

The checker graded 84 distinct responses as pass and seven as fail. Another 23 had no grade. The Ledger grid covered all 27 settings at the 16,384-token cap. Twenty of its 21 distinct outputs still had an open reasoning block. The one completed program failed the task tests. This grid uses different settings from the [two-path Ledger experiment](#longer-ledger-control).

Independent generation at all 162 settings would sample 1,331,030 IDs for these observed lengths. The 114 distinct histories contain 967,804 IDs. Depth-first traversal made 923,824 distinct prefix evaluations and no suffix replay, saving about 30.6% of logical head requests relative to fully independent points. An ideal grid trie can also reach the same prefix count. These figures do not establish an end-to-end speedup over such a control. The measured construction times exclude model loading, prior calibration and isolated program grading. [Full per-label measurements](data/thinking/longgrid-verified.jsonl)

### Same grids with the template switch disabled

![Distinct histories and prefix work by length, plus on and off outcomes at each task](../docs/thinking.svg)

| Enabled / disabled | Disabled pass | Disabled fail | Disabled ungraded |
|---|---:|---:|---:|
| Enabled pass | 32 | 88 | 2 |
| Enabled fail | 0 | 10 | 0 |
| Enabled ungraded | 0 | 30 | 0 |

Both templates produced a grade at 130 of the 162 paired settings. In 88 pairs only the enabled result passed. The other 42 pairs with grades agreed. The remaining 32 pairs had at least one unavailable grade. The two sets of final answers differed as strings on all 130 jointly completed settings. Different text alone cannot establish a semantic difference.

At two predetermined opposite corners of every grid, 24 [independent native generations](data/thinking/long-checks.jsonl) matched all 125,501 sampled IDs. Every recorded draw on these paths also agreed with the independent scalar implementation. This is a sample from the grids, separate from the direct anchor checks.

The disabled run needed 124,694 distinct prefixes in 916.14 seconds. It had 77 distinct terminal histories, including two without a completed answer. Total enabled construction time was 7.96 times the disabled total. Only the later disabled traversal wrote all candidate heads to the checkpoint. The two series ran sequentially. This time ratio describes the observed runs, with differences in prompt encoding, generated length, branching and recording overhead. It is not a controlled estimate of an intrinsic thinking penalty.

A fresh test run reproduced all 47 fail verdicts on generated programs across the paired grids. Forty-six submissions loaded the named callable. One Ledger program from the disabled template did not compile in the sandbox. [Disabled records](data/thinking/plaingrid-verified.jsonl) · [Paired records](data/thinking/paired-grids.jsonl) · [Program diagnostics](data/thinking/failed-programs.jsonl)

### Where the model work accumulates

The following values come from the completed enabled maps by exact prefix truncation with the same context. They quantify logical requests, not timings of separate shorter runs.

| Output cap | Distinct sequences, summed over tasks | Unique prefixes | Independent IDs | Settings at EOG / 162 |
|---:|---:|---:|---:|---:|
| 16 | 13 | 128 | 2,592 | 0 |
| 128 | 30 | 2,882 | 20,736 | 0 |
| 512 | 93 | 29,867 | 82,944 | 0 |
| 1,024 | 109 | 82,623 | 165,888 | 0 |
| 2,048 | 110 | 191,422 | 326,531 | 11 |
| 4,096 | 113 | 383,268 | 600,233 | 43 |
| 8,192 | 114 | 644,537 | 959,408 | 85 |
| 16,384 | 114 | 923,824 | 1,331,030 | 132 |

At 1,024 tokens, 109 of the eventual 114 histories were already distinct. The remaining suffixes still required **841,201** additional prefix evaluations. The savings relative to independent evaluation fell from 95.1% at 16 tokens to 30.6% at 16,384 tokens. None of the 16-token prefixes was a completed solution. This finding applies to these six finite grids. Larger domains can continue to branch much later. [All horizons](data/thinking/report.json)

### Joint perturbation

The [HumanEval 129 case study](interaction.md) locates the nearest change in the generated program’s test verdict. It includes an independent geometry verifier and a magnified view of the single-precision boundary. All grid programs passed. Reaching the nearest opposite grade required changing two parameters together. A projected fully known region included all 14 programs reached by the wide run.

![Test verdicts for generated code after joint and individual parameter changes](../docs/interaction.svg)

The [prefix evidence experiment](frontier.md) compressed the unfinished histories to 808 bytes of additional metadata. It recovered a further 30 exact token-stability results among 98 geometric queries. The [state management follow-up](state-protocol.md) specifies how we test execution cost.

## Architecture probes

The current large MoE profile uses **Qwen4-35B-A3B**. The earlier Qwen3-30B-A3B run is [archival](data/thinking/historical-moe.json). Both it and the earlier 1.7B series are excluded from this table. Each current model received the same HumanEval 129 task through its own text template. A native anchor run selected the local binary32 box by the same 1.25-radius rule. The boxes differ across models. The construction time excludes loading, calibration and subsequent independent generations.

| Model | Unique heads | Sampled lengths | Replayed tokens | Build, s | Peak device, GiB | Two outcomes |
|---|---:|---|---:|---:|---:|---|
| Qwen3-4B | 14,921 | 8,987 and 11,256 | 0 | 77.15 | 4.01 | Both passed |
| Qwen3-8B | 12,642 | 7,479 and 7,106 | 0 | 89.56 | 6.04 | Both passed |
| Qwen3.5-2B | 30,034 | 16,384 and 16,384 | 2,733 | 90.66 | 2.22 | Both ungraded |
| Qwen4-35B-A3B | 2,937 | 2,651 and 2,495 | 2,208 | 34.68 | 19.40 | Both passed |

Each local partition was complete. In the 2B hybrid runs a reasoning block closed, but the responses hit the output cap. The combined controls covered 35,501 ordered anchor heads, four independent alternative trajectories and three preselected points per model in a separate short grid. The two Qwen3 short grids each had only one distinct output. Neither this table nor a single task at seed 42 estimates a model's general coding performance.

With Qwen4, reasoning ended after 1,737 sampled IDs on both paths. The first different ID was at index 2,208, in the final response. The two programs differed while both satisfied the tests. Strict execution restored the hybrid state by replay, so the 2,937 different prefix distributions required 5,144 decode calls plus prefill. The input embedding table was mapped on the host. The observed memory figure is the device-wide peak sampled by the runtime, including other allocations on that device.

The first Qwen4 decode hid the special closing delimiter. It incorrectly classified both paths as unfinished. A vocabulary-only pass restored only the omitted delimiter. A new complete GPU build reproduced the ID sequences, region geometry, anchor head bytes and corrected text over all 15,411,823,270,536,963 settings. The table uses this fresh run. [Model guide](../docs/qwen4.md) · [Decoder evidence](data/thinking/qwen4-decoder.json) · [Per-model profiles](data/thinking/arch-profiles.jsonl) · [Direct anchors](data/thinking/arch-anchors.jsonl) · [Map observations](data/thinking/arch-verified.jsonl)

## Interpreting answer grades

Every interpretation of answer quality depends on the checker and the slice of parameter space. A function can pass the included tests while failing other inputs. A final integer can fail the required format even if the body contains the right number. Exact token changes establish neither a semantic change nor a grade change. Switching the thinking template changes the input tokens. Equal seeds do not force equal outputs across those inputs.
