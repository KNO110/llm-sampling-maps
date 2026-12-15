# Initial measurements

14 December 2026 · Research preview 0.1.0 · [Protocol](protocol.md) · [Follow-up](follow-up.md) · [Reproduction](../docs/reproducibility.md) · [Aggregate data](data/aggregate.json)

The first experiments below test search strategies and numerical agreement on short outputs. For multi-thousand-token tasks, see [long generations](thinking-results.md), [program checks](code-holdout-results.md) and [matched GPU timings](throughput-extension.md). A verdict grades the model’s output. A resolved case means the method answered the search question, regardless of the grade.

All accelerator results below used one RTX 4090. The main engine was llama.cpp b13171. The first model was Nanbeige4.3-3B Q4_K_M. Unless specified, the reference used one sequence, top-k 20, Q4_0 KV, fixed per-depth draws and the binary32 box [0.5, 1.5] × [0.9, 1] × [0, 0.1]. Temperatures follow both filters. No weights were trained. All interval estimates marked 95% use paired task-cluster resampling, 20,000 draws and NumPy PCG64(409013). They quantify task variation in these samples. Hardware variability and systematic error require independent replication.

## 1. Nearest changes

### Prospective follow-up on integer-only grading

The task is to find the nearest setting with a different pass/fail verdict, or establish that no such setting exists in the domain. The checker accepts just the expected integer with optional sign, leading zeros and surrounding whitespace. An irrevocably invalid prefix can be excluded when the reference is also wrong. The implementation never changes the model's logits or token choices. See the [proof](proofs.md).

We fixed the [follow-up protocol](follow-up.md) before measuring 40 additional GSM8K test items with seeds 42 and 71 and a 16-token limit. Within each task and seed, the methods ran in randomized order. The timed interval includes inference, selection, checking, partition validation and the verdict query. Weight loading, numerical calibration, storage and independent checks are excluded.

| Method | Resolved cases | Visited prefixes | Time, s |
|---|---:|---:|---:|
| Complete map and query | 80 | 9,430 | 69.13 |
| Distance-bounded depth-first search | 80 | 9,128 | 74.50 |
| Same search with prefix grading | 80 | 794 | 10.41 |

All three methods agreed on all 80 verdict radii and absence-of-change results. The ratio of complete-map time to prefix-graded time was **6.64× [5.57, 7.78]**. The ratio against search without prefix grading was **7.16× [5.95, 8.40]**. The native sampler repeated 80 anchors and 12 opposite-grade witnesses with matching token IDs and ordered top-20 score bits. [Per-case records](data/followup.jsonl)

Only six distinct questions had any changing verdict in this sample. Of the 80 cases, 68 were wrong everywhere in the box. Nine anchors were wrong with a passing alternative and three were correct with a failing alternative. The high frequency of universally wrong answers makes this workload especially favorable to early rejection. No general speedup for arbitrary grading follows.

### Original prompt study

The development sample contained eight arithmetic questions, five model families and two seeds. All 80 maps completed, with 466 native checks. A separate set of 24 arithmetic questions and eight seeds gave 192 Nanbeige trials with 1,147 native checks. All controls matched. In the first pass, 191 full maps finished. The last map and six censored verdict searches were resolved separately. [Development records](data/dev/summary.jsonl) · [Independent records](data/held/summary.jsonl) · [Recovery](data/recovery.jsonl)

For the 191 paired complete cases, constructing a full map took 251.38 s. A token-only trajectory analysis took 19.49 s, a cost ratio of **12.90× [10.29, 16.09]**. Token analysis answers a smaller question. The full map provides every continuation and supports arbitrary subsequent anchors.

The grade-specific optimization was developed after inspecting this set. On all 192 resolved cases it visited 1,797 prefixes, compared with 41,235 in full maps. All 192 grade results and 221 fresh controls agreed. Treat these numbers as development evidence. The 40-question follow-up above is the separate check. [Prefix results](data/prefix-grades.jsonl)

### Does one seed predict other seeds?

Over 24 prompts, Spearman correlation between seed 42's token radius and accuracy on the seven remaining seeds was 0.200 [−0.290, 0.591]. The sample provides no clear evidence of a positive relationship. For the verdict radius, the correlation was −0.761 [−0.953, −0.498], ranking unchanged cases above all finite changes. Nineteen of the 24 reference verdicts were unchanged. A consistently wrong answer may be highly stable. The latter statistic has many ties, and 77 bootstrap draws with undefined correlation were excluded. [Analysis](data/held/analysis.json)

## 2. What sampling misses

After the recovery pass, 171 of 192 cases had a token change and 29 had a grade change. For each query, use the reference point and 729 probes. A missed change means no witness was returned despite a known change. An overestimate means a witness was found farther away than the true nearest one. The adaptive control uses separate refinements for token and grade queries.

| Probe method | Token misses | Token overestimates | Exact token radii | Grade misses | Grade overestimates | Exact grade radii |
|---|---:|---:|---:|---:|---:|---:|
| 9 × 9 × 9 grid | 0 | 171 | 0 | 1 | 28 | 0 |
| Uniform random | 8 | 163 | 0 | 7 | 22 | 0 |
| Scrambled Sobol | 5 | 166 | 0 | 4 | 25 | 0 |
| Adaptive line refinement | 5 | 137 | 29 | 4 | 16 | 9 |

Exact equality is stringent. Among changes found, the median absolute error in normalized token distance was 0.07428 for the grid and 0.00179 for adaptive refinement. For verdicts the corresponding values were 0.05482 and approximately 0.00000072. Approximate queries can be adequate if the application tolerates such errors and occasional misses. None of these probes certifies absence of change.

[First-pass probes](data/held/queries.jsonl) · [Recovered case](data/held/recovery-probes.json) · [Scoring implementation](../experiments/analyze.py)

## 3. Equivalent-work comparisons

The strong finite-grid control groups settings by common history, computes both cutoff lengths and all CDF outcomes by temperature, and propagates the active coordinate buffer without copying if the entire domain chooses one ID. It uses C++ for the per-point loop. The range method instead constructs disjoint boxes. Identical heads, answer sequences and labels were required. Timings include prefill, traversal and the in-memory result representation. Initialization, numerical scans, exhaustive comparison and file export are separate.

### Nanbeige, 24 prompts, seed 42, two repetitions

| Values per axis | Grouped point buffers, s | Ranges, s | Time ratio, 95% interval |
|---:|---:|---:|---:|
| 3 | 11.85 | 11.92 | 0.994 [0.982, 1.001] |
| 33 | 21.39 | 21.35 | 1.002 [1.000, 1.003] |
| 129 | 27.56 | 23.27 | 1.184 [1.150, 1.234] |
| 257 | 63.37 | 23.63 | 2.682 [2.344, 3.167] |

At 257³ the sum of raw terminal coordinate payloads was 3,259,121,856 bytes versus 384,288 bytes for box extents. This is a comparison of these two in-memory coordinate encodings. It excludes labels, vectors, tree nodes, allocator overhead and shared weights. It is not a peak-memory or file-size measurement. [Records](data/density-strong.jsonl)

### Cross-model check

The additional comparison used eight of the 24 prompts, five families and seeds 42 and 71. It overlaps the single-model study. In 160 paired runs covering 1,529,702,560 settings, all recorded answers and common heads agreed.

| Grid | Point buffers, s | Ranges, s | Time ratio, 95% interval |
|---|---:|---:|---:|
| 129³ | 48.29 | 39.46 | 1.224 [1.163, 1.300] |
| 257³ | 119.11 | 40.68 | 2.928 [2.399, 3.599] |

The 257³ ratios by family were 2.28 for Nanbeige, 2.89 for Qwen3, 3.86 for Phi, 3.05 for SmolLM2 and 4.88 for Mistral. These are measurements of parameter sweeps with a 16-token limit. Counts of parameter settings are not independent sample sizes. [Cross-model rows](data/multidensity.jsonl)

For 432 native 3³ settings, separate generations took 20.16 s, shared prefill took 14.70 s, direct prefix grouping took 3.58 s and range construction took 3.69 s. Grouping and ranges each needed 834 heads. The two ungrouped controls each evaluated 4,360 heads. This small-grid test illustrates how much of the gain comes from prefix reuse alone. [Direct grid](data/direct-grid.jsonl) · [Top-k values 1, 4, 8, 20, 40, 64 and 128](data/top-k.jsonl)

## 4. Repeated queries and caching

On eight model/prompt pairs, the same coordinate lists were used in all methods. The map path pays for construction, serialization, opening and lookup. The on-demand cache stores full ordered heads at queried prefixes. The shared-prefill control directly generates every answer. Times below are cumulative sums across all eight pairs.

| Queries per pair | Build, save, open and query, s | Cached heads on demand, s | Direct with shared prefill, s |
|---:|---:|---:|---:|
| 1 | 8.796 | 0.395 | 0.349 |
| 10 | 8.797 | 1.231 | 2.724 |
| 100 | 8.800 | 3.263 | 24.582 |
| 1,000 | 8.834 | 7.360 | Unmeasured |
| 10,000 | 9.192 | 13.924 | Unmeasured |

At 100 queries the on-demand cache won all eight comparisons with full construction. At 1,000 the precomputed map won two, and at 10,000 it won six. These discrete samples do not locate one universal break-even point. The separate local browser-independent Python test measured a median of 48.92 ms for 10,000 lookups in an already opened map. [Same-host test](data/repeated.jsonl) · [Local queries](data/held/analysis.json)

A separate 48-case per-prefix cache study with shared prompts and different seeds and lengths reduced total time from 53.19 s to 49.21 s. It reused 1,816 of 7,847 heads but still replayed 1,188 tokens to restore state. All 48 complete maps agreed. [Cache results](data/caching.jsonl)

## 5. Length, coverage and numerical checks

For the later 16,384-token experiments with active reasoning, see the [long-generation protocol](thinking-protocol.md) and [local all-float measurements](data/thinking/thermal-verified.jsonl). The experiments below used the separate, earlier procedure.

All four long prompts reached each requested length through 4,096 tokens. All 32,704 anchor positions across 36 trials matched the native sampler's token IDs and top-20 score bits. All 36 first-change witnesses were verified. These are single-trajectory queries. [Lengths](data/lengths.jsonl)

Two targeted full maps at 2,048 tokens each contained two distinct 2,048-token answers. Their first differences occurred at indices 580 and 1,403. Construction used 3,515 and 2,692 nonterminal prefixes. Intervals were chosen using a previously found witness and padded by 16 representable steps in each direction on unchanged axes. This selection favors tractable maps. Both wide-domain 2,048-token runs with a 2,048-node budget remained partial. [Targeted maps](data/boundary.jsonl) · [Predefined ranges](data/scaling.jsonl)

On the original 36 tasks, the previous implementation reproduced both the map and native direct control artifacts with identical head bytes, region labels and leaf data. Expanding all three axes to raw binary32 gave the following results. Each input covers 21,888,188,677,861,623,013,050 triples. Only the original finite grids and the new range endpoints are comparable.

| Inputs | Limit | Nonterminal prefixes | Distinct answers summed per input | Boxes | Generation and partitioning, s |
|---|---:|---:|---:|---:|---:|
| 32 short | 16 | 6,188 | 1,232 | 170,274 | 42.42 |
| 4 longer | 64 | 7,081 | 262 | 67,005 | 49.71 |

All 180 direct GPU spot checks matched. An additional independent C++ executable used only the original llama.cpp filters and distribution sampler on 575,057 boundary and neighboring points from 9,805 recorded heads. No token discrepancies were detected. These are conditional single-step checks, not 575,057 independent generations. [Reproduction](data/reproduction.json) · [Pilot](data/pilot.jsonl) · [Native checks](data/native-control.json)

The eight-row synthetic test compared 100,663,304 direct temperature decisions on each of MSVC and GCC. One 128-candidate row had 16 downward rank reversals. The range solver agreed in both environments. Scalar expf and logf scans found no decreases on those hosts, but their fingerprints differed across systems. [Windows](data/exhaustive-windows.csv) · [Linux](data/exhaustive-linux.csv)

## 6. Which components helped?

| Component | Observation |
|---|---|
| Shared length classification and correlated division enclosure | Interval visits dropped from 6,487,467 to 525,002 on the stored 36 maps. [Ablation](data/interval-ablation.json) |
| Temperature subdivision with symbolic thresholds held fixed | Over 32 archived prompts and three repeats, the ratio of direct temperature scan time to interval time was 0.95 at 9 temperatures, 1.01 at 129 and 3.33 at 4,097. This CPU replay excludes the model and startup calibration. [Rows](data/temperature-control.jsonl) |
| Seven-box token search | Identical radii in all directions on 36 archived trajectories. Mean time per pass over recordings fell from 0.868 to 0.311 s. Separate, non-interleaved live totals were 92.29 and 86.30 s over 16 cases. [Archive](data/certificates.jsonl) · [Live](data/compact.jsonl) |
| Device top-k | Host and device agreed on all 32 maps and 11,186 matched heads. Total time decreased from 32.72 to 29.30 s. Guard candidates detected ties on two heads. The path remains experimental. [Device comparison](data/device.jsonl) |
| Parallel numerical startup | Two measurements per setting. Mean serial versus four-worker time was 13.36 versus 7.30 s on Windows, 9.75 versus 4.20 s on WSL, 9.21 versus 6.60 s on the server. Ordered fingerprints matched the single-threaded scans. [Windows](data/calibration-windows.jsonl) · [WSL](data/calibration-linux.jsonl) · [Server](data/calibration-server.jsonl) |

## 7. Other profiles and tasks

- Additional quantization and size checks produced 40 full maps and 235 matched native probes using Q6_K, Q8_0 and BF16 Nanbeige weights, Qwen3-0.6B Q8_0 and Qwen3-1.7B Q4_K_M. The separate generic search had one time limit. [Data](data/quantdev/summary.jsonl)
- A second pinned llama.cpp revision matched 16 full maps and 48 native controls on Nanbeige and Qwen3. The separate CPU Transformers profile matched direct scalar replay on all 108 grid coordinates over four tasks. [Revision](data/current.jsonl) · [Transformers](data/transformers.json)
- On 16 GSM8K test items in the external pilot, two had a passing setting and zero passed at the anchor. Four of 16 sampled short, integer-target MATH-500 items had a passing setting, with one passing at the anchor. The latter subset was filtered by response type and input length. These are not standard benchmark scores. [External](data/external.jsonl) · [MATH-500](data/math500.jsonl)
- Isolated function tests passed on 19 of 23 HumanEval programs and 2 of 25 MBPP programs, drawn from four tasks per dataset and 27 settings per task. Three of the eight tasks had a grade transition. We checked each reference and an empty program separately. These are dependent alternatives, not estimates of pass@k. [Controls](data/code-references.jsonl) · [Grades](data/code-grades.jsonl)
- A Ukrainian prompt reached 18,332 prefixes and 2,723 answers under a 32-token cap. Recovery preserved all previously covered settings. Five further point checks matched, and no completion passed the integer-only test. [First extension](data/uk-partial.json) · [Recovered map](data/uk-resumed.json)

The [programming cohort](code-holdout-results.md) measures full domain completion, test changes and seed sensitivity with active reasoning. The [state experiments](state-results.md) compare whole-map times and every visited head under different cache policies. The [batching study](batch-results.md) separates operator costs, numerical controls, whole-map generation and possible expert-weight reuse.

See [numerical limits and trial exclusions](negative-results.md) for the effects of scheduling, batch arithmetic and hardware changes.
