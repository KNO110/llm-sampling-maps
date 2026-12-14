# Numerical controls for batched tree traversal

The [protocol](batch-protocol.md) specifies complete-workload comparisons. The [fixed-input diagnostic](../experiments/stream_probe.py) separates logical branch count from physical microbatch width. It gives each tested backend the same input IDs and the same parent permutation. It grows the frontier by one child per step, continues at maximum width and shrinks back to one row. The comparator evaluates the distinct prescribed prefixes one at a time in lexicographic order. Every payload contains the ordered 20 candidate IDs and their binary32 scores.

## CPU and laptop controls

The standard multi-sequence adapter uses a unified KV buffer. The isolated-stream variant gives each physical sequence its own buffer and retains the original prompt in slot zero. At a fork, one child can continue in the parent slot, while the other children receive copies. Requests are reordered into contiguous physical slot order before the forward pass. The results are returned in logical order.

| Hardware | KV | Max live paths | Physical width | Compared | Different heads | Different first candidates |
|---|---|---:|---:|---:|---:|---:|
| Linux CPU | f16 | 6 | 6 | 64 | 59 | 3 |
| Linux CPU | f16 | 6 | 1 | 64 | 0 | 0 |
| Linux CPU | q4_0 | 6 | 6 | 64 | 54 | 6 |
| Linux CPU | q4_0 | 6 | 1 | 64 | 0 | 0 |
| RTX 3050 Laptop | q4_0 | 6 | 6 | 64 | 57 | 4 |
| RTX 3050 Laptop | q4_0 | 6 | 2 | 64 | 0 | 0 |
| RTX 3050 Laptop | q4_0 | 3 | 2 | 199 | 0 | 0 |

All six-path tests used the same 479-token input and prescribed row histories. The CPU and GPU controls are independently generated. CPU context was 1,024 and the first laptop tests used 512. The 199-head test used 1,024, an initial shared path of 39 tokens and a further 50 steps at maximum width. In the first laptop test the first mismatch occurred at generated depth six, the first three-row step. This suggests testing the matvec selection rule. It does not isolate a cause without an operator-level intervention.

The [recovery test](../experiments/stream_spill.py) alternates expansion, compaction, rollback, repeated parents and a previously inactive lane. For 23 requests at 17 distinct histories, both CPU cache types and the q4_0 laptop run returned all original heads. Each trial did nine copies, ten suffix removals and 40 replay steps. CPU width one required 40 replay forwards. Laptop width two used 28. The tests use artificial branches of real candidate IDs and do not measure complete map time.

[Measurements](data/compute/) · [Totals](data/compute/report.json) · [Recomputation](../benchmarks/batch_report.py)

## Independent processes on a single RTX 4090

Each trial generated 1,024 IDs on each of four Nanbeige inputs with active reasoning. The input set was the same in all six trials. All four warmed models remained resident throughout, including when a single worker did the work. The baseline uses the same process environment. The measured interval includes requests and receiving the last result. All 24,576 payloads and sampled token IDs matched independent singleton traces.

| Active workers | Elapsed seconds in trial order | Median total IDs/s |
|---:|---|---:|
| 1 | 27.421, 27.374 | 149.50 |
| 2 | 35.579, 35.845 | 114.70 |
| 4 | 34.520, 34.411 | 118.84 |

In the order 1, 2, 4, 4, 2, 1, running separate processes reduced aggregate throughput. The experiment used the default driver configuration. It does not evaluate scheduling several sequences within a shared model graph. [Measurements](data/compute/processes.jsonl) · [Worker implementation](../experiments/processes.py)

## First fixed-order kernel on the RTX 3050 Laptop

The Windows diagnostic used a separate SM86 build of the [lab code](../experiments/cuda/README.md) at commit `b257d22`. Its binary hash is recorded in each trial. The controls compare the original singleton, the modified engine with both options disabled, isolated interventions and the combined path. All rerun the same input IDs and parent mappings.

| Dense projection | Attention split | Different ordered heads / 64 |
|---|---|---:|
| Original | Original | 57 |
| Original | Fixed | 57 |
| Fixed | Original | 0 |
| Fixed | Fixed | 0 |
| Fixed, one column per tile | Fixed | 0 |

Together, the two options also matched 199 of 199 heads on the three-lane trace across the 512-position boundary. The combined configuration took 1.384 s in model decode on the short changing-width probe. With both options off it took 0.754 s and returned different heads. These short probes include multiple changes of graph geometry. The intervention isolates a source of numerical differences on this workload. The times do not establish an end-to-end benefit.

[Intervention records](data/compute/win-patched.jsonl) · [Longer check](data/compute/win-patchedlong.jsonl)

## Single-sequence trajectory checks on the RTX 4090

The [native coverage check](../experiments/coverage_controls.py) generated one fresh independent trajectory through each maximal recorded internal node. The [Nanbeige window](data/compute/audit-window.jsonl) required 14 runs, 77,809 observations and 566.87 s. Every one of its 47,792 distinct prefix heads was covered. The [Qwen4 window](data/compute/audit-q4.jsonl) required two runs, 5,146 observations and 35.78 s. All 2,937 heads were covered. Each comparison includes ordered IDs, binary32 score bits and sampled outcomes. These times measure a separate verification job and are excluded from map throughput.

### Operator costs

We used [CUDA graph node traces](../experiments/profile_decode.sh) over 64 decode steps after 128 or 2,048 generated positions on HumanEval/129. For each trace, an uninstrumented trial repeated the same history on the same weights and library. Both paths agreed with the stored scores through the end of each interval. Fractions below use summed activity duration, including recorded copies, within each trace. They do not measure end-to-end wall shares. The [summary script](../benchmarks/batch_report.py) checks the total of individual launch groups against the kernel totals.

| Profile | Depth | Plain ms / step | Traced ms / step | Quantized matvec | Attention | Activation quantization |
|---|---:|---:|---:|---:|---:|---:|
| Nanbeige | 128 | 6.587 | 7.153 | 78.97% | 6.58% | 4.29% |
| Nanbeige | 2,048 | 7.170 | 7.751 | 73.05% | 13.22% | 3.95% |
| Qwen4 | 128 | 6.606 | 7.332 | 56.96% | 2.62% | 7.49% |
| Qwen4 | 2,048 | 7.027 | 8.357 | 55.52% | 2.57% | 7.31% |

On Nanbeige, Q4_K matvec alone accounted for 48.70% and 45.03% of recorded duration. This motivates testing reuse of activation fragments and integer sums across output rows. On Qwen4 the matvec launches with a grid width of eight in the expert dimension accounted for 12.92% and 12.60%. Even eliminating the entire measured cost of those launches would leave most activity in place. These measurements do not establish that all expert-related work is contained in those kernels.

### Changing width on SM89

The [stock isolated-stream test](data/compute/sm89-stock.jsonl) evaluated a 220-head tree walk reaching 12 active branches with the 479-token input and a 1,024-position window. In the [one-row control](data/compute/sm89-serial.jsonl) all 220 matched. We reran the walk under each [kernel intervention](data/compute/sm89-lab.jsonl). Each run used a separate context.

| Dense projection | Attention split | Different ordered heads / 220 |
|---|---|---:|
| Original | Original | 215 |
| Fixed | Original | 215 |
| Original | Fixed | 213 |
| Fixed | Fixed | 0 |

All four additional column tiles of size 1, 4, 8 and 12 also passed with both interventions enabled. Error counts include downstream effects of changed cache entries. No inference about untested histories follows from this finite diagnostic.

## Measured Qwen4 expert overlap

On each generated nonterminal prefix, the [observer](../experiments/routes.py) captured the eight selected experts per layer at 40 down projections. It replayed each known answer from a fresh prompt and compared every head to that prefix's recorded payload. A repeated prefix had to give the same routes. The counts below exclude the prompt result and collapse duplicate visits to a shared history.

At a fixed depth and layer let w distinct histories each request eight experts. The count 8w minus the union size is the number of repeated requests if each distinct expert's weights can be read once at that depth. We sum these counts and divide by all requests, or by just those at depths with two or more histories.

| Map | Different generated prefixes | Repeated requests / total | Overall | Concurrent depths only |
|---|---:|---:|---:|---:|
| 129 window | 2,936 | 18,012 / 939,520 | 1.92% | 9.84% |
| 76, seed 137 | 4,101 | 103,366 / 1,312,320 | 7.88% | 10.17% |
| 38, seed 137 | 1,213 | 8,230 / 388,160 | 2.12% | 23.38% |

Across 14,152 single-sequence observations all ordered heads matched. These are counts of potentially redundant expert-weight requests, with no assumption that memory transactions and FLOPs scale in proportion. Even for a repeated expert the hidden vectors differ. The high conditional value for task 38 applies at only 55 of 1,158 measured depths. Cross-branch weight sharing looks less promising than reducing duplicate prefix computation on these narrow windows. Wider trees, expert fusion and cross-depth locality remain separate questions. [Aggregate counts by layer](data/compute/routes19.jsonl)

## Fixed trajectories and projection tests

In [the first width scan](data/compute/width20.jsonl) each stream consumed the same recorded inputs. The underlying map algorithm would coalesce identical histories. This diagnostic deliberately repeats them to isolate model cost. All 16,382 checked heads agreed with the native trajectory. For each width, take the median time per step in a 32-step segment, then average the two median times from the increasing and decreasing sweeps. The throughput ratio is the active width multiplied by the corresponding single-row time and divided by the batched time. Widths visit nearby positions, so moving across an attention-block boundary may affect the ratio.

| Generated depth at start | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|
| 0 | 1.74 | 2.80 | 3.12 | 3.28 | 3.43 |
| 2,048 | 1.67 | 2.49 | 2.74 | 2.82 | 2.94 |
| 8,192 | 1.52 | 1.99 | 2.13 | 2.17 | 2.21 |

The two initial projection sweeps use synthetic quantized blocks with fixed seeds. Device events time warmed projections. They omit input quantization, full attention, selection, branching and export. The first and second sweeps compared respectively 139,984,896 and 269,033,472 output values from the experimental kernels to per-column execution. No differences were observed. These numbers include multiple variants and are not counts of independent trials. Directly invoking the engine's multi-column matvec at widths up to eight changed 3,495,514 of 7,290,880 and 5,001,054 of 9,113,600 compared values respectively. This tests that operator specifically. The full engine can also dispatch other algorithms at the same width.

The peak observed isolated ratio in the second sweep was 7.63×. It does not describe the model or the complete map. Some matrices fit in device cache. Larger working sets and fresh full builds are needed to judge throughput. [First sweep](data/compute/proj20.jsonl) · [Second sweep](data/compute/proj23.jsonl) · [Recomputation](../benchmarks/throughput.py)
