# Complete reasoning maps on one RTX 4090

**How much time does batching save when building the same map?** Each pair compares single-sequence and accelerated construction on one RTX 4090 with the same prompt, draws, domain and token cap. A prefix is the token history before a prediction. To report a ratio, we required identical ordered top-20 IDs and score bits at every prefix, identical coordinate assignments, terminal histories and stopping reasons. The accelerated backend remains experimental.

The times measure **whole-map construction**. Model answer grades come from a separate test suite and play no role in the timing ratio. See the [complete register](run-table.md) for individual timings and [numerical exclusions](negative-results.md) for mismatches.

## What is timed

Construction includes prompt processing for the measured run, model calls, geometric classification, checking available inside the builder, all checkpoint transactions, recording the ordered score payloads and writing the portable map. The larger scope adds arithmetic calibration, engine setup, weight checks, warm-up and reopening the file. Neither scope includes process startup, the separate post-run verification or grading generated programs in disposable containers. Calibration and weight loading occur once per fresh process. Warm OS file caches can reduce subsequent setup time.

The original unmodified single-sequence engine used depth-first traversal. We compare each accelerated map with its own single-sequence target. GPU processes ran one at a time. CPU compilation, local data transfers and verification overlapped some runs. Several trials reuse a control. Ratios are observations, with no confidence interval for a population of tasks.

## Results

The table shows representative trials. For HumanEval/38, the first 72-lane pair measured 6.46×. [Combining both execution orders](#reversing-the-execution-order) gives 6.36× for construction and 5.78× with setup and reload.

The [larger HumanEval/38 extension](large-extension.md) tests a wider interval and a warm control with recorded heads. Its timing is accounted for separately.

All rows use active reasoning. The programming studies use a 16,384-token cap except for the explicitly shortened Ledger controls. The local binary32 box is the Cartesian product of [0.5995, 0.6005], [0.94995, 0.95005] and [0, 0.02] after endpoint rounding. It contains 28,659,590,127,469,298 points. The separate 27-point grid uses three values per axis. The first six decimal places of a coordinate cannot in general identify its region.

| Model, task, domain and trial | Prefixes | Answers | Construction in seconds | Ratio | With setup and reload | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Nanbeige HumanEval/115, grid, [adaptive](data/compute/trials/api115.json) | 44,940 | 18 | 314.89 → 66.96 | 4.70× | 325.41 → 77.54 | 4.20× |
| Nanbeige HumanEval/38, enlarged box, [64 lanes](data/compute/trials/fastbox38.json) | 81,185 | 71 | 579.41 → 122.13 | 4.74× | 589.84 → 133.00 | 4.43× |
| Nanbeige HumanEval/38, enlarged box, [64 lanes and host retention](data/compute/trials/deferred38.json) | 81,185 | 71 | 579.41 → 102.16 | 5.67× | 589.84 → 112.39 | 5.25× |
| Nanbeige HumanEval/38, enlarged box, [72 lanes](data/compute/trials/dense72.json) | 81,185 | 71 | 579.41 → 89.64 | 6.46× | 589.84 → 100.48 | 5.87× |
| Nanbeige Ledger, grid, [2,048 tokens](data/compute/trials/speed2048.json) | 34,543 | 20 | 237.56 → 40.16 | 5.92× | 248.69 → 50.43 | 4.93× |
| Nanbeige Ledger, grid, [4,096 tokens](data/compute/trials/speed4096.json) | 76,793 | 21 | 545.04 → 95.66 | 5.70× | 555.22 → 106.31 | 5.22× |
| Nanbeige Ledger, grid, [4,096 tokens with shared attention](data/compute/trials/shared4096.json) | 76,793 | 21 | 545.04 → 89.66 | 6.08× | 555.22 → 100.63 | 5.52× |
| Nanbeige Ledger, grid, [16,384 tokens](data/compute/trials/fastledger.json) | 334,767 | 21 | 2,801.77 → 631.76 | 4.43× | 2,812.97 → 643.03 | 4.37× |
| Nanbeige Ledger, grid, [16,384 tokens with shared attention](data/compute/trials/optledger.json) | 334,767 | 21 | 2,801.77 → 525.33 | 5.33× | 2,812.97 → 535.91 | 5.25× |
| Qwen4 HumanEval/76, box, [host snapshots](data/compute/trials/hostq76.json) | 4,102 | 3 | 44.38 → 26.21 | 1.69× | 81.15 → 54.83 | 1.48× |
| Qwen4 HumanEval/76, box, [three lanes](data/compute/trials/triq76.json) | 4,102 | 3 | 44.38 → 17.57 | 2.53× | 81.15 → 44.06 | 1.84× |
| Qwen4 HumanEval/154, box, [six saved states](data/compute/trials/slots6q154.json) | 32,942 | 7 | 401.01 → 219.86 | 1.82× | 438.28 → 255.73 | 1.71× |
| Qwen4 HumanEval/154, box, [six states and guarded readback](data/compute/trials/rankq154.json) | 32,942 | 7 | 401.01 → 209.31 | 1.92× | 438.28 → 237.41 | 1.85× |
| Qwen4 HumanEval/154, box, [six live lanes](data/compute/trials/sixq154.json) | 32,942 | 7 | 401.01 → 122.36 | 3.28× | 438.28 → 149.15 | 2.94× |
| Qwen4 HumanEval/154, box, [six lanes and tuned tiles](data/compute/trials/faster6q154.json) | 32,942 | 7 | 401.01 → 118.53 | 3.38× | 438.28 → 147.12 | 2.98× |
| Qwen4 HumanEval/129, grid, [host snapshots](data/compute/trials/gridhost129.json) | 22,544 | 15 | 175.90 → 142.57 | 1.23× | 213.62 → 169.32 | 1.26× |
| Qwen4 HumanEval/129, grid, [15 lanes in groups of five](data/compute/trials/pool15q129.json) | 22,544 | 15 | 175.90 → 84.94 | 2.07× | 213.62 → 112.30 | 1.90× |
| Qwen4 HumanEval/129, grid, [15 simultaneous lanes](data/compute/trials/shaped129.json) | 22,544 | 15 | 175.90 → 40.80 | 4.31× | 213.62 → 69.14 | 3.09× |
| Qwen4 HumanEval/76, grid, [12 simultaneous lanes](data/compute/trials/shaped76.json) | 17,440 | 12 | 145.72 → 38.80 | 3.76× | 183.02 → 66.45 | 2.75× |
| Qwen4 HumanEval/76, enlarged box, [groups of four](data/compute/trials/fourbox76.json) | 17,404 | 13 | 210.05 → 84.08 | 2.50× | 244.46 → 111.49 | 2.19× |
| Qwen4 HumanEval/76, enlarged box, [12 lanes with the vector indexer](data/compute/trials/pickervec.json) | 17,404 | 13 | 210.05 → 39.41 | 5.33× | 244.46 → 68.71 | 3.56× |
| Qwen4 HumanEval/129, [20-point grid](data/compute/trials/fastfan129.json) | 30,771 | 16 | 216.89 → 53.96 | 4.02× | 252.58 → 80.91 | 3.12× |
| Qwen4 HumanEval/76, [20-point grid](data/compute/trials/fastfan76.json) | 18,011 | 14 | 139.47 → 36.24 | 3.85× | 174.07 → 65.23 | 2.67× |

Each Ledger timing is a fresh build of the stated target. The three budgets are different tasks. All answers in both shortened controls reached the limit. In the 16,384-token run, 20 of 21 answers reached the limit. Complete coverage of the defined finite function does not imply completion of a program. No verdict is inherited from the long map into a shortened prefix.

The extended [Qwen4 grid 129](data/compute/extensions/q4gridref.json) and [grid 76](data/compute/extensions/q4grid76.json) yielded 15 and 12 distinct programs. All passed the corresponding HumanEval checks. These grids provide no evidence for a grade change. The local HumanEval/154 box does exhibit one.

The [additional grids](data/compute/fanout.json) used five temperatures from 0.50 to 0.70, two top-p levels (0.95 and 0.98) and two min-p levels (0 and 0.08). The named wide profile allocated 20 lanes with a 45,056-row unified cache. All [16 programs on task 129](data/compute/extensions/reffan129.json) and [14 on task 76](data/compute/extensions/reffan76.json) passed the official tests. The two measured ratios remained below 5×. The selected trials do not support a universal 5× or a complete-map 10× claim.

## Reversing the execution order

We repeated two Nanbeige comparisons in the opposite order, using a fresh process for every measurement. Other work occurred between the original and the repeat. In the trial register each accelerated row retains the reference originally used to verify it. Here the reverse pair uses the second timed singleton. The independent traversal digests agree across all four runs in each workload.

| Workload and implementation | First pair | Reverse pair | Ratio of summed construction times | Ratio of summed times with setup |
|---|---:|---:|---:|---:|
| HumanEval/38, 72 lanes | 6.46× | 6.25× | 6.36× | 5.78× |
| Ledger, 4,096 tokens, adaptive | 5.70× | 5.72× | 5.71× | 5.23× |

These are repeated observations on two selected tasks. They do not establish population-level speedups. [Raw order and times](data/compute/repeats.json) · [Verification](../benchmarks/repeats.py)

## Enlarging the binary32 ranges

The [next pair of boxes](data/compute/larger.json) covers all 462,045,257,865,129,840 binary32 settings in [0.598, 0.602] × [0.9498, 0.9502] × [0, 0.04]. The pilots supplied the prompt, generation settings and an independent projection for checking previously resolved cells. All timed constructions started from the prompt.

On Nanbeige HumanEval/38 seed 137, the full control produced 392 regions, 71 distinct terminal histories and up to 67 concurrent histories at one depth. Its longest answer was 2,865 tokens. All 71 reached EOG and passed the [official tests](data/compute/extensions/refbox38.json). The nearest token change has normalized distance 291/67109. The verdict never changes on the box under this checker.

The 64-lane run processed 3,268 replay tokens. The 72-lane variant eliminated replay while still using physical forwards of at most 64 rows. It began with 3,072 rows per lane, grew once near the end of the longest history and restored the last active state. Its observed GPU peak was 14.41 GiB. The [two independently verified traversals](data/compute/verified/dense72.json) have the same edges and ordered payloads. Both the reservation and the number of lanes changed, so the two times do not isolate either effect.

The corresponding [Qwen4 HumanEval/76 control](data/compute/extensions/refbox76.json) produced 13 programs, all passing. It visited 17,404 nonterminal prefixes and replayed 14,566 tokens because of the hybrid state. Earlier success on a smaller box or a grid is insufficient to validate the extended run.

For the same 64-lane setup, retaining only the parents whose children had to wait used 408,618,032 bytes at peak, including verification scratch. Three snapshots sufficed to avoid every replay token. The sum of restored path lengths (5,343) exceeds the 3,268 replays in the baseline because the baseline recovered parts of those paths from still-resident histories. The two counts measure different things.

## What one trajectory recovers

The [single-path experiment](../experiments/anchor_cost.py) constructed a fresh token certificate from the anchor, preserved every ordered score payload, and checked the result against the complete tree. It checked the joint minimum and the six axis directions by name, including any direction with no change. At every finite witness the full map agreed on the first different token. Each run used at most five live boxes. The two certificates each store an explicit unknown complement for alternative answers.

| Model and task | Anchor prefixes | Full prefixes | Prefix ratio | Certificate computation and write | Including setup and reload | Joint token radius |
|---|---:|---:|---:|---:|---:|---:|
| [Nanbeige HumanEval/38](data/compute/certificates/anchor38.json) | 2,390 | 81,185 | 33.97× | 16.46 s | 27.00 s | 291/67109 |
| [Qwen4 HumanEval/76](data/compute/certificates/anchor76.json) | 2,152 | 17,404 | 8.09× | 14.72 s | 51.65 s | 5022/67109 |

These are different queries. The ratio describes how many full-prefix calls a narrower question avoids. A token certificate says where a path changes. It cannot certify the grades of the other programs. Both examples used the enlarged domain, the unmodified singleton and seed 137. The anchor query excludes time spent looking up the comparison result or validating it after the run.

## Qwen4 grade boundary

**Complete map of long responses.** With seed 137, the [Qwen4 HumanEval/154 map](../examples/rotation.lsmap) covers every binary32 setting in the local box. Its 11 regions yield seven distinct outputs, ranging from 5,695 to 14,891 tokens. All seven end naturally. The first 2,050 tokens are common to the entire box. At the next step the lower 10,723 temperatures select token 11 and the upper 6,055 select token 283, for every top-p and min-p in the box.

| Search domain | Distinct prefix evaluations | Nearest verdict change |
|---|---:|---:|
| 27 grid points | 24,658 | 50% |
| 125 grid points | 32,942 | 50% |
| 729 grid points | 32,942 | 50% |
| Complete local box | 32,942 | 44.93% |

### How to read the distance

Start at the reference and measure how far each parameter moves as a fraction of its full range. The **largest** fraction determines the distance. For a fixed axis the contribution is zero.

| Setting | Temperature | Top-p | Min-p | Output |
|---|---:|---:|---:|---|
| Reference | 0.600000024 | 0.949999988 | 0 | #5 · Pass |
| One closest grid point | 0.599749982 | 0.949949980 | 0 | #6 · Fail |
| One closest point on the map | 0.599701881 | 0.949955046 | 0 | #6 · Fail |
| Equally close, top-p alone | 0.600000024 | 0.949955046 | 0 | #6 · Fail |

All three settings with output #6 give the **same 7,775-token sequence** on the [recorded map](https://kno110.github.io/llm-sampling-maps/?example=rotation). On the grid, top-p reaches the lower endpoint of its range, halfway across the full span from the reference. Between grid points, the same output appears with a smaller top-p change, even at the reference temperature.

| Axis | Configured range | Grid | Map, two parameters | Map, top-p alone |
|---|---|---:|---:|---:|
| Temperature | 0.5995–0.6005 | 25.00% | 29.81% | 0% |
| Top-p | 0.94995–0.95005 | 50.00% | 44.93% | 44.93% |
| Min-p | 0–0.02 | 0% | 0% | 0% |

Top-p sets the distance in all three cases. With the exact float32 endpoints, its change on the map is 754 of 1,678 representable steps, or $377/839$. The table rounds the displayed coordinates. The grid overestimates the distance by 5.07 percentage points.

The grid rows count unique prefixes by grouping recorded outputs at the sampled points. This comparison measures distance resolution. It does not time an independent grid implementation. [Raw grid controls](data/compute/extensions/refq154.json) · [Proof of the distance rule](proofs.md#4-nearest-changes-and-a-bounded-representation-for-one-trajectory)

### Independent checks

The full singleton extended a censored run by 4,372 prefixes, preserving all 28,570 previously recorded heads and every known assignment. All seven completions reached EOG. Six passed the official tests. A second isolated suite checked 15,876 pairs of nonempty binary strings of lengths one to six for each completion. It agreed with every original grade. The failing program produced the wrong result even for the separate input pair `("a", "aa")`.

The nearest token change has normalized distance 2334/16777. The nearest grade change has distance 377/839 and witness (0.5997018814086914, 0.9499550461769104, 0). All three ordinary grids with 3, 5 and 9 values per axis estimated the latter as 1/2. At the witness, increasing either temperature or top-p by one binary32 step gives a passing solution. On that temperature line the first failing interval comprises two consecutive values. There are six verdict transitions over 16,778 temperatures. The original engine reproduced 61,209 token and ordered-head comparisons over seven runs at five distinct points. Two controls repeat coordinates to check reproducibility. [Native observations](data/compute/extensions/controls154.jsonl) · [Grading](data/compute/extensions/refq154.json) · [Independent suite](data/compute/extensions/rotation154.json)

## Deep attention

At depth 8,192 in the 21-lane Ledger run, [attention](data/compute/trace50/detail.json) accounted for 51.8% of the recorded operation time. Quantized matrix-vector products accounted for 42.1%. The [fixed-history trace](data/compute/trace50/source.json) checked 163,670 ordered heads. The capture covered 40 steps. These fractions apply to that window.

The [PTX inspection](data/compute/reduction.json) distinguishes two possible operations on the accumulated value A, rescale s, dequantized value v and weight p at the first key of a tile. The original implementation rounds the product vp and computes FMA(s, A, round(vp)). A shorter loop in the same compiler rounded sA and computed FMA(v, p, round(sA)). In binary32, take A = 1 + 2⁻²³, s = 1 − 2⁻²³, v = −1 and p = 1. The first expression gives −2⁻⁴⁶ and the second gives zero. This is a counterexample to arithmetic equivalence. It is independent of the particular model.

The [controlled tensor experiment](../experiments/cuda/attention_bench.cpp) uses finite signed q4_0 scales, 48 query heads, eight KV heads and 21 histories. At length 641 the [abbreviated loop](data/compute/attention/key60order.jsonl) changed 1,246 of 129,024 words. At length 8,561 it changed 70,016. Restoring the [first contraction explicitly](../experiments/cuda/rescale.py) preserved all tested output words across [six variants](data/compute/attention/key60round.jsonl). The synthetic input comparison cannot replace the independent verification of a complete prefix tree.

The final long-context trial moved the first four updates outside the main value loop, used a seven-iteration unroll of the remainder, staged query fragments in shared memory, and processed six query heads per KV head. It requested four resident blocks per multiprocessor in the specialized kernels. For the [16,441-position synthetic tensor](data/compute/attention/key63occupy.jsonl), flag 33603643 took 552.1 microseconds against [764.1](data/compute/attention/key63select.jsonl) for the earlier three-head implementation. The complete Ledger construction fell from 631.76 to 525.33 seconds. The latter comparison includes a change to the Python history representation. It cannot attribute all the savings to attention.

In the subsequent [fixed-shape projection test](data/compute/proj69.jsonl), all 384,783,360 experimental output words matched the single-column comparator. At 21 active columns and inner dimension 3,072, the fastest tested Q4_K tile took 0.5134 ms against 0.5798 ms in the adaptive control. This is an isolated comparison. No whole-map improvement is attributed to that tile.

## Verification

The server compared full checkpoint trees through their indexed parent edges. The [independent verifier](../benchmarks/verify_tree_pair.py) re-read private copies, walked each pair in token order, checked payload digests, compared each edge and checked both portable exports. The [public receipts](data/compute/verified/) contain digests and counts. They allow consistency checks. Independently regenerating all observations also requires the pinned inputs, libraries, hardware and private checkpoints or new inference.

~~~sh
python benchmarks/throughput.py --check
python benchmarks/run_table.py --check
python benchmarks/repeats.py --check
python benchmarks/program_followup.py
~~~

See [the numerical study](qwen4-execution.md), [trial exclusions](negative-results.md) and [raw timing records](data/compute/trials/). A larger ratio on one matrix operation applies only to that operation.
