# Complete reasoning maps on one RTX 4090

The measurements below are paired engineering observations for specific tasks. A prefix is a full token history before the next prediction. The engineering goal is a lower wall time for the identical requested domain and length. Every accepted experiment kept the same ordered top-20 IDs and score bits on every prefix, exact coordinate assignments, terminal histories and stopping reasons. The accelerated backend remains experimental.

## What is timed

Construction includes prompt processing for the measured run, model calls, geometric classification, checking available inside the builder, all checkpoint transactions, recording the ordered score payloads and writing the portable map. The larger scope adds arithmetic calibration, engine setup, weight checks, warm-up and reopening the file. Neither scope includes process startup, the separate post-run verification or grading generated programs in disposable containers. Calibration and weight loading occur once per fresh process. Warm OS file caches can reduce subsequent setup time.

The original unmodified single-sequence engine used depth-first traversal. We compare each accelerated map with its own single-sequence target. GPU processes ran one at a time. CPU compilation, local data transfers and verification overlapped some runs. Several trials reuse a control. Ratios are observations, with no confidence interval for a population of tasks.

## Results

All rows use active reasoning. The programming studies use a 16,384-token cap except for the explicitly shortened Ledger controls. The local binary32 box is the Cartesian product of [0.5995, 0.6005], [0.94995, 0.95005] and [0, 0.02] after endpoint rounding. It contains 28,659,590,127,469,298 points. The separate 27-point grid uses three values per axis. The first six decimal places of a coordinate cannot in general identify its region.

| Model, task, domain and trial | Prefixes | Answers | Construction in seconds | Ratio | With setup and reload | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Nanbeige HumanEval/115, grid, [adaptive](data/compute/trials/api115.json) | 44,940 | 18 | 314.89 → 66.96 | 4.70× | 325.41 → 77.54 | 4.20× |
| Nanbeige Ledger, grid, [2,048 tokens](data/compute/trials/speed2048.json) | 34,543 | 20 | 237.56 → 40.16 | 5.92× | 248.69 → 50.43 | 4.93× |
| Nanbeige Ledger, grid, [16,384 tokens](data/compute/trials/fastledger.json) | 334,767 | 21 | 2,801.77 → 631.76 | 4.43× | 2,812.97 → 643.03 | 4.37× |
| Qwen4 HumanEval/76, box, [host snapshots](data/compute/trials/hostq76.json) | 4,102 | 3 | 44.38 → 26.21 | 1.69× | 81.15 → 54.83 | 1.48× |
| Qwen4 HumanEval/76, box, [three lanes](data/compute/trials/triq76.json) | 4,102 | 3 | 44.38 → 17.57 | 2.53× | 81.15 → 44.06 | 1.84× |
| Qwen4 HumanEval/154, box, [six saved states](data/compute/trials/slots6q154.json) | 32,942 | 7 | 401.01 → 219.86 | 1.82× | 438.28 → 255.73 | 1.71× |
| Qwen4 HumanEval/154, box, [six states and guarded readback](data/compute/trials/rankq154.json) | 32,942 | 7 | 401.01 → 209.31 | 1.92× | 438.28 → 237.41 | 1.85× |
| Qwen4 HumanEval/154, box, [six live lanes](data/compute/trials/sixq154.json) | 32,942 | 7 | 401.01 → 122.36 | 3.28× | 438.28 → 149.15 | 2.94× |
| Qwen4 HumanEval/129, grid, [host snapshots](data/compute/trials/gridhost129.json) | 22,544 | 15 | 175.90 → 142.57 | 1.23× | 213.62 → 169.32 | 1.26× |
| Qwen4 HumanEval/129, grid, [15 lanes in groups of five](data/compute/trials/pool15q129.json) | 22,544 | 15 | 175.90 → 84.94 | 2.07× | 213.62 → 112.30 | 1.90× |

Each Ledger timing is a fresh build of the stated target. The two budgets are different tasks. All 20 answers in the short control reached the limit. In the 16,384-token run, 20 of 21 answers reached the limit. Complete coverage of the defined finite function does not imply completion of a program. No verdict is inherited from the long map into a shortened prefix.

The extended [Qwen4 grid 129](data/compute/extensions/q4gridref.json) and [grid 76](data/compute/extensions/q4grid76.json) yielded 15 and 12 distinct programs. All passed the corresponding HumanEval checks. These grids provide no evidence for a grade change. The local HumanEval/154 box does exhibit one.

## Qwen4 grade boundary

The full singleton extended a censored run by 4,372 prefixes, preserving all 28,570 previously recorded heads and every known assignment. All seven completions reached EOG. Six passed the official tests. A second isolated suite checked 15,876 pairs of nonempty binary strings of lengths one to six for each completion. It agreed with every original grade. The failing program produced the wrong result even for the separate input pair `("a", "aa")`.

The nearest token change has normalized distance 2334/16777. The nearest grade change has distance 377/839 and witness (0.5997018814086914, 0.9499550461769104, 0). All three ordinary grids with 3, 5 and 9 values per axis estimated the latter as 1/2. At the witness, increasing either temperature or top-p by one binary32 step gives a passing solution. On that temperature line the first failing interval comprises two consecutive values. There are six verdict transitions over 16,778 temperatures. The original engine reproduced 61,209 token and ordered-head comparisons over seven runs at five distinct points. Two controls repeat coordinates to check reproducibility. [Native observations](data/compute/extensions/controls154.jsonl) · [Grading](data/compute/extensions/refq154.json) · [Independent suite](data/compute/extensions/rotation154.json)

## Verification

The server compared full checkpoint trees through their indexed parent edges. The [independent verifier](../benchmarks/verify_tree_pair.py) re-read private copies, walked each pair in token order, checked payload digests, compared each edge and checked both portable exports. The [public receipts](data/compute/verified/) contain digests and counts. They allow consistency checks. Independently regenerating all observations also requires the pinned inputs, libraries, hardware and private checkpoints or new inference.

~~~sh
python benchmarks/throughput.py --check
python benchmarks/program_followup.py
~~~

See [the numerical study](qwen4-execution.md), [negative results](negative-results.md) and [raw timing records](data/compute/trials/). A larger ratio on one matrix operation is an operator measurement only.
