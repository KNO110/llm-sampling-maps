# Programming with active reasoning

We used the [prospective protocol](code-holdout-protocol.md). Each attempt covers 28,659,590,127,469,298 binary32 settings in a small three-dimensional domain. A task is the independent unit. The two seeds on the same input are paired observations. All grades below refer to the fixed isolated test suite for the task.

## Qwen4-35B-A3B

All 16 primary runs had a separately generated anchor. All 18,973 anchor heads matched the corresponding map paths bit for bit. Construction took 420.95 s in total, including the 300 s partial attempt. The single-trajectory controls took another 127.55 s. There were 43,005 visited prefixes and 20,161 repeated decode steps. These figures exclude model load and the separate test containers.

| Outcome | Count |
|---|---:|
| Complete parent domains | 15 of 16 |
| Complete central boxes of normalized radius 1/4 | 16 of 16 |
| Confirmed changes to tokens and final text | 3 of 16 |
| Confirmed changes to test outcome | 1 of 16 |
| Sequences evaluated | 22 |
| Passed / failed | 20 / 2 |
| Shortest / median / longest generation | 399 / 1,051 / 10,447 |

All 22 sequences had a nonempty reasoning section, a final response and a model end token. For the completion rate, a paired task bootstrap gives a 95% interval of 81.25% to 100%. With eight tasks this is a descriptive result for this cohort.

### A partial map with a certified change

For HumanEval/154 with seed 137 the anchor passed. At the 300 s limit the map had four sequences, including a failure. The known fraction of settings was 99.70%, but the known fraction of numeric volume was only 81.78%. The unknown regions were too far from the anchor to improve either minimum. These distances use the local domain spans.

| First change | Normalized distance | Temperature | Top-p | Min-p | First differing token |
|---|---|---:|---:|---:|---:|
| Token and final text | 2334/16777 | 0.6001391410827637 | 0.949999988079071 | 0 | 2,050 |
| Test outcome | 377/839 | 0.5997018814086914 | 0.9499550461769104 | 0 | 4,344 |

The other changes were HumanEval/76 and /38 at seed 137. Each completed map had a constant passing grade despite different final texts. Across the 15 complete maps, all grid, random and Sobol controls at 27, 125 and 729 points returned a more distant token change on those two cases. The other 13 complete maps were constant. No complete map in this cohort had a grade change. The partial case is excluded from that control comparison.

Grouping the 27-point grid by prefix would require 14,064 prefix evaluations over the 15 complete maps. The full-domain method used 14,435. Uniform random and Sobol probes at the same budget each reached 14,435. These control counts come from offline lookups. A prefix count gives no measured time advantage over an optimized grid baseline.

### Seed sensitivity

HumanEval/96 had one sequence throughout the entire parent box at each seed. The seed 71 program failed the tests, while the seed 137 program passed. A [supplementary check](data/code-qwen4/prime.json) over integers 0 through 256 first exposed a discrepancy at 9 for seed 71 and found none for seed 137. This is a counterexample to treating local constancy as a guarantee of success or of consistency across seeds.

[Per-run measurements](data/code-qwen4/trials.jsonl) · [Aggregates](data/code-qwen4/report.json) · [Experimental code](../experiments/code_holdout.py) · [Recomputation](../benchmarks/code_report.py)

~~~sh
python benchmarks/code_report.py --root research/data/code-qwen4 --check
~~~
