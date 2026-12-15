# Programming with active reasoning

We used the [prospective protocol](code-holdout-protocol.md). Each attempt targets 28,659,590,127,469,298 binary32 settings in a small three-dimensional domain. A task is the independent unit. The two seeds on the same input are paired observations.

**Completion** measures how many domains the builder covered within its time budget. **Head agreement** compares recorded token candidates and scores with independent inference. **Pass / fail** grades the generated program against the task’s isolated test suite.

## Nanbeige4.3-3B

Ten of the 16 primary runs completed the entire box. All 16 completed the central box of radius 1/8, 14 the box of radius 1/4 and 13 the box of radius 1/2. Over the eight paired tasks the 95% bootstrap interval for completion was 25.0–87.5%. The mean known fraction of numeric volume was 90.03%. The two-seed results on one task are dependent.

All 72,377 independently generated anchor heads matched. Construction took 2,277.67 s for 279,873 visited prefixes, with another 21,421 decode steps spent on replay. The native anchor controls took 528.80 s. Each of the six censored attempts used the full 300 s map allowance. The minimum, median and maximum sequence lengths were 1,152, 2,950 and 16,384. Of 76 observed histories, 73 reached an end token after active reasoning and three reached the token cap without closing the reasoning section. The checker recorded 68 passes, five failures and three ungraded cases.

We found the exact nearest token change in 15 cases. In one complete map the sequence was constant. At the final-text level we observed 14 exact changes, one constant case and one bounded result. The anchor passed the tests on all 16 attempts. Ten completed maps had constant passing grades. For two of the six partial maps, every unclassified region was far enough away to certify the nearest test failure. Four grade distances remain unresolved.

| HumanEval task | Seed | Nearest verdict change | Temperature | Top-p | Min-p | First differing index (zero-based) |
|---|---:|---|---:|---:|---:|---:|
| 76 | 71 | 15490045/21474836 | 0.5995346903800964 | 0.949999988079071 | 0.01442622859030962 | 1,421 |
| 117 | 71 | 701/16777 | 0.5999582409858704 | 0.949999988079071 | 0 | 355 |

### Same complete inputs, different information

All nine finite controls found some token change on the nine nonconstant complete maps. Every reported change was farther away than the true minimum. One map was constant. The following counts are the number of unique prefix distributions required to answer just the selected points, grouped by their exact histories. The full box required 66,555 prefixes on these ten complete cases.

| Points per map | Grid | Random | Sobol |
|---:|---:|---:|---:|
| 27 | 53,170 | 55,388 | 58,972 |
| 125 | 55,728 | 62,900 | 64,416 |
| 729 | 61,324 | 64,416 | 64,617 |

At 729 grid points, the extra cost of covering the entire box was 5,231 distinct prefixes (8.53% relative to the grouped grid). The grid alone cannot certify the minimum over the unsampled space. The offline counts do not measure throughput. In particular it would be misleading to compare only against 16,752,384 independently sampled token positions and call the ratio a speedup.

[Per-run measurements](data/code/trials.jsonl) · [Aggregates](data/code/report.json) · [Recomputation](../benchmarks/code_report.py)

### Nanbeige seed extension

The six supplementary seeds for tasks 96 and 37 produced 12 complete maps. All 24,091 anchor heads matched. Construction took 506.25 s for 67,503 prefixes and the direct controls took 163.57 s. Ten maps contained changes to both the tokens and the final text. Two were constant. All 49 histories reached an end token after active reasoning and passed the tests. Including the two primary seeds per task, task 96 had between two and eleven histories per seed and task 37 had between one and five. There is no grade variation in these two tasks from which to estimate a relationship between token stability and correctness.

## Qwen4-35B-A3B

All 16 primary runs had a separately generated anchor. All 18,973 anchor heads matched the corresponding map paths bit for bit. Construction took 420.95 s in total, including the 300 s partial attempt. The single-trajectory controls took another 127.55 s. There were 43,005 visited prefixes and 20,161 repeated decode steps. These figures exclude model load and the separate test containers.

| Outcome | Count |
|---|---:|
| Complete parent domains | 15 of 16 |
| Complete central boxes of normalized radius 1/4 | 16 of 16 |
| Confirmed changes to tokens and final text | 3 of 16 |
| Confirmed changes to test outcome | 1 of 16 |
| Sequences evaluated | 22 |
| Programs passing / failing the task tests | 20 / 2 |
| Shortest / median / longest generation | 399 / 1,051 / 10,447 |

All 22 sequences had a nonempty reasoning section, a final response and a model end token. For the completion rate, a paired task bootstrap gives a 95% interval of 81.25% to 100%. With eight tasks this is a descriptive result for this cohort.

### A partial map with a certified change

For HumanEval/154 with seed 137 the anchor passed. At the 300 s limit the map had four sequences, including a failure. The known fraction of settings was 99.70%, but the known fraction of numeric volume was only 81.78%. The unknown regions were too far from the anchor to improve either minimum. These distances use the local domain spans.

| First change | Normalized distance | Temperature | Top-p | Min-p | First differing index (zero-based) |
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

## Engineering follow-up on HumanEval/76

The [interactive example](../docs/examples.md#beyond-a-27-point-grid) uses the complete follow-up map. The original time-limited run stays in the prospective analysis above.

We revisited the censored Nanbeige seed 71 run after closing the original analysis. A fresh singleton traversal took 384.42 s, covering all 28,659,590,127,469,298 settings. It reproduced every one of the 38,836 previously scored prefixes, matched the known labels and visited 11,291 additional prefixes. The corresponding accelerated traversal took 137.91 s and matched all 50,127 ordered heads and all 12 terminal labels. This fits the original 300 s time allowance on this input. The original observation remains censored.

Ten programs passed the official tests. Two failed. We submitted each program to an independent test suite in a fresh offline container with 4,096 pairs of positive arguments, x from 1 through 256 and n from 1 through 16. The oracle enumerates exponents zero through eight. This suffices because the smallest base greater than one is two and 2 to the ninth power exceeds 256. Both rejected programs contain `abs(x) //= abs_n`, an invalid assignment target in Python. The [syntax check](../benchmarks/verify_examples.py) matches the saved code to the graded source hashes. The probe logged `(1, 1)` as its first test case. Neither program compiled, so neither returned a value for that input. All ten other programs passed the bounded suite. This does not certify the full input range.

The confirmed nearest test change is at distance **15490045/21474836**, approximately **0.72131145**. All six one-sided axis searches through the anchor have constant passing verdicts. The nearest witness changes both temperature and min-p. At its fixed top-p and min-p, exhaustive offline lookup of 16,778 temperatures found 18 grade transitions, 4,840 failing points and five failing runs consisting of a single representable temperature. One such run contains this witness.

| Temperature | Top-p | Min-p | Test | Native IDs |
|---:|---:|---:|---|---:|
| 0.5995346307754517 | 0.949999988079071 | 0.01442622859030962 | Pass | 4,989 |
| 0.5995346903800964 | 0.949999988079071 | 0.01442622859030962 | Fail | 8,213 |
| 0.5995347499847412 | 0.949999988079071 | 0.01442622859030962 | Pass | 4,989 |
| 0.5995346903800964 | 0.949999988079071 | 0.014426227658987045 | Pass | 8,064 |
| 0.5996418595314026 | 0.9499499797821045 | 0.01442622859030962 | Fail | 6,914 |

Each row was regenerated with the unmodified model runner. All 33,169 sampled IDs, termination reasons and corresponding score payloads matched the map. The grid with 27 settings missed both failures. The 125- and 729-point grids detected a change at distance 3/4. The 729-point grid visited the same set of 50,127 prefixes as the full map, but the sampled coordinates still did not give the true minimum. One randomized 27-point search missed the grade change. The corresponding Sobol control returned a more distant one. No evaluated finite control certified the exact minimum.

[All finite controls](data/compute/extensions/ref76.json) · [Native checks](data/compute/extensions/controls76.jsonl) · [Positive-integer tests](data/compute/extensions/power76.json) · [Independent checks](../benchmarks/program_followup.py)
