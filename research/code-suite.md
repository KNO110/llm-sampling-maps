# Checking the fixed HumanEval suite

The original [protocol](code-holdout-protocol.md) specifies eight tasks, two seeds and two model profiles. The following **retrospective** checks use the 32 primary attempts with their original 300-second limits. Later completions do not replace any of those attempts.

## Run locally

From a checkout, Python 3.10+ suffices for the first command. The second regenerates every point design, including scrambled Sobol points (rechecked with Python 3.12 and SciPy 1.18.1). The third needs the installed project and checks the geometric construction and four synthetic products. No command loads model weights or runs generated programs.

~~~sh
python benchmarks/verify_suite.py
python benchmarks/verify_suite.py --replay
python benchmarks/verify_box_bound.py
~~~

[Suite verifier](../benchmarks/verify_suite.py) · [Box verifier](../benchmarks/verify_box_bound.py) · [Nanbeige trials](data/code/trials.jsonl) · [Qwen4 trials](data/code-qwen4/trials.jsonl)

## One setting shared by all runs

Use the largest absolute parameter change divided by its axis span, after rounding endpoints to binary32. The reference is the binary32 rounding of (0.6, 0.95, 0). All runs use the same domain and metric, with their own prompts, models and draws.

| Joint query per run | Finite minimum | Constant | Unresolved |
|---|---:|---:|---:|
| Token sequence | 18 | 14 | 0 |
| Test verdict | 3 | 25 | 4 |

For the verdict vector, take the minimum over runs of the distances to known changes and the minimum over runs of the distances to pending or ungraded settings. The former is **701/16777**, the latter **2070/16777**. Every closer setting preserves each reference verdict. The first unresolved setting is a capped response without a grade.

In the open ball of radius 706/16777, the only departure is on the temperature plane 701 binary32 steps below the reference. For each top-p and min-p inside that ball on this plane, Nanbeige HumanEval/117 at seed 71 switches from pass to fail. The other 31 verdicts stay fixed. With the reference top-p and min-p, both adjacent temperatures return the original sequence. The first difference is at generated position 356 (one-based). On a 9 by 9 by 9 grid the nearest known failure is at 2098/16777. The 81 pending grid settings are all at distance one. This partial case is outside the complete-map comparisons.

## Complete-map controls

Of 25 complete maps, 14 were constant in token IDs. The other 11 have a finite token radius. For each of the 11, compare grid, uniform pseudorandom and scrambled Sobol probes at 27, 125 and 729 points. All 99 nearest sampled changes lay farther from the reference than the exact minimum. In 58 comparisons the probes reached every distinct path. Each cell below is the median of 11 relative excesses, computed as 100 times (sampled radius / exact radius minus one).

| Method | 27 | 125 | 729 |
|---|---:|---:|---:|
| Grid | 91.86% | 91.86% | 21.39% |
| Random | 43.13% | 19.08% | 2.21% |
| Sobol | 44.99% | 18.78% | 2.34% |

The same cases recur across methods and budgets. These are descriptive measurements on the chosen inputs. All complete maps had constant verdicts. The [point generators](../experiments/code_review.py) use decimal-endpoint interpolation followed by binary32 rounding. Random and Sobol designs include the reference and use the case name and method to seed the stream.

## Numeric records

[regions.json](data/code-suite/regions.json) has one entry per model and primary case. The digest identifies the original ungraded map in its trial record. Each seven-integer row stores T start, T stop, p start, p stop, m start, m stop, label. Indices are zero-based, starts inclusive and stops exclusive. Add the axis's lower endpoint bit pattern to an index to recover its binary32 code. Axis lengths are 16778, 1679 and 1017370379.

- Positive labels index the trial's terminal details starting at one. Labels −1, −2 and so on identify separate pending histories. Neither a pending history nor a terminal response without a grade is counted as a failure.
- The strict lower triangle of terminal common-prefix lengths and the pending-by-terminal lengths store counts of shared IDs. Descriptor rows give a half-open range of region indices, a one-based representative label and a shared length. The verifier checks the inferred first divergence for 160 pairs and reproduces the increase from 211 to 245 resolved queries at 35 terminal probes. All 34 additional resolutions concern one axis.
- The two static checks for HumanEval/117 give the terminal label, whether the vowel set included the letter i (1 or 0) and the number of consonants counted in the word little. These observations were taken from the two programs matching the trial's source hashes. The programs are not distributed in these records.

[checks.json](data/code-suite/checks.json) records the enlarged-domain certificates for Nanbeige /38 and Qwen4 /76. A separate section compares the original partial maps with later completions for Nanbeige /76 and Qwen4 /154. Each query group is ordered as joint, lower and upper T, lower and upper p, lower and upper m. Certificates contain the rational distance, ordinal witness and one-based first difference. Follow-ups contain the distance and one-based first difference for each midpoint probe. Null fields mean no change. The two later builds had different adapter digests. The [recorded temperature strip](data/thinking/strip.json) is accompanied by seven retained binary32 score bit patterns and a binary64 draw for step 1401. The portable check rounds the host's double exponential to binary32 as a diagnostic and compares selected ranks. The original host experiment used the [native sampler](../tests/native_strip.cpp).

For the two [HumanEval/129 searches](interaction.md#finding-the-same-verdict-change-in-a-live-search), accepted program hashes match labels 1 through 9 and their 157 boxes in the [wide-domain record](data/thinking/resolved.json). The first unknown distance for those nine is 1973/4194304. The 14-answer record covers a larger region. Query times include grader communication and checkpointing, excluding weight loading and arithmetic calibration.

These checks verify geometry, consistency and arithmetic conditional on the supplied data. New files contain no response text or token sequences. Reproducing original inference, grading or wall times requires the original setup. No results here establish a guarantee for unseen seeds.
