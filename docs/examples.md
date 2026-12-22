# Explore the recorded maps

Open the [interactive demo](https://kno110.github.io/llm-sampling-maps/), download the [offline viewer](https://github.com/KNO110/llm-sampling-maps/releases/download/v0.2.0/llm-sampling-maps-0.2.0-viewer.zip) or run `lsm view`. The first map shows a programming task with 12 distinct responses. Press **E** for eight guided experiments. Pick a bar to open a response, or use the blue button to compare results.

| Label | What it describes |
|---|---|
| **Complete** or **Partial** | Whether the map covers every setting in its selected ranges |
| **EOG** or **Limit** | Whether the model emitted an end token or reached the configured token cap |
| **Pass**, **Fail** or **Unrated** | The [checker’s verdict](program-checks.md) on the generated answer, or the absence of a verdict |

## Beyond a 27-point grid

The model’s code passed the HumanEval/76 tests at all 27 grid settings. LLM Sampling Maps found two other programs between those points. Both contain `abs(x) //= abs_n`. Python rejects this assignment before the function can run.

Independent generations at five selected settings reproduced all 33,169 sampled tokens. See the [program checks and map verification](../research/code-holdout-results.md#engineering-follow-up-on-humaneval76).

Select [**Compare the programs**](https://kno110.github.io/llm-sampling-maps/?example=power). Point **A** pins the reference at temperature 0.6, top-p 0.95 and min-p 0. Point **B** is a nearest setting with a different verdict for these ranges and seed 71. The two outputs share their first 1,421 tokens.

![Two recorded programs on either side of the nearest known change on HumanEval 76](power.png)

- Click **T only** and **Min-p only**. Either change alone produces code that passes. Return to **B** to apply both.
- Use the expand icon beneath the program. Switch between the final text, full model output and token IDs. **Jump to first difference** scrolls both sides.
- At B, press ↑ in the temperature field once. The program at the next representable temperature passes. Use **Alt+←** to go back.
- Click **Answers** in the inspector and filter by **Fail**. The two programs together occupy 8.04% of this parameter range by numerical volume.

~~~sh
lsm summary demo:power
lsm query demo:power --brief --stability
lsm query demo:power --brief --point 0.5995347,0.95,0.014426229
~~~

The last lookup selects answer 11 with 8,213 sampled IDs. The short decimals in the viewer round back to the recorded binary32 values. Use **Copy coordinates** beside the readout to query other points.

## Trace long responses

In **Examples → Trace long responses**, the dark part of each bar marks the same 2,248 tokens. The model then took two different paths. Choose [**Compare both responses**](https://kno110.github.io/llm-sampling-maps/?example=ledger), expand the inspector and switch to **Token IDs** to jump to the first difference.

The [Ledger study](../research/thinking-results.md#longer-ledger-control) used a narrow range and a 65,536-token generation cap. Both paths reached an end token. The reference used 22,930 tokens and the alternative used 28,162.

![Both generations share 2,248 tokens and continue past the earlier 16,384-token cutoff](ledger.png)

~~~sh
lsm growth demo:ledger --limits 16384 28162
lsm query demo:ledger --brief --stability
~~~

| Cutoff | Distinct prefixes evaluated | Responses still generating |
|---:|---:|---:|
| 16,384 | 30,519 | 2 |
| 28,162 | 48,843 | 0 |

The first command counts the work represented in the saved map at each cutoff. The second locates the change in output. The independently graded programs have the same verdict, so the verdict distance reads **unchanged**.

## Choose a question

| Question | Maps for the CLI | What to check |
|---|---|---|
| Can a partial map prove a minimum? | `demo:joint-change` | On [HumanEval/129](../research/interaction.md), every uncomputed region lies farther from the reference than the nearest verdict change. |
| How late do trajectories diverge? | `demo:rotation` | The two [Qwen4 outputs](../research/throughput-extension.md#qwen4-grade-boundary) share 4,344 tokens before producing programs with different test verdicts. |
| What changes with thinking enabled? | `demo:schedule`, `demo:schedule-plain` | Select a column in **Thinking on and off** to compare [job scheduling](../research/thinking-results.md) at the same setting. The generated code passed at 17 of 27 settings with thinking on and 0 with it off. Two enabled settings had no grade. |
| Does stability imply correctness? | `demo:primes-71`, `demo:primes-137` | [HumanEval/96](../research/code-holdout-results.md#seed-sensitivity) is constant across the local box at each seed. The two seeds give opposite grades. |
| What changes with the execution engine? | `demo:power`, `demo:power-fast` | The same terminal sequences and grades cover the same coordinates. Open **Run metadata** on the fast map for the paired measurement. |
| How much work did batching save? | `demo:decode-fast` | The [HumanEval/38 run](../research/throughput-extension.md#enlarging-the-binary32-ranges) has 81,185 matched prefixes. Compare construction time with total time. |
| How do I start with a short answer? | `demo:ratio-71`, `demo:ratio-42` | On the water tank question, 54 / 0.30 − 54 = 126. Follow the verdict change from 540. |

## Comparing two maps

Press **L**, choose **Compare two**, then select **A** and **B**. The second list only shows maps with matching axes. Use **Compare maps** to apply the pair. The [library guide](quickstart.md#library) covers search operators and filters.

![The library compares two maps in one dialog](library.png)

In **Verdict** mode, blue indicates agreement, green a change from failure to pass, orange a change from pass to failure, and gray an unknown comparison. Swap the maps with the two-arrow button to reverse direction. Percentages refer to the full domain. Large overlays can show only the color key.

~~~sh
lsm compare demo:schedule demo:schedule-plain --cross-profile --field verdict --transitions
lsm compare demo:power demo:power-fast --cross-profile --field token --numeric
~~~

A numerical share uses equal weight on a grid, and the width of rounding cells on a dense axis. A tiny change in one axis can correspond to many binary32 settings. Treat coverage, answer length and correctness as separate observations.

## Provenance

The [catalog](../examples/catalog.json) pins the twelve example files. Each response was generated by the test model named in its map. Files contain full model outputs, including reasoning text where recorded, token IDs, grades and numerical metadata. They do not contain the weights or private SQLite checkpoints. Treat model-generated programs as untrusted text.

Run `python benchmarks/verify_examples.py` from the checkout to check file hashes, the grade records for long runs, response lengths and the recorded coordinates of verdict changes. This offline check does not repeat GPU inference or execute generated code. [Full study protocol](thinking-study.md) · [Component notices](../THIRD_PARTY.md)
