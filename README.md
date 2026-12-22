# LLM Sampling Maps

**How much can you change temperature, top-p or min-p before a language model gives a different answer?**

[**Open the interactive demo**](https://kno110.github.io/llm-sampling-maps/) · [Compare two programs](https://kno110.github.io/llm-sampling-maps/?example=power) · [Download the offline viewer](https://github.com/KNO110/llm-sampling-maps/releases/download/v0.2.0/llm-sampling-maps-0.2.0-viewer.zip) · [Build your own map](docs/quickstart.md#build-your-first-gguf-map)

With the model, prompt and random draws fixed, LLM Sampling Maps uses the token scores from **one generation** to find the nearest setting that changes the token sequence or prove it stays the same across the chosen ranges. To compare final texts or test verdicts, the engine also follows alternative continuations.

[![Interactive map of HumanEval/76. Select a region to read its generated program and inspect the nearest change in tokens, final text or test verdict.](docs/viewer.png)](https://kno110.github.io/llm-sampling-maps/)

The demo includes **12 recorded maps**. Click a region to read the response, press **V** to color by test verdict, or open **Examples** for eight guided experiments. Everything runs in your browser without model weights, Python or a GPU.

## A failure between grid points

On HumanEval/76, Nanbeige4.3-3B passed the tests at **all 27 settings** on a regular grid. The complete follow-up map revealed two programs with the same syntax error, `abs(x) //= abs_n`. Python rejects both before the function can run.

[![All 27 grid points pass. Two programs with invalid syntax occupy 8.04% of the selected parameter volume. Each dot represents three top-p settings.](docs/grid-failures.svg)](https://kno110.github.io/llm-sampling-maps/?example=power)

[**Compare the programs**](https://kno110.github.io/llm-sampling-maps/?example=power). **A** is the reference (temperature 0.6, top-p 0.95, min-p 0). Try **T only** and **Min-p only**. Each change alone passes. Select **B** to apply both and see the failing program. The two responses share their first 1,421 tokens.

The two programs occupy **8.04% of the parameter volume** shown for this prompt, model and seed. [Follow-up measurements](research/code-holdout-results.md#engineering-follow-up-on-humaneval76) · [Step-by-step guide](docs/examples.md#beyond-a-27-point-grid)

## What changes first?

| Open an experiment | What to look for |
|---|---|
| [Change the seed](https://kno110.github.io/llm-sampling-maps/?example=primes-71) | Each seed gives a single program throughout the local range. One passes the checks and the other fails. |
| [Turn thinking on and off](https://kno110.github.io/llm-sampling-maps/?example=schedule) | Compare both responses at the same settings and see which programs pass, fail or have no grade. |
| [Trace a long response](https://kno110.github.io/llm-sampling-maps/?example=ledger) | Jump past 2,248 shared tokens to the first difference. Both answers receive the same verdict. |
| [Find a different numerical answer](https://kno110.github.io/llm-sampling-maps/?example=ratio-71) | Select the verdict distance to find the closest setting where the answer changes from 540 to 126. |

## How close is the nearest change?

In [32 HumanEval runs](research/code-suite.md) with a 300-second budget per map, 14 runs produced one token sequence across the full range. In the other 18, the engine found the exact distance to a different sequence. Test verdicts stayed constant in 25 runs, had a proven nearest change in three and remained unresolved in four.

On the 11 complete maps with multiple token sequences, we tried grids, random samples and Sobol points at three sample sizes. **All 99 comparisons overestimated the distance to the nearest different sequence**, even though 58 found every distinct sequence. [Check the results with Python](research/code-suite.md#run-locally)

### A grid can find every answer and still miss the nearest failure

[Qwen4-35B-A3B](docs/qwen4.md#inputs-and-launch) · UD-IQ4_XS · HumanEval/154 · Seed 137 · [Open the map](https://kno110.github.io/llm-sampling-maps/?example=rotation)

In a separate follow-up, a 9 × 9 × 9 grid found all seven outputs, each ending naturally after 5,695–14,891 tokens. The complete map located the same failing program closer to the passing reference. Changing top-p alone was enough.

[![The model shares 2,050 tokens across all settings. Two temperature intervals select different tokens, then further splits produce seven complete outputs.](docs/shared-prefix.svg)](https://kno110.github.io/llm-sampling-maps/?example=rotation)

To compare settings, divide each parameter change by that parameter’s full range and take the largest percentage.

| Nearest failing setting | Temperature shift | Top-p shift | Min-p shift | Distance |
|---|---:|---:|---:|---:|
| 729-point grid | 25.00% | 50.00% | 0% | **50.00%** |
| Complete map, two parameters | 29.81% | 44.93% | 0% | **44.93%** |
| Complete map, top-p alone | 0% | 44.93% | 0% | **44.93%** |

The grid overstated the distance by **5.07 percentage points**. [Check the coordinates and calculation](research/throughput-extension.md#how-to-read-the-distance)

### A partial map can prove an exact distance

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf) · Q4_K_M · HumanEval/129 · Seed 42 · [Compare the four settings](https://kno110.github.io/llm-sampling-maps/?example=joint-change)

When the 480-second budget ended, every unexplored region was farther from the reference than a known failure. That proved the nearest verdict change. Near this boundary the verdict switched **53 times across 256 consecutive float32 temperatures** with top-p and min-p held fixed.

[![Passing and failing programs at four settings, with a close-up of repeated verdict changes between adjacent temperature values.](docs/interaction.svg)](research/interaction.md)

[Experiment details](research/interaction.md) · [Proof](research/proofs.md#certifying-a-verdict-change) · [Independent verification](benchmarks/verify_witness.py)

## How it works

The model predicts the next token scores once per shared token history. The engine finds which candidates survive top-p and min-p filtering, then bounds the rounded weights over temperature intervals. If every setting in an interval selects the same token, the engine processes those settings together. It subdivides only the intervals it cannot resolve yet.

The guarantees apply to the given model, prompt, random draws, parameter ranges and [numerical profile](docs/numerics.md). A single token change can leave the final text or its grade unchanged.

[Algorithm](docs/algorithm.md) · [Single-generation proof](research/proofs.md#4-nearest-changes-and-a-bounded-representation-for-one-trajectory) · [Complete and partial maps](research/proofs.md#3-complete-answers-and-partial-coverage) · [Reusing scores](research/replay.md) · [Backend checks](docs/head-audit.md)

<details>
<summary><strong>Performance on one RTX 4090</strong></summary>

[![Time to build and save three maps. Batched construction took 118.53, 89.64 and 137.91 seconds in the three trials.](docs/build-times.svg)](https://kno110.github.io/llm-sampling-maps/?example=decode-fast)

Each pair produced the same map with matching candidate scores at every prefix. These times cover construction and export. Batching is experimental. [Inspect a run](https://kno110.github.io/llm-sampling-maps/?example=decode-fast) · [Setup costs and all trials](research/throughput-extension.md)

</details>

## Build your own map

Start with [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf) (Q4_K_M, 2.79 GB). Save the GGUF as `models/nanbeige.gguf` in your checkout. With the [build tools](docs/quickstart.md#build-your-first-gguf-map) installed, run setup on CPU or add `--cuda 89` for an RTX 4090. Review `study.toml` before building.

~~~sh
python scripts/maps.py setup --model "models/nanbeige.gguf"
python scripts/maps.py build study.toml --progress
python scripts/maps.py view out/study.lsmap
~~~

For the nearest token change alone, run `python scripts/maps.py stability study.toml --compact` after setup. It follows one generation and saves the result separately in `out/study.stability.lsmap`. [How to interpret a partial map](docs/algorithm.md#three-operations)

[CLI](docs/quickstart.md#build-and-install) · [Python](docs/quickstart.md#python-api) · [MCP](docs/agents.md) · [Long runs](docs/long-runs.md) · [Reproduction](docs/reproducibility.md) · [Related work](research/related-work.md)

## Project

Research preview **0.2.0** · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Cite this software](CITATION.cff) · [Notices](THIRD_PARTY.md)

© 2026 Nikita Kotelevskyi (Kno110). [Apache-2.0](LICENSE).
