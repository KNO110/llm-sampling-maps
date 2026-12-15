# LLM Sampling Maps

**How far can you adjust the sampling settings before the answer changes?**

LLM Sampling Maps finds the nearest change in a token, the final text or a test verdict. It divides ranges of **temperature**, **top-p** and **min-p** into regions that select the same token, so one model prediction can cover many settings.

[**Algorithm**](docs/algorithm.md) · [**Mathematical proofs**](research/proofs.md) · [**Build your first map**](docs/quickstart.md#build-your-first-gguf-map) · [**Explore saved maps**](docs/examples.md)

[![Sampling map showing the settings for one selected response and the nearest changes in tokens, text and test verdict](docs/viewer.png)](docs/quickstart.md#viewer-controls)

Each color groups settings that produce the same token sequence. Click a region to read the response. Press **V** to see test verdicts.

## How the algorithm works

For each shared token history, the model predicts the next token scores once. The engine finds the regions where top-p and min-p retain the same candidates. It then uses bounds on rounded token weights to decide whether a whole temperature interval selects one token. Only uncertain intervals need further subdivision.

### Mathematical foundations

| Question | Proof |
|---|---|
| Which settings select the same token? | [Filter thresholds](research/proofs.md#1-threshold-rectangles) · [Temperature bounds](research/proofs.md#2-temperature-enclosure) |
| What guarantees full coverage? | [Partition by token history](research/proofs.md#3-complete-answers-and-partial-coverage) |
| Can a single generation certify the nearest token change? | [Distance and memory bound](research/proofs.md#4-nearest-changes-and-a-bounded-representation-for-one-trajectory) |
| When can a partial map prove the nearest verdict change? | [Certificate proof](research/proofs.md#certifying-a-verdict-change) · [Verified example](research/interaction.md#why-this-minimum-is-exact-despite-incomplete-coverage) |
| What can we recover from unfinished paths? | [First differing token](research/frontier.md) · [Fully mapped windows](research/progressive.md) · [Reusing scores](research/replay.md) |

The guarantees apply to a fixed model, prompt, draw sequence and [numerical profile](docs/numerics.md). Even the order of float32 operations can change the result.

## The nearest verdict change on a partial map

On **HumanEval/129**, Nanbeige generated code that passed the tests at all 27 grid points. Starting at **A**, changing either temperature or top-p to its value at **B** preserved the verdict. Changing both reversed it.

[![Temperature and top-p at A, B and two single-axis controls. A magnified strip shows 53 verdict changes in 256 adjacent temperatures.](docs/interaction.svg)](research/interaction.md)

At B’s fixed top-p and min-p, the verdict switched **53 times across 256 consecutive float32 temperatures**. A search assuming a single threshold would miss that structure.

The program at A used **4,855 tokens** and the one at B used **5,584**. The map proved the minimum distance to a change in verdict. Every unexplored region lay farther from A than B did. [Inspect the six control runs](research/interaction.md#observation) · [Verify the distance](benchmarks/verify_witness.py)

## A complete map of long responses

**Qwen4-35B-A3B · HumanEval/154** — All seven outputs reached an end token after **5,695–14,891 tokens**. The map covered every float32 setting in the selected ranges.

![The first 2,050 tokens are shared. Two temperature intervals select different tokens, then further splits produce seven complete outputs.](docs/shared-prefix.svg)

A grid of 729 points covered the same **32,942 distinct prefixes** as the complete map. Yet the closest verdict change on the grid was **50%** of the normalized range away. The complete map placed it at **44.93%**. [How we compared the two](research/throughput-extension.md#qwen4-grade-boundary)

## Performance on one RTX 4090

![Time to build and save three maps. Batched construction took 118.53, 89.64 and 137.91 seconds in the three trials.](docs/build-times.svg)

Each pair produced the same map with matching candidate scores at every prefix. These times cover construction and export. Batching is experimental. [Setup costs and all trials](research/throughput-extension.md)

## What you can do

- [Tune sampling settings](docs/algorithm.md#interpretation) by measuring how far a response stays unchanged for a particular prompt and seed.
- [Compare seeds or reasoning modes](docs/examples.md#comparing-two-maps) at the same coordinates.
- [Check an inference backend](docs/head-audit.md) against recorded tokens and candidate scores.

## Quick start

From a checkout with the [build tools](docs/quickstart.md#build-your-first-gguf-map) installed, supply a compatible GGUF. Add `--cuda 89` to setup for an RTX 4090. Review the prompt and expected answer in `study.toml` before building.

~~~sh
python scripts/maps.py setup --model "models/nanbeige.gguf"
python scripts/maps.py build study.toml --progress
python scripts/maps.py view out/study.lsmap
~~~

[CLI](docs/quickstart.md#build-and-install) · [Python](docs/quickstart.md#python-api) · [AI agents](docs/agents.md) · [Long runs](docs/long-runs.md) · [Reproduction](docs/reproducibility.md) · [Related work](research/related-work.md)

## Project

Research preview **0.2.0** · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Notices](THIRD_PARTY.md)

© 2026 Nikita Kotelevskyi (Kno110). [Apache-2.0](LICENSE).
