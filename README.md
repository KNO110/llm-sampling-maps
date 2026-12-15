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

Both studies use thinking mode, top-k 20, an 18,432-token context, a 16,384-token output cap and a Q4_0 KV cache. The reference settings are temperature 0.6, top-p 0.95 and min-p 0.

## The nearest verdict change on a partial map

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf) · Q4_K_M · HumanEval/129 · Seed 42

The generated code passed the tests at all 27 grid points. Starting at **A**, changing either temperature or top-p to its value at **B** preserved the verdict. Changing both reversed it.

[![Temperature and top-p at A, B and two single-axis controls. A magnified strip shows 53 verdict changes in 256 adjacent temperatures.](docs/interaction.svg)](research/interaction.md)

At B’s fixed top-p and min-p, the verdict switched **53 times across 256 consecutive float32 temperatures**. A search assuming a single threshold would miss that structure.

The program at A used **4,855 tokens** and the one at B used **5,584**. The map proved the minimum distance to a change in verdict. Every unexplored region lay farther from A than B did. [Inspect the six control runs](research/interaction.md#observation) · [Verify the distance](benchmarks/verify_witness.py)

## A complete map of long responses

[Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) · UD-IQ4_XS ([two files](docs/qwen4.md#inputs-and-launch)) · HumanEval/154 · Seed 137

The map covered every float32 setting in the selected ranges. All seven outputs reached an end token after **5,695–14,891 tokens**.

![The first 2,050 tokens are shared. Two temperature intervals select different tokens, then further splits produce seven complete outputs.](docs/shared-prefix.svg)

**The grid found every answer but missed the nearest change.** A 9 × 9 × 9 grid captured all seven outputs and all 32,942 distinct token prefixes. Between grid points, the same failing program appeared closer to the passing reference.

Distance measures how far the settings moved. Divide each change by that parameter’s full range and take the largest percentage.

| Nearest different verdict | Temperature shift | Top-p shift | Min-p shift | Distance |
|---|---:|---:|---:|---:|
| 729-point grid | 25.00% | 50.00% | 0% | **50.00%** |
| Complete map | 29.81% | 44.93% | 0% | **44.93%** |

The grid overstated the distance by **5.07 percentage points**. [Check the coordinates and calculation](research/throughput-extension.md#how-to-read-the-distance)

## Performance on one RTX 4090

![Time to build and save three maps. Batched construction took 118.53, 89.64 and 137.91 seconds in the three trials.](docs/build-times.svg)

Each pair produced the same map with matching candidate scores at every prefix. These times cover construction and export. Batching is experimental. [Setup costs and all trials](research/throughput-extension.md)

## What you can do

- [Tune sampling settings](docs/algorithm.md#interpretation) by measuring how far a response stays unchanged for a particular prompt and seed.
- [Compare seeds or reasoning modes](docs/examples.md#comparing-two-maps) at the same coordinates.
- [Check an inference backend](docs/head-audit.md) against recorded tokens and candidate scores.

## Quick start

Start with [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf) (Q4_K_M, 2.79 GB). Save the GGUF as `models/nanbeige.gguf` in your checkout. With the [build tools](docs/quickstart.md#build-your-first-gguf-map) installed, run setup on CPU or add `--cuda 89` for an RTX 4090. Review `study.toml` before building.

~~~sh
python scripts/maps.py setup --model "models/nanbeige.gguf"
python scripts/maps.py build study.toml --progress
python scripts/maps.py view out/study.lsmap
~~~

[CLI](docs/quickstart.md#build-and-install) · [Python](docs/quickstart.md#python-api) · [AI agents](docs/agents.md) · [Long runs](docs/long-runs.md) · [Reproduction](docs/reproducibility.md) · [Related work](research/related-work.md)

## Project

Research preview **0.2.0** · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Notices](THIRD_PARTY.md)

© 2026 Nikita Kotelevskyi (Kno110). [Apache-2.0](LICENSE).
