# LLM Sampling Maps

**How much can you change a language model’s settings before its answer changes?**

LLM Sampling Maps shows which combinations of **temperature**, **top-p** and **min-p** produce the same response to a prompt. Pick a point to read the answer. Jump to the nearest setting where the wording changes or the code stops passing its tests.

[**Open saved maps offline**](docs/quickstart.md#open-a-map) · [**Use your own model**](docs/quickstart.md#build-your-first-gguf-map) · [CLI and Python](docs/quickstart.md#build-and-install) · [AI agents](docs/agents.md)

[![A three-dimensional map with temperature, top-p and min-p on the axes. The selected response appears on the right.](docs/viewer.png)](docs/quickstart.md)

Each color groups settings that produce the same sequence of tokens. Press **V** to color by test results or **L** to compare maps.

## How it works

The model generates one token at a time. Settings that share the same answer so far also share the work of predicting the next token. When they choose different tokens, the engine follows each continuation separately.

![Two recorded responses share 1,421 tokens before splitting into programs of 8,064 and 8,213 tokens.](docs/shared-prefix.svg)

With the model, prompt and seed fixed, the engine evaluated **50,127 distinct prefixes** to cover the selected range. You can inspect every point offline without rerunning the model.

[Compare the programs](docs/examples.md#beyond-a-27-point-grid) · [Verify the result](research/code-holdout-results.md#engineering-follow-up-on-humaneval76)

## Build a map

With the [build tools](docs/quickstart.md#build-your-first-gguf-map) installed, run this from the repository root with your own compatible GGUF. Setup creates an isolated environment and a starter configuration.

~~~sh
python scripts/maps.py setup --model "models/nanbeige.gguf"
~~~

Review the prompt and expected answer in `study.toml`, then run

~~~sh
python scripts/maps.py build study.toml --progress
python scripts/maps.py view out/study.lsmap
~~~

The default uses the CPU. For an RTX 4090 with the CUDA toolkit, add `--cuda 89` to setup. [Installation and troubleshooting](docs/quickstart.md#build-your-first-gguf-map)

## Measured performance

![Map build and export times on an RTX 4090. Batched construction took 137.91, 89.64 and 39.41 seconds on three selected runs.](docs/build-times.svg)

Each pair built and saved the same map on one GPU. The bars exclude setup and reload. On HumanEval/38, batching measured **6.46×** in the trial shown and **6.25×** when we reversed the run order. Batching is experimental. [All trials and methods](research/throughput-extension.md)

## More to explore

- **[Long responses](docs/examples.md#trace-long-responses)** — Two outputs share 2,248 tokens and end at 22,930 and 28,162.
- **[Partial maps](research/interaction.md)** — Find the nearest verdict change before every region is computed.
- **[Seed comparisons](research/code-holdout-results.md#seed-sensitivity)** — Two seeds each give a stable program. Only one program passes.

Results apply to the selected prompt, seed and [numerical profile](docs/numerics.md). Coverage measures settings explored. Pass and Fail grade the generated answer.

[Algorithm](docs/algorithm.md) · [Long runs](docs/long-runs.md) · [Replay](docs/replay.md) · [Verification](docs/head-audit.md) · [Reproduction](docs/reproducibility.md) · [Numerical limits](research/negative-results.md) · [Related work](research/related-work.md)

## Project

Research preview **0.2.0** · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Notices](THIRD_PARTY.md)

© 2026 Nikita Kotelevskyi (Kno110). [Apache-2.0](LICENSE).
