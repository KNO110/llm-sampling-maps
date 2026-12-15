# LLM Sampling Maps

Explore how **temperature**, **top-p** and **min-p** change a model’s response. Find the nearest setting where a token, the final text or a test verdict changes. Inspect the saved map offline.

[**Download the desktop viewer**](https://github.com/KNO110/llm-sampling-maps/releases/download/v0.2.0/llm-sampling-maps-0.2.0-viewer.zip) · [Examples](docs/examples.md) · [CLI and Python](docs/quickstart.md) · [AI agents](docs/agents.md) · [Measurements](#what-the-runs-show)

[![Interactive response map for Nanbeige with the selected point, its answer and the closest changes](docs/viewer.png)](docs/examples.md)

## Beyond a 27-point grid

Unzip the [viewer](https://github.com/KNO110/llm-sampling-maps/releases/download/v0.2.0/llm-sampling-maps-0.2.0-viewer.zip) and open **index.html** in a desktop browser. It includes 12 recorded maps. No Python, GPU or network needed.

On [HumanEval/76](research/code-holdout-results.md#engineering-follow-up-on-humaneval76), Nanbeige generated code that passed the tests at all 27 grid points. Mapping the intervals between them revealed two programs that mishandled `is_simple_power(1, 1)`.

1. Choose **Examples → Beyond a 27-point grid → Compare the programs**.
2. Switch between **A** and **B**. Changing temperature and min-p together changes the verdict. Try **T only** and **Min-p only** to isolate each change.
3. Return to **B**, expand the response and select **Token IDs**. The first 1,421 tokens match. Jump to the first difference to see where the outputs diverge.

[![Examples with measured token lengths for the twelve programs on HumanEval 76](docs/examples.png)](docs/examples.md)

## Work from a terminal

Install a matching [release wheel](https://github.com/KNO110/llm-sampling-maps/releases/tag/v0.2.0) with `python -m pip install PATH_TO_WHEEL`. To build from a checkout, use Python 3.10+, CMake, a C++20 compiler and Node.js 24.

~~~sh
npm ci --prefix viewer
npm run build --prefix viewer
python -m pip install .
~~~

~~~sh
lsm doctor
lsm summary demo:power
lsm query demo:power --stability --brief
lsm compare demo:schedule demo:schedule-plain --cross-profile --field verdict --transitions
lsm view
~~~

Use `--text` for terminal summaries or `--json` for scripts. Piped output defaults to JSON. Agents can use the [local MCP server and portable skill](docs/agents.md).

| Goal | Start with |
|---|---|
| Run a model-free experiment | `lsm init study.toml`, then `lsm build study.toml` |
| Build a map from a GGUF | [Install the llama.cpp adapter](docs/quickstart.md#use-llamacpp) and use `lsm init study.toml --model MODEL.gguf` |
| Find the nearest token or verdict change | [Stability and search](docs/algorithm.md) |
| Track and resume a long run | [Checkpoints, snapshots and complete windows](docs/long-runs.md) |
| Reuse or independently verify recorded scores | [Replay](docs/replay.md) · [Audit](docs/head-audit.md) |
| Compare accelerated builds with a reference | [Experimental CUDA trees](docs/cuda-tree.md) · [Qwen4](docs/qwen4.md) |

## What the runs show

| Question | Measured result | How to check |
|---|---|---|
| Can a partial map locate the nearest verdict change? | Yes, on HumanEval/129. Every unknown region was farther from the reference than the observed change. Six independent generations matched the recorded tokens. | [Verify the distance](research/interaction.md#why-this-minimum-is-exact-despite-incomplete-coverage) |
| Can a long run reproduce a shorter one? | The two Ledger responses ended at **22,930 and 28,162 tokens**. Cutting both at 16,384 reproduced the earlier token sequences and regions throughout the same narrow range. | [Inspect both paths offline](docs/examples.md#trace-long-responses) |
| How much faster was batched map construction on an RTX 4090? | Against single-sequence construction of each map, **6.36×** for Nanbeige HumanEval/38 (two pairs) and **5.33×** for Qwen4 HumanEval/76 (one pair). With setup and reload, 5.78× and 3.56×. | [Timing method](research/throughput-extension.md) · [All trials](research/run-table.md) |

## Scope of a result

- **Coverage** tracks settings with recorded outputs. A complete map can include outputs that hit the token cap. When the run budget leaves regions unknown, the [distance bounds](docs/algorithm.md#interpretation) show what remains uncertain.
- **Pass and Fail** grade the model’s answer against a specific checker. Percentages describe the selected parameter ranges for one prompt and seed. Measuring model accuracy requires a separate set of tasks.
- **Reproduction** depends on the model, sampler, random draws and [numerical profile](docs/numerics.md). The reported CUDA speedups required matching scores at every visited prefix. New workloads need their own checks.

[Algorithm](docs/algorithm.md) · [Proofs](research/proofs.md) · [Reproduction](docs/reproducibility.md) · [Numerical limits and trial exclusions](research/negative-results.md) · [Related work](research/related-work.md) · [Architecture](docs/architecture.md) · [File format](docs/file-format.md)

## Project

Research preview **0.2.0** · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Notices](THIRD_PARTY.md)

© 2026 Nikita Kotelevskyi (Kno110). [Apache-2.0](LICENSE).
