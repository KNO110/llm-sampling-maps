# LLM Sampling Maps

Find the smallest change in **temperature**, **top-p** and **min-p** that changes a token, a final answer or a test verdict. A map fixes the prompt, model, sampler and seed. Open it later and inspect any recorded point offline.

[**Download the desktop viewer**](https://github.com/KNO110/llm-sampling-maps/releases/download/v0.2.0/llm-sampling-maps-0.2.0-viewer.zip) · [Examples](docs/examples.md) · [CLI and Python](docs/quickstart.md) · [AI agents](docs/agents.md)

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

## Project

Research preview **0.2.0** · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Notices](THIRD_PARTY.md)

© 2026 Nikita Kotelevskyi (Kno110). [Apache-2.0](LICENSE).
