# LLM Sampling Maps

Find the nearest change in a language model's output as you vary **temperature**, **top-p** and **min-p**. Fix the prompt, model, sampler and seed. Explore the resulting parameter regions offline, down to individual binary32 values.

[Quickstart](docs/quickstart.md) · [Algorithm](docs/algorithm.md) · [Proofs](research/proofs.md) · [Measurements](research/results.md) · [Reasoning maps](research/throughput-extension.md) · [Limitations](research/negative-results.md)

## Try it without a model

Build the standalone viewer with Node.js 24 and open `viewer/dist/index.html`. It includes a real [Nanbeige example](examples/ratio-71.lsmap). Load [a second seed](examples/ratio-42.lsmap) with **Compare**.

~~~sh
npm ci --prefix viewer
npm run build --prefix viewer
~~~

For the CLI and Python API, install with a C++20 compiler and Python 3.10 or later.

~~~sh
python -m pip install .
lsm query examples/ratio-71.lsmap --temperature 1 --top-p 0.95 --min-p 0.05
lsm query examples/ratio-71.lsmap --stability
lsm build examples/demo.toml
lsm export out/demo.lsmap
~~~

## Choose a question

| Command | Result |
|---|---|
| `lsm build` | Complete answers for every resolved region, plus the exact unknown remainder |
| `lsm stability` | Nearest token change, its position and six directional bounds using one trajectory |
| `lsm search` | Nearest pass/fail change for a deterministic checker |
| `lsm resume` | Continue from a private SQLite checkpoint |
| `lsm status` | Read the last committed coverage while inference continues |
| `lsm snapshot` | Export a partial full-length map or a complete shorter map without inference |
| `lsm window` | Extract a guaranteed complete region from a partially known map |
| `lsm replay` | Repartition [recorded score heads](docs/replay.md) on a second domain without loading the model |
| `lsm audit` | Plan or run a [minimum set of trajectories](docs/head-audit.md) covering every recorded head |

~~~python
from sampling_maps import SamplingMap

m = SamplingMap.open("examples/ratio-71.lsmap")
print(m.lookup(1.0, 0.95, 0.05)["text"])       # 540
change = m.stability(1.0, 0.95, 0.05)["verdict"]
print(m.lookup(*change["point"])["text"])     # 126
~~~

See the [build instructions](docs/quickstart.md) for llama.cpp, local weights and the optional Transformers provider. Weights and inference libraries are separate dependencies.

The [Qwen4-35B-A3B guide](docs/qwen4.md) covers the split GGUF, its separate n-gram embeddings and the available reasoning effort settings. Use `examples/qwen4.toml` for a time-bounded local-domain run.

The [experimental CUDA tree guide](docs/cuda-tree.md) describes the separate native libraries, CLI, Python API and full-tree comparison. The [measurements](research/batch-results.md) distinguish map construction from individual kernel timings.

For **long generations and thinking**, use a [template-aware configuration](examples/thinking.toml) and the [long-run guide](docs/long-runs.md). The viewer distinguishes changes to raw tokens, completed final text and task verdict. For work in progress, an [exact box optimizer](research/progressive.md) can maximize the already resolved volume around a reference setting. See [measurements on long tasks](research/thinking-results.md).

On a strict partial map, [prefix evidence](research/frontier.md) can determine the exact nearest token change from every resolved point. The model still needs to finish the other branch to establish its final text and grade.

## Research and development

[Reproduce the studies](docs/reproducibility.md) · [Related work](research/related-work.md) · [Architecture](docs/architecture.md) · [File format](docs/file-format.md) · [Third-party notices](THIRD_PARTY.md)

Research preview 0.1.0. Cite this software using [CITATION.cff](CITATION.cff).

© 2026 Nikita Kotelevskyi (Kno110). [Apache-2.0](LICENSE).
