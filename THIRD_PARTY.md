# Third-party components

LLM Sampling Maps is distributed under Apache-2.0. The optional components and data below retain their respective licenses.

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/LICENSE) use the MIT license. The optional adapter links to a separately supplied build. The CUDA experiment applies source edits to a separate checkout and calls ggml's quantized dot, reduction and launch primitives. Retain the upstream license and notices with any resulting modified distribution. This repository does not redistribute the engine or trained weights.
- [pybind11](https://github.com/pybind/pybind11/blob/master/LICENSE) uses a BSD-style license. The build obtains it from the Python environment.
- Python dependencies are installed separately. See the pinned benchmark environment and package metadata.
- React, React DOM, Scheduler, Three.js and fzstd use MIT licenses. Lucide includes ISC and MIT notices. Manrope and IBM Plex Mono use the SIL Open Font License. The offline viewer includes their complete license texts in the `third-party-licenses` element.
- The [example catalog](examples/catalog.json) identifies the measured maps distributed with the viewer. These include generated model outputs and token IDs from [Nanbeige4.3-3B Q4_K_M](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) and [Qwen4-35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS). The arithmetic, scheduling and ledger problems were written for the project.
- Some generated programs use function signatures and fragments of the [OpenAI HumanEval](https://github.com/openai/human-eval) tasks. Copyright (c) OpenAI. The [MIT license](licenses/human-eval.txt) is included in the repository, viewer and packaged distributions. HumanEval is described by Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). The benchmark dataset and private checkpoint directories are not bundled.
- The optional local agent interface uses the [Model Context Protocol Python SDK](https://github.com/modelcontextprotocol/python-sdk), installed separately with the agent extra.
- Benchmark model revisions and license identifiers from the respective model cards are in [the model manifest](benchmarks/models.json). Verify permissions for the particular weights and datasets before redistributing them.

The mathematics and code in this repository were developed from Nikita Kotelevskyi's earlier sampling experiments. External research and implementations are credited separately in the related work document.
