# Third-party components

LLM Sampling Maps is distributed under Apache-2.0. The optional components and data below retain their respective licenses.

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/LICENSE) use the MIT license. The optional adapter links to a separately supplied build. The CUDA experiment applies source edits to a separate checkout and calls ggml's quantized dot, reduction and launch primitives. Retain the upstream license and notices with any resulting modified distribution. This repository does not redistribute the engine or trained weights.
- [pybind11](https://github.com/pybind/pybind11/blob/master/LICENSE) uses a BSD-style license. The build obtains it from the Python environment.
- Python dependencies are installed separately. See the pinned benchmark environment and package metadata.
- React, React DOM, Scheduler, Three.js and fzstd use MIT licenses. Lucide includes ISC and MIT notices. Manrope and IBM Plex Mono use the SIL Open Font License. The offline viewer includes their complete license texts in the `third-party-licenses` element.
- The example maps contain numerical measurements and short model completions on an original arithmetic question. The weights used were [Nanbeige4.3-3B Q4_K_M](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f). No prompts or raw output files from the private historical benchmark are included.
- Benchmark model revisions and license identifiers from the respective model cards are in [the model manifest](benchmarks/models.json). Verify permissions for the particular weights and datasets before redistributing them.

The mathematics and code in this repository were developed from Nikita Kotelevskyi's earlier sampling experiments. External research and implementations are credited separately in the related work document.
