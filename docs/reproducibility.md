# Reproducing the studies

Use a fresh output directory for each run. Keep raw maps private until inputs, output rights and possible sensitive content are reviewed. The repository includes code, measurement records and [twelve selected example maps](examples.md). Hardware measurements are specific to their recorded environments.

## Build and tests

Follow [quickstart](quickstart.md) for the numerical core and optional llama.cpp shared libraries. Then run the tests from the root:

~~~sh
python -m pytest -q
python benchmarks/verify_examples.py
cmake -S . -B build-tests -DLSM_PYTHON=OFF -DLSM_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-tests --parallel 3
ctest --test-dir build-tests --output-on-failure
./build-tests/exhaustive
npm test --prefix viewer
~~~

Install Chromium once with `npx playwright install chromium` from the viewer directory, or set `LSM_BROWSER=chrome` for the installed browser. The browser test suite uses local files with networking disabled. Build the viewer first. The [CI workflow](../.github/workflows/test.yml) generates fixtures from the public samples. Six extra browser tests require local study archives and skip when those files are absent. Install the agent extra to include the MCP tests. For sanitizer builds on Linux use a separate Debug build with `-DLSM_SANITIZE=ON`.

The exhaustive executable evaluates 12,582,913 temperatures for each of eight synthetic score lists. It terminates with an error at the first discrepancy. C++ unit tests use Catch2 v3.8.1 when an installed Catch2 3 is unavailable. The Python suite includes randomized Hypothesis checks, corrupted files, explicit unknown regions, restart after forced process exit, exact nearest witnesses and comparisons against direct enumeration.

## Hardware and software for the reported runs

The context sizes below describe the initial experiments. The [reasoning study](../research/thinking-results.md) used 18,432 context slots by default and 67,584 for the extended Ledger check. Its [reproduction guide](thinking-study.md) lists the separate commands and inputs.

RTX 4090, reported 24,564 MiB, NVIDIA driver 610.57.04, CUDA toolkit 13.3.73, Ubuntu 24.04, glibc 2.39, GCC 13.3, Python 3.12.16. Use CUDA architecture 89, release shared libraries with all flash-attention quantizations enabled. The adapter fixes prefill chunks to 64 and requests logits for the final token of each chunk. Original controls use four CPU threads, 99 requested GPU layers, normal EOG handling, a 3,072-token context, Q4_0 K/V and k=20. The long study uses 6,144 context slots. Batch diagnostics use 512 per sequence and an extra slot for shared prompts.

Use `profile="llama-b13171"` for commit `88405c1afe4557e6e90e078650d94d61a3a568aa` or `profile="llama-2b4e7f6"` for `2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a`. Build the adapter and engine together in separate build trees. Dynamic linking to an unrelated library can invalidate a result. The supplied numerical fingerprints depend on the target process.

## Independent runs

The [protocol](../research/protocol.md) specifies the questions, independent task grouping and seeds. [Original prompts](../experiments/tasks.py) and [model digests](../benchmarks/models.json) are versioned. Download only after verifying the terms for the selected artifacts. The following commands assume an installed GPU-enabled package, a shell in the project root and a fresh `runs` directory.

~~~sh
python benchmarks/fetch.py models nanbeige qwen06 qwen06q8 smol phi mistral
python benchmarks/fetch.py models nanbeigeq6 nanbeigeq8 nanbeigebf16
python experiments/full.py models runs/dev --aliases nanbeige qwen06 smol phi mistral --seeds 42 71 --cap 3072 --seconds 24
python experiments/full.py models runs/held --aliases nanbeige --held-out --seeds 42 71 137 2027 8191 65537 409013 104729 --cap 3072 --seconds 24
python experiments/full.py models runs/quantdev --aliases nanbeigeq6 nanbeigeq8 nanbeigebf16 qwen06q8 --tasks 0 1 4 7 --seeds 42 71 --cap 2400 --seconds 20
python experiments/analyze.py runs/held runs/held-summary
python experiments/recovery.py models/nanbeige.gguf runs/held runs/recovery
python experiments/optimization.py schedules models runs/schedules.jsonl --aliases nanbeige qwen06 smol phi mistral
python experiments/optimization.py batch models runs/batch.jsonl --aliases nanbeige qwen06 --repeat 2 --sizes 1 64 2 4 8 16 32
python experiments/optimization.py batch models runs/frontier.jsonl --aliases nanbeige qwen06 --repeat 2 --strategy frontier
python experiments/batch_diagnostics.py models runs/diagnostics.jsonl
python experiments/controls.py models runs/directcheck.jsonl
python experiments/controls.py models runs/top-k.jsonl --aliases nanbeige --tasks 7 --ks 1 4 8 20 40 64 128 --methods map grouped shared --repeat 1
python experiments/density.py models/nanbeige.gguf runs/density.jsonl
python experiments/lengths.py models/nanbeige.gguf nanbeige runs/lengths.jsonl --tasks 0 1 2 3 --caps 16 32 64 128 256 512 1024 2048 4096
python experiments/scaling.py compact models/nanbeige.gguf runs/compact.jsonl
python experiments/scaling.py scaling models/nanbeige.gguf runs/scaling.jsonl
python experiments/scaling.py caching models/nanbeige.gguf runs/caching.jsonl
python experiments/boundary_map.py models/nanbeige.gguf runs/boundary
~~~

The main comparisons interleave operations within prompts. The large batch configurations and calibration checks run separately. Timings include the stages measured by each script. Model loading is excluded from warmed per-query costs. Stored model profiles may include the load time as a repeated diagnostic field. Never sum that field over queries.

Further controls and ablations use the same directories. The two temperature-only baselines share the symbolic threshold calculation. The stronger finite-grid control reuses unchanged coordinate buffers. The cross-model comparison uses prompts with indices 0, 3, 6, 9, 12, 15, 18 and 21 and seeds 42 and 71.

~~~sh
python experiments/density.py models/nanbeige.gguf runs/densecontrol.jsonl --strong --held-out --repeat 2 --sides 3 33 129 257
python experiments/multidensity.py models runs/multidensity.jsonl
python experiments/calibration.py runs/calibration.jsonl
python experiments/repeated.py models runs/repeated.jsonl
python experiments/backend_check.py models runs/device.jsonl
python experiments/prefix_grades.py models/nanbeige.gguf runs/held runs/recovery runs/prefix-grades.jsonl
python experiments/window_study.py runs/held runs/recovery runs/window-study.jsonl
python experiments/order_study.py runs/held runs/recovery runs/order-study.jsonl
python benchmarks/report.py --check
python benchmarks/figures.py
~~~

For the engine revision comparison use the second adapter build and add `--reference runs/dev` to the backend check, using a fresh result filename. The fixed-revision adapter must match its installed engine. The GPU profile was compiled with CUDA graphs enabled. Experimental device top-k requests k+1 candidates, sorts the returned pairs on the host and records ties.

Use `python benchmarks/campaign.py models runs/campaign --allocated-at YYYY-MM-DDTHH:MM:SS+00:00 --dry-run` with the actual allocation start to inspect a bounded campaign. Remove the dry-run flag to execute. The controller checks the remaining budget before each child, reserves time for independent controls, records pilot throughput and limits process groups. It does not rent, stop or destroy cloud instances. A running host may continue billing after the command exits.

## External datasets

Install pyarrow for the dataset scripts. The [manifest](../benchmarks/datasets.json) identifies the test splits, terms and checksums. The examples below use Hugging Face mirrors of [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) and the sanitized split of [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp). MBPP is from Austin et al., *Program Synthesis with Large Language Models*, 2021, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The prompt builder adds a function-name requirement.

~~~sh
python benchmarks/fetch.py datasets gsm8k humaneval mbpp
python experiments/tasks_external.py datasets models/nanbeige.gguf runs/external
python experiments/follow_up.py models/nanbeige.gguf datasets/gsm8k.parquet runs/followup.jsonl
~~~

Run program verification only on a separate local host with an offline disposable Docker setup. It requires the exact pinned Python image. Each candidate gets a read-only container with no network or host mounts, no Linux capabilities, an unprivileged user, CPU, memory, process and time limits. An infrastructure failure remains distinct from an incorrect answer. The grader first tests the reference and an empty submission. Treat all generated files as untrusted. Do not execute them directly.

~~~sh
docker pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
python experiments/code_check.py datasets runs/grades --maps runs/external
~~~

For the secondary backend install the Transformers extra. The CPU check used torch 2.8.0+cpu, Transformers 4.57.6, three threads and [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Keep only model.safetensors, config.json, generation_config.json, special_tokens_map.json, tokenizer.json and tokenizer_config.json in a local directory. Run `python experiments/transformer_check.py models/smol135 runs/transformers.json`. This is a small control using the declared project policy.

## Historical recordings

The original 36 tasks, traces, prompts, checks and raw answers are private. Reproducing that historical comparison requires the unmodified study directory and the original numerical environment. The independent examples above have no such dependency.

~~~sh
python experiments/archive.py PATH_TO_THREE --replay --ablate --out runs/interval-ablation.json
python experiments/certificates.py PATH_TO_THREE runs/certificates.jsonl --repeats 5
python experiments/pilot.py models/nanbeige.gguf PATH_TO_THREE/requests.json runs/pilot.jsonl
python experiments/reproduction.py PATH_TO_THREE runs/reproduction.zip runs/reproduction.json
python experiments/temperature_control.py PATH_TO_THREE runs/temperature-control.jsonl
~~~

Omit `--replay` to validate stored coverage, checksums, point controls and the independent T=1 slice without recomputing binary floating-point decisions. Use `--save DIRECTORY` on the certificates script to convert the original raw answers to local maps. Do not publish these converted files.

For the independent sampler check, unpack `reproduction.zip` in a private directory with its `repro-short` and `repro-long` folders. Run `python experiments/boundaries.py PATH_TO_UNPACKED runs/challenges.bin`. Compile `tests/native_control.cpp` as C++20 with the pinned llama.cpp and ggml include paths and libraries. It intentionally has no link to this project's sampler. Pass the binary challenge file as its only argument.

## Private comparison gallery

The [timing register](../research/run-table.md) can be checked from the text-free records in this repository. Local viewer exports additionally require the corresponding measured maps, graded copies and the built viewer. Keep the private collection outside the source distribution. From a checkout with the private studies available, use

~~~sh
python experiments/gallery.py
python experiments/compare_runs.py
python experiments/package_results.py
~~~

Open `out/collections/results.html` to switch timing scopes and follow a link to the exact pair. The report checks both embedded maps against the selected files and their recorded digests. The optional private archive contains a snapshot of the committed source, the map library and reviewed maps. Its internal digest list is checked before the archive is installed. It contains generated text and must be kept separate from the distributable preview.

For private inventories, `python benchmarks/verify_inventory.py ROOT INVENTORY --deep` compares the recorded file lengths and SHA-256 digests, parses each map, checks partition counts, runs the SQLite page check and verifies checkpoint node and score digests. The manifest is a JSON object mapping paths relative to `ROOT` to lists that begin with byte count and SHA-256. Use a trusted copy of the manifest.
