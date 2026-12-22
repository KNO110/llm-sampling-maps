# Quickstart

[View a saved map](#open-a-map) · [Run a local GGUF](#build-your-first-gguf-map) · [Install the CLI](#build-and-install) · [Python API](#python-api)

## Open a map

1. [Open the interactive demo](https://kno110.github.io/llm-sampling-maps/) in a browser. For offline use, download the [viewer ZIP](https://github.com/KNO110/llm-sampling-maps/releases/download/v0.2.0/llm-sampling-maps-0.2.0-viewer.zip), extract it and open **index.html**. Both include 12 recorded maps and work without Python or a GPU.
2. On the first map, click a color to read a generated answer. Press **V** to color by test verdict.
3. Choose **Examples → Beyond a 27-point grid → Compare the programs** or [open the comparison directly](https://kno110.github.io/llm-sampling-maps/?example=power). Select **A** and **B**, then **T only** and **Min-p only**. Only the joint change produces code that fails the tests at these settings.

**Complete map** means every setting has a recorded output. **EOG** means the model emitted its end token. **Pass** means the generated program passed the task’s tests. [More examples](examples.md)

## Build your first GGUF map

Use a checkout of this repository and a local GGUF with a chat template that supports thinking mode. The commands below use Nanbeige4.3-3B. Substitute the path to your own compatible file.

| Platform | Install first |
|---|---|
| Windows x64 | Python 3.10–3.14, Git, CMake 3.20+, Node.js 24 with npm, Visual Studio Build Tools with **Desktop development with C++** |
| Linux x86-64 | Python 3.10–3.14 with `venv` and pip, Git, CMake 3.20+, Node.js 24 with npm, a C++20 compiler and build tools |
| NVIDIA GPU | Also install a compatible driver and CUDA toolkit. Check that `nvcc --version` works |

Run **one** setup command from the project root. On Windows use Developer PowerShell and substitute `py` for `python` if needed. On Linux the command may be `python3`.

**CPU**

~~~sh
python scripts/maps.py setup --model "models/nanbeige.gguf"
~~~

**RTX 4090**

~~~sh
python scripts/maps.py setup --cuda 89 --model "models/nanbeige.gguf"
~~~

Setup downloads the pinned llama.cpp revision and build dependencies, builds the viewer, installs the adapter in `build/maps-env` and creates `study.toml` in your current directory. It leaves the model in place. Subsequent commands use the same local environment automatically.

Open `study.toml`. Edit `[chat].user` and the expected answer under `[checker]` together. The starter uses an integer answer, 18 settings, a 16,384-token cap per output and a five-minute construction budget.

~~~sh
python scripts/maps.py build study.toml --progress
python scripts/maps.py view out/study.lsmap
~~~

If the map is partial, the gray regions still need computation. Continue from the checkpoint with `python scripts/maps.py resume out/study.lsmwork --max-seconds 1800`. [Long runs and checkpoints](long-runs.md)

<details>
<summary>Troubleshooting and changing models</summary>

- **Existing study.toml** — Omit `--model` to install without creating a configuration. Use `python scripts/maps.py init second.toml --model "models/another.gguf"` for a separate experiment. Add `--gpu-layers 99` to that command for GPU offload.
- **Missing compiler** — Open a shell that can run your C++ compiler. On Windows, check that `cl` is available in Developer PowerShell.
- **Missing nvcc** — Check your CUDA toolkit path or omit `--cuda` to build for CPU.
- **Chat template error** — The starter requires a thinking switch. For a model without one, replace the `[chat]` section with a fully formatted `prompt` under `[generation]`. [Prompt formats](long-runs.md)
- **After moving the checkout** — Use a fresh checkout and run setup there. Virtual environments and native build files can contain absolute paths.

</details>

## Viewer controls

The browser needs WebAssembly. Without WebGL2 the viewer uses 2D slices.

| Action | How |
|---|---|
| Open one or more files | Drop `.lsmap` files onto the workspace or use **Open files** (Ctrl+O). **Library → Add files** keeps the current collection |
| Find a map | Press **L**. Search by name, task, model or seed. Use ↑ / ↓ and Enter to open a result |
| Move through the collection | Use **[** and **]**. The arrows follow the library's current search and sort order |
| Go to a map by number | Click the counter next to **Library** or press **G**. Enter the position within the current results. Press **Enter** to open or **Esc** to cancel |
| Change color or dimension | **A** for answers, **V** for correctness, **1**, **2** or **3** for dimension |
| Inspect a point | Drag to rotate, scroll to zoom, right-drag to pan and click a visible surface. Use **Clip** to expose an interior region |
| Step precisely | Use the small arrows or ↑ / ↓ in a parameter field. Paste the copied coordinates into `lsm query MAP --point T,P,M` |
| Return to a previous point | **Alt+←** and **Alt+→** move through selections on the current map |
| Read long answers | Drag the inspector divider to resize. Select the expand icon for the full text or token IDs. Press **P** to pin a reference |
| Find specific answers | Press **/**, search for text or an answer ID and filter by verdict. Sort by length or share |
| See the nearest change | Click the distance to jump, or use the magnifier to inspect both sides of the boundary |
| See every interval | Choose **1D** and the varying axis. Step between intervals even when one is too narrow to see |
| Get help | Press **?** for the guide or **F** to focus the map |

Changing maps keeps the color choice and camera orientation. A selected point carries over when the new map has identical axes. If the selection is still at the original reference, the new map opens at its own reference. The **Thinking** color mode falls back to **Answers** on maps without thinking and returns on a compatible map. The library stores its search and sorting for the current collection in memory.

### Library

The same dialog opens a single map and sets up comparisons. Select a study on the left or use **Starred** and **Recent**. Stars and query settings stay in memory during the session. The arrows preserve the order of the selected **Recent** list as you browse. Clear the filter to return to the whole collection. Press **Ctrl+F** to return to the search field. Use **Page Up** and **Page Down** to move through a long list.

| Search | Matches |
|---|---|
| `qewn4 he154` | Qwen4, HumanEval 154, with an adjacent spelling error |
| `nanbeige seed:71` | Names matching Nanbeige and an exact seed |
| `task:he76 mode:strict` | Strict runs of the specified task |
| `limit:>=16k answers:>5` | At least 16,384 allowed tokens and more than five answers |
| `tokens:>14000` | A recorded answer longer than 14,000 tokens |
| `"joint change"` | The literal phrase |

Word matches tolerate small spelling errors. Close matches appear after exact results and carry an ≈ mark. Numeric filters support =, <, >, <= and >=. A k suffix means 1,024. Choose **Mixed verdicts** to locate maps with both passing and failing answers. Outcome filters and **Longest answer** use a background scan of answer blocks, only when requested. The preview omits oversized answer blocks and reports unavailable results. Opening a map performs the full check.

For a pair, choose **Compare two**. **A** starts with the active map. Select A to replace it, then choose **B** from the compatible maps. Results with the same prompt or task get priority. Matching axes alone do not ensure the same prompt or checker. Select **Compare maps** or press **Ctrl+Enter** to apply the pair. Escape cancels the draft.

**Display → Compare by** switches between token IDs, final text and verdict. Token comparisons need matching model hashes or two built-in synthetic providers. Verdict comparisons need matching checker metadata. Large comparisons can omit aggregate percentages. For exact fractions use the CLI.

**Numeric** positions axes by actual value. **Bit index** assigns equal widths to consecutive recorded values. Neither changes the lookup. Shares use rounding-cell widths for dense axes and uniform weights on explicit grids. The bottom status shows the exact coordinate count. Unknown regions remain separate from finished answers without a verdict.

**Export JSON** saves a selection with coordinates, lengths, grades and changes. Including full outputs, token IDs, filenames and raw metadata is optional. A standalone HTML export from `lsm export MAP` always contains the entire requested map, including its recorded text. Review files before sharing.

## Build and install

For offline analysis, download the wheel matching your Python version and system from [Releases](https://github.com/KNO110/llm-sampling-maps/releases/tag/v0.2.0). Run the commands in the download folder. These examples use CPython 3.12. To run your own GGUF, use [the setup command](#build-your-first-gguf-map) instead.

**Windows x64 · PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\llm_sampling_maps-0.2.0-cp312-cp312-win_amd64.whl
.\.venv\Scripts\lsm.exe view
~~~

Windows wheels are available for Python 3.10–3.14. For 3.13, for example, use `py -3.13` and replace both `cp312` tags with `cp313`.

**Linux x86-64 · Bash**

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install ./llm_sampling_maps-0.2.0-cp312-cp312-linux_x86_64.whl
.venv/bin/lsm view
~~~

The following examples use `lsm` in an activated environment. You can also use its full path as above, or `python scripts/maps.py` after a managed setup.

**Source checkout.** Use Python 3.10 or later, a C++20 compiler and CMake 3.20 or later. Building the viewer requires Node.js 24 and npm. Build it before installing the package. A checkout installed without the viewer build supports command-line analysis only. If you skipped the build, run all three commands to enable HTML export.

~~~sh
npm ci --prefix viewer
npm run build --prefix viewer
python -m pip install ".[test]"
~~~

Check the installation from any directory.

~~~sh
lsm doctor
lsm examples
lsm summary demo:power
lsm query demo:power --stability --brief
lsm query demo:power --point 0.5995347,0.95,0.014426229 --brief
lsm view
~~~

For a synthetic trial, start in a directory where you want to keep results. The configuration and checkpoint are created locally.

~~~sh
lsm init study.toml
lsm build study.toml --progress
lsm verify out/study.lsmap
lsm query out/study.lsmap --stability
lsm export out/study.lsmap
~~~

`lsm init` refuses to overwrite an existing file. Command-line paths resolve against the current directory. Inside TOML, model, checkpoint and output paths resolve against the configuration file. `--output`, `--checkpoint`, `--seed` and `--max-tokens` override configuration fields for a new build, stability query or search.

Use `lsm COMMAND --help` for options. Use `--text` for a terminal report, `--pretty` for indented JSON, or `--json` for machine output. Piped results default to JSON. Progress goes to stderr. `lsm inspect` reads the manifest. `lsm summary` validates the full map and reports verdict counts, numerical shares and the largest answers. See [agent integration](agents.md) for compact queries and the MCP server.

~~~sh
lsm compare demo:schedule demo:schedule-plain --field verdict --transitions --cross-profile
lsm compare demo:ratio-42 demo:ratio-71 --cross-profile --numeric
lsm export demo:power --include demo:power-fast -o power.html
~~~

Use `--cross-profile` only when intentionally comparing different seeds or inference conditions. A numeric comparison returns exact fractions in JSON. With `--field verdict --transitions`, a pass on the first map and a failure on the second contributes to `pass_to_fail`.

The viewer build creates `viewer/dist/index.html` and stages a copy for Python packaging. Use `python scripts/pack_viewer.py` from the checkout to build a standalone page and ZIP. The packaging script only accepts the [reviewed example catalog](../examples/catalog.json).

## Use llama.cpp

Use an activated virtual environment and a checkout of this project. The setup helper prints a plan by default. With `--install` it obtains the pinned llama.cpp revision, builds shared libraries, rebuilds the viewer using npm and installs the adapter. The default is CPU. For CUDA supply the compute architecture of your device, for example 89 on an RTX 4090.

~~~sh
python scripts/install_llama.py --cuda 89
python scripts/install_llama.py --cuda 89 --install
~~~

For CPU use `python scripts/install_llama.py --install`. You can reuse a clean pinned checkout with `--source DIR`, add `--existing-build DIR` to reuse compiled shared libraries, or skip the npm step with `--headless`. Set the runtime directory using the command printed at the end. Use a separate environment for each experimental build. On Windows, `scripts/lsm.ps1` runs the project .venv and uses `LSM_LLAMA_LIB` or the trusted local DLL folder `.local/runtime`.

Create a starter configuration for a compatible GGUF with a working thinking template. Replace its question and checker as needed. The default grid has 18 points, the output limit is 16,384 tokens and the time budget is 300 seconds. A budget stop produces a partial map.

~~~sh
lsm init reasoning.toml --model models/nanbeige.gguf --gpu-layers 99
lsm build reasoning.toml --progress
lsm status out/reasoning.lsmwork
~~~

Omit `--gpu-layers` for CPU. For the specific Qwen4 and Nanbeige study settings use the [Qwen4 guide](qwen4.md) or [long-run examples](long-runs.md).

### Manual build

Build the pinned shared libraries first. Linux example with an RTX 4090 and CUDA:

~~~sh
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout --detach 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S ../llama.cpp -B ../llama-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build ../llama-build --target llama -j 8
python -m pip install ".[gpu]" \
  -Ccmake.define.LSM_LLAMA_SOURCE="$(realpath ../llama.cpp)" \
  -Ccmake.define.LSM_LLAMA_BUILD="$(realpath ../llama-build)"
export LD_LIBRARY_PATH="$(realpath ../llama-build/bin):${LD_LIBRARY_PATH:-}"
~~~

Use a matching CUDA architecture for your GPU. For a CPU build omit CUDA options and set `gpu_layers = 0` and `kv = "f16"` in the configuration. Hardware and KV changes define a different profile.

On Windows, in a developer PowerShell with a compatible 64-bit llama.cpp build:

~~~powershell
$src = (Resolve-Path ..\llama.cpp).Path
$build = (Resolve-Path ..\llama-build).Path
$env:LSM_LLAMA_LIB = Join-Path $build "bin"
python -m pip install ".[gpu]" "-Ccmake.define.LSM_LLAMA_SOURCE=$src" "-Ccmake.define.LSM_LLAMA_BUILD=$build"
~~~

The library directory must contain the trusted DLLs for that exact build. Use `bin/Release` instead for a multi-configuration generator if necessary. Keep the corresponding CUDA runtime libraries resolvable. Do not mix a different engine DLL into the library search path.

Fetch verified weights only after checking their terms. The following command downloads about 2.8 GB. All files remain local.

~~~sh
python benchmarks/fetch.py models nanbeige
lsm calibrate
lsm build examples/nanbeige.toml
lsm view out/nanbeige.lsmap
~~~

## Configuration and recovery

TOML relative paths resolve against the configuration file. Use `temperature.range = [0.5, 1.5]`, `temperature.grid = [0.5, 1.0, 1.5]` or `temperature = 1.0`. The same conventions apply independently to the two thresholds.

For a greedy comparison on a discrete axis, try `temperature.grid = [0.0, 0.125, 0.5, 1.0, 2.0]`. For a wider dense interval use a positive lower bound, such as `temperature.range = [0.03125, 4.0]`. See [arithmetic restrictions](numerics.md).

Choose `mode = "strict"` for one sequence. For experimental multi-sequence execution, set `mode = "fast"` and `strategy = "level"` or `"frontier"` under `[generation]`. Put `parallel = 8` under `[model]`. The adapter reserves an extra sequence for the prompt. Never treat a fast map as a verified substitute for strict inference.

~~~sh
lsm build examples/nanbeige.toml --max-nodes 10
lsm resume out/nanbeige.lsmwork --max-nodes 8192
lsm resume out/nanbeige.lsmwork --resume-order prefix_order --max-nodes 16384
lsm stability examples/demo.toml --compact
lsm search examples/demo.toml
lsm benchmark examples/demo.toml
lsm compare examples/ratio-42.lsmap examples/ratio-71.lsmap --cross-profile
lsm compare examples/ratio-42.lsmap examples/ratio-71.lsmap --cross-profile --numeric
~~~

Use a fresh checkpoint directory for a fresh run. The two build commands above illustrate separate starts. The node limit is cumulative, and the time limit applies to the current invocation. Interrupting the CLI requests a stop at the next safe scheduler boundary. A terminated process can lose uncommitted work. Only resume a trusted work directory because its local manifest specifies model and output paths. Share a sanitized map instead.

A zero exit status indicates that an operation returned a valid result. Inspect `complete`, `unknown`, the reported reason and individual certificate statuses before using the result. Invalid arguments and failed verification return a nonzero status. Use `--json` for scripts. Diagnostics go to standard error. For CLI stability and verdict queries with a checkpoint, use a separate config and directory for each goal. Compact certificates are single-invocation queries. A compact stability run skips the configured checkpoint and adds `.stability` before the output extension unless you specify `-o`.

## Python API

~~~python
from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, Checker

engine = LlamaCpp("models/nanbeige.gguf")
domain = Domain((0.5, 1.5), (0.9, 1.0), (0.0, 0.1))
builder = MapBuilder(engine, domain, checker=Checker("integer", 84))
prompt = "Give only the integer. Six times fourteen equals"
token = builder.stability(prompt, seed=42, max_tokens=16, compact=True)
verdict = builder.search(prompt, seed=42, max_tokens=16, max_nodes=4096)
result = builder.build(prompt, seed=42, top_k=20, max_tokens=16,
                       max_nodes=4096, checkpoint="run.lsmwork")
result.save("example.lsmap")
loaded = SamplingMap.open("example.lsmap")
print(loaded.lookup(1.0, 0.95, 0.05))
print(loaded.stability(1.0, 0.95, 0.05))
~~~

In Python a tuple specifies an inclusive range, a list a grid and a number a fixed value. Values are rounded to binary32 before membership checks. A grid must be strictly increasing after rounding. No automatic chat template is inserted. Supply the actual formatted prompt. `examples/nanbeige.toml` shows the exact template used in the example family.

For exact grade-aware rejection, construct `MapBuilder(engine, domain, checker=Checker("integer", 84), prefix_pruning=True)` and call `search`. The result includes a verdict certificate. A saved partial map can contain that certificate in its manifest even when many alternate texts have never been generated.

Use `loaded.measures()` to compare coordinate counts with numeric widths. On explicit grids, `loaded.distribution(top_p=[1, 2, 1])` supplies relative weights for a three-value top-p axis. Other axes retain their default measures. The return values are exact fractions. In the viewer, pin an answer before selecting another point to compare their token sequences.
