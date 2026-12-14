# Quickstart

## Open a map

Double-click the standalone viewer HTML file, then choose **Open map** or drop an `.lsmap` file on the page. A current browser with WebAssembly is required. WebGL2 enables the 3D view. Slices and the table work without it. The standalone file contains its fonts, scripts, decompressor, index and an example. It does not need a model, Python, an inference GPU or a network connection.

After building the viewer and installing the Python package, run `python scripts/pack_viewer.py` from the repository root to produce a local `dist/llm-sampling-maps.html` and a ZIP with both example seeds, a short guide, notices and checksums. The packaging script uses an explicit allowlist. It never searches private experiment directories.

The bundled example is a measured Nanbeige4.3-3B response map for a short arithmetic prompt. At (1, 0.95, 0.05), seed 71, the model answered 540. The requested number of additional liters is 54 / 0.30 − 54 = 126. Use **Nearest change** to move to a witness. **Change coordinates** lists the witness and zero-based token position. The example was selected after observing the outputs. It illustrates the interface, not expected model accuracy.

- Drag to rotate, scroll to zoom, right-drag to pan and click a visible surface to select a point. Use **Clip** to expose interior regions.
- **2D** fixes one axis and uses the other two. **1D** lists every contiguous run on the chosen axis, including one-value intervals invisible at the current display resolution.
- **Numeric** uses the actual parameter values. **Bit index** assigns equal widths to consecutive representable coordinates or grid entries. The exact lookup is independent of the display scale.
- The share column uses numeric rounding-cell widths for dense axes and uniform point weights for explicit grids. The bottom status shows the exact coordinate count. Unknown regions remain explicit.
- **Compare** opens a second file with matching axes. Inspect the active sequences and first difference. For meaningful comparisons use the same token vocabulary. **Export** downloads JSON for the current selection.

## Build and install

Use Python 3.10 or later, a C++20 compiler and CMake 3.20 or later. To build the offline viewer from source use Node.js 24 and npm. From the repository root in an activated virtual environment:

~~~sh
npm ci --prefix viewer
npm run build --prefix viewer
python -m pip install ".[test]"
lsm build examples/demo.toml
lsm inspect out/demo.lsmap
lsm verify out/demo.lsmap
lsm query out/demo.lsmap --temperature 1 --top-p 0.95 --min-p 0.05
lsm query out/demo.lsmap --stability
lsm export out/demo.lsmap --format html
~~~

The viewer build creates `viewer/dist/index.html` and stages a copy for Python packaging. Rebuild before packaging when the frontend changes. Omitting npm produces a headless installation. The standard wheel includes the numerical core and offline tools. The llama.cpp adapter is optional and links to a local shared-library build.

To pack several saved maps into one standalone local file, run `lsm export examples/ratio-71.lsmap --include examples/ratio-42.lsmap --output out/collection.html`. The viewer also accepts a multiple-file selection or drag and drop. Use the arrow keys in a numeric field to step through adjacent recorded values. Embedded files include the full map contents. Review them before sharing.

Choose **Library** when several maps are open. Search by model, task, filename or seed. Filter by coverage, arithmetic mode or thinking mode. **Same axes** selects maps with the active coordinate sets. The comparison icon opens an overlay on those coordinates. Check model, prompt, seed and arithmetic metadata before interpreting differences.

The library reads just the header, directory and manifest of each file in a worker. It verifies checksums of the directory and manifest. Opening a map also verifies the answer blocks, regions and geometric coverage. A preview is not a full integrity check. Individual files and grouped HTML exports remain self-contained.

For comparison overlays, use **Display → Compare by** to choose token IDs, final text or verdict. Token comparison in the browser requires a matching model hash or two built-in synthetic providers. Verdict overlays require matching checker metadata. Unknown and ungraded values stay separate from a known change. In the CLI use `lsm compare first.lsmap second.lsmap --field final_text --cross-profile`. The available fields are `token`, `final_text` and `verdict`. Omit `--cross-profile` when you expect otherwise identical run conditions. Use `--numeric` for geometric fractions.

The synthetic demonstration has 270 points. A small explicit temperature grid avoids the wide-domain exponential scan. Use a single Python process for repeated expensive runs. Each process that needs certified intervals performs its own numerical calibration.

For a Windows checkout with a project virtual environment, `./scripts/lsm.ps1` invokes that environment's CLI. It accepts a preconfigured `LSM_LLAMA_LIB` or the local trusted DLL directory `.local/runtime`. The [small GPU example](../examples/local.toml) offloads 12 layers and uses a 512-token context.

## Use llama.cpp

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

Choose `mode = "strict"` for one sequence. For experimental multi-sequence execution set `mode = "fast"`, `strategy = "level"` or `"frontier"` and `parallel = 8` in the model section. The adapter reserves an extra sequence for the prompt. Never treat a fast map as a verified substitute for strict inference.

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

A zero exit status indicates that an operation returned a valid result. Inspect `complete`, `unknown`, the reported reason and individual certificate statuses before using the result. Invalid arguments and failed verification return a nonzero status. Output is JSON, diagnostics go to standard error. For CLI stability and verdict queries with a checkpoint, use a separate config and directory for each goal. Compact certificates are single-invocation queries.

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
