# Experimental CUDA tree execution

Use this backend to measure whole-map acceleration over a fixed single-sequence reference. A successful comparison covers one particular input tree. It does not certify unseen prefixes. The normal engine and the normal CLI default remain strict. Inspect [the paired measurements](../research/batch-results.md) and [the numerical limitations](../research/negative-results.md) before choosing a profile.

## Separate engine builds

First follow [the llama.cpp instructions](quickstart.md#use-llamacpp) to build the unmodified b13171 engine and install the optional native adapter. Use a second clone and a fresh process for the experimental library. Run these commands from the project root on Linux with an RTX 4090.

~~~sh
git clone --local ../llama.cpp ../llama-tree
git -C ../llama-tree checkout --detach 88405c1afe4557e6e90e078650d94d61a3a568aa
python experiments/cuda/apply.py ../llama-tree --gqa
python experiments/cuda/reserve.py ../llama-tree
cmake -S ../llama-tree -B ../tree-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=ON
cmake --build ../tree-build --target llama -j 8
export LSM_LLAMA_LIB="$(realpath ../tree-build/bin)"
export LD_LIBRARY_PATH="$LSM_LLAMA_LIB:${LD_LIBRARY_PATH:-}"
lsm build examples/nanbeige-tree.toml --resume-if-exists
lsm verify out/nanbeige-tree.lsmap
lsm export out/nanbeige-tree.lsmap
~~~

For the Windows SM86 diagnostic, pass `--windows-sm86 --gqa` to the patch and `--windows` to the reservation script. Use architecture `86-real` and the same CUDA toolkit and CPU build options as the local reference. In a dynamic-backend build compile both `llama` and `ggml-cuda`. Put the matching runtime DLLs in the directory specified by `LSM_LLAMA_LIB` and add it to `PATH` before starting the process. The 4 GiB laptop trial used `parallel = 4`. Available memory depends on display and other application use.

Only load libraries built from trusted source. The directory cannot be supplied by a TOML file or a map. The binding checks the lab interface, requested features, CUDA visibility and linked library digests. The process must use one build at a time. Changing the engine or the preset invalidates a checkpoint. To return to the reference, use a fresh shell pointing at the unmodified libraries.

## Python

~~~python
from sampling_maps import CudaTree, Domain, MapBuilder

model = CudaTree("models/nanbeige.gguf", parallel=8, context=18432,
                 kernel="folded", reuse_prompt_slot=True)
builder = MapBuilder(model, Domain((0.5995, 0.6005), (0.94995, 0.95005), (0, 0.02)),
                     mode="fast", strategy="frontier", thinking=True)
prompt = model.render_chat("Write a Python function for interval scheduling.", thinking=True)
m = builder.build(prompt, 71, 20, 16384, anchor=(0.6, 0.95, 0),
                  checkpoint="out/branches.lsmwork", resume_if_exists=True,
                  record_heads=True, max_nodes=None, max_seconds=300)
m.save("out/branches.lsmap")
~~~

The example can return a partial map. Check `m.complete` and `m.counts[0]`. The checkpoint stores the remaining branches. An answer to a narrower stability question can be certified before the full map is finished.

| Option | Meaning |
|---|---|
| `paired` | Reuse activation reads for two output rows. Keep independent ordered sums for each query. |
| `grouped` | Also share KV reads among three query heads on the supported q4_0 attention geometry. |
| `folded` | Also compute the first three levels of each compatible key reduction within a lane. |
| `parallel` | Maximum number of live histories. Additional work remains queued. |
| `stream_width` | Number of rows to pass to each forward. Defaults to the live capacity. |
| `reuse_prompt_slot` | Let the first live history occupy the prompt slot. Retain the prompt at the start of every history. |
| `physical_kv_rows` | Optional reservation for the patched 44-layer q4_0 model. Must cover the actual prompt and the full requested output limit, rounded up to 256 positions. |

The shipped dense presets were evaluated on the Nanbeige4.3-3B Q4_K_M deployment. They require a separate native build. No tensor precision is changed. Unsupported operations retain their engine dispatch and can still be sensitive to batch shape. The model's logical context is independent of the optional physical reservation. On a different GGUF or shape, validate against a new control.

## Verification

Record the complete singleton prefix heads and the candidate heads in separate directories. In each, call the portable file `run.lsmap` and the matching working directory `run.lsmwork`. Run the following on a machine without model weights if desired.

~~~sh
python benchmarks/verify_tree_pair.py runs/single runs/candidate
~~~

The command checks file and checkpoint integrity, compares the complete label assignment, and walks both prefix trees in increasing token-ID order. It compares all edges, terminal histories and the ordered score bytes. It refuses to certify an incomplete pair. The digest in the output identifies the matched traversal. Private checkpoints contain prompt and score data.

## Qwen4

For the Qwen4-35B-A3B hybrid profile, whole-state retention is available without the CUDA patch. Use a fresh process with the unmodified engine and the [pinned split weights](qwen4.md). The measured state-copy trials use a single active sequence with additional retained states.

~~~python
from sampling_maps import LlamaCpp
model = LlamaCpp("models/qwen4_35b", context=18432, branch_slots=2, guarded_top_k=True)
~~~

Use `mode="fast"` in the builder and compare to a fresh singleton without retention. The [hybrid experiments](../research/state-results.md) show why a match in sampled tokens alone is insufficient. Work on simultaneous hybrid rows is tracked separately from the dense presets.
