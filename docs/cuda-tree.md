# Experimental CUDA tree execution

Use this backend to measure whole-map acceleration over a fixed single-sequence reference. A successful comparison covers one particular input tree. It does not certify unseen prefixes. The normal engine and the normal CLI default remain strict. Inspect [the paired measurements](../research/batch-results.md) and [the numerical limitations](../research/negative-results.md) before choosing a profile.

## Separate engine builds

First follow [the llama.cpp instructions](quickstart.md#use-llamacpp) to build the unmodified b13171 engine and install the optional native adapter. Use a second clone and a fresh process for the experimental library. Run these commands from the project root on Linux with an RTX 4090.

~~~sh
git clone --local ../llama.cpp ../llama-tree
git -C ../llama-tree checkout --detach 88405c1afe4557e6e90e078650d94d61a3a568aa
python experiments/cuda/tree.py ../llama-tree
cmake -S ../llama-tree -B ../tree-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=ON
cmake --build ../tree-build --target llama -j 8
export LSM_LLAMA_LIB="$(realpath ../tree-build/bin)"
export LD_LIBRARY_PATH="$LSM_LLAMA_LIB:${LD_LIBRARY_PATH:-}"
python -m pip install . -Ccmake.define.LSM_LLAMA_SOURCE="$(realpath ../llama-tree)" \
  -Ccmake.define.LSM_LLAMA_BUILD="$(realpath ../tree-build)" \
  -Ccmake.define.LSM_HYBRID_STREAMS=ON -Ccmake.define.LSM_CUDA_SHORTLIST=ON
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
| `adaptive` | Select the dense tile shape by the number of active columns and inner dimension, with folded attention on matching hardware. |
| `shared` | Stage query fragments in shared memory and process six grouped q4_0 heads together with explicit rounding at tile boundaries. Requires the dedicated long-context build. |
| `qwen4` | Use Qwen4-specific routed products, singleton router and BF16 projections, aligned sparse attention pools and singleton RMSNorm reduction order. |
| `qwen4-wide` | Preserve single-column expert fusion above eight rows and the vector scoring path for the sparse indexer. Also batch the router as channels and use the measured Qwen4 projection shapes. Requires the wide build. |
| `shortlist` | Optional guarded device readback for top-k 20. Ties, overflow and unsupported layouts retain the full-row path. |
| `parallel` | Maximum number of live histories. Additional work remains queued. |
| `stream_width` | Maximum rows per forward. The dense default is at most 64. The hybrid default is at most eight. |
| `reuse_prompt_slot` | Let the first live history occupy the prompt slot. Retain the prompt at the start of every history. |
| `physical_kv_rows` | Optional reservation for the patched 44-layer q4_0 model. With fixed storage, cover the prompt and full output limit rounded up to 256 positions. |

The shipped dense presets were evaluated on the Nanbeige4.3-3B Q4_K_M deployment. They require a separate native build. No tensor precision is changed. Unsupported operations retain their engine dispatch and can still be sensitive to batch shape. The model's logical context is independent of the optional physical reservation. On a different GGUF or shape, validate against a new control.

### Shared attention build

Use the Linux build instructions above with `python experiments/cuda/long_context.py ../llama-tree` in place of the combined installer. Build the matching adapter with `-Ccmake.define.LSM_CUDA_SHORTLIST=ON` and omit the hybrid flags. Choose `kernel="shared"` and q4_0 KV. This profile targets the 48-query, eight-KV-head, 128-element-head geometry on SM89. The additional library entry point identifies its rounding and scheduling choices. A different toolchain requires a fresh singleton comparison.

## Verification

Record the complete singleton prefix heads and the candidate heads in separate directories. In each, call the portable file `run.lsmap` and the matching working directory `run.lsmwork`. Run the following on a machine without model weights if desired.

~~~sh
python benchmarks/verify_tree_pair.py runs/single runs/candidate
~~~

The command checks file and checkpoint integrity, compares the complete label assignment, and walks both prefix trees in increasing token-ID order. It compares all edges, terminal histories and the ordered score bytes. It refuses to certify an incomplete pair. The digest in the output identifies the matched traversal. Private checkpoints contain prompt and score data.

## Qwen4

The combined Linux build above supports an experimental whole-state tree profile. See [the Qwen4 execution study](../research/qwen4-execution.md) for the numerical controls. Use the same template, input IDs, RNG profile, weights and generation limit in both runs. The following settings are for the experimental run.

~~~python
from sampling_maps import CudaTree, MapBuilder

model = CudaTree("models/qwen4_35b", kernel="qwen4", context=18432,
                 parallel=6, shortlist=True)
builder = MapBuilder(model, domain, mode="fast", strategy="frontier", thinking=True)
~~~

For the CLI use [the hybrid example](../examples/qwen4-tree.toml). The mapped GGUF architecture must be `qwen4exp`. The combined build uses up to eight simultaneous forward rows. The allocation depends on the number of lanes, context and live allocations on the same device. Keep the 0.90 allocation policy. A 24 GB card can reject a larger request.

An optional `pool_rows` sets a shared KV allocation for a maximum of 24 whole-state lanes. The row count must be divisible by 256, at least twice the logical context plus 256 and no greater than the ordinary reservation. At depth `d`, the scheduler limits live branches to the number that can fit even when charged the whole prompt plus `d` rows each. It reserves an additional copy of the original prompt and 256 spare rows. It retains excess work for later traversal. Set `stream_width` to control how these live histories are split into physical forwards. Changing the allocation is an experimental profile change.

### More than eight rows

Start from a new checkout and replace the installer command with `python experiments/cuda/tree.py ../llama-tree --wide`. Also pass `-Ccmake.define.LSM_HYBRID_WIDE=ON` when installing the Python adapter. The named wide profile requires the feature bit set by the final combined installer. An earlier diagnostic with only the higher capacity produced incorrect histories. The verified presets remain experimental on unobserved inputs. The capacity of a particular card depends on other allocations.

~~~python
model = CudaTree("models/qwen4_35b", kernel="qwen4-wide", context=18432,
                 parallel=15, stream_width=15, pool_rows=65536, shortlist=True)
~~~

The [Windows SM86 build](../experiments/cuda/README.md) uses `apply.py --windows-sm86 --gqa` and `reserve.py --windows` on a separate clean checkout. The combined Linux installer and hybrid presets are outside that diagnostic.

For the Qwen4-35B-A3B hybrid profile, whole-state retention is available without the CUDA patch. Use a fresh process with the unmodified engine and the [pinned split weights](qwen4.md). The measured state-copy trials use a single active sequence with additional retained states.

~~~python
from sampling_maps import LlamaCpp
model = LlamaCpp("models/qwen4_35b", context=18432, branch_slots=2, guarded_top_k=True)
~~~

To keep fork states in host RAM use `fork_mib=4096` in place of `branch_slots`. This policy serializes whole hybrid states at forks, compares the bytes on each restore and falls back to replay when no eligible state is available. The retained byte limit covers saved states and verification scratch. It excludes model weights, process memory and the working map. Use the same fast-mode controls as for retained device states.

Use `mode="fast"` in the builder and compare to a fresh singleton without retention. The [hybrid experiments](../research/state-results.md) show why a match in sampled tokens alone is insufficient. Work on simultaneous hybrid rows is tracked separately from the dense presets.

## Growing dense histories

When most histories end before a long generation cap, reserving a full KV cache in every lane wastes device memory. For a dense q4_0 model on the combined build try

~~~python
model = CudaTree("models/nanbeige.gguf", kernel="adaptive", context=18432,
                 parallel=48, physical_kv_rows=2048, reuse_prompt_slot=True,
                 grow_cache=True, growth_mib=12288, shortlist=True)
~~~

The prompt must fit the first reservation. Reserve at least two full logical contexts in aggregate. For a new decode position that no longer fits, double the rows per lane up to the requested prompt and output budget rounded to 256. Reduce lane capacity to stay within the initial total number of rows. The model weights stay resident. The scheduler retains deferred work. Start a fresh backend for a new build after the layout has changed.

With positive `growth_mib`, the adapter can temporarily save the active attention streams in host RAM. This bounded in-memory transfer is specific to the pinned sequence-state format. It checks the source header, cell counts and empty trailing descriptors, then re-serializes and compares every transferred state. If there are insufficient host resources, more active histories than destination lanes or a failed check, it repeats the prompt and replays the required histories. A zero transfer budget always uses replay. Checkpoint files remain independent of native KV snapshots.

On the [115 test](../research/data/compute/trials/resize115.json), two changes restored 20 active states in total without a replay. The observed device peak fell from 18.64 to 8.13 GiB. Map construction rose from 66.96 to 73.00 seconds. The transient state buffer and verification scratch occupied up to 1,557,523,140 bytes. A periodic RSS sample can miss that allocation. Recent builds additionally report the process lifetime high-water mark, which can include earlier work in a long-lived Python process.

With prompt slot reclamation, `parallel` may reach 128 while `stream_width` stays at or below 64. At a full frontier `deferred_mib` lets the executor preserve parents of children that remain queued. This budget covers serialized data, saved token IDs and one readback buffer. A layout change clears those temporary entries. For a fixed allocation, replay remains available if an entry is absent, evicted or fails verification. Count memory used by the rest of the process separately.
