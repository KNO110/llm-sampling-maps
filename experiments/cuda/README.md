# Fixed-order CUDA experiment

This is a research build for a dedicated Linux SM89 worker. Keep the official singleton libraries and the experimental libraries in separate directories and processes. The default package does not load a lab build automatically. The source transformations target llama.cpp b13171 exactly. The resulting tree includes the original MIT notices.

## Build

Start with the exact engine checkout and the optional adapter described in [the quickstart](../../docs/quickstart.md). Use a disposable clone. The patch checks the revision, checks for pre-existing edits to target files, and writes the digest of each modified file into `.lsm-lab.json`. Build the same architecture and CUDA flags for both libraries.

~~~sh
git clone --local llama llama-lab
python experiments/cuda/apply.py llama-lab
cmake -S llama-lab -B cuda-lab -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=ON
cmake --build cuda-lab --target llama -j 10
~~~

`--windows-sm86` generates a separate Windows diagnostic for the 3050 Laptop. Use its own CUDA 12.9 toolchain, model controls and library hashes. The tests do not compare logits between devices or different operating systems.

## Profiles

Set `LD_LIBRARY_PATH` before starting Python. Confirm the shared objects resolved with `ldd` on the adapter. A zero flag keeps the original decode dispatch in the experimental binary. Negative one selects the ordinary library and does not request any symbols from the patch. All modified runs remain experimental. The profile includes the library digests, selected flags, stream capacity, microbatch width and top-k policy. Do not mix profiles in a checkpoint. Start a fresh context for each intervention so CUDA graph reuse cannot preserve the preceding choice.

| Integer bit | Effect |
|---:|---|
| 1 | Dense quantized matrix-vector products over several independent prefix columns using the singleton reduction layout |
| 2 | Determine the vector attention split count using one sequence for equal-length single queries |
| 4 | When bit 1 is active, assign each output row to one warp and accumulate four separate partial sums per lane |
| 8, 16, 24 | With the optional `--gqa` build, process two, three or six query heads per shared KV head tile |
| 32 | Process two output rows per block, reusing activation reads when the row count is even |
| 64 | Center signed six-bit weights before the loop over columns |
| 128 | Repack Q4_K activation fragments and integer sums into transient memory |
| 8–12 (bit positions) | Optional fixed number of columns per tile, encoded as `pack << 8` |
| 8192 | Process four rows per block where the row count is divisible by four and the column tile has at most eight entries |
| 16384 | Try the four-lane Q4_0 key reduction on a grouped-attention build |

The first two bits together give 3. Packs may be 1, 2, 3, 4, 6, 8, 12 or 16. Zero uses a width-dependent tile. The implementation delegates unhandled operations and single-column forwards to the upstream path. It leaves prompt processing in the original dispatch. The Qwen4 observer is activated separately by `routes.py`, which never enables the dense experiment.

## Reproduction

Run from the measurement directory. `STOP` is an absolute Unix deadline. Use a shell timeout on the whole job as a second bound. The projection control requires no model. Other examples use private outputs of the [programming](../../research/code-holdout-protocol.md) and [long-context](../../research/thinking-protocol.md) runs. Use fresh output names on repetition.

~~~sh
export LD_LIBRARY_PATH="$PWD/build/bin"
bash experiments/profile_decode.sh runs/profile "$STOP"
python experiments/stream_probe.py runs/stock.jsonl runs/probe.bin \
  --width 12 --steps 6 --baseline --guarded
python experiments/stream_probe.py runs/serial.jsonl runs/probe.bin \
  --width 12 --steps 6 --microbatch 1 --guarded
python experiments/stream_map.py nan-he4 runs/refhe4 --until "$STOP" --warmup

export LD_LIBRARY_PATH="$PWD/cuda-lab/bin"
python experiments/stream_probe.py runs/lab.jsonl runs/probe.bin \
  --width 12 --steps 6 --modes 0 1 2 3 259 1027 2051 3075 --guarded --fresh
python experiments/cuda/projection.py runs/projection.jsonl --until "$STOP"
python experiments/steady_stream.py runs/width.jsonl --until "$STOP" --early
python experiments/routes.py runs/routes.jsonl --until "$STOP"
python experiments/stream_map.py nan-he4 runs/batchhe4 --reference runs/refhe4 \
  --width 7 --flags 3 --guarded --until "$STOP" --warmup
~~~

`stream_probe.py` reproduces fixed parent permutations and token inputs using a fresh sorted-trie control. `steady_stream.py` gives every lane the same known input history to isolate batching across attention lengths. Neither advances the main end-to-end objective by itself. `stream_map.py` generates new paths with independent checkpoints. It records full map times and compares every visited head when a recorded singleton tree is supplied. The older finite grids have no recorded heads. For those, first run a fresh singleton control with recording, then pass the new control directory with `--reference`.

## Arithmetic

In the tested 128-thread SM89 reference for the four supported weight types, let q be the number of threads covering a quantized block. Lane t receives block indices floor(t/q) + i(128/q) in increasing i. The new implementation gives each independent output column exactly this index sequence and calls the same block dot primitive. All four warp partials are combined in the original order at a fixed lane. Lane zero uses the same final warp shuffle reduction. The alternate implementation computes four independent partials before combining them with round-to-nearest addition.

The reduction argument assumes identical quantized inputs, effective floating-point instructions and initial states. It does not cover changes to instruction contraction, activation fusion, KV layout, attention reduction, operand scaling or unrelated operations in the graph. Those obligations are why we keep independent prefix comparisons and separate experimental metadata.

### Additional variants

For Q6_K, a packed byte contains an unsigned code u in [0,63]. We need the signed byte representing u − 32. Add 96 in each byte and flip bit seven. No byte can exceed 159 before the flip, so a four-byte add has no cross-byte carry. For u below 32 the result represents a negative number, and for u at least 32 the result lies in [0,31]. Integer products and partial sums fit in int32. This removes the constant correction dot product inside the column loop while preserving the original per-lane scale operations. The two-row kernel shares activation reads and keeps two independent reductions. Bit 64 takes priority on Q6_K and bit 32 takes priority over bit 4 on even row counts.

To try the grouped attention variant, use a second checkout and add `--gqa` to the patch command. It modifies the vector kernel for dimension 128, q4_0 keys and values, 48 query heads, eight KV heads and one query per sequence. Heads in a tile refer to the same KV rows and mask. Each has a separate query, softmax maximum, denominator and result. The host chooses the split using the original kernel's occupancy before reducing the number of thread blocks for the grouped launch. Unsupported biases, indexed KV rows, attention sinks and softcaps bypass grouping.

The four-lane key reduction is specialized to the same shapes and one, two or three query heads per tile. The original 32 lanes sum contributions in pairs with XOR distances 16, 8, 4, 2 and 1. Lane a in the smaller group gathers contributions a, a+4, …, a+28, evaluates the first three levels locally and performs the last two levels with shuffles. A permutation returns one unnormalized score per key to its original lane before the softmax. Grouping the query heads and reorganizing the key reduction are independently selectable.

The repacking experiment reuses precomputed sums of two sets of eight signed activation bytes. It retains the dot products in int32 and converts to binary32 before applying the original two scale factors. The order of contracted floating-point operations matters. See [the failed first version](../../research/negative-results.md#reordering-the-activation-fragments).

### Physical KV allocation

For the optional 44-layer Nanbeige capacity test, apply `python experiments/cuda/reserve.py llama-lab` **after** the CUDA patch in a separate clone and rebuild the engine. With `--compact`, the caller rounds the input count plus the entire generation limit upward to a multiple of 256. The modified constructor reserves exactly that many cells per stream. It keeps the original logical context, prefill, token limit, positional encoding and cache type. The caller checks the actual reservation and verifies that the prepared prompt and the full limit fit. The test only allows non-unified q4_0 KV buffers without a sliding window. An unexpected model or capacity fails closed.

With `--reclaim`, the prompt's stream becomes the first live lane. A request at the root truncates that lane to the prompt before reuse. An unrelated history can always obtain its prompt from the first lane. A whole state is copied before truncation. These options reduce the reservation and do not assume future termination at a particular output length. Always compare against a full independent control.

### Hybrid and compact score builds

The dense CLI uses only the main patch and the optional physical reservation. Additional laboratory variants use separate clones. Apply all desired source transformations once before configuration.

* For whole-state Qwen4 rows use `hybrid.py` after the main patch, followed optionally by `align_pools.py`. Build the adapter with `-DLSM_HYBRID_STREAMS=ON`. The latter geometry is valid only for equal-depth text branches with the same number of complete pools. It changes how the supported row-list length is calculated. Always use the matching mask kernel for this intervention. [Hypotheses and proof](../../research/qwen4-execution.md)
* For the Linux CUDA candidate transfer study apply `shortlist.py` last and build the adapter with `-DLSM_CUDA_SHORTLIST=ON`. This requires the directly linked, single-device CUDA backend. The test explicitly requests compact output through the adapter. Normal calls retain their original raw score extraction.
* Use the same source and build directories when compiling the adapter. Run `test_scores.py` in a fresh process for the CUDA candidate probe. In the combined package build, `shortlist=True` enables guarded readback for top-k 20.

Additional flag values are 32768 for shape selection, 65536 for routed projections using independent samples, 131072 for separate floating-point router columns, 262144 for warp-based sparse-attention ranking, 524288 for the singleton BF16 path and 8388608 for the fused normalization and rotary geometry. The reference build uses no flags.

### Reproducing the later trials

The [combined installer](tree.py) starts from a clean checkout, applies the dense, reservation, hybrid, aligned-pool, BF16, rotary and compact-output changes and records SHA-256 digests in `.lsm-tree.json`. Build the [experimental adapter](../../docs/cuda-tree.md) against that checkout. The named profiles `adaptive` and `qwen4` select 49203 and 9371683 respectively. `stream_map.py --preset` invokes the Python API. The earlier measurements use a separate lab adapter and record that identity.

Use independent checkouts for each change of arithmetic. The following variants are research probes.

* After the combined installer, `whole_batch.py` extends the sample grid up to 24 and requires `-DLSM_HYBRID_WIDE=ON`. The [first test beyond eight](../../research/data/compute/trials/all15q129.json) failed. A completed output file alone does not establish equality. `route_channels.py` subsequently adds a switch (536870912) for a single MMVF launch across the activation columns.
* For the dense loop ablations apply `apply.py --gqa`, `reserve.py`, `shortlist.py`, `lean.py` and `striped.py`, in that order. The striped reduction has bit 1048576. `values.py` adds exponent-based and signed-byte unpacking at 2097152 and 4194304. `ordering.py` adds the isolated unroll and FMA variants at bits 24 through 28. Compare with `steady_stream.py` before using any variant on a map.
* `shapes.py` measures projections with the dimensions seen in the split Qwen4 GGUF. Shapes, repeated launches, single-column comparison and changed output words are present in each JSONL record. A matrix-level speed ratio is unsuitable for a map-level claim.

### Prefix storage

For incremental step APIs, live Python histories use 64-token chunks. Each new token copies at most one tail and may reference immutable preceding chunks. External callbacks, model reloads and final answers receive complete token tuples. An archived node still stores its parent ID, token, length and checksum. The [path extension benchmark](../../research/data/compute/paths42.jsonl) checks every terminal ID sequence. Its timings exclude inference and storage and must remain separate from the construction comparison.

### Late attention experiments

Use [the long-context installer](long_context.py) on a separate clean checkout. It combines the shortened key loop, value conversion, explicit first contraction, peeled loop, shared query table and occupancy experiment. It does not enable any of the hybrid routing changes. [The timing register](../../research/run-table.md) includes the complete-map results.

For a synthetic comparison build the standalone probe against the pinned headers and link the selected release libraries. The first three arguments are the visible KV length, number of histories and launches per timing group. Each process constructs independent singleton results for every lane. The fourth and following arguments identify the tested dispatches. Use a fresh backend per dispatch. Run the stock probe with flag 0 and compare the control checks across builds.

~~~sh
g++ -std=c++20 -O3 -ffp-contract=off -I ../llama-tree/ggml/include \
  -L ../tree-build/bin experiments/cuda/attention_bench.cpp \
  -lggml-cuda -lggml-base -lggml -ldl -o attention_bench
LD_LIBRARY_PATH=../tree-build/bin ./attention_bench 16441 21 32 33603643
~~~

For the hybrid wide profile, `tree.py --wide` applies the capacity, broadcast, expert fusion and shape changes together. The original 12-lane extended box exposed a discrepancy after the sparse indexer became selective. Use the independent comparator for every map. Preserve all failed trials when testing `qsa_selection.py`.

### Candidate transfer rule

The device partitions one row into 32 disjoint stripes, takes their maxima and uses the 21st largest maximum as a threshold. The 21 winning stripes contain 21 distinct entries at or above the threshold. Thus no element below it can belong to the top 21. Keep every element at or above that threshold. Integer keys order the finite binary32 bit patterns, including subnormal scores. Both signs of zero receive one key.

If a packet would overflow, a nonfinite value appears, fewer than 21 scores arrive, or any of the first 20 scores ties a neighbor including the guard, copy the complete original batch and apply the original host sampler. Otherwise the first 20 scores have a unique order, independent of packet insertion order. The proof presumes a complete disjoint stripe partition, correct device indexing, no unsynchronized producer and matching input bits. The [delegate-based GPU selection literature](https://doi.org/10.1145/3458817.3476141) includes antecedents of this rule. Here the guard also preserves the engine-specific tie order through fallback.

The GPU candidate step includes synchronization and a CPU sort of the compact row. In these trials that cost is charged inside decode. Comparing only the lower standalone host selection counter would overstate the benefit.
