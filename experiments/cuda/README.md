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
| 8–12 (bit positions) | Optional fixed number of columns per tile, encoded as `pack << 8` |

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
