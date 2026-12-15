# Architecture

The C++ library owns floating-point arithmetic, threshold partitioning, interval classification, geometry, the spatial index and the optional llama.cpp binding. Python owns orchestration, experiment logic, SQLite persistence and the high-level file API. Browser code uses the same ordinal interval predicates in a freestanding WebAssembly module.

## Numerical core

- `ParameterDomain` exposes ordinal coordinates for dense axes and irregular grids. `Count` implements checked arithmetic on four 32-bit limbs. The native index verifies disjointness and builds a median-split bounding volume hierarchy.
- `NumericEnvironment` checks the current floating-point mode. Scalar function scans are immutable, process-local values. The code does not share model or RNG state globally.
- `SamplerPolicy` exposes direct selection and RNG draws. `IntervalSolver` returns the complete partition for a single ordered score head or fails without committing any child. `GridControl` is a separate materialized baseline for small finite domains.
- The llama.cpp binding owns model, context, batch and sampler handles with RAII. Engine registration is initialized once per process. Isolate different engine builds in separate processes.

## Prefix traversal

`MapBuilder` owns the current query. A node has a stable numeric ID, a parent, generated token IDs, a set of regions and an optional terminal answer. The next head is requested once for each visited prefix. The scheduler supports depth first, increasing depth, deepest active level, decreasing numeric volume, increasing distance and depth-first branch and bound. Increasing depth and deepest level can batch independent histories in fast mode.

Checkpoints store changed rows and the state record in one transaction at 1,000 processed nodes or 30 seconds, whichever comes first, checked between model calls. The initial root and graceful stop also commit. SQLite uses a single writer, WAL and full synchronization. A failed prefix split retains its original area. Budget checks are cooperative and can be exceeded during one model evaluation, classification, serialization or validation. A hard wall-time limiter must surround a rented job.

`PrefixCache` optionally stores the ordered top-k at previously evaluated full prefixes. Cache keys include the model identity, prompt hash, top-k and complete generated sequence. The cache is safe across seeds and domains only for a deterministic head provider. Its in-memory LRU limit is approximate. Disk storage is optional and contains original scores. Cache hits can save an oracle call but can still require KV replay on the next miss. Measure that cost.

For long runs, [record the heads inside the prefix tree](replay.md). A transaction persists each score row together with its split. `ReusedHeads` follows a path of edge IDs into a source tree and can fall back to a live model. `replay` computes the region of applicability of known terminal labels on a new domain offline.

## Backends

The [Qwen4 profile](qwen4.md) verifies every numbered part of a split model. The same file-set identity is used for model-backed resume, vocabulary-only snapshots and persistent head reuse.

Two optional state policies are restricted to `mode="fast"`. They cannot be combined with each other, device-side candidate selection or parallel-sequence inference.

- Set `snapshot_mib` on a single-path attention model to store a bounded list of serialized KV states in host RAM. The minimum savings for restoration is controlled by `snapshot_min_tokens` (default 32). `snapshot_verify` defaults to true and compares the entire serialized state after loading. The entries are private to a prompt and are dropped on the next preparation.
- Set `branch_slots` on a hybrid or recurrent model to reserve one to eight extra sequence slots. A branch point with at least two active children can copy the entire active sequence before either child advances. Preserve occupied slots and skip an additional save if no free slot remains. A later branch can restore only a saved history that matches its entire initial segment. A miss reconstructs state from the prompt and clears the pool. Reusing an occupied slot changed 33 of 71 heads on one CPU test. Skipping the overwrite passed that case. Treat this option as a numerical experiment.

The [verification plan](head-audit.md) revisits all recorded strict prefixes. It deliberately rejects fast checkpoints and replay caches as independent reference providers.

The experimental attention backend also offers `stream_kv=True` with a fixed parallel capacity. This uses one isolated KV stream per live branch plus the prompt slot. `stream_width` limits the number of simultaneous rows independently of the stream count. At a fork the first child can retain its parent's physical state. The remaining children receive whole-stream copies. Once all copies are scheduled, the adapter appends one new token per active row in physical stream order and restores logical result order. It falls back to history-based recovery when a requested parent was absent from the last batch. This can involve substantial replay for frontiers wider than memory permits.

With `reuse_prompt_slot=True` the first branch keeps the original prompt's physical slot. On a restart the scheduler finds the longest surviving exact prefix in any stream. It schedules all required whole-state clones before truncating a source. The missing suffixes are replayed in groups of contiguous lanes at identical positions.

`guarded_top_k=True` uses an in-memory heap and a guard candidate. If any top score ties another or the cutoff ties the guard, selection restarts using the entire original host sampler. This is separate from the device sampler. Both the stream and guarded policies currently require `mode="fast"`. See [the numerical experiment](../research/batch-protocol.md).

The default strict build uses depth first, and the default verdict search uses bounded DFS. Select `strategy="nearest"` for global distance priority. The experimental fast build uses the deepest active level by default. A strict map may resume with `resume_order="prefix_order"` to keep adjacent histories together. Every resumed attempt must still pass the original identity check.

Prefix grading is opt-in. Set `prefix_pruning=True` in the builder or `prefix_pruning = true` under `[generation]` in TOML. Only discard a node when its definite grade equals the anchor's. The answer remains unknown, even when a verdict is proven. A backend must supply an immutable text prefix. See [checker exclusions](../research/proofs.md#5-checker-specific-exclusions).

Implement `ModelBackend` with these operations:

| Method | Contract |
|---|---|
| `prepare(prompt, top_k, max_tokens)` | Tokenize, reset state and return a reproducible JSON-compatible identity. Include every factor that can alter scores. |
| `head(prefix)` | Return ordered, distinct native token IDs and their corresponding binary32 scores before the three changing filters. |
| `eog(token)` | Return the exact terminal predicate used by the control. |
| `decode(ids)` | Decode a full answer for display, omitting terminal EOG. |
| `batch(prefixes)` | Optional. Return one head per complete history in input order. |
| `advance_rows(parents, last_tokens, depth)` | Optional. Each parent is a zero-based result index from the immediately preceding batch. Return children at one depth in input order. |
| `reference(...)` | Override the generic direct scalar control with the backend's native independent sampler where compatible. |

History-dependent deterministic edits may be applied before the head only when the exact edited head is supplied to all decisions and controls. A text-only remote API cannot provide this interface. The optional Transformers provider uses local safetensors, full-prefix eager inference, CPU stable sorting with ID tie order and the explicit sampling policy. It provides no guarantee about other libraries' default samplers.

## KV behavior and resources

The single-sequence adapter retains an active path and rewinds to the common prefix. Missing suffixes are replayed one token at a time. Full prompt replay handles unsupported partial removal in single-sequence mode. Hybrid and recurrent networks cannot request multiple slots. For multi-sequence decoding, sequence zero retains the prompt and the other slots copy matching parent state. Missing suffixes can be batched. The numerical effect of this change is measured separately.

Single-device monitoring uses NVML when installed, otherwise a coarse pre/post loading check with nvidia-smi where available. The limit defaults to 90% of space free at model load, allowing for existing usage. `auto_batch=True` can shrink the requested multi-sequence capacity when context initialization fails or the initial budget is exceeded. It never silently changes KV precision or weight placement. Limits are not a device allocation sandbox. Use explicit GPU reservation on a shared host.

## Viewer

The library reads file previews in a worker and caches them by File identity. It normalizes searchable fields once per entry. A bounded edit distance allows transpositions while keeping numeric filters exact. The dialog renders a window of rows for collections larger than 80 maps. A separate on-demand pass checks answer-block hashes and extracts grade counts and the longest response. It discards text and IDs after counting. This pass skips maps whose answer blocks exceed 32 MiB in aggregate. Main and comparison selections are both read before either is applied.

A worker decodes and hashes blocks, checks coverage with BigInt and builds a WebAssembly spatial index. Main-thread selection uses the full index even when rendering cannot resolve microscopic intervals. Three.js displays instanced axis-aligned volumes. CPU canvas code draws slices. The 1D table gives inclusive binary32 endpoints. A file can be viewed offline with no backend. Rebuild the generated WebAssembly module with Zig 0.14.1 by running `node scripts/wasm.mjs` in the viewer directory.

The boundary inspector magnifies a slice around a reference and its closest observed change. It crops by cell indices while keeping distances normalized by the original domain. A third changed coordinate can place the two markers on different slices. Only the marker matching the current fixed coordinate is drawn. The reference and change buttons always select the complete original triples.

Open the map name to inspect its recorded traversal. If the stored per-depth counts sum to the visited prefix total, the chart shows the peak parallel width across generated positions. Use the cursor or arrow keys for the exact count at one depth. Changing batch capacity recomputes the number of level-order rounds under the [unit-cost model](../research/batch-protocol.md). It never alters map data or estimates hardware time. An extracted window can retain its parent's traversal statistics and is labeled accordingly.
