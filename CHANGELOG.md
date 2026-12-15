# Changes

## 0.2.0 · Research preview

### Desktop viewer

- Keep the chosen color mode, camera and compatible coordinates when changing maps. Browse collections in filtered order.
- Choose both maps in one library dialog. Search with typo tolerance, filter by outcome, star maps and prioritize matching prompts.
- Browse with fixed-position arrows and jump to a result by clicking the map counter or pressing **G**. The Recent list keeps its order during navigation.
- Compare final outputs, full generations and token IDs side by side. Jump to the first difference, resize the inspector and step through point history.
- Filter by verdict and sort by share, length or ID. Verdict overlays distinguish gains and losses.
- Explore eight guided experiments from twelve measured maps. Start with HumanEval/76, trace a shared prefix across two long outputs, compare all 27 thinking settings or inspect paired RTX 4090 timings.
- Export selection metrics by default. Including full answer data requires an explicit choice.

### CLI and integrations

- New `doctor`, `examples`, `init` and `summary` commands. Run `lsm view` with no path to open the gallery.
- Terminal sessions show a readable report by default. **Use `--json` in automation**. Pipes still default to JSON. Use `--pretty` for indented JSON.
- New compact point lookups, coordinate pasting, progress reporting and directional verdict comparisons.
- Output checks protect checkpoint files. Compact stability queries use a separate default output. Benchmark runs skip checkpoint recording.
- Optional read-only MCP server, portable agent skill and a helper for building the pinned llama.cpp adapter.

The version 1 map format and sampling policy are unchanged. Existing HTML exports contain an older viewer. Open their original maps in the new viewer or export them again.

## 0.1.0

Initial research preview with binary32 partitions, offline queries, checkpoint recovery, replay, proof records and experimental CUDA traversal.
