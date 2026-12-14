# Expand a map from saved candidate scores

Use this when a finite grid is already worth running and a finer analysis may follow. Keep a private working directory. A portable map contains answers and regions. Replaying a different domain requires the corresponding ordered scores at the nonterminal prefixes.

## Example without a model

Run these commands from the repository root with a fresh `out/recording.lsmwork` directory name.

~~~sh
lsm build examples/recording.toml
lsm replay out/recording.lsmwork --domain examples/finer.toml --output out/known.lsmap
lsm build examples/finer.toml --reuse out/recording.lsmwork
lsm compare out/known.lsmap out/finer.lsmap
~~~

`--record-heads` enables recording for a CLI calculation with a checkpoint. Alternatively, set `record_heads = true` under `[generation]`. The setting persists across resume. Recording is opt-in. The database can contain the input, score bits and private model output. In fast mode, recorded heads are for numerical audits only. Both forms of reuse reject experimental recordings.

The example starts with 27 settings. It expands onto 45. With the specified synthetic generator and seed, 36 receive a complete answer offline. The last build requests missing heads from the original provider. The comparison must find no differences where both maps have labels.

~~~python
from sampling_maps import Domain, MapBuilder, ReusedHeads, Synthetic, replay

target = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])
source = "out/recording.lsmwork"
known = replay(source, target)
print(known.summary())

with ReusedHeads(Synthetic(4), source) as engine:
    full = MapBuilder(engine, target).build("Test", seed=42, top_k=20, max_tokens=16)
    print(engine.stats())
print(known.compare(full))
~~~

## Offline replay

The reader opens one committed SQLite snapshot. Each internal source node supplies the IDs and exact binary32 scores of the ordered top-k head before filtering. The reader verifies row checksums, model-independent sampler identity, the native binary digest, certificates used by the source and draw-stream digest. The new domain can require additional scalar function scans. Use the same numerical environment as the original run.

The algorithm propagates parameter sets through the recorded tree. It revisits a source head only when at least one target coordinate reaches the corresponding prefix. It assigns the saved terminal label if the entire path is present. A missing edge, an unfinished prefix or a refused split contributes an explicit unknown region. A newly seen final token also stays unknown if the recorded answer and stop information are missing. There is no model request, tokenization or evaluation of a candidate program.

For a **complete** source with no solver refusals, every point in the new domain whose answer equals a recorded sequence receives a label. This includes disconnected parameter regions that give the same answer. The method cannot provide the unseen continuations from a finite grid. See the [proof](../research/replay.md).

The output uses the target domain's spans. `--domain` reads only the TOML domain section. Omitting it replays the source domain. A supplied `--anchor` must be a member of the new domain. If the original anchor is outside and none is supplied, the map takes the normal default anchor for the new axes. No old distance certificate is carried over.

## Filling missing branches

`ReusedHeads` opens the source read-only and wraps a live strict provider. A lookup follows a complete path of token edges. Scores are used only with a matching prompt hash, model profile and top-k. A provider must explicitly declare length invariance to reuse a head under a different output cap. The pinned llama.cpp implementation fixes the context size when it creates the engine. A new cap must still fit.

A different seed changes subsequent sampling. The provider is independent of the sampler's RNG. It can reuse any head reached by the same tokens. Every target draw and every target grade is computed again.

The GPU still performs model setup and prompt prefill. A score hit makes no forward pass. A miss after one or more hits can require restoration of the entire token path. Check `last_backend.reused_heads`, `new_heads`, `decode_tokens`, `replayed_tokens` and wall time before claiming savings. An all-hit offline replay is usually simpler.

## Storage

The database stores one row per successfully classified internal node, in the same transaction as the corresponding split. Each head payload costs exactly $8K$ bytes, followed by a 32-byte integrity digest, indices and database overhead. Node edges store one token plus a parent ID. Internal nodes do not contain concatenated token arrays. For K = 20, a million head payloads occupy 160 MB before integrity, index and tree costs.

Recording reuses the ordinary checkpoint budget. A full record of every head can eventually cost more disk space than the portable result. Set a disk reserve, monitor ongoing work and keep unrelated experiments in separate directories. Integrity checks detect accidental damage. They do not authenticate an untrusted database.
