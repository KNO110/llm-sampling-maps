"""Measure branch snapshots against a strict single-path reference.

For the comparison every nonterminal prefix is checked by matching a complete
token edge through its parent, then comparing ordered head bytes. The fast
profile remains experimental regardless of the observation.
"""

from __future__ import annotations

import argparse
import gc
import json
import sqlite3
import time
from pathlib import Path

from sampling_maps import LlamaCpp, MapBuilder, SamplingMap, _core, replay
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from thinking import CENTER, CONTEXT, render, template


def compare_heads(a, b, *, max_depth=None):
    CheckpointStore.snapshot(a)
    if b != a:
        CheckpointStore.snapshot(b)
    # A connection in read-only mode to both completed private trees.
    uri = lambda d: (d / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri(a), uri=True)
    try:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("ATTACH DATABASE ? AS fresh", (uri(b),))
        # Match each prefix through its parent's already matched ID. This is
        # independent of the order among siblings or the chosen traversal.
        pairs = {-1: -1}
        shared = mismatch = token_mismatch = 0
        limit = (1 << 62) if max_depth is None else max_depth
        total = conn.execute(
            "SELECT COUNT(*) FROM main.heads JOIN main.nodes USING(id) WHERE depth<?", (limit,)
        ).fetchone()[0]
        other = conn.execute("SELECT COUNT(*) FROM fresh.heads").fetchone()[0]
        for j, parent, token, payload in conn.execute(
            "SELECT n.id,n.parent,n.token,h.payload FROM main.nodes n JOIN main.heads h USING(id) "
            "WHERE n.depth<? ORDER BY n.id",
            (limit,),
        ):
            if parent not in pairs:
                continue
            row = conn.execute(
                "SELECT n.id,h.payload FROM fresh.nodes n JOIN fresh.heads h USING(id) "
                "WHERE n.parent=? AND n.token=?",
                (pairs[parent], token),
            ).fetchone()
            if not row:
                continue
            pairs[j] = row[0]
            shared += 1
            if payload != row[1]:
                mismatch += 1
                token_mismatch += any(
                    payload[i : i + 4] != row[1][i : i + 4] for i in range(0, len(payload), 8)
                )
        return {
            "prefixes": shared,
            "reference_only": total - shared,
            "trial_only": other - shared,
            "different_heads": mismatch,
            "different_candidate_lists": token_mismatch,
        }
    finally:
        conn.close()


def probe(engine, prompt, history, length):
    before = time.perf_counter()
    engine.prepare(prompt, 20, 16384)
    head = engine.head(history[:length])
    original_s = time.perf_counter() - before
    before = time.perf_counter()
    engine.head(history[:16])
    restored = engine.head(history[:length])
    seconds = time.perf_counter() - before
    stats = engine.stats()
    require(head.pack() == restored.pack(), "head bits differ after returning to a prefix")
    if engine.experimental:
        require(
            stats["snapshot_hits"] == 1
            and stats["snapshot_checks"] == 1
            and stats["snapshot_avoided_tokens"] == length - 17,
            "snapshot inactive",
        )
    return {
        "length": length,
        "seconds": seconds,
        "first_s": original_s,
        "match": True,
        "head_sha256": digest_head(head),
        "stats": stats,
    }


def digest_head(head):
    import hashlib

    return hashlib.sha256(head.pack()).hexdigest()


def trial(args, stream):
    old = SamplingMap.open(args.raw)
    window = old.completed_window(CENTER, shape="numeric", max_seconds=90)
    require(window.complete and window.metadata["window"]["optimal"], "incomplete source window")
    _core.calibrate(False)
    _core.calibrate(True)
    fmt, digest = template(args.model)
    prompt, _ = render(fmt, "he129", args.datasets, True)
    require(digest == old.metadata["template_sha256"], "model template changed")
    history = tuple(old.lookup(*CENTER)["ids"])
    profile = {}
    for i, mib in enumerate([0, args.mib]):
        if time.time() > args.until - 480:
            return
        engine = LlamaCpp(args.model, context=CONTEXT, snapshot_mib=mib)
        for length in args.lengths:
            require(16 + 32 < length < len(history), "invalid probe length")
            r = probe(engine, prompt, history, length)
            profile.setdefault(length, r["head_sha256"])
            require(profile[length] == r["head_sha256"], "reference and snapshot heads differ")
            print(json.dumps({"kind": "probe", "mib": mib, **r}), file=stream, flush=True)
            print("jump", mib, length, round(r["seconds"], 4), flush=True)
        del engine
        gc.collect()
    # Do not start a pair that will obviously exceed the allocation.
    sequence = [0, args.mib, args.mib, 0] if args.repeat == 2 else [0, args.mib]
    source = args.out / "trial0.lsmwork"
    for j, mib in enumerate(sequence):
        if time.time() > args.until - 750:
            return
        engine = LlamaCpp(args.model, context=CONTEXT, snapshot_mib=mib)
        mode = "fast" if mib else "strict"
        b = MapBuilder(engine, window.domain, mode=mode, strategy="progressive", thinking=True)
        engine.reference(prompt, 42, 20, 32, CENTER)
        checkpoint = args.out / f"trial{j}.lsmwork"

        def report(stats, j=j):
            if stats["nodes"] % 5000 == 0:
                print("trial", j, stats["nodes"], round(stats["seconds"], 3), flush=True)

        begin = time.perf_counter()
        m = b.build(
            prompt,
            42,
            20,
            16384,
            anchor=CENTER,
            record_heads=True,
            checkpoint=checkpoint,
            max_nodes=None,
            max_seconds=700,
            progress=report,
        )
        elapsed = time.perf_counter() - begin
        target = args.out / f"trial{j}.lsmap"
        m.save(target)
        require(m.complete, "unfinished KV trial")
        replayed = replay(checkpoint) if not mib else None
        if replayed:
            require(replayed.compare(m)["different"] == "0", "record replay changed results")
        same = m.compare(window, allow_different_profiles=True)
        heads = compare_heads(source, checkpoint)
        stats = m.metadata["stats"]
        record = {
            "kind": "build",
            "index": j,
            "policy": mode,
            "mib": mib,
            "seconds": elapsed,
            "points": str(m.domain.count),
            "answers": len(m.answers),
            "regions": len(m.regions),
            "heads": heads,
            "comparison": same,
            "stats": stats["last_backend"],
            "sha": file_hash(target),
            "peak_rss": stats["peak_rss"],
        }
        print(json.dumps(record), file=stream, flush=True)
        print("trial result", j, round(elapsed, 3), heads, same, flush=True)
        if mib and (
            heads["different_heads"]
            or heads["reference_only"]
            or heads["trial_only"]
            or same["different"] != "0"
        ):
            return
        if not mib:
            require(same["different"] == "0", "strict reference differs")
        del b, engine
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--datasets", type=Path, default=Path("datasets"))
    p.add_argument("--raw", type=Path, default=Path("runs/wide/nanbeige-he129.lsmap"))
    p.add_argument("--until", type=float, required=True)
    p.add_argument("--mib", type=int, default=4096)
    p.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 4096])
    p.add_argument("--repeat", type=int, choices=[1, 2], default=2)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    with (a.out / "results.jsonl").open("x") as f:
        trial(a, f)
