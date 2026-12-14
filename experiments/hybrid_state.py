"""Whole-sequence copies at branch points. Check each head against its exact parent path."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sqlite3
import time
from pathlib import Path

from kv_snapshots import compare_heads
from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from sampling_maps.backends import Head
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require

ALIAS = "qwen4_35b"


def detail(first, other):
    stats = compare_heads(first, other)
    if not stats["different_heads"]:
        return stats

    def uri(path):
        return (path / "tree.sqlite3").resolve().as_uri() + "?mode=ro"

    c = sqlite3.connect(uri(first), uri=True)
    top_changes = 0
    peak = 0.0
    earliest = None
    shared = 0
    paths = {-1: -1}
    try:
        c.execute("PRAGMA trusted_schema=OFF")
        c.execute("ATTACH DATABASE ? AS fresh", (uri(other),))
        for i, parent, token, depth, payload in c.execute(
            "SELECT n.id,n.parent,n.token,n.depth,h.payload FROM main.nodes n JOIN main.heads h USING(id) ORDER BY n.id"
        ):
            if parent not in paths:
                continue
            row = c.execute(
                "SELECT n.id,h.payload FROM fresh.nodes n JOIN fresh.heads h USING(id) WHERE n.parent=? AND n.token=?",
                (paths[parent], token),
            ).fetchone()
            if not row:
                continue
            paths[i] = row[0]
            shared += 1
            if row[1] == payload:
                continue
            earliest = depth if earliest is None else min(earliest, depth)
            a, b = Head.unpack(payload), Head.unpack(row[1])
            top_changes += a.ids[0] != b.ids[0]
            diffs = [
                abs(x - y)
                for t, x in zip(a.ids, a.scores)
                for u, y in zip(b.ids, b.scores)
                if t == u
            ]
            peak = max(peak, max(diffs, default=0))
    finally:
        c.close()
    require(shared == stats["prefixes"], "prefix alignment failed")
    stats.update(earliest=earliest, top_changes=top_changes, max_shared_logit_change=peak)
    return stats


def run(args):
    record = args.source
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        context = 512
        d = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
        q = (1.0, 0.95, 0.05)
        limit = 20 if args.alias == ALIAS else 30
        order = ("reference", "geometry", "copy")
        old = None
    else:
        require(args.alias == ALIAS, "GPU workload fixed to Qwen4")
        old = SamplingMap.open(record / (args.alias + "-he129.lsmap"))
        manifest = CheckpointStore.read_manifest(record / (args.alias + "-he129.lsmwork"))
        prompt = manifest["task"]["prompt"]
        context = old.metadata["profile"]["context"]
        limit = old.metadata["max_tokens"]
        d = old.domain
        q = old.metadata["anchor"]
        order = ("reference", "geometry", "copy", "copy", "geometry", "reference")
        _core.calibrate(False)
        _core.calibrate(True)
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    path = args.models / (args.alias if args.alias == ALIAS else args.alias + ".gguf")
    control = None
    mismatch = False
    with (out / "results.jsonl").open("x") as sink:
        for i, kind in enumerate(order):
            if time.time() > args.until - (180 if not args.cpu else 90):
                return
            extra = 0 if kind == "reference" else args.slots
            model = LlamaCpp(
                path,
                context=context,
                threads=3 if args.cpu else 4,
                gpu_layers=0 if args.cpu else 99,
                branch_slots=extra,
            )
            if args.cpu:
                prompt = model.render_chat("Give the sum of 412 and 385.", thinking=True)
            else:
                require(
                    model.id["model_sha256"] == old.metadata["profile"]["model_sha256"],
                    "different model",
                )
                model.reference(prompt, 42, 20, 16, q)
            if kind == "geometry":
                del model.retain_branch
            builder = MapBuilder(
                model, d, mode="fast" if extra else "strict", strategy="progressive", thinking=True
            )
            chk = out / f"{i}.lsmwork"
            begin = time.perf_counter()
            m = builder.build(
                prompt,
                42,
                20,
                limit,
                checkpoint=chk,
                anchor=q,
                record_heads=True,
                max_seconds=min(400, int(args.until - time.time() - 25)),
                max_nodes=None,
            )
            elapsed = time.perf_counter() - begin
            require(m.complete, "incomplete hybrid trial")
            if i == 0:
                control = m
            heads = detail(out / "0.lsmwork", chk)
            labels = m.compare(control, allow_different_profiles=True)
            previous = None
            if old is not None and not extra:
                previous = detail(record / (args.alias + "-he129.lsmwork"), chk)
                require(
                    m.compare(old, allow_different_profiles=True)["different"] == "0"
                    and not previous["different_heads"]
                    and not previous["reference_only"]
                    and not previous["trial_only"],
                    "strict reference differs from existing pilot",
                )
            row = {
                "index": i,
                "alias": args.alias,
                "profile": kind,
                "mode": m.metadata["mode"],
                "slots": extra,
                "seconds": elapsed,
                "limit": limit,
                "cpu": args.cpu,
                "points": str(d.count),
                "heads": heads,
                "same_as_pilot": previous,
                "labels": labels,
                "regions": len(m.regions),
                "answers": len(m.answers),
                "backend": model.stats(),
            }
            if kind == "copy":
                row["same_geometry"] = detail(out / "1.lsmwork", chk)
            print(json.dumps(row, separators=(",", ":")), file=sink, flush=True)
            print(args.alias, i, kind, round(elapsed, 3), heads, labels["different"], flush=True)
            mismatch = mismatch or bool(
                heads["different_heads"]
                or heads["reference_only"]
                or heads["trial_only"]
                or int(labels["different"])
            )
            # Always collect the first same-geometry control and copy pair.
            if not args.cpu and i >= 2 and mismatch:
                print("stop after mismatch", flush=True)
                return
            del builder, model
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("runs/arch-repeat/qwen4_35b"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--alias", choices=[ALIAS, "qwen35hybrid"], default=ALIAS)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--until", type=int, required=True)
    run(p.parse_args())
