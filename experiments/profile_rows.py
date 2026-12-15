"""Fixed-width probe using paths from a completed and independently scored tree.

Each active item is an actual model evaluation. The input continuation is
provided by the reference for diagnosis, so this is not construction time.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sqlite3
import time
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_map import LabModel


def selected(answers, depth, steps, width):
    result = {}
    for answer in answers:
        ids = tuple(answer["ids"])
        if len(ids) <= depth + steps:
            continue
        result.setdefault(ids[:depth], ids)
        if len(result) == width:
            return tuple(result.values())
    raise ValueError(f"only {len(result)} paths reach this fixed width")


def plan(tree, paths, end):
    uri = (tree / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        root, payload = db.execute(
            "SELECT id,payload FROM nodes JOIN heads USING(id) WHERE parent<0"
        ).fetchone()
        last = [root] * len(paths)
        order = {root: 0}
        batches = []
        for depth in range(end):
            ids = []
            parents = []
            tokens = []
            expected = []
            current = {}
            for path, parent in zip(paths, last, strict=True):
                token = path[depth]
                index, h = db.execute(
                    "SELECT id,payload FROM nodes JOIN heads USING(id) WHERE parent=? AND token=?",
                    (parent, token),
                ).fetchone()
                ids.append(index)
                if index in current:
                    continue
                current[index] = len(current)
                parents.append(order[parent])
                tokens.append(token)
                expected.append(h)
            batches.append((parents, tokens, expected))
            last, order = ids, current
    return payload, batches


def run(args):
    record = args.source / "run.lsmwork"
    task = CheckpointStore.read_manifest(record)["task"]
    original = SamplingMap.open(args.source / "run.lsmap")
    require(original.complete and original.metadata["mode"] == "strict", "singleton tree required")
    paths = selected(original.answers, args.depth, args.steps, args.width)
    root, batches = plan(record, paths, args.depth + args.steps)
    extras = {}
    if args.pool_rows:
        require(args.hybrid, "only use pooled rows in the hybrid profile")
        extras["pool_rows"] = args.pool_rows
    if args.microbatch:
        extras["stream_width"] = args.microbatch
    if args.reclaim:
        require(not args.hybrid, "the hybrid prompt must remain resident")
        extras["reuse_prompt_slot"] = True
        prompt = original.metadata["profile"]["prompt_token_count"]
        extras["physical_rows"] = (prompt + task["max_tokens"] + 255) // 256 * 256
    model = LabModel(
        "models/qwen4_35b" if args.hybrid else "models/nanbeige.gguf",
        context=original.metadata["profile"]["context"],
        flags=args.flags,
        parallel=args.width,
        stream_kv=True,
        guarded_top_k=True,
        **extras,
    )
    if args.shortlist:
        model.engine.enable_shortlist()
        model.id["shortlist"] = True
    if args.hybrid:
        model.id["hybrid_streams"] = True
    require(
        model.id["model_sha256"] == original.metadata["profile"]["model_sha256"], "different model"
    )
    model.prepare(task["prompt"], 20, task["max_tokens"])
    runtime = ctypes.CDLL("libcudart.so") if args.capture else None
    require(model.head(()).pack() == root, "changed prompt head")
    checked = 1
    mismatches = 0
    times = []
    for depth, (parents, tokens, control) in enumerate(batches, 1):
        if depth == args.depth + 1 and runtime:
            require(runtime.cudaProfilerStart() == 0, "capture range failed")
        start = time.perf_counter_ns()
        heads = model.advance_rows(parents, tokens, depth)
        elapsed = time.perf_counter_ns() - start
        if depth > args.depth:
            require(len(heads) == args.width, "width changed")
            times.append(elapsed)
        mismatches += sum(h.pack() != b for h, b in zip(heads, control, strict=True))
        checked += len(heads)
        if depth % 64 == 0 and time.time() > args.until - 15:
            raise TimeoutError("allocation")
    if runtime:
        require(runtime.cudaProfilerStop() == 0, "capture stop failed")
    row = {
        "profile": model.id,
        "source": file_hash(args.source / "run.lsmap"),
        "checked": checked,
        "mismatches": mismatches,
        "ns_per_round": times,
        "depth": args.depth,
        "width": args.width,
        "steps": args.steps,
        "capture": args.capture,
    }
    args.out.write_text(json.dumps(row, indent=2) + "\n")
    print(
        "heads",
        checked,
        "errors",
        mismatches,
        "ms/round",
        round(sum(times) / len(times) * 1e-6, 3),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--depth", type=int, default=512)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--flags", type=int, default=3)
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--shortlist", action="store_true")
    p.add_argument("--reclaim", action="store_true")
    p.add_argument("--microbatch", type=int)
    p.add_argument("--pool-rows", type=int)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--capture", action="store_true")
    run(p.parse_args())
