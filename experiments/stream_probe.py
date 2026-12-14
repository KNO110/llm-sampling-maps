"""Separately test numerical parity, parent restoration, reordering and width scaling."""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import random
import struct
import time
from pathlib import Path

from profile_decode import source
from sampling_maps import LlamaCpp
from sampling_maps.backends import Head
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require


def schedule(width, common, extension, control, seed):
    randomizer = random.Random(seed)
    layouts = (
        [1] * common
        + list(range(1, width + 1))
        + [width] * extension
        + list(range(width - 1, 0, -1))
    )
    count = 1
    for i, size in enumerate(layouts):
        parents = list(range(count))
        if i >= common:
            randomizer.shuffle(parents)
        parents = parents[:size]
        if size > count:
            parents.append(randomizer.randrange(count))
        datum = control[i * 164 : i * 164 + 164]
        token = struct.unpack_from("<I", datum)[0]
        head = Head.unpack(datum[4:])
        tokens = [token if i < common else head.ids[j % len(head.ids)] for j in range(size)]
        yield parents, tokens
        count = size


def histories(plan):
    result = [()]
    last = [()]
    for parents, tokens in plan:
        last = [last[p] + (t,) for p, t in zip(parents, tokens, strict=True)]
        result.extend(last)
    return result


def mode_switch(value):
    lib = ctypes.CDLL(
        str(Path(os.environ["LSM_LLAMA_LIB"]).resolve() / "ggml-cuda.dll")
        if os.name == "nt"
        else "libggml-cuda.so.1"
    )
    mode = lib.lsm_lab_mode
    mode.argtypes = [ctypes.c_int]
    mode.restype = ctypes.c_int
    return mode(value)


def base_engine(args, width=1, guard=False):
    model_path, _, _ = source("nanbeige")
    return LlamaCpp(
        model_path,
        context=args.context,
        parallel=width,
        stream_kv=width > 1,
        stream_width=args.microbatch if width > 1 else None,
        guarded_top_k=guard,
        threads=4,
        gpu_layers=0 if args.cpu else args.layers,
        kv=args.kv,
    )


def baseline(args, plan, prompt):
    order = histories(plan)
    engine = base_engine(args)
    engine.prepare(prompt, 20, max(map(len, order)) + 1)
    reference = {p: engine.head(p).pack() for p in sorted(set(order))}
    data = b"".join(reference[p] for p in order)
    args.control.write_bytes(data)
    return {
        "control_heads": len(order),
        "distinct": len(reference),
        "stats": engine.stats(),
        "profile": engine.id,
    }


def difference(expected, observed):
    if expected == observed:
        return (0, 0, 0, 0.0)
    x, y = Head.unpack(expected), Head.unpack(observed)
    delta = max(
        (abs(a - b) for i, a in zip(x.ids, x.scores) for j, b in zip(y.ids, y.scores) if i == j),
        default=0.0,
    )
    return (1, int(x.ids != y.ids), int(x.ids[0] != y.ids[0]), delta)


def probe(engine, plan, prompt, control, mode):
    if mode >= 0:
        mode_switch(0)
    engine.prepare(prompt, 20, len(plan) + 1)
    if mode >= 0:
        mode_switch(mode)
    rows = []
    off = 0

    def audit(width, depth, heads, seconds):
        nonlocal off
        diffs = []
        for h in heads:
            diffs.append(difference(control[off : off + 160], h.pack()))
            off += 160
        a, b, c, d = zip(*diffs)
        rows.append((width, depth, sum(a), sum(b), sum(c), max(d), seconds))

    audit(1, 0, [engine.head(())], 0)
    for depth, (parents, tokens) in enumerate(plan, 1):
        start = time.perf_counter()
        values = engine.advance_rows(parents, tokens, depth)
        elapsed = time.perf_counter() - start
        audit(len(tokens), depth, values, elapsed)
    require(off == len(control), "wrong reference")
    if mode >= 0:
        mode_switch(0)
    stats = {}
    for width in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == width]
        stats[str(width)] = {
            "n": len(rr) * width,
            "different": sum(r[2] for r in rr),
            "candidate_order": sum(r[3] for r in rr),
            "top": sum(r[4] for r in rr),
            "seconds": sum(r[6] for r in rr),
        }
    first = next((r[1] for r in rows if r[2]), None)
    return {
        "mode": mode,
        "heads": off // 160,
        "different": sum(r[2] for r in rows),
        "first": first,
        "widths": stats,
        "max_error": max(r[5] for r in rows),
        "stats": engine.stats(),
        "profile": engine.id,
    }


def main(args):
    _, chk, base = source("nanbeige")
    chk = args.runs / chk.relative_to("runs")
    base = args.runs / base.relative_to("runs")
    prompt = CheckpointStore.read_manifest(chk)["task"]["prompt"]
    plan = list(schedule(args.width, args.common, args.steps, base.read_bytes(), args.seed))
    with args.out.open("x") as out:
        if args.baseline:
            record = baseline(args, plan, prompt)
            print(json.dumps(record), file=out, flush=True)
            print("reference", record["control_heads"], flush=True)
            gc.collect()
        if not args.modes:
            return
        data = args.control.read_bytes()
        engine = base_engine(args, args.width, args.guarded)
        for flag in args.modes:
            entry = probe(engine, plan, prompt, data, flag)
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            print(json.dumps(entry), file=out, flush=True)
            print(
                flag,
                entry["heads"],
                entry["different"],
                entry["first"],
                entry["max_error"],
                "copies",
                entry["stats"].get("copies"),
                flush=True,
            )
            if args.fresh:
                del engine
                gc.collect()
                engine = base_engine(args, args.width, args.guarded)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--guarded", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--layers", type=int, default=99)
    p.add_argument("--modes", nargs="*", type=int, default=[-1])
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--common", type=int, default=3)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--kv", default="q4_0")
    p.add_argument("--seed", type=int, default=15891)
    main(p.parse_args())
