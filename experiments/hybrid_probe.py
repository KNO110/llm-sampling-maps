"""Distinguish graph shape, cache transfer and MoE routing on the Qwen4 profile.

The stored anchor provides a known record for the first path. The other
lanes follow alternative first tokens and different prescribed continuations.
No output from this probe is counted as a map-building speedup.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import struct
import time
from pathlib import Path

from profile_decode import source
from sampling_maps import LlamaCpp
from sampling_maps.backends import Head
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_probe import difference, mode_switch


def records(data, n, lanes):
    paths = [[] for _ in range(lanes)]
    for j in range(n):
        pos = 164 * j
        paths[0].append(struct.unpack_from("<I", data, pos)[0])
        candidates = Head.unpack(data[pos + 4 : pos + 164]).ids
        others = [i for i in candidates if i != paths[0][-1]]
        for k in range(1, lanes):
            paths[k].append(others[(k + j - 1) % len(others)])
    return paths


def model(file, args, capacity=1, micro=1):
    return LlamaCpp(
        file,
        context=args.context,
        parallel=capacity,
        stream_kv=capacity > 1,
        guarded_top_k=capacity > 1,
        stream_width=micro if capacity > 1 else None,
        threads=4,
        gpu_layers=0 if args.cpu else 99,
    )


def reference(args, file, prompt, paths, data):
    if not args.cpu:
        mode_switch(0)
    engine = model(file, args)
    trace = []
    checked = 0
    for lane, path in enumerate(paths):
        engine.prepare(prompt, 20, len(path) + 1)
        heads = [engine.head(()).pack()]
        heads.extend(engine.advance(t, i + 1).pack() for i, t in enumerate(path))
        trace.append(heads)
        if lane == 0 and not args.cpu:
            for j, h in enumerate(heads):
                require(
                    h == data[j * 164 + 4 : j * 164 + 164],
                    "control differs from original unmodified engine",
                )
                checked += 1
    return trace, {
        "profile": engine.id,
        "original_anchor": checked,
        "control": hashlib.sha256(b"".join(h for path in trace for h in path)).hexdigest(),
    }


def trial(engine, args, flags, prompt, paths, control):
    if not args.cpu:
        mode_switch(0)
    engine.prepare(prompt, 20, args.steps + 1)
    if not args.cpu:
        mode_switch(flags)
    diffs = [difference(control[0][0], engine.head(()).pack())]
    order = []
    times = []
    parents = [0] * len(paths)
    histories = list(range(len(paths)))
    for i in range(args.steps):
        tokens = [paths[k][i] for k in histories]
        t = time.perf_counter()
        answers = engine.advance_rows(parents, tokens, i + 1)
        times.append(time.perf_counter() - t)
        errors = [
            difference(control[k][i + 1], h.pack()) for k, h in zip(histories, answers, strict=True)
        ]
        diffs.extend(errors)
        order.append(sum(a[0] for a in errors))
        if args.rotate:
            parents = list(range(1, len(paths))) + [0]
            histories = histories[1:] + histories[:1]
        else:
            parents = list(range(len(paths)))
    if not args.cpu:
        mode_switch(0)
    return {
        "flags": flags,
        "microbatch": engine.id["stream_width"],
        "capacity": len(paths),
        "rows": len(diffs),
        "different": sum(d[0] for d in diffs),
        "candidate_order": sum(d[1] for d in diffs),
        "first_candidates": sum(d[2] for d in diffs),
        "largest_difference": max(d[3] for d in diffs),
        "prefill_mismatch": diffs[0][0],
        "first_step_mismatches": order[0],
        "last_step_mismatches": order[-1],
        "first_change": next((i + 1 for i, n in enumerate(order) if n), None),
        "observed_s": sum(times),
        "steps": args.steps,
        "rotating": args.rotate,
        "backend": engine.stats(),
        "profile": engine.id,
    }


def run(args):
    file, chk, original = source("qwen4_35b")
    prompt = CheckpointStore.read_manifest(chk)["task"]["prompt"]
    data = original.read_bytes()
    require(0 < args.steps < len(data) // 164 - 1 and 2 <= args.width <= 8, "invalid test")
    paths = records(data, args.steps, args.width)
    with args.out.open("x") as sink:
        control, identity = reference(args, file, prompt, paths, data)
        print(json.dumps(identity, separators=(",", ":")), file=sink, flush=True)
        print("anchor comparisons", identity["original_anchor"], flush=True)
        gc.collect()
        for size in args.microbatch:
            if time.time() > args.until - 45:
                break
            engine = model(file, args, args.width, size)
            for flags in [0] if size == 1 else args.flags:
                if time.time() > args.until - 25:
                    break
                r = trial(engine, args, flags, prompt, paths, control)
                print(json.dumps(r, separators=(",", ":")), file=sink, flush=True)
                print(
                    "trial",
                    size,
                    flags,
                    r["different"],
                    r["first_change"],
                    r["largest_difference"],
                    round(r["observed_s"], 3),
                    flush=True,
                )
            del engine
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--context", type=int, default=18432)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--microbatch", type=int, nargs="+", default=[1, 3])
    p.add_argument("--flags", type=int, nargs="+", default=[0, 35, 65571, 196643, 458787])
    run(p.parse_args())
