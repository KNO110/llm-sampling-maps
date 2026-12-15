"""Locate the earliest mismatching step on a prescribed hybrid tree.

Probe the same first history both with the other alternatives and with exact
duplicates. This checks when a layout effect first reaches a score payload.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from hybrid_layers import compare
from hybrid_probe import records
from profile_decode import source
from sampling_maps import LlamaCpp
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_probe import mode_switch


def prepare(engine, args, flags):
    mode_switch(0)
    engine.prepare(args.prompt, 20, args.steps + 1)
    mode_switch(flags)


def sequence(engine, args, paths, flags, depth=None, level=0):
    prepare(engine, args, flags)
    width = len(paths)
    result = []
    captured = []
    for i in range(depth or args.steps):
        if depth and i == depth - 1:
            if isinstance(level, str):
                engine.engine.cut_probe(level)
            else:
                engine.engine.start_probe(level)
        if width == 1:
            h = [engine.advance(paths[0][i], i + 1)]
        else:
            parents = [0] * width if i == 0 else list(range(width))
            h = engine.advance_rows(parents, [p[i] for p in paths], i + 1)
        result.append([t.pack() for t in h])
    if depth:
        captured = engine.engine.read_probe()
    mode_switch(0)
    return result, captured


def inspect(args, sink):
    model, chk, path = source("qwen4_35b")
    args.prompt = CheckpointStore.read_manifest(chk)["task"]["prompt"]
    data = path.read_bytes()
    paths = records(data, args.steps, args.width)
    mode_switch(0)
    base = LlamaCpp(model, context=18432)
    control = [[a[0] for a in sequence(base, args, [p], 0)[0]] for p in paths]
    require(
        all(v == data[164 * (j + 1) + 4 : 164 * (j + 2)] for j, v in enumerate(control[0])),
        "changed unmodified anchor",
    )
    del base
    gc.collect()
    options = {}
    if args.pool_rows:
        options = {"pool_rows": args.pool_rows, "stream_width": args.microbatch or args.width}
    engine = LlamaCpp(
        model, context=18432, parallel=args.width, stream_kv=True, guarded_top_k=True, **options
    )
    for flags in args.flags:
        if time.time() > args.until - 60:
            break
        to_check = []
        for prefix in (0, 1, args.width - 1):
            order = list(range(prefix, args.width)) + list(range(prefix))
            current = [paths[i] for i in order]
            for same in (False, True):
                chosen = [current[0]] * args.width if same else current
                result, _ = sequence(engine, args, chosen, flags)
                expected = [order[0]] * args.width if same else order
                mismatches = [
                    [i + 1 for i in range(args.steps) if result[i][j] != control[id_][i]]
                    for j, id_ in enumerate(expected)
                ]
                first = [v[0] if v else None for v in mismatches]
                if first[0] and not same:
                    to_check.append((prefix, first[0], chosen))
                r = {
                    "kind": "trajectory",
                    "flags": flags,
                    "order": order,
                    "duplicate": same,
                    "first": first,
                    "mismatches": mismatches,
                    "steps": args.steps,
                }
                print(json.dumps(r, separators=(",", ":")), file=sink, flush=True)
                print(
                    "trajectory",
                    flags,
                    order,
                    same,
                    first,
                    [len(v) for v in mismatches],
                    flush=True,
                )
        if args.diagnostic and to_check:
            prefix, d, chosen = min(to_check, key=lambda x: x[1])
            cases = {}
            for level in args.levels:
                batch, acts = sequence(engine, args, chosen, flags, d, level)
                cases[level] = (batch[-1][0], acts)
            del engine
            gc.collect()
            base = LlamaCpp(model, context=18432)
            for level in args.levels:
                single, first = sequence(base, args, [chosen[0]], 0, d, level)
                batch, second = cases[level]
                lhs = [
                    r
                    for r in first
                    if r[1] not in ("VIEW", "RESHAPE", "TRANSPOSE", "PERMUTE", "CPY")
                    and not r[0].startswith("cache_")
                ]
                rhs = [
                    r
                    for r in second
                    if r[1] not in ("VIEW", "RESHAPE", "TRANSPOSE", "PERMUTE", "CPY")
                    and not r[0].startswith("cache_")
                ]
                result = compare(lhs, rhs)
                r = {
                    "kind": "operators",
                    "flags": flags,
                    "level": level,
                    "depth": d,
                    "path": prefix,
                    "label_match": batch == single[-1][0],
                    "control_unchanged": single[-1][0] == control[prefix][d - 1],
                    **result,
                }
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=sink, flush=True)
                print(
                    "op",
                    prefix,
                    d,
                    level,
                    r["control_unchanged"],
                    r["label_match"],
                    [v["name"] for v in r["first"][:6]],
                    flush=True,
                )
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--pool-rows", type=int)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--flags", type=int, nargs="+", default=[983075])
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--until", type=int, required=True)
    args = p.parse_args()
    with args.out.open("x") as f:
        inspect(args, f)
