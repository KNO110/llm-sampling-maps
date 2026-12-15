"""Find the first observable differences between Qwen4 graph shapes.

The callback copies only the first contiguous row of each selected operation
and may change fusion. Nothing from the activation buffers is persisted.
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np
from profile_decode import source
from sampling_maps import LlamaCpp
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_probe import mode_switch


def frames(rows):
    counts = Counter()
    result = {}
    for name, op, kind, size, payload in rows:
        key = (name, op, kind, size)
        counts[key] += 1
        result[(*key, counts[key])] = payload
    return result


def compare(first, second):
    left, right = frames(first), frames(second)
    keys = [key for key in left if key in right]
    diffs = []
    for key in keys:
        a, b = left[key], right[key]
        if a == b:
            continue
        name, op, kind, size, occ = key
        summary = {"name": name, "op": op, "type": kind, "elements": size, "occurrence": occ}
        if op == "QSA" and len(a) == len(b):
            summary["row_bytes"] = summary.pop("elements")
            delta = np.frombuffer(a, dtype=np.uint8) != np.frombuffer(b, dtype=np.uint8)
            changed = np.flatnonzero(delta.reshape(-1, size).any(axis=1))
            summary["rows"] = len(a) // size
            summary["changed_rows"] = len(changed)
            summary["first_rows"] = changed[:8].tolist()
            summary["changed_bytes"] = int(delta.sum())
        if kind == "f32" and len(a) == len(b) and len(a) % 4 == 0:
            x, y = [np.frombuffer(v, dtype="<f4") for v in (a, b)]
            summary["changed"] = int(np.count_nonzero(x.view("<u4") != y.view("<u4")))
            good = np.isfinite(x) & np.isfinite(y)
            if np.any(good):
                summary["max_abs"] = float(np.abs(x[good].astype(np.float64) - y[good]).max())
        diffs.append(summary)
    return {
        "reference_frames": len(left),
        "trial_frames": len(right),
        "comparable": len(keys),
        "nonidentical": len(diffs),
        "first": diffs[:24],
        "layer_differences": [r["name"] for r in diffs if r["name"].startswith("l_last")],
        "first_layer": [r for r in diffs if r["name"].endswith("-0")][:12],
    }


def inspect(engine, prompt, control, width, flags, level, common, repeat):
    mode_switch(0)
    engine.prepare(prompt, 20, common + 2)
    require(control[4:164] == engine.head(()).pack(), "different prefill")
    mode_switch(flags)
    for d in range(common):
        token = struct.unpack_from("<I", control, d * 164)[0]
        if width == 1:
            h = engine.advance(token, d + 1)
        else:
            h = engine.advance_rows([0], [token], d + 1)[0]
        require(
            h.pack() == control[164 * (d + 1) + 4 : 164 * (d + 2)], "initial shared prefix changed"
        )
    token = struct.unpack_from("<I", control, common * 164)[0]
    engine.engine.start_probe(level)
    if width == 1:
        h = engine.advance(token, common + 1)
    else:
        ids = (
            [token] * width
            if repeat
            else [token]
            + [
                struct.unpack_from("<I", control, common * 164 + 4 + 8 * j)[0]
                for j in range(1, width)
            ]
        )
        h = engine.advance_rows([0] * width, ids, common + 1)[0]
    records = engine.engine.read_probe()
    mode_switch(0)
    original = control[(common + 1) * 164 + 4 : (common + 2) * 164]
    return h.pack(), records, h.pack() == original


def run(args):
    model, chk, path = source("qwen4_35b")
    prompt = CheckpointStore.read_manifest(chk)["task"]["prompt"]
    data = path.read_bytes()
    with args.out.open("x") as sink:
        baseline = LlamaCpp(model, context=18432)
        ref = {}
        for level in args.levels:
            ref[level] = inspect(baseline, prompt, data, 1, 0, level, args.common, False)
            print("single", level, len(ref[level][1]), ref[level][2], flush=True)
        del baseline
        gc.collect()
        batch = LlamaCpp(
            model, context=18432, parallel=args.width, stream_kv=True, guarded_top_k=True
        )
        for flag in args.flags:
            for repeat in (False, True):
                for level in args.levels:
                    if time.time() > args.until - 15:
                        return
                    h, records, exact = inspect(
                        batch, prompt, data, args.width, flag, level, args.common, repeat
                    )
                    ctrl, first, known = ref[level]
                    row = {
                        "level": level,
                        "flags": flag,
                        "width": args.width,
                        "common": args.common,
                        "duplicates": repeat,
                        "control_matches_archive": known,
                        "trial_matches_archive": exact,
                        "heads_equal": h == ctrl,
                        **compare(first, records),
                    }
                    print(
                        json.dumps(row, separators=(",", ":"), allow_nan=False),
                        file=sink,
                        flush=True,
                    )
                    print(
                        flag,
                        level,
                        repeat,
                        known,
                        exact,
                        h == ctrl,
                        row["nonidentical"],
                        [x["name"] for x in row["first"][:3]],
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--flags", type=int, nargs="+", default=[458787])
    p.add_argument("--common", type=int, default=0)
    p.add_argument("--until", type=int, required=True)
    run(p.parse_args())
