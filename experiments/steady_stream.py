"""Measure width vs. context with identical reference histories in every lane.

This is an isolated decode control. It does not construct an answer map.
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import time
from pathlib import Path

from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_map import LabModel
from stream_probe import mode_switch


def measure(args, log):
    manifest = CheckpointStore.read_manifest(Path("runs/longgrid/nanbeige-ledger.lsmwork"))
    task = manifest["task"]
    path = Path("runs/thinking/nanbeige-ledger.bin")
    control = path.read_bytes()
    limit = len(control) // 164
    width = max(args.widths)
    total = manifest["identity"]["profile"]["prompt_token_count"] + task["max_tokens"]
    options = {"reuse_prompt_slot": True} if args.reclaim else {}
    engine = LabModel(
        "models/nanbeige.gguf",
        context=18432,
        parallel=width,
        stream_kv=True,
        stream_width=args.microbatch,
        guarded_top_k=True,
        physical_rows=(total + 255) // 256 * 256 if args.compact else 0,
        **options,
        flags=args.flags,
    )
    info = engine.prepare(task["prompt"], 20, task["max_tokens"])
    require(engine.head(()).pack() == control[4:164], "different prefill")
    print(json.dumps({"profile": info, "trace": file_hash(path)}), file=log, flush=True)
    depth = 0
    active = 1
    mismatch = 0
    heads = 0

    def advance(count):
        nonlocal depth, active, mismatch, heads
        token = struct.unpack_from("<I", control, 164 * depth)[0]
        parents = [min(i, active - 1) for i in range(count)]
        start = time.perf_counter_ns()
        results = engine.advance_rows(parents, [token] * count, depth + 1)
        elapsed = time.perf_counter_ns() - start
        active = count
        depth += 1
        expected = control[depth * 164 + 4 : depth * 164 + 164]
        mismatch += sum(h.pack() != expected for h in results)
        heads += count
        return elapsed

    for offset in args.depths:
        require(
            depth <= offset < limit - 2 * len(args.widths) * (args.steps + 3), "bad depth range"
        )
        while depth < offset:
            if depth % 64 == 0 and time.time() > args.until - 15:
                return
            advance(1)
        for w in args.widths + args.widths[::-1]:
            if time.time() > args.until - 15:
                return
            for _ in range(3):
                advance(w)
            before = engine.engine.stats()
            times = [advance(w) for _ in range(args.steps)]
            after = engine.stats()
            row = {
                "offset": offset,
                "width": w,
                "end_depth": depth,
                "steps": len(times),
                "median_ns": statistics.median(times),
                "sum_ns": sum(times),
                "forward": after["decode_s"] - before["decode_s"],
                "select": after["top_k_s"] - before["top_k_s"],
                "peak_device_bytes": after["peak_device_bytes"],
                "payloads": heads,
                "mismatches": mismatch,
            }
            print(json.dumps(row, separators=(",", ":")), file=log, flush=True)
            print(offset, w, round(row["median_ns"] / 1000000, 4), heads, mismatch, flush=True)
            if args.early and mismatch:
                return
    mode_switch(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--flags", type=int, default=3)
    p.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16])
    p.add_argument("--depths", type=int, nargs="+", default=[0, 2048, 8192])
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--reclaim", action="store_true")
    p.add_argument("--early", action="store_true")
    args = p.parse_args()
    with args.out.open("x") as f:
        measure(args, f)
