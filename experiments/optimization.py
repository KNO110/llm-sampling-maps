"""Paired scheduler ablation and batch-size study. Keep experimental profiles separate."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, _core
from tasks import ANCHOR, DEVELOPMENT, SEEDS, integer_task


def measure(engine, task, alias, seed, method, cap, limit, mode="strict"):
    name, prompt, checker = integer_task(alias, task)
    builder = MapBuilder(engine, Domain(), checker=checker, mode=mode, strategy=method)
    heads = {}
    start = time.perf_counter()
    if method in ("nearest", "bounded_dfs"):
        report = builder.search(
            prompt,
            seed,
            max_tokens=limit,
            max_nodes=cap,
            record_head=lambda p, h: heads.setdefault(p, h.pack()),
        )
    else:
        builder.build(
            prompt,
            seed,
            max_tokens=limit,
            max_nodes=cap,
            record_head=lambda p, h: heads.setdefault(p, h.pack()),
        )
        report = builder.last_map.stability()
    cost = time.perf_counter() - start
    m = builder.last_map
    stats = m.metadata["stats"]
    v = report.get("verdict") or {}
    return (
        {
            "alias": alias,
            "task": name,
            "seed": seed,
            "method": method,
            "mode": mode,
            "seconds": cost,
            "nodes": stats["nodes"],
            "complete": m.complete,
            "unknown": str(m.counts[0]),
            "status": v.get("status"),
            "radius": v.get("upper_exact"),
            "backend": engine.stats(),
            "answers": len(m.answers),
            "peak_rss": stats["peak_rss"],
        },
        m,
        heads,
    )


def schedules(modeldir, aliases, out, caps, repeat):
    order = random.Random(137)
    for alias in aliases:
        engine = LlamaCpp(modeldir / (alias + ".gguf"))
        engine.reference("One, two,", 35183, 20, 8, ANCHOR)
        for rep in range(repeat):
            for task in DEVELOPMENT:
                for seed in SEEDS[:2]:
                    methods = ["nearest", "bounded_dfs", "dfs"]
                    order.shuffle(methods)
                    rows = []
                    for method in methods:
                        r, _m, _heads = measure(engine, task, alias, seed, method, caps, 16)
                        r["rep"] = rep
                        rows.append(r)
                    definitive = {
                        (r["status"], r["radius"])
                        for r in rows
                        if r["status"] in ("unchanged", "exact")
                    }
                    if len(definitive) > 1:
                        raise ValueError(f"inconsistent certificates: {rows}")
                    print(json.dumps(rows), file=out, flush=True)
                    print(
                        alias,
                        task[0],
                        seed,
                        [(r["method"], round(r["seconds"], 3), r["nodes"]) for r in rows],
                        flush=True,
                    )
        del engine
        gc.collect()


def batch(modeldir, aliases, out, cap, repeat, strategy="level", sizes=(1, 2, 4, 8, 16, 32, 64)):
    for alias in aliases:
        controls = {}
        # Fixed commands and task subset. Model loading is always outside the per-map times.
        for capacity in sizes:
            engine = LlamaCpp(modeldir / (alias + ".gguf"), parallel=capacity, context=512)
            engine.reference("One, two,", 35183, 20, 8, ANCHOR)
            for rep in range(repeat):
                for i in [3, 4, 7]:
                    task = DEVELOPMENT[i]
                    key = (i, rep)
                    mode = "strict" if capacity == 1 else "fast"
                    row, m, heads = measure(
                        engine, task, alias, 42, "dfs" if capacity == 1 else strategy, cap, 16, mode
                    )
                    if capacity == 1:
                        controls[key] = m, heads
                    ref, old = controls[key]
                    common = set(heads) & set(old)
                    row["rep"] = rep
                    row["capacity"] = capacity
                    row["common"] = len(common)
                    row["equal_heads"] = sum(heads[k] == old[k] for k in common)
                    row["comparison"] = m.compare(ref, allow_different_profiles=True)
                    row["anchor_equal"] = m.lookup().get("ids") == ref.lookup().get("ids")
                    print(json.dumps(row), file=out, flush=True)
                    print(
                        alias,
                        capacity,
                        i,
                        round(row["seconds"], 3),
                        row["equal_heads"],
                        len(common),
                        row["comparison"]["different"],
                        flush=True,
                    )
            del engine
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["batch", "schedules"])
    p.add_argument("modeldir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--aliases", nargs="+", default=["nanbeige"])
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--strategy", choices=["level", "frontier"], default="level")
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    args = p.parse_args()
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    with args.output.open("x") as f:
        if args.experiment == "batch":
            if args.sizes[0] != 1:
                raise ValueError("the first batch size must be the strict control")
            batch(args.modeldir, args.aliases, f, args.cap, args.repeat, args.strategy, args.sizes)
        else:
            schedules(args.modeldir, args.aliases, f, args.cap, args.repeat)
