"""Compare compiled materialized and geometric prefix grouping at increasing density."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from controls import grid
from sampling_maps import LlamaCpp, _core
from tasks import ANCHOR, DEVELOPMENT, HELD_OUT, integer_task


def compute(engine, domain, method, prompt, seed, k=20, limit=16):
    heads = {}
    terminal = {}
    stack = [
        (
            (),
            [domain.full]
            if method == "ranges"
            else _core.GridPoints()
            if method == "reuse"
            else b"",
        )
    ]
    draws = _core.draws(seed, limit)
    begin = time.perf_counter()
    engine.prepare(prompt, k, limit)
    solver = (
        _core.IntervalSolver(domain.native)
        if method == "ranges"
        else _core.GridControl(domain.native)
    )
    cost = 0.0
    peak = 0
    while stack:
        prefix, pop = stack.pop()
        h = engine.head(prefix)
        heads[prefix] = h.pack()
        t = time.perf_counter()
        if method == "ranges":
            by_id, _ = solver.split(h.scores, draws[len(prefix)], pop)
        elif method == "reuse":
            by_id = solver.reuse(h.scores, draws[len(prefix)], pop)
        else:
            by_id = solver.group(h.scores, draws[len(prefix)], pop)
        cost += time.perf_counter() - t
        for rank, part in by_id.items():
            token = h.ids[rank]
            ids = prefix + (token,)
            if engine.eog(token) or len(ids) == limit:
                terminal[ids] = part
            else:
                stack.append((ids, part))
        peak = max(peak, len(stack))
    seconds = time.perf_counter() - begin
    size = sum(
        len(z) * (24 if method == "ranges" else 4 if method == "reuse" else 1)
        for z in terminal.values()
    )
    return (
        {
            "method": method,
            "nodes": len(heads),
            "answers": len(terminal),
            "split_s": cost,
            "seconds": seconds,
            "terminal_payload_bytes": size,
            "peak_pending": peak,
        },
        heads,
        terminal,
    )


def verify(domain, recorded):
    a = recorded["ranges"][2]
    baseline = recorded.get("reuse", recorded.get("grid"))
    b = baseline[2]
    if recorded["ranges"][1] != baseline[1] or set(a) != set(b):
        raise RuntimeError("head or output mismatch")
    n = domain.axes[0].size
    table = np.full((n, n, n), -1, dtype=np.int32)
    for i, ids in enumerate(a):
        for x, y, p, q, u, v in a[ids]:
            cells = table[x:y, p:q, u:v]
            if np.any(cells != -1):
                raise ValueError("overlap")
            cells[:] = i
    if np.min(table) < 0:
        raise ValueError("incomplete partition")
    counted = 0
    for j, ids in enumerate(a):
        if len(b[ids]) == 0 and len(b) == 1:
            counted = domain.count
            continue
        points = np.frombuffer(b[ids], dtype=np.uint32)
        counted += len(points)
        if np.any(points[1:] <= points[:-1]) or not np.all(table.ravel()[points] == j):
            raise RuntimeError("label mismatch")
    if counted != domain.count:
        raise RuntimeError("incorrect number of grouped points")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sides", type=int, nargs="+", default=[3, 9, 33, 65, 129])
    p.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 3, 7])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--strong", action="store_true")
    p.add_argument("--held-out", action="store_true")
    a = p.parse_args()
    engine = LlamaCpp(a.model)
    engine.reference("One, two,", 35183, 20, 8, ANCHOR)
    print(_core.calibrate(False), flush=True)
    order = random.Random(137)
    with a.out.open("x") as f:
        for rep in range(a.repeat):
            for i in range(len(HELD_OUT)) if a.held_out else a.tasks:
                name, prompt, _ = integer_task(
                    "nanbeige", (HELD_OUT if a.held_out else DEVELOPMENT)[i]
                )
                for n in a.sides:
                    d = grid(n)
                    methods = ["reuse" if a.strong else "grid", "ranges"]
                    order.shuffle(methods)
                    runs = {k: compute(engine, d, k, prompt, 42) for k in methods}
                    verify(d, runs)
                    print(
                        json.dumps(
                            {
                                "task": name,
                                "rep": rep,
                                "side": n,
                                "points": d.count,
                                "runs": [r[0] for r in runs.values()],
                            }
                        ),
                        file=f,
                        flush=True,
                    )
                    print(
                        name,
                        rep,
                        n,
                        [(k, round(v[0]["seconds"], 3)) for k, v in runs.items()],
                        flush=True,
                    )
