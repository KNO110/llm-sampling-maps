"""Retrospective coverage experiment on terminal boxes of complete maps.

Reconstruct the oracle tree exactly. Never infer time from an oracle count.
The prefixes are traversed by a predefined policy before masking the unresolved
terminal boxes. Geometry optimization is then allowed to use the partial labels only.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.domain import Metric, volume
from sampling_maps.window import optimize


def visits(m, metric):
    children = defaultdict(set)
    distance = {}
    terminal = {}
    for b in m.regions:
        label = b[-1]
        lower = metric.lower(b)
        if label not in distance or distance[label] > lower:
            distance[label] = lower
    priority = {}
    for j, a in enumerate(m.answers, 1):
        ids = tuple(a["ids"])
        terminal[ids] = j
        for depth in range(len(ids)):
            p = ids[:depth]
            children[p].add(ids[: depth + 1])
            priority[p] = min(priority.get(p, distance[j]), distance[j])
    sequence = []
    queue = [(0, 0, ())]
    while queue:
        _, depth, prefix = heapq.heappop(queue)
        emitted = set()
        for child in sorted(children[prefix]):
            if child in terminal:
                emitted.add(terminal[child])
            else:
                heapq.heappush(queue, (priority[child], depth - 1, child))
        sequence.append(emitted)
    if len(sequence) != m.summary()["stats"]["nodes"]:
        raise ValueError("the reconstructed tree differs in size")
    return sequence


def simulate(m, metadata):
    q = m.domain.anchor()
    metric = Metric(m.domain, q)
    steps = visits(m, metric)
    for fraction in (25, 50, 75):
        n = math.ceil(len(steps) * fraction / 100)
        labels = set().union(*steps[:n])
        unknown = [b for b in m.regions if b[6] not in labels]
        row = dict(
            **metadata,
            fraction=fraction,
            processed=n,
            total=len(steps),
            solved_answers=len(labels),
            complete=not unknown,
        )
        d = min((metric.lower(b) for b in unknown), default=None)
        if d == 0:
            yield dict(row, anchor=False, radial=0, optimized=0)
            continue
        base = metric.interior(d) if unknown else m.domain.full
        start = time.perf_counter()
        box, cert = optimize(metric, unknown, base, "numeric")
        wall = time.perf_counter() - start
        if not cert["optimal"] or m.domain.measure(box) < m.domain.measure(base):
            raise ValueError("incorrect improvement")
        for r in m.index.intersect(box):
            if m.regions[r][-1] not in labels:
                raise ValueError("window includes an unresolved point")
        yield dict(
            row,
            anchor=True,
            radial=float(m.domain.measure(base)),
            optimized=float(m.domain.measure(box)),
            points=str(volume(box)),
            searched=cert["candidates"],
            optimize_s=wall,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("recovery", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x") as f:
        for i, row in enumerate(
            map(json.loads, (args.folder / "summary.jsonl").read_text().splitlines())
        ):
            name = "{alias}-{task}-{seed}-{limit}.lsmap".format(**row)
            m = SamplingMap.open(args.folder / name)
            if not m.complete:
                m = SamplingMap.open(args.recovery / name)
            if not m.complete:
                raise RuntimeError("expected complete source")
            for item in simulate(m, {"task": row["task"], "seed": row["seed"]}):
                print(json.dumps(item), file=f, flush=True)
            print(i, name, flush=True)
