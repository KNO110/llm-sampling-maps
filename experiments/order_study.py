"""Policy comparison with exact prefix and KV replay counts on completed maps.

For each historical map its terminal regions give the union for each active
prefix. No priority uses answers, future costs, lengths or grades.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.domain import Metric, project
from sampling_maps.window import optimize


def prior(metric, b):
    q = project(b, metric.anchor)
    dist = metric.distance(q)
    volume = metric.domain.measure(b)
    tails = []
    for i, (p, c) in enumerate(zip(q, metric.anchor)):
        a = metric.domain.axes[i]
        if p < c:
            tails.append(a.measure(0, p + 1))
        if p > c:
            tails.append(a.measure(p, a.size))
    return {
        "distance": -dist,
        "face": min(tails, default=Fraction(1)),
        "orthant": math.prod(tails),
        "volume": volume,
    }


def tree(m, metric):
    sets = defaultdict(list)
    for b in m.regions:
        sets[b[-1]].append(b)
    priorities = {}
    kids = defaultdict(set)
    labels = {}
    for j, a in enumerate(m.answers, 1):
        ids = tuple(a["ids"])
        labels[ids] = j
        leaf = {}
        for b in sets[j]:
            for name, val in prior(metric, b).items():
                leaf[name] = (
                    leaf.get(name, 0) + val if name == "volume" else max(leaf.get(name, val), val)
                )
        for depth in range(len(ids)):
            p = ids[:depth]
            kids[p].add(ids[: depth + 1])
            rank = priorities.setdefault(p, {})
            for name, val in leaf.items():
                rank[name] = (
                    rank.get(name, 0) + val if name == "volume" else max(rank.get(name, val), val)
                )
    return kids, labels, priorities, sets


def simulate(m, metric, t, mode):
    kids, labels, priority, sets = t
    queue = [(0, 0, ())]
    unresolved = set(sets)
    max_work = m.metadata["stats"]["nodes"]
    budgets = defaultdict(list)
    for f in (25, 50, 75):
        budgets[math.ceil(f * max_work / 100)].append(f)
    evaluated = 0
    replayed = 0
    last = ()
    while queue:
        _, depth, prefix = heapq.heappop(queue)
        common = 0
        for x, y in zip(last, prefix):
            if x != y:
                break
            common += 1
        replayed += max(0, len(prefix) - common - 1)
        last = prefix
        evaluated += 1
        for child in sorted(kids[prefix]):
            if child in labels:
                unresolved.remove(labels[child])
            else:
                heapq.heappush(queue, (-priority[child][mode], depth - 1, child))
        if evaluated in budgets:
            unknown = [b for j in sorted(unresolved) for b in sets[j]]
            radius = min((metric.lower(b) for b in unknown), default=None)
            if radius != 0:
                start = metric.interior(radius) if radius is not None else m.domain.full
                box, proof = optimize(metric, unknown, start, "numeric")
                if not proof["optimal"]:
                    raise ValueError("unresolved optimum")
                best = float(m.domain.measure(box))
                radial = float(m.domain.measure(start))
            else:
                best = radial = 0.0
            for f in budgets[evaluated]:
                yield {
                    "method": mode,
                    "work": f,
                    "nodes": evaluated,
                    "replay": replayed,
                    "anchor": radius != 0,
                    "radial": radial,
                    "optimal": best,
                }
        if evaluated >= max(budgets):
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("recovery", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x") as f:
        for index, row in enumerate(
            map(json.loads, (args.folder / "summary.jsonl").read_text().splitlines())
        ):
            name = "{alias}-{task}-{seed}-{limit}.lsmap".format(**row)
            m = SamplingMap.open(args.folder / name)
            if not m.complete:
                m = SamplingMap.open(args.recovery / name)
            if not m.complete:
                raise RuntimeError("expected complete source")
            metric = Metric(m.domain, m.domain.anchor())
            t = tree(m, metric)
            for mode in ("distance", "volume", "face", "orthant"):
                for r in simulate(m, metric, t, mode):
                    print(
                        json.dumps(dict(task=row["task"], seed=row["seed"], **r)),
                        file=f,
                        flush=True,
                    )
            print(index, flush=True)
