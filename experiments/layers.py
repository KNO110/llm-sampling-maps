"""Simulate healthy single-path KV on a compacted trie of real output histories.

Every policy sees only the distance minimum of each current region union.
No scheduling decision uses the length, grade or children of a future edge.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.domain import Domain, Metric
from sampling_maps.storage import require


@dataclass
class Segment:
    start: int
    end: int
    representative: int
    distance: int
    children: list
    terminal: list


def common(a, b, cap):
    for j, x, y in zip(range(cap), a, b):
        if x != y:
            return j
    return cap


def compress(m, use_parent=False):
    require(m.complete, "use a complete map")
    q = m.domain.anchor(m.metadata.get("anchor"))
    metric = Metric(m.domain, q)
    if use_parent:
        parent = Domain.parse(m.metadata["window"]["parent_domain"])
        ref = Metric(parent, parent.index(*m.domain.values(q)))
        metric.scale = ref.scale
        metric.denominator = ref.denominator
    distances = {}
    for b in m.regions:
        d = metric.lower(b)
        distances[b[-1] - 1] = min(distances.get(b[-1] - 1, d), d)
    ids = [a["ids"] for a in m.answers]
    groups = {0: sorted(range(len(ids)), key=ids.__getitem__)}
    nodes = [None]
    waiting = [(0, 0)]
    while waiting:
        index, start = waiting.pop()
        labels = groups.pop(index)
        first, last = ids[labels[0]], ids[labels[-1]]
        depth = common(first, last, min(len(first), len(last)))
        dist = min(distances[i] for i in labels)
        require(depth >= start, "bad edge")
        if depth == len(first):
            require(len(labels) == 1, "terminal prefix of another output")
            nodes[index] = Segment(start, depth, labels[0], dist, [], labels)
            continue
        children = []
        terminal = []
        for _, group in groupby(labels, key=lambda i, depth=depth: ids[i][depth]):
            sub = list(group)
            if len(ids[sub[0]]) == depth + 1:
                require(len(sub) == 1, "terminal prefix of another output")
                terminal.extend(sub)
            else:
                j = len(nodes)
                groups[j] = sub
                children.append(j)
                nodes.append(None)
                waiting.append((j, depth + 1))
        nodes[index] = Segment(start, depth + 1, labels[0], dist, children, terminal)
    require(
        sum(s.end - s.start for s in nodes) == m.growth()[-1]["prefixes"], "prefix count mismatch"
    )
    return ids, distances, nodes, metric


def priority(s, method):
    d = s.distance
    if method == "dfs":
        return -s.start, d
    if method == "exact":
        return d, -s.start
    # In a band with q fractional bits, round only the priority down.
    # Within one band, a deeper node wins over a closer shallow one.
    q = int(method)
    shift = max(0, d.bit_length() - 1 - q)
    group = (d >> shift) << shift
    return group, -s.start, d


def simulate(m, tree, method):
    ids, distances, nodes, metric = tree
    total = sum(n.end - n.start for n in nodes)
    anchor = next(j for j, x in distances.items() if not x)
    queue = [(priority(nodes[0], method), 0)]
    resolved = set()
    n = replayed = 0
    last = []
    cap = 0
    time_to_grade = None
    samples = {}
    stops = [25, 50, 75, 100]

    def progress():
        nearest = min((d for j, d in distances.items() if j not in resolved), default=None)
        radial = (
            0
            if nearest == 0
            else float(m.domain.measure(metric.interior(nearest)))
            if nearest is not None
            else 1.0
        )
        return {"answers": len(resolved), "radius": metric.exact(nearest), "radial_share": radial}

    ref = m.answers[anchor]["verdict"]
    unknown = min(
        (d for j, d in distances.items() if m.answers[j]["verdict"] not in ("pass", "fail")),
        default=metric.denominator + 1,
    )
    target = min(
        (
            d
            for j, d in distances.items()
            if m.answers[j]["verdict"] in ("pass", "fail") and m.answers[j]["verdict"] != ref
        ),
        default=None,
    )
    possible = ref in ("pass", "fail") and target is not None and unknown >= target
    required = {j for j, d in distances.items() if possible and d < target}
    while queue:
        _, idx = heapq.heappop(queue)
        s = nodes[idx]
        path = ids[s.representative]
        keep = common(last, path, min(cap, s.start))
        replayed += max(0, s.start - keep - 1)
        n += s.end - s.start
        while stops and n + replayed > math.ceil(total * stops[0] / 100):
            samples[stops.pop(0)] = progress()
        last = path
        cap = s.end - 1
        resolved.update(s.terminal)
        for j in s.children:
            heapq.heappush(queue, (priority(nodes[j], method), j))
        if (
            possible
            and time_to_grade is None
            and required <= resolved
            and any(
                distances[i] == target
                and m.answers[i]["verdict"] in ("pass", "fail")
                and m.answers[i]["verdict"] != ref
                for i in resolved
            )
        ):
            time_to_grade = {
                "nodes": n,
                "replay": replayed,
                "heads": n + replayed,
                "answers": len(resolved),
            }
    for f in stops:
        samples[f] = progress()
    require(len(resolved) == len(ids) and n == total, "incomplete simulated traversal")
    return {
        "method": method,
        "prefixes": n,
        "replay": replayed,
        "answers": len(ids),
        "samples": samples,
        "to_grade": time_to_grade,
    }


def run(paths, target, summary=None):
    with target.open("w") as f:
        for folder, path, parent in paths:
            m = SamplingMap.open(path)
            require(m.complete, "missing completed study")
            tree = compress(m, parent)
            for method in ("exact", "3", "2", "1", "0", "dfs"):
                r = simulate(m, tree, method)
                print(
                    json.dumps({"group": folder, "name": path.stem, **r}, separators=(",", ":")),
                    file=f,
                )
    aggregate(target, summary)


def aggregate(target, summary=None):
    import statistics

    groups = defaultdict(list)
    for r in map(json.loads, target.read_text().splitlines()):
        groups[(r["group"], r["method"])].append(r)
    saved = []
    for (group, method), data in groups.items():
        cases = [r["to_grade"] for r in data if r["to_grade"]]
        item = {
            "group": group,
            "method": method,
            "tasks_with_seeds": len(data),
            "prefixes": sum(r["prefixes"] for r in data),
            "replay": sum(r["replay"] for r in data),
            "mean_radial_share": {
                i: statistics.mean(r["samples"][i]["radial_share"] for r in data)
                for i in ("25", "50", "75", "100")
            },
            "grade_changes": len(cases),
            "to_grade_unique": sum(r["nodes"] for r in cases),
            "to_grade_replay": sum(r["replay"] for r in cases),
        }
        saved.append(item)
        print(group, method, item["replay"], round(item["mean_radial_share"]["50"], 5))
    if summary:
        summary.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in saved))


def inputs(root):
    base = root / "verified" / "runs"
    for path in sorted((base / "held").glob("*.lsmap")):
        recovered = base / "recovercheck" / path.name
        yield "arithmetic", recovered if recovered.exists() else path, False
    yield "interaction", root / "graded" / "wide" / "nanbeige-he129-numeric.lsmap", True
    for folder in ("longgrid", "plaingrid"):
        for path in sorted((root / "graded" / folder).glob("nanbeige-*.lsmap")):
            if "-window" not in path.stem:
                yield folder, path, False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    run(inputs(args.root), args.target, args.summary)
