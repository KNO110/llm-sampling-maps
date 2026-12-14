"""Make private boundary challenges for the independent b13171 C++ sampler."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

from sampling_maps import Domain, _core
from sampling_maps.backends import Head
from sampling_maps.domain import value

HEADER = struct.Struct("<III")
POINT = struct.Struct("<IIII")


def challenge(root, path):
    d = Domain()
    solver = _core.IntervalSolver(d.native)
    total = 0
    with path.open("xb") as f:
        for phase, n in (("repro-short", 32), ("repro-long", 4)):
            for i in range(n):
                base = root / phase / f"case-{i}-box"
                r = json.loads(base.with_suffix(".json").read_text())
                raw = base.with_suffix(".head").read_bytes()
                depths = {}
                for leaf in r["leaves"]:
                    for depth, idx in enumerate(leaf["path"]):
                        if depths.setdefault(idx, depth) != depth:
                            raise ValueError("ambiguous depth")
                draws = _core.draws(r["seed"], r["limit"])
                for idx in range(r["nodes"]):
                    depth = depths[idx]
                    h = raw[idx * 160 : idx * 160 + 160]
                    head = Head.unpack(h)
                    parts, _ = solver.split(head.scores, draws[depth], [d.full])
                    rows = [(b, k) for k, boxes in parts.items() for b in boxes]
                    spatial = _core.RegionIndex(d.full, [b for b, k in rows])
                    points = set()
                    # Include endpoints and their immediate neighbors across all axes.
                    size = len(rows)
                    for j in sorted(
                        {int(p * (size - 1) / min(11, size)) for p in range(min(11, size) + 1)}
                    ):
                        b, _k = rows[j]
                        for edge in (0, 1):
                            v = [b[2 * t + edge] - edge for t in range(3)]
                            points.add(tuple(v))
                            for a in range(3):
                                q = v.copy()
                                q[a] += 1 if edge else -1
                                if 0 <= q[a] < d.axes[a].size:
                                    points.add(tuple(q))
                    points.add(d.index(1.0, 0.95, value(1)))
                    points.add(d.index(0.5, 1.0, 0.0))
                    points.add(d.index(1.5, 0.9, 0.1))
                    f.write(HEADER.pack(r["seed"], depth, len(points)))
                    f.write(h)
                    for q in sorted(points):
                        rank = rows[spatial.lookup(q)][1]
                        f.write(POINT.pack(*(a.raw(p) for a, p in zip(d.axes, q)), head.ids[rank]))
                    total += len(points)
                print(phase, i, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    challenge(a.archive, a.out)
