"""Independent b13171 controls for greedy and extended-temperature regions."""

import argparse
import json
import random
from pathlib import Path

from boundaries import HEADER, POINT
from sampling_maps import Domain, _core
from sampling_maps.backends import Head, file_hash
from sampling_maps.domain import value

TEMPS = [
    0.0,
    1e-36,
    1e-7,
    0.0001,
    0.01,
    0.03125,
    0.1,
    0.25,
    0.5,
    1.0,
    1.5,
    2.0,
    4.0,
    8.0,
    32.0,
    1e18,
    value(0x7F7FFFFF),
]


def rows(folder, rng):
    for line in (folder / "summary.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["alias"] != "nanbeige":
            continue
        path = folder / f"nanbeige-{r['task']}.bin"
        if file_hash(path) != r["trace"]:
            raise ValueError("recording digest changed")
        raw = path.read_bytes()
        for i in sorted(rng.sample(range(min(2049, r["tokens"])), 40)):
            yield r["seed"], i, Head.unpack(raw[i * 164 + 4 : i * 164 + 164]), "recorded"
    for j in range(160):
        base = rng.choice((-90.0, -40.0, 0.0, 12.0, 31.0, 90.0))
        step = rng.choice((0.0, 2**-13, 0.01, 0.25, 1.5, 4.0))
        logits = [base - step * i for i in range(20)]
        h = Head.unpack(Head(tuple(range(20)), tuple(logits)).pack())
        yield rng.randint(1, 2**31), j, h, "synthetic"


def make(source, dest):
    rng = random.Random(30144)
    d = Domain((0.03125, 4.0), [0.5, 0.9, 0.95, 1], [0.0, 0.01, 0.05, 0.1, 1.0])
    solver = _core.IntervalSolver(d.native)
    grid = Domain(TEMPS, [0.9, 0.95, 1], [0.0, 0.05, 1])
    points_solver = _core.IntervalSolver(grid.native)
    out = {
        "expf": _core.calibrate(False),
        "tail": _core.calibrate_tail(),
        "rows": 0,
        "checks": 0,
        "recorded": 0,
        "synthetic": 0,
        "greedy": 0,
        "continuous": 0,
        "discrete": 0,
    }
    with dest.open("xb") as f:
        for seed, depth, h, group in rows(source, rng):
            u = _core.draws(seed, depth + 1)[-1]
            checks = {}
            for dom, solve in [(grid, points_solver), (d, solver)]:
                split, _ = solve.split(h.scores, u, [dom.full])
                parts = [(b, k) for k, v in split.items() for b in v]
                index = _core.RegionIndex(dom.full, [b for b, _ in parts])
                if dom is grid:
                    probes = {(i, j, j) for i in range(len(TEMPS)) for j in range(3)}
                    out["discrete"] += len(probes)
                else:
                    probes = set()
                    for b, _ in rng.sample(parts, min(16, len(parts))):
                        for i in (b[0] - 1, b[0], b[1] - 1, b[1]):
                            if 0 <= i < dom.axes[0].size:
                                probes.add((i, b[2], b[4]))
                    out["continuous"] += len(probes)
                for q in probes:
                    coords = tuple(a.raw(k) for a, k in zip(dom.axes, q))
                    rank = parts[index.lookup(q)][1]
                    if rank != _core.select(h.scores, u, *dom.values(q)):
                        raise ValueError("scalar mismatch")
                    checks[coords] = h.ids[rank]
            if len(checks) > 120:
                raise ValueError("too many challenge points")
            f.write(HEADER.pack(seed, depth, len(checks)))
            f.write(h.pack())
            for pt, label in sorted(checks.items()):
                f.write(POINT.pack(*pt, label))
            out["rows"] += 1
            out[group] += 1
            out["checks"] += len(checks)
            out["greedy"] += sum(t == 0 for t, p, m in checks)
    out["sha256"] = file_hash(dest)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    print(json.dumps(make(a.source, a.dest)))
