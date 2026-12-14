"""Hold analytic threshold splitting fixed. Compare interval T against a direct scan of T."""

import argparse
import json
import random
import time
from pathlib import Path

from archive import load
from sampling_maps import Domain, _core


def compute(d, model, meta, enumerate_all):
    solver = _core.IntervalSolver(
        d.native, enumeration_limit=d.axes[0].size if enumerate_all else 0
    )
    draws = _core.draws(meta["seed"], meta["limit"], model.rng)
    start = time.perf_counter()
    stack = [((), [d.full])]
    stats = {"nodes": 0, "visits": 0, "weights": 0, "singleton": 0, "fragments": 0}
    leaves = []
    while stack:
        prefix, pop = stack.pop()
        h = model.head(prefix)
        split, t = solver.split(h.scores, draws[len(prefix)], pop)
        for k in ("visits", "weights", "singleton", "fragments"):
            stats[k] += t[k]
        stats["nodes"] += 1
        for j, regions in split.items():
            token = h.ids[j]
            ids = prefix + (token,)
            if model.eog(token) or len(ids) == meta["limit"]:
                leaves.extend((b, ids) for b in regions)
            else:
                stack.append((ids, regions))
    stats["seconds"] = time.perf_counter() - start
    stats["boxes"] = len(leaves)
    return stats, leaves


def check(d, a, b):
    idx = _core.RegionIndex(d.full, [p[0] for p in a])
    _core.RegionIndex(d.full, [p[0] for p in b])
    for box, label in b:
        if not all(a[i][1] == label for i in idx.intersect(box)):
            raise ValueError("temperature scan mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sizes", type=int, nargs="+", default=[9, 129, 257, 1025, 4097])
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    rng = random.Random(137)
    print(_core.calibrate(False), flush=True)
    with a.out.open("x") as f:
        for i in range(32):
            meta, model, orig, _, _ = load(a.archive, "dense", i)
            for size in a.sizes:
                d = Domain.parse(
                    {
                        **orig.spec(),
                        "temperature": Domain([0.5 + j / (size - 1) for j in range(size)]).spec()[
                            "temperature"
                        ],
                    }
                )
                for rep in range(a.reps):
                    modes = ["enumerate", "interval"]
                    rng.shuffle(modes)
                    runs = {k: compute(d, model, meta, k == "enumerate") for k in modes}
                    check(d, *(r[1] for r in runs.values()))
                    print(
                        json.dumps(
                            {
                                "task": i,
                                "size": size,
                                "rep": rep,
                                "domain": str(d.count),
                                **{key: r[0] for key, r in runs.items()},
                            }
                        ),
                        file=f,
                        flush=True,
                    )
            print(i, flush=True)
