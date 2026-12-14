"""Numerical analysis of recorded long trajectories. No weight access required."""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

from sampling_maps import Domain, _core
from sampling_maps.analysis import Bounds
from sampling_maps.backends import Head, file_hash
from sampling_maps.certificate import live_boxes
from sampling_maps.domain import Metric, contains, volume
from thinking import CENTER


def scan(path, ref, compact):
    if file_hash(path) != ref["trace"]:
        raise ValueError("invalid native trace")
    d = Domain()
    q = d.index(*CENTER)
    solver = _core.IntervalSolver(d.native)
    metric = Metric(d, q)
    bounds = Bounds(metric)
    draws = _core.draws(ref["seed"], ref["tokens"])
    boxes = [d.full]
    milestone = []
    visits = fragments = alternate = 0
    peak = 1
    begin = time.perf_counter()
    with path.open("rb") as f:
        for j, u in enumerate(draws):
            token = struct.unpack("<I", f.read(4))[0]
            row = Head.unpack(f.read(160))
            rank = _core.select(row.scores, u, *CENTER)
            split, stats = solver.split(row.scores, u, boxes)
            visits += stats["visits"]
            fragments += stats["fragments"]
            if row.ids[rank] != token or not any(contains(b, q) for b in split[rank]):
                raise ValueError(f"anchor mismatch at {j}")
            previous = (bounds.best, *bounds.directions)
            for k, sub in split.items():
                if k != rank:
                    alternate += 1
                    for b in sub:
                        bounds.consider(b, j)
            if compact:
                if previous != (bounds.best, *bounds.directions):
                    boxes = live_boxes(bounds)
            else:
                boxes = split[rank]
            peak = max(peak, len(boxes))
            if j + 1 in (16, 64, 256, 1024, 2048, 4096, 8192, ref["through_close"], ref["tokens"]):
                r = bounds.report()
                milestone.append(
                    {
                        "depth": j + 1,
                        "radius": r["upper_exact"],
                        "first": r["first_difference"],
                        "boxes": len(boxes),
                        "other_prefixes": alternate,
                        "remaining": str(sum(map(volume, boxes))),
                    }
                )
    return {
        "compact": compact,
        "seconds": time.perf_counter() - begin,
        "visits": visits,
        "fragments": fragments,
        "peak": peak,
        "alternate": alternate,
        "token": bounds.report(),
        "milestones": milestone,
    }


def check(recording, target):
    _core.calibrate(False)
    _core.calibrate(True)
    previous = set()
    if target.exists():
        previous = {
            (r["alias"], r["task"]) for r in map(json.loads, target.read_text().splitlines())
        }
    with target.open("a") as out:
        for ref in map(json.loads, (recording / "summary.jsonl").read_text().splitlines()):
            name, task = ref["alias"], ref["task"]
            if (name, task) in previous:
                continue
            path = recording / (name + "-" + task + ".bin")
            first = scan(path, ref, True)
            second = scan(path, ref, False)
            for r in [first["token"]] + [
                d for sides in first["token"]["axes"].values() for d in sides.values()
            ]:
                if r["status"] == "bounded":
                    raise RuntimeError("unresolved certificate")

            def sig(t):
                return [
                    r["upper_exact"]
                    for r in [t] + [s for a in t["axes"].values() for s in a.values()]
                ]

            if sig(first["token"]) != sig(second["token"]):
                raise ValueError("radius differs")
            print(
                json.dumps(
                    {
                        "alias": name,
                        "task": task,
                        "tokens": ref["tokens"],
                        "compact": first,
                        "full": second,
                    }
                ),
                file=out,
                flush=True,
            )
            print(
                name,
                task,
                ref["tokens"],
                first["token"]["first_difference"],
                second["alternate"],
                second["peak"],
                round(first["seconds"], 3),
                round(second["seconds"], 3),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("recording", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    check(a.recording, a.target)
