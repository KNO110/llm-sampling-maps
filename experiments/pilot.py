"""First full binary32 GPU pilot. Requires the private three/ request file."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import _core
from sampling_maps.domain import Domain, contains, volume
from sampling_maps.llama import LlamaCpp


def trial(engine, solver, d, request, cap, limit, anchor_only=False):
    begin = time.perf_counter()
    prompt = request["prompt"]
    seed = request["seed"]
    profile = engine.prepare(prompt, 20, limit)
    draws = _core.draws(seed, limit)
    anchor = d.index(1.0, 0.95, 0.05)
    tasks = [((), [d.full])]
    answers = []
    seen = {}
    regions = []
    visited = 0
    stats = {}
    while tasks and visited < cap:
        prefix, pop = tasks.pop()
        head = engine.head(prefix)
        seen[prefix] = head
        visited += 1
        split, counters = solver.split(head.scores, draws[len(prefix)], pop)
        for k, v in counters.items():
            stats[k] = stats.get(k, 0) + v
        for rank, group in split.items():
            if anchor_only and not any(contains(b, anchor) for b in group):
                continue
            ids = prefix + (head.ids[rank],)
            if engine.eog(ids[-1]) or len(ids) == limit:
                answers.append(ids)
                regions.extend([(*b, len(answers) - 1) for b in group])
            else:
                tasks.append((ids, group))
    elapsed = time.perf_counter() - begin
    backend = engine.stats()
    if not anchor_only:
        for _, group in tasks:
            regions.extend([(*b, -1) for b in group])
        index = _core.RegionIndex(d.full, [b[:6] for b in regions])
    matches = 0
    direct = 0
    head_match = 0
    for q in (
        [anchor]
        if anchor_only
        else [
            anchor,
            (0, 0, 0),
            tuple(a.size - 1 for a in d.axes),
            d.index(0.9, 0.95, 0),
            d.index(1.25, 1, 0.05),
        ]
    ):
        if anchor_only:
            if not answers:
                continue
            n = 0
        else:
            n = regions[index.lookup(q)][-1]
        if n < 0:
            continue
        ids, rows = engine.reference(prompt, seed, 20, limit, d.values(q))
        direct += 1
        matches += int(ids == answers[n])
        head_match += int(all(seen.get(ids[:i]) == h for i, h in enumerate(rows)))
    unknown = sum(volume(b) for b in regions if b[-1] < 0)
    return {
        "group": request["group"],
        "i": request["i"],
        "limit": limit,
        "seed": seed,
        "anchor_only": anchor_only,
        "nodes": visited,
        "answers": len(answers),
        "boxes": len(regions),
        "unknown": str(unknown) if not anchor_only else None,
        "points": str(d.count),
        "checks": direct,
        "token_match": matches,
        "head_match": head_match,
        "seconds": elapsed,
        "backend": backend,
        "stats": stats,
        "model": profile["model_sha256"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    requests = {(x["group"], x["i"]): x for x in json.loads(args.requests.read_text())}
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    d = Domain()
    solver = _core.IntervalSolver(d.native)
    engine = LlamaCpp(args.model)
    print(json.dumps(engine.id), flush=True)
    engine.reference("Answer with a number. Two plus two is", 35183, 20, 8, (1.0, 0.95, 0.05))
    queue = [("dense", 11, 16, 4096, False)]
    queue.extend(("dense", i, 16, 4096, False) for i in range(32) if i != 11)
    queue.extend(("long", i, 64, 6000, False) for i in range(4))
    with args.output.open("x") as f:
        for group, i, limit, cap, one in queue:
            row = trial(engine, solver, d, requests[group, i], cap, limit, one)
            print(json.dumps(row), file=f, flush=True)
            print(
                group,
                i,
                limit,
                row["nodes"],
                row["answers"],
                row["unknown"],
                row["seconds"],
                flush=True,
            )
            if row["checks"] != row["token_match"] or row["checks"] != row["head_match"]:
                raise RuntimeError("native control mismatch")
        del engine
        engine = LlamaCpp(args.model, context=6144)
        for i in range(4):
            row = trial(engine, solver, d, requests["long", i], 2048, 2048, True)
            row["context"] = 6144
            print(json.dumps(row), file=f, flush=True)
            if row["checks"] != 1 or row["token_match"] != 1 or row["head_match"] != 1:
                raise RuntimeError("long native control mismatch")


if __name__ == "__main__":
    main()
