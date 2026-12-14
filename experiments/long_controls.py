"""Fresh native rollouts at predetermined points on long maps. No code execution."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import LlamaCpp, SamplingMap, _core
from sampling_maps.analysis import divergence
from thinking import CONTEXT, render, template


def check(engine, alias, fmt, folder, record, points, data, out, until):
    name = f"{alias}-{record['task']}"
    prompt, _ = render(fmt, record["task"], data, record["enabled"])
    m = SamplingMap.open(folder / (name + ".lsmap"))
    if m.metadata["profile"]["model_sha256"] != engine.id["model_sha256"]:
        raise ValueError("model digest changed")
    for point in points:
        if time.time() > until - 180:
            return False
        answer = m.lookup(*point)
        if answer["status"] != "known":
            continue
        t = time.perf_counter()
        ids, heads = engine.reference(prompt, record["seed"], 20, record["limit"], point)
        elapsed = time.perf_counter() - t
        diff = divergence(ids, answer["ids"])
        draws = _core.draws(record["seed"], len(ids))
        scalar = all(
            h.ids[_core.select(h.scores, draws[i], *point)] == ids[i] for i, h in enumerate(heads)
        )
        row = {
            "alias": alias,
            "folder": folder.name,
            "task": record["task"],
            "point": point,
            "seconds": elapsed,
            "tokens": len(ids),
            "first_difference": diff,
            "scalar": scalar,
            "match": list(ids) == answer["ids"],
        }
        print(json.dumps(row), file=out, flush=True)
        print(name, point, len(ids), diff, scalar, round(elapsed, 3), flush=True)
        if diff is not None or not scalar:
            raise RuntimeError("native mismatch")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("datasets", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--groups", nargs="+", default=["longgrid", "plaingrid"])
    p.add_argument("--aliases", nargs="+", default=["nanbeige"])
    args = p.parse_args()
    with args.out.open("x") as f:
        for alias in args.aliases:
            engine = LlamaCpp(args.models / (alias + ".gguf"), context=CONTEXT)
            fmt, _ = template(args.models / (alias + ".gguf"))
            for group in args.groups:
                folder = args.runs / group
                if not (folder / "summary.jsonl").exists():
                    continue
                points = [(0.55, 0.93, 0.0), (0.65, 0.97, 0.03)]
                for r in map(json.loads, (folder / "summary.jsonl").read_text().splitlines()):
                    if r["alias"] == alias and not check(
                        engine, alias, fmt, folder, r, points, args.datasets, f, args.until
                    ):
                        raise SystemExit(0)
            del engine
