"""Same-host, same-point comparison of precomputation and on-demand cached sampling."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from tasks import ANCHOR, DEVELOPMENT, integer_task

SIZES = (1, 10, 100, 1000, 10000)


def materialize(engine, prompt, pts, folder):
    start = time.perf_counter()
    m = MapBuilder(engine, Domain()).build(prompt, 42, max_tokens=16, max_nodes=5000)
    if not m.complete:
        raise RuntimeError("incomplete precomputation")
    built = time.perf_counter() - start
    path = folder / "sample.lsmap"
    m.save(path)
    saved = time.perf_counter() - start
    opened = SamplingMap.open(path)
    loaded = time.perf_counter() - start
    times = {}
    answers = []
    for j, pt in enumerate(pts, 1):
        answers.append(tuple(opened.lookup(*pt)["ids"]))
        if j in SIZES:
            times[j] = time.perf_counter() - start
    return answers, {
        "build_s": built,
        "save_s": saved - built,
        "open_s": loaded - saved,
        "total_s": times,
        "oracle_calls": m.metadata["stats"]["nodes"],
        "bytes": path.stat().st_size,
    }


def cached(engine, prompt, pts):
    start = time.perf_counter()
    engine.prepare(prompt, 20, 16)
    draws = _core.draws(42, 16)
    table = {}
    answers = []
    times = {}
    counts = {}
    for j, pt in enumerate(pts, 1):
        prefix = ()
        for u in draws:
            if prefix not in table:
                table[prefix] = engine.head(prefix)
            h = table[prefix]
            token = h.ids[_core.select(h.scores, u, *pt)]
            prefix = prefix + (token,)
            if engine.eog(token):
                break
        answers.append(prefix)
        if j in SIZES:
            times[j] = time.perf_counter() - start
            counts[j] = len(table)
    return answers, {"total_s": times, "oracle_calls": counts, "backend": engine.stats()}


def shared(engine, prompt, pts):
    start = time.perf_counter()
    engine.prepare(prompt, 20, 16)
    times = {}
    answers = []
    for j, pt in enumerate(pts[:100], 1):
        ids, _ = engine.direct(42, 16, pt)
        answers.append(ids)
        if j in SIZES:
            times[j] = time.perf_counter() - start
    return answers, {"total_s": times, "backend": engine.stats()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--aliases", nargs="+", default=["nanbeige", "qwen06"])
    p.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 3, 7])
    a = p.parse_args()
    order = random.Random(137)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    with a.output.open("x") as f, tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        for alias in a.aliases:
            engine = LlamaCpp(a.models / (alias + ".gguf"))
            engine.reference("One, two,", 35183, 20, 8, ANCHOR)
            for i in a.tasks:
                name, prompt, _ = integer_task(alias, DEVELOPMENT[i])
                pts = (
                    np.random.default_rng(409013 + i)
                    .uniform([0.5, 0.9, 0], [1.5, 1, 0.1], size=(max(SIZES), 3))
                    .astype(np.float32)
                    .tolist()
                )
                methods = ["materialize", "cached", "shared"]
                order.shuffle(methods)
                results = {}
                for method in methods:
                    if method == "materialize":
                        results[method] = materialize(engine, prompt, pts, Path(temp))
                    elif method == "cached":
                        results[method] = cached(engine, prompt, pts)
                    else:
                        results[method] = shared(engine, prompt, pts)
                ref = results["materialize"][0]
                if results["cached"][0] != ref or results["shared"][0] != ref[:100]:
                    raise RuntimeError("same-point comparison failed")
                row = {
                    "alias": alias,
                    "task": name,
                    "checks": len(ref),
                    "methods": {k: results[k][1] for k in methods},
                }
                print(json.dumps(row), file=f, flush=True)
                print(
                    alias,
                    name,
                    [
                        (k, round(v[1]["total_s"][max(v[1]["total_s"])], 3))
                        for k, v in results.items()
                    ],
                    flush=True,
                )
            del engine
