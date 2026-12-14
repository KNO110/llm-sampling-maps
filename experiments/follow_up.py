"""Additional GSM8K grade-search comparison. See research/follow-up.md."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
from sampling_maps import Checker, Domain, LlamaCpp, MapBuilder, _core
from sampling_maps.backends import file_hash
from tasks import ANCHOR, chat


def selected(source):
    meta = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "datasets.json").read_text()
    )
    if file_hash(source) != meta["gsm8k"]["sha256"]:
        raise ValueError("unexpected test split")
    tasks = pq.read_table(source).to_pylist()
    excluded = set(random.Random(409013).sample(range(len(tasks)), 16))
    selected = random.Random(1843).sample([i for i in range(len(tasks)) if i not in excluded], 40)
    for i in selected:
        target = int(tasks[i]["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
        yield i, chat("nanbeige", tasks[i]["question"]), Checker("integer", target)


def run(model, source, output):
    engine = LlamaCpp(model)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    engine.reference("One, two,", 35183, 20, 8, ANCHOR)
    order = random.Random(1811)
    with output.open("x") as f:
        for index, prompt, checker in selected(source):
            for seed in [42, 71]:
                methods = ["build", "bounded", "prefix"]
                order.shuffle(methods)
                observations = []
                certificates = set()
                for method in methods:
                    b = MapBuilder(
                        engine,
                        Domain(),
                        checker=checker,
                        strategy="dfs" if method == "build" else "bounded_dfs",
                        prefix_pruning=method == "prefix",
                    )
                    heads = {}
                    kwargs = {"max_nodes": 6000, "max_seconds": 50, "record_head": heads.setdefault}
                    start = time.perf_counter()
                    if method == "build":
                        report = b.build(prompt, seed, max_tokens=16, **kwargs).stability()
                    else:
                        report = b.search(prompt, seed, max_tokens=16, **kwargs)
                    cost = time.perf_counter() - start
                    verdict = report.get("verdict") or {}
                    m = b.last_map
                    stats = m.metadata["stats"]
                    grade = m.lookup().get("verdict")
                    if verdict.get("status") in ("exact", "unchanged"):
                        certificates.add((verdict["status"], verdict["upper_exact"], grade))
                    checks = 0
                    if method == "prefix":
                        for point in (ANCHOR, verdict.get("point")):
                            if not point:
                                continue
                            ids, trace = engine.reference(prompt, seed, 20, 16, point)
                            if list(ids) != m.lookup(*point).get("ids") or any(
                                heads.get(ids[:i]) != h for i, h in enumerate(trace)
                            ):
                                raise RuntimeError(
                                    f"native control mismatch on {index}, seed {seed}"
                                )
                            checks += 1
                    observations.append(
                        {
                            "method": method,
                            "status": verdict.get("status"),
                            "radius": verdict.get("upper_exact"),
                            "seconds": cost,
                            "nodes": stats["nodes"],
                            "skipped": stats["matching_grade_prefixes"],
                            "checks": checks,
                            "anchor": grade,
                            "reason": stats["reason"],
                            "peak_rss": stats["peak_rss"],
                            "grade_s": stats["grade_s"],
                            "samples": m.summary()["points"],
                            "unknown": m.summary()["unknown"],
                        }
                    )
                if len(certificates) > 1:
                    raise RuntimeError(f"contradictory results for {index}, seed {seed}")
                print(
                    json.dumps({"index": index, "seed": seed, "runs": observations}),
                    file=f,
                    flush=True,
                )
                print(
                    index,
                    seed,
                    [(r["method"], r["nodes"], r["status"]) for r in observations],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.model, a.source, a.output)
