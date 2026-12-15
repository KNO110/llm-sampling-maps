"""Grade the fixed-domain study in local disposable containers and score point controls."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from code_check import IMAGE
from code_holdout import CENTER, DOMAIN, schedule
from deep_grade import Evaluator, extract_code
from sampling_maps import SamplingMap
from sampling_maps.analysis import divergence
from sampling_maps.backends import file_hash
from sampling_maps.domain import Metric
from sampling_maps.storage import require, sha
from scipy.stats import qmc

RANGES = ((0.5995, 0.6005), (0.94995, 0.95005), (0, 0.02))
WIDTHS = (3, 5, 9)


def trajectory_count(m, labels):
    ordered = sorted(m.answers[j - 1]["ids"] for j in set(labels))
    previous = None
    total = 0
    for ids in ordered:
        shared = divergence(ids, previous) if previous is not None else -1
        require(shared is not None, "duplicate label history")
        total += len(ids) - shared - 1
        previous = ids
    return total


def candidates(name, method, width):
    anchor = DOMAIN.index(*CENTER)
    if method == "grid":
        axes = [[a + (b - a) * t / (width - 1) for t in range(width)] for a, b in RANGES]
        out = [DOMAIN.index(*p) for p in itertools.product(*axes)]
        require(anchor in out and len(set(out)) == width**3, "incorrect grid")
        return out
    seed = int.from_bytes(hashlib.sha256(f"{name}/{method}".encode()).digest()[:4], "little")
    k = width**3 - 1
    if method == "sobol":
        samples = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(10)[:k]
    elif method == "random":
        gen = random.Random(seed)
        samples = [[gen.random() for _ in range(3)] for j in range(k)]
    else:
        raise ValueError(method)
    return [anchor] + [
        DOMAIN.index(*(a + (b - a) * float(u) for (a, b), u in zip(RANGES, pt))) for pt in samples
    ]


def one_control(m, report, name, method, width):
    points = candidates(name, method, width)
    metric = Metric(m.domain, m.domain.index(*CENTER))
    labels = [m.regions[m.index.lookup(p)][-1] for p in points]
    require(all(labels), "point experiment on an incomplete map")
    grades = [m.answers[j - 1]["verdict"] for j in labels]
    anchor = m.lookup(*CENTER)
    out = {
        "method": method,
        "width": width,
        "points": len(points),
        "distinct": len(set(points)),
        "prefixes": trajectory_count(m, labels),
        "direct": sum(len(m.answers[j - 1]["ids"]) for j in labels),
    }
    for key in ("token", "verdict"):
        truth = report.get(key)
        if not truth or truth["status"] != "exact":
            out[key] = {"status": truth["status"] if truth else "ungraded"}
            continue
        if key == "token":
            mask = [j != anchor["label"] for j in labels]
        else:
            mask = [grade in ("pass", "fail") and grade != anchor["verdict"] for grade in grades]
        d = min((metric.distance(p) for p, flag in zip(points, mask) if flag), default=None)
        from fractions import Fraction

        best = Fraction(truth["upper_exact"]) * metric.denominator
        require(d is None or d >= best, "point beats a certified minimum")
        out[key] = {
            "distance": metric.exact(d),
            "status": "miss" if d is None else "exact" if d == best else "farther",
        }
    return out


def axis_changes(m):
    # A finite product has an axis-only change iff an adjacent pair on an
    # axis line changes labels. Partial maps report positive evidence only.
    out = []
    for i in (0, 2, 4):
        witness = None
        for b in m.regions:
            if not b[6] or b[i + 1] == m.domain.full[i + 1]:
                continue
            cut = list(b[:6])
            cut[i], cut[i + 1] = b[i + 1], b[i + 1] + 1
            for index in m.index.intersect(cut):
                other = m.regions[index]
                if not other[6] or other[6] == b[6]:
                    continue
                q = [max(cut[j], other[j]) for j in (0, 2, 4)]
                upper = m.domain.values(q)
                q[i // 2] -= 1
                lower = m.domain.values(q)
                require(
                    m.lookup(*upper)["label"] == other[6] and m.lookup(*lower)["label"] == b[6],
                    "bad adjacent witness",
                )
                witness = [lower, upper]
                break
            if witness is not None:
                break
        out.append(witness if witness is not None else False if m.complete else None)
    return out


def review(m, r, task, evaluator, *, grid=None):
    models = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "models.json").read_text()
    )
    require(
        m.metadata["example"]["alias"] == r["alias"]
        and m.metadata["profile"]["model_sha256"] == models[r["alias"]]["sha"]
        and m.metadata["template_sha256"] == r["template_sha256"],
        "different model or chat profile",
    )
    fn = task["entry_point"]
    test = task["test"] + "\ncheck(" + fn + ")\n"
    if evaluator.execute(task["prompt"] + task["canonical_solution"], test) != "pass":
        raise RuntimeError("HumanEval reference failed")
    if evaluator.execute("pass", test) != "fail":
        raise RuntimeError("empty submission passed")
    require(
        m.domain.spec() == (DOMAIN.spec() if grid is None else grid)
        and m.complete == r["complete"]
        and r["unknown"] == str(m.counts[0])
        and r["answers"] == len(m.answers),
        "map and row differ",
    )
    require(
        m.metadata["mode"] == "strict"
        and m.metadata["thinking"]
        and m.metadata["seed"] == r["seed"],
        "unexpected generation profile",
    )
    details = []
    for j, a in enumerate(m.answers, 1):
        block = m.completion(j)
        program = extract_code(block.final, fn) if block.final else None
        a["verdict"] = evaluator.execute(program, test) if program else "ungraded"
        details.append(
            {
                "tokens": len(a["ids"]),
                "stop": a["stop"],
                "state": block.state,
                "verdict": a["verdict"],
                "points": str(m.counts[j]),
                "final_sha": sha(block.final.encode()) if block.final else None,
                "program_sha": sha(program.encode()) if program else None,
            }
        )
    m.metadata["checker"] = {"type": "final_only", "task": r["name"].split("-")[0], "image": IMAGE}
    answer = m.lookup(*CENTER)
    stable = m.stability(*CENTER)
    require(stable["token"]["upper_exact"] == r["token"], "reading changed radius")
    controls = []
    if m.complete:
        require(
            trajectory_count(m, range(1, len(m.answers) + 1)) == r["nodes"], "trie size changed"
        )
        if grid is None:
            controls = [
                one_control(m, stable, r["name"], method, w)
                for w in WIDTHS
                for method in ("grid", "random", "sobol")
            ]
    return {
        "anchor": answer["verdict"],
        "details": details,
        "axes": axis_changes(m),
        "controls": controls,
        "grades": dict(Counter(a["verdict"] for a in m.answers)),
        "stability": {
            k: {
                p: v[p]
                for p in ("status", "first_difference", "lower_exact", "upper_exact", "point")
            }
            if v
            else None
            for k, v in stable.items()
            if k in ("token", "verdict", "final_text")
        },
    }


def main(a):
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "datasets.json").read_text()
    )
    path = a.datasets / "humaneval.parquet"
    require(file_hash(path) == spec["humaneval"]["sha256"], "unexpected test data")
    tasks = pq.read_table(path).to_pylist()
    evaluator = Evaluator(a.datasets, a.cache, a.context)
    a.out.mkdir(parents=True, exist_ok=True)
    records = []
    plan = {f"he{i}-{seed}": (i, seed, group) for i, seed, group in schedule(True)}
    for r in map(json.loads, (a.source / "summary.jsonl").read_text().splitlines()):
        key = r["name"]
        require(
            key in plan and plan[key] == (r["index"], r["seed"], r["group"]), "unexpected cohort"
        )
        if "error" in r:
            records.append(r)
            continue
        file = a.source / (key + ".lsmap")
        if not file.exists():
            if a.partial:
                continue
            raise ValueError(f"missing map for {key}")
        require(file_hash(file) == r["digest"], "map checksum changed")
        dest = a.out / (key + ".json")
        if dest.exists():
            meta = json.loads(dest.read_text())
            require(
                meta["digest"] == r["digest"] and (a.out / file.name).is_file(),
                "use a new folder for a new run",
            )
        else:
            m = SamplingMap.open(file)
            meta = {**r, **review(m, r, tasks[r["index"]], evaluator)}
            m.save(a.out / file.name)
            dest.write_text(json.dumps(meta, indent=2) + "\n")
        print(key, meta["nodes"], meta["complete"], meta["grades"], flush=True)
        records.append(meta)
    require(records and len(records) == len({r["name"] for r in records}), "empty or duplicate run")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("datasets", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--context")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--cache", type=Path, required=True)
    main(p.parse_args())
