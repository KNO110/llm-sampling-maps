"""Offline comparisons on complete maps. Scores are clustered by task."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.domain import Metric
from scipy.stats import qmc, spearmanr
from tasks import SEEDS


def interval(a):
    values = np.asarray(a, float)
    return [
        float(np.mean(values)),
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    ]


def ratio(pairs):
    x, y = np.array(pairs, dtype=float).T
    if len(x) < 2 or y.sum() <= 0:
        return None
    ids = np.random.default_rng(409013).integers(len(x), size=(20000, len(x)))
    draws = x[ids].sum(1) / y[ids].sum(1)
    return [float(x.sum() / y.sum()), *map(float, np.quantile(draws, [0.025, 0.975]))]


def observed_radius(m, metric, points):
    """Report witness distances only. None means no witness was sampled."""
    anchor = m.lookup(*m.domain.values(metric.anchor))
    best = [None, None]
    for q in points:
        r = m.regions[m.index.lookup(q)]
        a = m.answers[r[-1] - 1]
        if r[-1] == anchor["label"]:
            continue
        d = metric.distance(q)
        if best[0] is None or d < best[0]:
            best[0] = d
        if a["verdict"] != anchor["verdict"] and (best[1] is None or d < best[1]):
            best[1] = d
    return best


def refine(m, metric, sequence, cost, kind):
    """Search along a line when a closer change is observed. No monotonicity assumption in the score."""
    origin = m.domain.values(metric.anchor)
    anchor = m.lookup(*origin)
    candidate = None
    radius = None
    a, b = 0.0, 1.0
    seen = set()
    for i in range(cost):
        if candidate is None or i % 3 == 0:
            q = sequence[i]
            key = None
        else:
            t = (a + b) * 0.5
            v = m.domain.values(candidate)
            q = m.domain.index(*(x + (y - x) * t for x, y in zip(origin, v)))
            if q in seen:
                q = sequence[i]
                key = None
            else:
                key = t
        seen.add(q)
        label = m.regions[m.index.lookup(q)][-1]
        changed = (
            label != anchor["label"]
            if kind == 0
            else m.answers[label - 1]["verdict"] != anchor["verdict"]
        )
        if changed:
            d = metric.distance(q)
            if radius is None or d < radius:
                radius = d
                if key is None:
                    candidate = q
                    a, b = 0.0, 1.0
                else:
                    b = key
            elif key is not None:
                b = key
        elif key is not None:
            a = key
    return radius


def compare_points(m, seed):
    d = m.domain
    metric = Metric(d, d.anchor())
    ends = [(ax.native.at(0), ax.native.at(ax.size - 1)) for ax in d.axes]

    def points(rows):
        return [d.index(*(a + (b - a) * float(t) for (a, b), t in zip(ends, row))) for row in rows]

    rng = np.random.default_rng(seed)
    sobol = points(qmc.Sobol(3, scramble=True, seed=seed).random_base2(10))
    uniform = points(rng.random((729, 3)))
    exact = m.stability()
    result = {}
    for side in [3, 5, 9]:
        n = side**3
        grid = points(product(np.linspace(0, 1, side), repeat=3))
        samples = {
            "grid": observed_radius(m, metric, grid),
            "random": observed_radius(m, metric, uniform[:n]),
            "sobol": observed_radius(m, metric, sobol[:n]),
            "adaptive": [refine(m, metric, sobol, n, i) for i in range(2)],
        }
        for method, best in samples.items():
            for i, key in enumerate(["token", "verdict"]):
                ref = exact[key]["upper_exact"]
                if ref is None:
                    if best[i] is not None:
                        raise ValueError("witness contradicts an unchanged domain")
                    state = "unchanged"
                elif best[i] is None:
                    state = "miss"
                else:
                    x = Fraction(best[i], metric.denominator)
                    if x < Fraction(ref):
                        raise ValueError("sample closer than exact certificate")
                    state = "over" if x > Fraction(ref) else "equal"
                result[f"{method}_{n}_{key}"] = {"state": state, "observed": metric.radius(best[i])}
    return result


def lookup_benchmark(m, seed):
    rng = np.random.default_rng(seed)
    v = rng.uniform([0.5, 0.9, 0.0], [1.5, 1.0, 0.1], (10000, 3)).tolist()
    samples = {}
    for n in [1, 10, 100, 1000, 10000]:
        times = []
        part = v[:n]
        for j in range(3):
            start = time.perf_counter_ns()
            for pt in part:
                m.lookup(*pt)
            times.append(time.perf_counter_ns() - start)
        samples[n] = int(np.median(times))
    return samples


def transfer(rows):
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    result = {}
    for key in ["token", "verdict"]:
        x = []
        y = []
        for group in by_task.values():
            if {r["seed"] for r in group} != set(SEEDS) or len(group) != len(SEEDS):
                continue
            anchor = next(r for r in group if r["seed"] == SEEDS[0])
            others = [r for r in group if r is not anchor]
            if any(not r.get("anchor") for r in group):
                continue
            m = anchor["methods"]["build"]
            if m[key + "_status"] not in ("unchanged", "exact"):
                continue
            # An unchanged box ranks above every possible finite change.
            x.append(2 if m[key + "_radius"] is None else float(Fraction(m[key + "_radius"])))
            y.append(sum(r["anchor"]["verdict"] == "pass" for r in others) / len(others))
        r = {"n": len(x), "unchanged": x.count(2)}
        if len(set(x)) > 1 and len(set(y)) > 1:
            from scipy.stats import rankdata

            r["rho"] = float(spearmanr(x, y).statistic)
            ids = np.random.default_rng(409013).integers(len(x), size=(20000, len(x)))
            a, b = (rankdata(np.asarray(v)[ids], axis=1) for v in (x, y))
            a -= a.mean(1, keepdims=True)
            b -= b.mean(1, keepdims=True)
            denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            mask = denom > 0
            rho = (a * b).sum(1)[mask] / denom[mask]
            r["ci"] = list(map(float, np.quantile(rho, [0.025, 0.975])))
            r["undefined_bootstrap"] = int((~mask).sum())
        result[key] = r
    return result


def analyze(folder, out):
    records = []
    raw = [json.loads(s) for s in (folder / "summary.jsonl").read_text().splitlines()]
    for idx, r in enumerate(raw):
        methods = {m["method"]: m for m in r["methods"]}
        r["methods"] = methods
        row = {k: r[k] for k in ("alias", "task", "seed", "limit")}
        if not methods["build"]["classified"]:
            continue
        name = "{alias}-{task}-{seed}-{limit}.lsmap".format(**r)
        path = folder / name
        if file_hash(path) != r["sha"]:
            raise ValueError(f"{name} checksum failed")
        start = time.perf_counter()
        m = SamplingMap.open(path)
        row["local_open_s"] = time.perf_counter() - start
        row["samples"] = compare_points(m, 409013 + idx)
        row["queries_ns"] = lookup_benchmark(m, 71 + idx)
        records.append(row)
        print(name, flush=True)
    by_task = defaultdict(list)
    for r in raw:
        by_task[r["task"]].append(r)
    summary = {
        "rows": len(raw),
        "complete": len(records),
        "tasks": len(by_task),
        "checks": sum(len(r["checks"]) for r in raw),
        "mismatch": sum(not (c["ids"] and c["heads"]) for r in raw for c in r["checks"]),
        "transfer": transfer(raw),
        "methods": {},
    }
    for method in ["build", "search", "stability"]:
        if not all(method in r["methods"] for r in raw):
            continue
        ms = [r["methods"][method] for r in raw]
        pairs = []
        for group in by_task.values():
            group = [
                r
                for r in group
                if r["methods"]["build"]["classified"]
                and r["methods"][method]["token_status"] in ("unchanged", "exact")
                and (
                    method != "search"
                    or r["methods"][method]["verdict_status"] in ("unchanged", "exact")
                )
            ]
            if group:
                pairs.append(
                    [sum(r["methods"][k]["seconds"] for r in group) for k in ("build", method)]
                )
        summary["methods"][method] = {
            "seconds": sum(v["seconds"] for v in ms),
            "nodes": sum(v["nodes"] for v in ms),
            "build_time_ratio": ratio(pairs),
            "replayed": sum(v["backend"].get("replayed_tokens", 0) for v in ms),
            "latency_s": list(map(float, np.quantile([v["seconds"] for v in ms], [0.1, 0.5, 0.9]))),
        }
    if records:
        summary["probes"] = {
            k: {
                s: sum(r["samples"][k]["state"] == s for r in records)
                for s in ("unchanged", "miss", "over", "equal")
            }
            for k in records[0]["samples"]
        }
        summary["lookup_median_ns"] = {
            n: float(np.median([r["queries_ns"][n] for r in records]))
            for n in records[0]["queries_ns"]
        }
        summary["open_median_s"] = float(np.median([r["local_open_s"] for r in records]))
    out.mkdir(exist_ok=True, parents=True)
    (out / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "queries.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    )
    (out / "summary.jsonl").write_bytes((folder / "summary.jsonl").read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyze(a.folder, a.out)
