"""Recompute the aggregate benchmark table from versioned numerical records."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "research" / "data"


def lines(name):
    return [json.loads(s) for s in (ROOT / (name + ".jsonl")).read_text().splitlines()]


def ensure(test):
    if not test:
        raise ValueError("inconsistent benchmark records")


def paired(rows, baseline, method):
    groups = defaultdict(lambda: [0.0, 0.0])
    for key, table in rows:
        groups[key][0] += table[baseline]["seconds"]
        groups[key][1] += table[method]["seconds"]
    a, b = np.asarray(list(groups.values()), dtype=float).T
    ids = np.random.default_rng(409013).integers(len(a), size=(20000, len(a)))
    draws = a[ids].sum(1) / b[ids].sum(1)
    return {
        "tasks": len(a),
        "a_s": float(a.sum()),
        "b_s": float(b.sum()),
        "ratio": float(a.sum() / b.sum()),
        "ci": [float(w) for w in np.quantile(draws, [0.025, 0.975])],
    }


def density(name):
    data = lines(name)
    result = {}
    for n in sorted({r["side"] for r in data}):
        rows = [r for r in data if r["side"] == n]
        groups = []
        sizes = Counter()
        for row in rows:
            runs = {r["method"]: r for r in row["runs"]}
            ensure(len({(v["nodes"], v["answers"]) for v in runs.values()}) == 1)
            for k, v in runs.items():
                sizes[k] += v["terminal_payload_bytes"]
            ensure(row["points"] == n**3)
            groups.append((row["task"], runs))
        other = "reuse" if "reuse" in sizes else "grid"
        result[str(n)] = dict(
            points=len(rows) * n**3,
            rows=len(rows),
            payload=sizes,
            **paired(groups, other, "ranges"),
        )
    return result


def near(name):
    data = lines(name + "/summary")
    runs = []
    for r in data:
        ensure(all(c["heads"] and c["ids"] for c in r["checks"]))
        ms = {t["method"]: t for t in r["methods"]}
        for k in ("token", "verdict"):
            signatures = {
                (t[k + "_status"], t[k + "_radius"])
                for t in ms.values()
                if t[k + "_status"] in ("unchanged", "exact")
            }
            ensure(len(signatures) <= 1)
        runs.append((r["task"], ms))
    complete = [(key, ms) for key, ms in runs if ms["build"]["classified"]]
    return {
        "rows": len(data),
        "complete": len(complete),
        "checks": sum(len(r["checks"]) for r in data),
        "token_time": paired(complete, "build", "stability"),
        "verdict_changes": sum(ms["build"]["verdict_status"] == "exact" for _, ms in complete),
    }


def probe_errors():
    rows = lines("held/summary")
    known = {(r["task"], r["seed"]): {m["method"]: m for m in r["methods"]} for r in rows}
    probes = lines("held/queries")
    probes.append(
        {
            "task": "ranks",
            "seed": 65537,
            "samples": json.loads((ROOT / "held/recovery-probes.json").read_text()),
        }
    )
    ensure(len(probes) == len(known) == 192)
    result = {}
    for key in probes[0]["samples"]:
        kind = key.split("_")[-1]
        counts = Counter()
        gaps = []
        for r in probes:
            ms = known[r["task"], r["seed"]]
            exact = ms["stability" if kind == "token" else "build"][kind + "_radius"]
            sample = r["samples"][key]
            counts[sample["state"]] += 1
            if sample["observed"] is not None:
                gap = sample["observed"] - float(Fraction(exact))
                ensure(gap >= -1.0e-15)
                gaps.append(gap)
        result[key] = {
            "counts": counts,
            "median_absolute_overestimate": float(np.median(gaps)) if gaps else None,
        }
    return result


def report():
    result = {}
    for system in ("windows", "linux"):
        rows = list(csv.DictReader((ROOT / f"exhaustive-{system}.csv").read_text().splitlines()))
        ensure(len(rows) == 8 and all(int(r["points"]) == 12582913 for r in rows))
        result["exhaustive_" + system] = {
            k: sum(int(r[k]) for r in rows) for k in ("points", "reversals", "transitions")
        }
        cal = lines("calibration-" + system)
        ensure(len(cal) == 4)
        for f in ("expf", "logf"):
            ensure(len({r[f]["fingerprint"] for r in cal}) == 1)
        result["calibration_" + system] = {
            str(w): sum(
                r["logf"]["seconds"] + r["expf"]["seconds"] for r in cal if r["workers"] == w
            )
            / 2
            for w in (1, 4)
        }
    old = json.loads((ROOT / "reproduction.json").read_text())
    ensure(
        len(old) == 72
        and all(r["leaves"] and r["labels"] and r["head"] and r["unknown"] == "0" for r in old)
    )
    ablation = json.loads((ROOT / "interval-ablation.json").read_text())
    ensure(len(ablation) == 36 and sum(r["direct"] for r in ablation) == 324)
    result["visits"] = {
        k: sum(r[k]["visits"] for r in ablation) for k in ablation[0] if k.startswith("joint")
    }
    for name in ["dev", "held", "quantdev"]:
        result[name] = near(name)
    result["probes"] = probe_errors()
    result["density"] = density("density")
    result["strong"] = density("density-strong")
    result["multimodel"] = density("multidensity")
    temp = lines("temperature-control")
    ensure(len(temp) == 480)
    result["temperature"] = {
        str(n): paired([(r["task"], r) for r in temp if r["size"] == n], "enumerate", "interval")
        for n in sorted({r["size"] for r in temp})
    }
    schedule = lines("schedules")
    groups = []
    for s in schedule:
        ensure(len({(r["status"], r["radius"]) for r in s}) == 1)
        groups.append((s[0]["task"], {r["method"]: r for r in s}))
    result["branch_and_bound"] = paired(groups, "nearest", "bounded_dfs")
    result["full_vs_bound"] = paired(groups, "dfs", "bounded_dfs")
    cert = lines("prefix-grades")
    ensure(len(cert) == 192 and all(r["status"] in ("unchanged", "exact") for r in cert))
    result["prefix"] = {
        key: sum(r[key] for r in cert)
        for key in ("nodes", "full_nodes", "checks", "seconds", "pruned")
    }
    result["prefix"]["changes"] = sum(r["status"] == "exact" for r in cert)
    if (ROOT / "followup.jsonl").exists():
        extra = lines("followup")
        groups = []
        for r in extra:
            ms = {t["method"]: t for t in r["runs"]}
            if all(t["status"] in ("unchanged", "exact") for t in ms.values()):
                ensure(len({(t["status"], t["radius"], t["anchor"]) for t in ms.values()}) == 1)
                groups.append((r["index"], ms))
        ensure(len(extra) == 80)
        result["followup"] = {
            "complete": len(groups),
            "runs": len(extra),
            "checks": sum(t["checks"] for r in extra for t in r["runs"]),
            "changes": sum(ms["build"]["status"] == "exact" for _, ms in groups),
            "total_nodes": {
                k: sum(ms[k]["nodes"] for _, ms in groups) for k in ["build", "bounded", "prefix"]
            },
            "full": paired(groups, "build", "prefix"),
            "bound": paired(groups, "bounded", "prefix"),
        }
    for mode in ("batch", "frontier"):
        data = lines(mode)
        ensure(len(data) == 84)
        result[mode] = {}
        for size in (1, 2, 4, 8, 16, 32, 64):
            rows = [r for r in data if r["capacity"] == size]
            ensure(len(rows) == 12 and all(r["complete"] for r in rows))
            result[mode][str(size)] = {
                "seconds": sum(r["seconds"] for r in rows),
                "identical": sum(r["comparison"]["different"] == "0" for r in rows),
                "same_center": sum(r["anchor_equal"] for r in rows),
                "peak_bytes": max(r["backend"]["peak_device_bytes"] for r in rows),
            }
    dev = lines("device")
    ensure(
        len(dev) == 32
        and all(r["same_heads"] == r["common"] and r["comparison"]["different"] == "0" for r in dev)
    )
    result["device"] = paired(
        [(r["task"], {t["device"]: t for t in r["runs"]}) for r in dev], False, True
    )
    repeated = lines("repeated")
    result["lookup"] = {}
    for n in ("1", "10", "100", "1000", "10000"):
        result["lookup"][n] = {
            k: sum(r["methods"][k]["total_s"][n] for r in repeated)
            for k in ("materialize", "cached", "shared")
            if n in repeated[0]["methods"][k]["total_s"]
        }
    lengths = lines("lengths")
    ensure(
        len(lengths) == 36
        and all(
            r["same_heads_and_ids"] and r["witness_match"] and r["previous_prefix"] for r in lengths
        )
    )
    result["tokens"] = sum(r["tokens"] for r in lengths)
    by_length = {(r["task"], r["limit"]): r for r in lengths}
    for r in lines("compact"):
        old = by_length[r["task"], r["limit"]]
        ensure(
            r["max_live_boxes"] <= 7
            and old["position"] == r["position"]
            and old["token_radius"] == r["token_radius"]
        )
    for r in lines("boundary"):
        ensure(r["checks"] == 2 and r["complete"] and r["lengths"] == [2048, 2048])
    ensure(all(r["comparison"]["different"] == "0" for r in lines("caching")))
    ensure(all(r["comparison"]["different"] == "0" for r in lines("current")))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = ROOT / "aggregate.json"
    values = report()
    if args.check:
        expected = json.loads(path.read_text())

        def same(a, b):
            if isinstance(a, dict):
                return set(a) == set(b) and all(same(v, b[k]) for k, v in a.items())
            if isinstance(a, list):
                return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
            if isinstance(a, float):
                return bool(np.isclose(a, b, rtol=1.0e-11, atol=1.0e-12))
            return a == b

        ensure(same(values, expected))
        print("Verified benchmark totals and task-clustered estimates")
    else:
        path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
        print(path)
