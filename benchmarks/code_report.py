"""Recompute the fixed-domain programming tables from output-free measurements."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "research" / "data" / "code"
CHOSEN = [96, 37, 76, 104, 4, 154, 38, 117]
POINTS = 28659590127469298


def require(ok, text):
    if not ok:
        raise ValueError(text)


def plan():
    return [(i, s, "primary") for s in (71, 137) for i in CHOSEN] + [
        (i, s, "extension") for s in (42, 2027, 8191, 65537, 409013, 104729) for i in CHOSEN[:2]
    ]


def check(r):
    if "error" in r:
        return
    require(r["points"] == str(POINTS), "unexpected cardinality")
    require(r["complete"] == (int(r["unknown"]) == 0), "wrong coverage")
    require(bool(r["complete"]) == (Fraction(r["numeric_share"]) == 1), "numeric coverage")
    require(r["direct"]["tokens"] == r["checked_heads"], "unchecked anchor heads")
    require(r["answers"] == len(r["details"]) == sum(r["grades"].values()), "grade count")
    require(
        sum(int(a["points"]) for a in r["details"]) + int(r["unknown"]) == POINTS, "point totals"
    )
    require(r["stability"]["token"]["status"] in ("unchanged", "exact"), "missing token evidence")
    if r["token"]:
        require(r["stability"]["token"]["upper_exact"] == r["token"], "changed token radius")
    for x in r["boxes"].values():
        require(0 < int(x["points"]) <= POINTS and int(x["unknown"]) <= int(r["unknown"]), "box")
        require(x["complete"] == (int(x["unknown"]) == 0), "box status")
    require(len(r["controls"]) == (9 if r["complete"] else 0), "missing or extra control runs")
    require(
        len({(v["method"], v["width"]) for v in r["controls"]}) == len(r["controls"]),
        "duplicate control runs",
    )
    for v in r["controls"]:
        require(
            v["points"] == v["width"] ** 3 and v["prefixes"] <= min(r["nodes"], v["direct"]),
            "point control count",
        )
        for key in ("token", "verdict"):
            result = v[key]
            if result["status"] in ("exact", "farther"):
                delta = Fraction(result["distance"]) - Fraction(r["stability"][key]["upper_exact"])
                require(
                    delta >= 0 and (delta == 0) == (result["status"] == "exact"), "control distance"
                )


def bootstrap(rows, measure):
    """Resample entire task IDs with their nested seeds."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["index"]].append(measure(r))
    if not grouped:
        return None
    values = np.array([statistics.mean(v) for v in grouped.values()], dtype=float)
    if len(values) < 3:
        return {"tasks": len(values), "mean": float(values.mean()), "interval": None}
    rng = np.random.default_rng(409013)
    indices = rng.integers(len(values), size=(20000, len(values)))
    lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return {"tasks": len(values), "mean": float(values.mean()), "interval": [float(lo), float(hi)]}


def group(rows):
    usable = [r for r in rows if "error" not in r]
    full = [r for r in usable if r["complete"]]
    result = {
        "attempts": len(rows),
        "errors": len(rows) - len(usable),
        "tasks": len({r["index"] for r in rows}),
        "complete": len(full),
        "completion_rate": bootstrap(rows, lambda r: int(r.get("complete", False))),
        "known_numeric": bootstrap(rows, lambda r: float(Fraction(r.get("numeric_share", 0)))),
        "boxes": {
            radius: sum(r["boxes"][radius]["complete"] for r in usable)
            for radius in ("1/8", "1/4", "1/2")
        },
        "anchor_grades": dict(Counter(r["anchor"] for r in usable)),
        "sequences": sum(r["answers"] for r in usable),
        "terminations": dict(Counter(a["stop"] for r in usable for a in r["details"])),
        "thinking": dict(Counter(a["state"] for r in usable for a in r["details"])),
        "grades": dict(Counter(a["verdict"] for r in usable for a in r["details"])),
        "lengths": {},
        "cost": {
            k: sum(r[k] for r in usable)
            for k in (
                "nodes",
                "checked_heads",
                "direct_s",
                "construction_s",
                "wall_s",
                "map_bytes",
                "work_bytes",
            )
        },
        "axis_observed": [sum(bool(r["axes"][i]) for r in usable) for i in range(3)],
        "three_observed": sum(all(r["axes"]) for r in usable),
        "stability": {},
        "control": {},
    }
    details = [a for r in usable for a in r["details"]]
    if details:
        lengths = [a["tokens"] for a in details]
        result["lengths"] = {
            "min": min(lengths),
            "median": statistics.median(lengths),
            "max": max(lengths),
        }
    result["cost"]["replay"] = sum(r["backend"].get("replayed_tokens", 0) for r in usable)
    for key in ("token", "final_text", "verdict"):
        states = Counter()
        ids = set()
        inputs = set()
        for r in usable:
            v = r["stability"][key]
            state = v["status"] if v else "ungraded"
            states[state] += 1
            if state == "exact":
                ids.add(r["index"])
            if v and v["upper_exact"] is not None:
                inputs.add(r["name"])
        result["stability"][key] = {
            "cases": dict(states),
            "tasks_with_exact_changes": len(ids),
            "cases_with_a_witness": len(inputs),
        }
    for w in (3, 5, 9):
        for method in ("grid", "random", "sobol"):
            base = [
                a for r in full for a in r["controls"] if a["method"] == method and a["width"] == w
            ]
            require(len(base) == len(full), "incorrect control pair count")
            result["control"][f"{method}-{w}"] = {
                "token": dict(Counter(v["token"]["status"] for v in base)),
                "verdict": dict(Counter(v["verdict"]["status"] for v in base)),
                "direct_ids": sum(v["direct"] for v in base),
                "grid_prefixes": sum(v["prefixes"] for v in base),
                "complete_map_prefixes": sum(r["nodes"] for r in full),
            }
    return result


def summarize(rows):
    models = {r["alias"] for r in rows}
    require(len(models) == 1 and models <= {"nanbeige", "qwen4_35b"}, "mixed or retired cohort")
    ids = [(r["index"], r["seed"], r["group"]) for r in rows]
    require(len(set(ids)) == len(ids) and all(t in plan() for t in ids), "unexpected study cohort")
    for r in rows:
        check(r)
    return (
        {"model": next(iter(models))}
        | {
            label: group([r for r in rows if r["group"] == label])
            for label in ("primary", "extension")
        }
        | {"not_run": [[i, s] for i, s, g in plan() if (i, s, g) not in ids]}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    measured = [json.loads(line) for line in (args.root / "trials.jsonl").read_text().splitlines()]
    result = summarize(measured)
    destination = args.root / "report.json"
    if args.check:
        require(json.loads(destination.read_text()) == result, "changed result")
        print("Verified", len(measured), "attempts")
    else:
        destination.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        for c in ("primary", "extension"):
            item = result[c]
            print(c, item["attempts"], item["complete"], item["stability"]["verdict"])
