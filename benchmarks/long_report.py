"""Check numerical evidence from long maps without loading model text or weights."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research" / "data" / "thinking"


def rows(name):
    return [json.loads(s) for s in (ROOT / f"{name}.jsonl").read_text().splitlines()]


def key(r):
    return r["alias"], r["task"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def anchors(enabled):
    direct = {
        key(r): r for r in rows("anchors" if enabled else "plain") if r["alias"] == "nanbeige"
    }
    sampled = {
        key(r): r for r in rows("scan" if enabled else "plain-scan") if r["alias"] == "nanbeige"
    }
    grades = {
        key(r): r
        for r in rows("anchor-grades")
        if r["alias"] == "nanbeige" and (r["thinking"] != "disabled") == enabled
    }
    require(
        len(direct) == 6 and direct.keys() == sampled.keys() == grades.keys(),
        "anchor cohort changed",
    )
    for k, r in direct.items():
        trial = sampled[k]
        left = trial["full"]
        right = trial["compact"]
        require(r["tokens"] == trial["tokens"] == grades[k]["tokens"], "native token count")
        require(r["enabled"] == enabled and bool(r["eog"]) == grades[k]["eog"], "termination")
        require(right["peak"] <= 7, "compact storage bound")
        for p, q in zip(left["milestones"], right["milestones"]):
            require(p["radius"] == q["radius"] and p["depth"] == q["depth"], "radius at depth")
        for axis in ("temperature", "top_p", "min_p"):
            for side in ("lower", "upper"):
                a, b = (d["token"]["axes"][axis][side] for d in (left, right))
                require(
                    a["upper_exact"] == b["upper_exact"] and a["status"] == b["status"],
                    "axis radius",
                )
    return {
        "cases": len(direct),
        "tokens": sum(r["tokens"] for r in direct.values()),
        "eog": sum(r["eog"] for r in direct.values()),
        "seconds": sum(r["seconds"] for r in direct.values()),
        "states": Counter(r["thinking"] for r in grades.values()),
        "grades": Counter(r["verdict"] for r in grades.values()),
        "median_radius": statistics.median(
            float(Fraction(r["compact"]["token"]["upper_exact"])) for r in sampled.values()
        ),
        "compact_s": sum(r["compact"]["seconds"] for r in sampled.values()),
        "unclipped_s": sum(r["full"]["seconds"] for r in sampled.values()),
    }


def check_group(items):
    seen = set()
    by_label = Counter()
    by_point = Counter()
    lengths = []
    for r in items:
        if key(r) in seen:
            raise ValueError("use a new folder for repeated attempts")
        seen.add(key(r))
        require(r["answers"] == len(r["details"]) == sum(r["grades"].values()), "grade count")
        require(sum(int(n) for n in r["counts"].values()) == int(r["points"]), "point counts")
        require(int(r["unknown"]) + int(r["covered"]) == int(r["points"]), "coverage accounting")
        require(r["complete"] == (int(r["unknown"]) == 0), "completion flag")
        require(len(r["answer_lengths"]) == r["answers"], "length count")
        require(
            sum(int(a["settings"]) for a in r["details"]) == int(r["covered"]),
            "per-label settings differ from resolved coverage",
        )
        require([a["tokens"] for a in r["details"]] == r["answer_lengths"], "per-label lengths")
        if r["complete"]:
            require(r["growth"][-1]["prefixes"] == r["nodes"], "wrong number of prefixes")
            require(r["growth"][-1]["answers"] == r["answers"], "wrong number of answers")
            require(r["known_anchor"], "missing anchor")
        lengths.extend(r["answer_lengths"])
        by_label.update(r["grades"])
        by_point.update({k: int(n) for k, n in r["counts"].items()})
    result = {
        k: sum(r[k] for r in items)
        for k in (
            "nodes",
            "answers",
            "active",
            "finished",
            "regions",
            "distinct_finals",
            "distinct_programs",
            "elapsed_s",
            "checked_heads",
            "extra_checks",
            "complete",
        )
    }
    result.update(
        cases=len(items),
        verdicts=by_label,
        longest=max(lengths, default=None),
        output_ids=sum(lengths),
        independent_output_ids=str(
            sum(int(a["settings"]) * a["tokens"] for r in items for a in r["details"])
        ),
        changed_verdict=sum(
            r["earliest"].get("verdict", {}).get("status") == "exact" for r in items
        ),
        coverage_points={k: str(n) for k, n in by_point.items()}
        if len({r["points"] for r in items}) == 1
        else None,
    )
    return result


def growth_summary(items):
    if not items or any(not r["complete"] for r in items):
        return []
    summary = []
    for parts in zip(*(r["growth"] for r in items), strict=True):
        cap = parts[0]["limit"]
        require(all(p["limit"] == cap for p in parts), "unmatched horizons")
        n = sum(p["prefixes"] for p in parts)
        independent = sum(
            min(cap, a["tokens"]) * int(a["settings"]) for r in items for a in r["details"]
        )
        ended = sum(
            int(a["settings"])
            for r in items
            for a in r["details"]
            if a["stop"] == "eog" and a["tokens"] <= cap
        )
        require(
            n <= independent and sum(int(p["eog_points"]) for p in parts) == ended,
            "growth statistics invalid",
        )
        summary.append(
            {
                "limit": cap,
                "heads": n,
                "answers": sum(p["answers"] for p in parts),
                "independent_ids": str(independent),
                "eog": str(ended),
            }
        )
    return summary


def paired_results():
    pairs = rows("paired-grids")
    enabled = {r["task"]: r for r in rows("longgrid-verified")}
    disabled = {r["task"]: r for r in rows("plaingrid-verified")}
    require(
        len(pairs) == len({r["task"] for r in pairs}) == len(disabled),
        "incomplete pairing of template grids",
    )
    joint = Counter()
    matrix = Counter()
    for r in pairs:
        e = enabled[r["task"]]
        d = disabled[r["task"]]
        require(
            e["enabled"]
            and not d["enabled"]
            and e["seed"] == d["seed"]
            and e["area"] == d["area"]
            and e["points"] == d["points"] == "27",
            "pair identity",
        )
        counts = Counter(r["enabled_disabled"])
        grades = Counter(r["all_grades"])
        matrix.update(grades)
        require(sum(grades.values()) == 27, "missing paired settings")
        for i, rec in enumerate((e, d)):
            projection = Counter()
            for name, count in grades.items():
                projection[name.split("-")[i]] += count
            require(
                dict(projection) == {k: int(v) for k, v in rec["counts"].items()}, "wrong margins"
            )
        require(
            sum(counts.values())
            == 27
            == r["final_same"] + r["final_different"] + r["final_unknown"],
            "pair cardinality",
        )
        for grade in ("pass", "fail"):
            require(
                sum(v for k, v in counts.items() if k.startswith(grade + "-"))
                <= int(e["counts"].get(grade, 0)),
                "enabled grade count",
            )
            require(
                sum(v for k, v in counts.items() if k.endswith("-" + grade))
                <= int(d["counts"].get(grade, 0)),
                "disabled grade count",
            )
        joint.update(counts)
    failures = rows("failed-programs")
    controls = rows("long-checks")
    tested = {(r["folder"], r["task"], tuple(r["point"])) for r in controls}
    expected = {
        (group, task, point)
        for group in ("longgrid", "plaingrid")
        for task in enabled
        for point in ((0.55, 0.93, 0.0), (0.65, 0.97, 0.03))
    }
    require(
        len(controls) == len(tested)
        and tested == expected
        and all(
            r["alias"] == "nanbeige"
            and r["match"]
            and r["scalar"]
            and r["first_difference"] is None
            for r in controls
        ),
        "native grid controls",
    )
    require(all(r["rerun"] == "fail" for r in failures), "program control differed")
    require(
        len(failures) == len({(r["study"], r["task"], r["label"]) for r in failures}),
        "duplicate diagnostic",
    )
    originals = {
        (group, r["task"], j): v["settings"]
        for group, records in [("longgrid", enabled), ("plaingrid", disabled)]
        for r in records.values()
        if r["task"] not in ("math9", "math50")
        for j, v in enumerate(r["details"], 1)
        if v["verdict"] == "fail"
    }
    require(
        originals == {(r["study"], r["task"], r["label"]): r["points"] for r in failures},
        "missing diagnostic",
    )
    return {
        "failed_programs": len(failures),
        "native_controls": len(controls),
        "native_ids": sum(r["tokens"] for r in controls),
        "callable": sum(r["callable"] == "pass" for r in failures),
        "compile_fail": sum(r["compiles"] == "fail" for r in failures),
        "tasks": len(pairs),
        "points": sum(joint.values()),
        "grades": dict(joint),
        "all_grades": dict(matrix),
        "final_same": sum(r["final_same"] for r in pairs),
        "final_different": sum(r["final_different"] for r in pairs),
        "final_unknown": sum(r["final_unknown"] for r in pairs),
    }


def architecture_results():
    pinned = json.loads((ROOT.parents[2] / "benchmarks" / "models.json").read_text())
    profiles = {r["alias"]: r for r in rows("arch-profiles")}
    direct = {r["alias"]: r for r in rows("arch-anchors")}
    maps = {r["alias"]: r for r in rows("arch-verified")}
    require(profiles.keys() == direct.keys() == maps.keys(), "architecture cohorts differ")
    for name, p in profiles.items():
        require(pinned[name].get("status") != "historical", "retired model in current cohort")
        m = maps[name]
        a = direct[name]
        require(
            p["model_sha256"] == pinned[name]["sha"] and p["map_sha"] == m["raw_digest"],
            "architecture digest differs",
        )
        require(
            a["tokens"] == m["checked_heads"] == m["anchor_length"] and m["known_anchor"],
            "missing direct path",
        )
        require(
            p["native_checks"] == m["short_control"]["points"] == 3
            and p["extra"] == m["extra_checks"],
            "control count changed",
        )
        require(
            a["task"] == m["task"] == "he129" and m["seed"] == a["seed"] == 42,
            "different task or seed",
        )
        if name == "qwen4_35b":
            fmt = json.loads((ROOT / "qwen4-template.json").read_text())
            checks = fmt["checks"]
            require(
                len(checks) == 6
                and all(item["match"] for item in checks)
                and checks[0]["prompt_sha256"] == a["prompt_sha"]
                and fmt["template"] == a["template"],
                "Qwen4 template audit changed",
            )
            fix = json.loads((ROOT / "qwen4-decoder.json").read_text())
            require(
                fix["fresh"] == m["raw_digest"]
                and fix["same_settings"] == m["points"]
                and fix["identical_anchor_trace"]
                and fix["identical_regions"]
                and fix["all_redecoded_text_matches"],
                "Qwen4 rebuild differs",
            )
            require(
                fix["model"]["shard_sha256"] == [s["sha"] for s in pinned[name]["shards"]],
                "different Engram or main weights",
            )
            for record, entry in zip(fix["records"], m["details"], strict=True):
                require(
                    record["unchanged_except_delimiter"]
                    and record["through_close"] == entry["through_close"]
                    and record["length"] == entry["tokens"],
                    "Qwen4 marker mismatch",
                )
    return {
        "aliases": list(profiles),
        "ordered_heads": sum(r["tokens"] for r in direct.values()),
        "short_points": sum(r["native_checks"] for r in profiles.values()),
        "alternates": sum(r["extra"] for r in profiles.values()),
    }


def report():
    result = {"thinking": anchors(True), "plain": anchors(False), "maps": {}}
    for path in sorted(ROOT.glob("*-verified.jsonl")):
        name = path.name.removesuffix("-verified.jsonl")
        data = rows(path.stem)
        result["maps"][name] = check_group(data)
        if name in ("longgrid", "plaingrid"):
            result["maps"][name]["horizons"] = growth_summary(data)
    if "plaingrid" in result["maps"]:
        result["paired_grids"] = paired_results()
    if "arch" in result["maps"]:
        result["architectures"] = architecture_results()
    if "maxlength" in result["maps"]:
        r = rows("maxlength-verified")[0]
        shorter = r["shorter_run"]
        probes = json.loads((ROOT / "ledger-checks.json").read_text())
        require(
            shorter["matched_points"] == r["points"]
            and sorted(shorter["old_prefix_hashes"]) == sorted(shorter["long_prefix_hashes"]),
            "shorter output does not match",
        )
        require(
            r["complete"]
            and r["extra_checks"] == 1
            and r["checked_heads"] == r["anchor_length"]
            and len(probes["results"]) == r["answers"],
            "incomplete extended control",
        )
        for case, observed in zip(r["details"], probes["results"], strict=True):
            require(
                case["tokens"] == observed["tokens"]
                and observed["probes"]["suite"] == case["verdict"],
                "changed long-program grade",
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    output = ROOT / "report.json"
    d = report()
    if args.check:
        require(d == json.loads(output.read_text()), "long report changed")
        print("Verified long-run tables")
    else:
        output.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        print(output)
