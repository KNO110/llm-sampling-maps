"""Verify the workload shared by construction, offline projection, and KV controls."""

from __future__ import annotations

import argparse
import json
import statistics
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research" / "data" / "thinking"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(name):
    return [json.loads(s) for s in (ROOT / name).read_text().splitlines() if s]


def measurement(name):
    return json.loads((ROOT / name).read_text())


def verify_reconstruction(wide):
    data = measurement("reconstruction.json")
    window = wide["windows"]["numeric"]
    rebuilt = data["output"]
    require(data["raw"] == wide["raw_digest"], "wrong parent map")
    require(
        rebuilt["mode"] == "strict"
        and rebuilt["complete"]
        and rebuilt["points"] == window["points"] == data["fixed"]["same"],
        "window comparison",
    )
    require(data["target"] == window["area"], "domain changed")
    require(
        rebuilt["answers"] == window["answers"] == wide["answers"], "different terminal dictionary"
    )
    calls = rebuilt["stats"]["nodes"]
    for k, target in (("self_replay", window["points"]), ("global_replay", wide["covered"])):
        r = data[k]
        require(
            r["stats"]["model_calls"] == 0 and r["stats"]["recorded_heads"] == calls,
            "unexpected model request or missing heads",
        )
        require(r["covered"] == target, "did not recover the complete preimage")
        require(r["answers"] == rebuilt["answers"], "lost terminal label")
    require(data["global_replay"]["unknown"] == wide["unknown"], "unknown complement changed")
    require(data["reuse"]["checked"] == 27 and data["reuse"]["misses"] == 0, "live lookup missed")
    return {
        "heads": calls,
        "seconds": data["elapsed"],
        "same": data["fixed"]["same"],
        "storage_bytes": data["file_size"],
        "full_replay_s": data["global_replay"]["elapsed"],
        "recovered_settings": data["global_replay"]["covered"],
        "off_domain_known": str(int(wide["covered"]) - int(window["points"])),
        "cache_hits": data["reuse"]["hits"],
    }


def verify_live(wide, name="live"):
    data = measurement(name + ".json")
    head_counts = measurement("live-compare.json")[name]
    require(
        head_counts["prefixes"] == data["summary"]["stats"]["nodes"]
        and all(
            head_counts[k] == 0
            for k in ("trial_only", "different_heads", "different_candidate_lists")
        ),
        "live head or history mismatch",
    )
    expected = wide["earliest"]["verdict"]
    for k in ("geometric_verdict", "verdict"):
        require(
            data[k]["status"] == "exact" and data[k]["upper_exact"] == expected["upper"],
            "different grade bound",
        )
    require(
        data["token"]["upper_exact"] == wide["earliest"]["token"]["upper"], "different token bound"
    )
    require(data["summary"]["mode"] == "strict", "wrong live profile")
    calls = data["calls"]
    require(len(calls) == data["summary"]["answers"], "missing grade")
    verified = {v["id"]: v for v in table(name + "-receipts.jsonl")}
    grades = {
        v["program_sha256"]: v["official"] for v in measurement("witness.json")["groups"]["wide"]
    }
    for c in calls:
        answer = verified[c["id"]]
        require(
            grades[answer["program_sha256"]] == c["verdict"] == answer["verdict"],
            "different graded final program",
        )
    perf = data["summary"]["stats"]["last_backend"]
    return {
        "settings_known": data["summary"]["covered"],
        "elapsed": data["elapsed"],
        "heads": data["summary"]["stats"]["nodes"],
        "grades": len(calls),
        "replayed": perf.get("replayed_tokens", 0),
        "evaluation_s": sum(r["elapsed"] for r in calls),
        "containers_s": sum(r["elapsed"] for r in verified.values()),
        "distance": expected["upper"],
    }


def verify_kv(window, heads):
    rows = table("snapshots.jsonl")
    probes = [r for r in rows if r["kind"] == "probe"]
    full = [r for r in rows if r["kind"] == "build"]
    jumps = []
    for depth in sorted({r["length"] for r in probes}):
        pair = [r for r in probes if r["length"] == depth]
        require(
            all(r["match"] for r in pair) and len({r["head_sha256"] for r in pair}) == 1,
            "jump changed the ordered head",
        )
        if len(pair) == 2:
            a, b = pair
            require(
                a["mib"] == 0
                and b["stats"]["snapshot_avoided_tokens"] == depth - 17
                and b["stats"]["snapshot_checks"] == 1,
                "restore was not used",
            )
            jumps.append({"depth": depth, "replay_s": a["seconds"], "restore_s": b["seconds"]})
    matches = 0
    by_policy = {}
    for i, r in enumerate(full):
        require(
            r["policy"] == ("strict", "fast", "fast", "strict")[i]
            and r["points"] == window["points"],
            "changed execution order or workload",
        )
        h = r["heads"]
        require(h["prefixes"] + h["reference_only"] == heads, "wrong reference count")
        match = (
            r["comparison"]["same"] == r["points"]
            and h["prefixes"] == heads
            and h["trial_only"] == 0
            and h["different_heads"] == 0
        )
        if r["policy"] == "strict":
            require(match, "strict profile mismatch")
        if r["mib"]:
            require(
                r["stats"].get("snapshot_hits", 0) == r["stats"].get("snapshot_checks", 0),
                "unverified snapshot",
            )
            require(
                r["stats"].get("snapshot_peak_bytes", 0) <= r["mib"] * (1 << 20),
                "host budget exceeded",
            )
        matches += int(match)
    for policy in ("strict", "fast"):
        cases = [r for r in full if r["policy"] == policy]
        if cases:
            by_policy[policy] = {
                "n": len(cases),
                "median_s": statistics.median(r["seconds"] for r in cases),
                "median_replay": statistics.median(
                    r["stats"].get("replayed_tokens", 0) for r in cases
                ),
                "max_rss": max(r["peak_rss"] for r in cases),
                "max_device": max(r["stats"]["peak_device_bytes"] for r in cases),
            }
    return {"matching_trials": matches, "jumps": jumps, "by_policy": by_policy}


def verify_portability():
    results = measurement("portable.json")
    trials = {r["work"]: r for r in results["tests"]}
    plain = {
        r["alias"] + "-" + r["task"]: r
        for r in table("plain-scan.jsonl")
        if r["alias"] == "nanbeige"
    }
    refs = plain.copy()
    refs["window"] = next(
        r for r in table("scan.jsonl") if r["alias"] == "nanbeige" and r["task"] == "he129"
    )
    require(len(trials) == 7 and refs.keys() == trials.keys(), "missing replay")
    for k, report in trials.items():
        evidence = refs[k]["compact"]["token"]
        spectrum = [evidence["upper_exact"]] + [
            evidence["axes"][axis][side]["upper_exact"]
            for axis in ("temperature", "top_p", "min_p")
            for side in ("lower", "upper")
        ]
        require(
            spectrum == report["anchor_distances"]
            and report["first"] == evidence["first_difference"],
            "replay and anchor disagree",
        )
        require(
            report["inference_calls"] == 0 and report["certificate_bytes"] > 0,
            "not a recorded replay",
        )
    projected = table("projections.jsonl")
    require(len(projected) == 6 and {r["name"] for r in projected} == set(plain), "missing grid")
    for row in projected:
        trial = trials[row["name"]]
        require(
            row["answers"] == trial["answers"]
            and row["covered"] == trial["known"]
            and row["model_calls"] == 0
            and row["grid_checks"] == 27
            and row["recorded"] == trial["head_count"]
            and int(row["covered"]) + int(row["unknown"]) == 21888188677861623013050,
            "projection changed",
        )
        require(
            row["stability"]["token"]["upper_exact"] == trial["anchor_distances"][0],
            "projection token radius",
        )
    return {
        "trials": len(trials),
        "spectrum_checks": 7 * len(trials),
        "recorded": sum(r["head_count"] for r in trials.values()),
        "local_replay_s": sum(r["seconds"] for r in trials.values()),
        "server_grid_s": sum(r["seconds"] for r in projected),
        "median_numeric_share": statistics.median(float(Fraction(r["numeric"])) for r in projected),
        "bounded_grades": sum(r["stability"]["verdict"]["status"] == "bounded" for r in projected),
    }


def hybrid(name, alias, cpu):
    rows = table(name + ".jsonl")
    plan = ["reference", "geometry", "copy", "copy", "geometry", "reference"]
    require(
        3 <= len(rows) <= len(plan) and [r["profile"] for r in rows] == plan[: len(rows)],
        "incomplete comparison or different trial order",
    )
    result = {}
    for mode in ("reference", "geometry", "copy"):
        trials = [r for r in rows if r["profile"] == mode]
        for r in trials:
            require(
                r["alias"] == alias
                and r["cpu"] == cpu
                and r["mode"] == ("strict" if mode == "reference" else "fast"),
                "mislabeled profile",
            )
            require(
                int(r["labels"]["same"]) + int(r["labels"]["different"]) == int(r["points"]),
                "incomplete label comparison",
            )
            if mode == "reference":
                require(
                    r["heads"]["different_heads"] == 0 and r["labels"]["same"] == r["points"],
                    "strict inconsistency",
                )
        result[mode] = {
            "runs": len(trials),
            "median_s": statistics.median(r["seconds"] for r in trials),
            "matched_prefixes": [r["heads"]["prefixes"] for r in trials],
            "head_mismatches": [r["heads"]["different_heads"] for r in trials],
            "labels_equal": all(r["labels"]["same"] == r["points"] for r in trials),
            "replayed": [r["backend"].get("replayed_tokens", 0) for r in trials],
            "hits": [r["backend"].get("branch_hits", 0) for r in trials],
        }
    return result


def validate_retention(name, alias):
    rows = table(name + ".jsonl")
    seeds = [42, 71, 137, 2027, 8191, 65537, 409013, 104729]
    methods = ["reference", "geometry", "copy"]
    require(
        [(r["method"], r["seed"]) for r in rows] == [(m, s) for m in methods for s in seeds],
        "partial or reordered retention run",
    )
    expected = {r["seed"]: r["heads"] for r in rows if r["method"] == "reference"}
    summary = {}
    for i, method in enumerate(methods):
        subset = [r for r in rows if r["method"] == method]
        for r in subset:
            require(
                r["alias"] == alias
                and r["heads"] == expected[r["seed"]]
                and r["limit"] == (20 if alias == "qwen4_35b" else 30),
                "incompatible cohort",
            )
            for earlier in methods[:i]:
                result = r[earlier]
                cmp = result["pairs"]
                require(
                    result["labels"]["same"] == "45"
                    and cmp["prefixes"] == r["heads"]
                    and not any(
                        cmp[k]
                        for k in (
                            "trial_only",
                            "reference_only",
                            "different_heads",
                            "different_candidate_lists",
                        )
                    ),
                    "hybrid prefix, score or label mismatch",
                )
        summary[method] = {
            "heads": sum(r["heads"] for r in subset),
            "seconds": sum(r["time"] for r in subset),
            "replayed": sum(r["backend"].get("replayed_tokens", 0) for r in subset),
            "hits": sum(r["backend"].get("branch_hits", 0) for r in subset),
        }
    return summary


def report():
    wide = table("wide-verified.jsonl")[0]
    out = {"wide": {k: wide[k] for k in ("nodes", "covered", "points", "elapsed_s", "answers")}}
    out["reconstruction"] = verify_reconstruction(wide)
    out["portability"] = verify_portability()
    if (ROOT / "live.json").exists():
        out["live"] = verify_live(wide)
    if (ROOT / "live-repeat.json").exists():
        out["live_repeat"] = verify_live(wide, "live-repeat")
        for key in ("heads", "grades", "replayed", "distance", "settings_known"):
            require(out["live"][key] == out["live_repeat"][key], "different live workload")
    if (ROOT / "snapshots.jsonl").exists():
        out["snapshots"] = verify_kv(wide["windows"]["numeric"], out["reconstruction"]["heads"])
    out["cpu_hybrid"] = {
        "qwen4": hybrid("branch4", "qwen4_35b", True),
        "qwen35": hybrid("branch35", "qwen35hybrid", True),
    }
    if (ROOT / "branch-gpu.jsonl").exists():
        out["gpu_hybrid"] = hybrid("branch-gpu", "qwen4_35b", False)
    out["retention"] = {
        "qwen4": validate_retention("seeds4", "qwen4_35b"),
        "qwen35": validate_retention("seeds35", "qwen35hybrid"),
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = report()
    if args.check:
        require(result == measurement("execution.json"), "execution report changed")
        print("Verified", list(result))
    else:
        summary = json.dumps(result, indent=2, allow_nan=False)
        (ROOT / "execution.json").write_text(summary + "\n")
        print(summary)
