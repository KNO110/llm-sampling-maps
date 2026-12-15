"""Check matched workloads before calculating speed. Include failures in the trial register."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research/data/compute"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def records(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row]


def routing():
    output = {}
    for r in records(ROOT / "routes19.jsonl"):
        counts = {int(k): v for k, v in r["widths"].items()}
        calls = sum(k * n for k, n in counts.items())
        check(
            sum(counts.values()) == r["levels"] and calls + r["repeated"] == r["checked"],
            "broken route cover",
        )
        check(
            calls * 40 * 8 == r["requested"] and (calls - counts[1]) * 40 * 8 == r["concurrent"],
            "wrong routed token count",
        )
        excess = sum(r["redundant_by_layer"])
        check(
            len(r["redundant_by_layer"]) == 40
            and r["requested"] - r["unique"] == r["concurrent"] - r["unique_concurrent"] == excess,
            "wrong layer counts",
        )
        output[r["case"]] = {
            "observations": r["checked"],
            "different_prefixes": calls,
            "coincident": excess,
            "total": r["requested"],
            "duplicate_share": excess / r["requested"],
            "simultaneous_share": excess / r["concurrent"],
        }
    check(set(output) == {"window", "he76", "he38"}, "missing routing probe")
    return output


def widths(path):
    identity, *measure = records(path)
    check(measure and "trace" in identity, "no width observations")
    grouped = defaultdict(lambda: defaultdict(list))
    last = errors = 0
    for r in measure:
        check(
            r["payloads"] > last and r["mismatches"] >= errors and r["steps"] > 0,
            "invalid width accounting",
        )
        last, errors = r["payloads"], r["mismatches"]
        grouped[r["offset"]][r["width"]].append(r["median_ns"])
    sections = {}
    for start, views in grouped.items():
        median = {k: statistics.median(v) / 1e6 for k, v in views.items()}
        sections[str(start)] = {
            str(k): {
                "ms": v,
                "measurements": len(views[k]),
                "ratio": k * median[1] / v if 1 in median and not errors else None,
            }
            for k, v in sorted(median.items())
        }
    return {
        "profile": identity["profile"].get("cuda_lab_flags"),
        "payloads": last,
        "errors": errors,
        "trace": identity["trace"],
        "depth": sections,
    }


def projections(path):
    groups = defaultdict(list)
    totals = Counter()
    changed = Counter()
    for r in records(path):
        category = "single" if not r["mode"] else "native_multi" if r["mode"] < 0 else "lab"
        check(
            r["milliseconds"] > 0 and 0 <= r["different"] <= r["rows"] * r["cols"],
            "invalid projection",
        )
        totals[category] += r["rows"] * r["cols"]
        changed[category] += r["different"]
        groups[(r["type"], r["k"], r["rows"], r["cols"], r["seed"], r["reps"])].append(r)
    check(changed["single"] == 0 and totals["single"] > 0, "irreproducible reference projection")
    winners = []
    for (name, k, rows, n, seed, reps), items in sorted(groups.items()):
        ok = {r["mode"] for r in items if r["mode"] >= 0} - {
            r["mode"] for r in items if r["different"]
        }
        by_mode = {mode: [q for q in items if q["mode"] == mode] for mode in ok}
        turns = {r["turn"] for r in by_mode[0]}
        for runs in by_mode.values():
            check(
                len(runs) == len(turns) and {r["turn"] for r in runs} == turns,
                "unbalanced repeated kernel",
            )
        times = {
            mode: statistics.median(q["milliseconds"] for q in runs)
            for mode, runs in by_mode.items()
        }
        best = min(times, key=times.get)
        winners.append(
            {
                "type": name,
                "k": k,
                "rows": rows,
                "columns": n,
                "mode": best,
                "ratio": times[0] / times[best],
            }
        )
    return {"values": dict(totals), "different": dict(changed), "best_observed": winners}


def head_match(h, n):
    return bool(
        h
        and h["prefixes"] == n
        and all(
            h[k] == 0
            for k in (
                "different_candidate_lists",
                "different_heads",
                "reference_only",
                "trial_only",
            )
        )
    )


def same_task(reference, trial):
    return all(
        reference[k] == trial[k] for k in ("case", "limit", "control", "seed", "points", "warmup")
    ) and all(
        reference["profile"][k] == trial["profile"][k]
        for k in ("model_sha256", "context", "kv", "revision", "gpu_layers", "threads", "system")
    )


def compare(trials):
    status = {}
    controls = {v["digest"]: k for k, v in trials.items() if v["mode"] == "strict"}
    for key, r in trials.items():
        check(r["mode"] in ("strict", "fast"), "invalid mode")
        times = [
            r[t] for t in ("calibration_s", "load_s", "setup_s", "build_s", "write_s", "read_s")
        ]
        check(
            all(math.isfinite(x) and x >= 0 for x in times)
            and math.isclose(sum(times), r["total_s"], abs_tol=1e-8)
            and math.isclose(r["map_s"], r["build_s"] + r["write_s"], abs_tol=1e-8),
            f"timing error in {key}",
        )
        labels = r["labels"]
        check(
            sum(int(labels[k]) for k in ("same", "different", "unknown")) == int(r["points"]),
            "label counts outside requested volume",
        )
        item = {
            "case": r["case"],
            "time": r["map_s"],
            "total": r["total_s"],
            "nodes": r["nodes"],
            "complete": r["complete"],
            "device": r["backend"]["peak_device_bytes"],
            "replays": r["backend"].get("replayed_tokens", 0),
        }
        if not r["complete"]:
            item["status"] = "incomplete"
        elif r["mode"] == "strict":
            check(
                r["flags"] == -1
                and r["profile"]["parallel"] == 1
                and not r["profile"].get("guarded_top_k")
                and not r["profile"].get("branch_slots"),
                "experimental control",
            )
            check(r["control_labels"]["different"] == "0", "changed singleton")
            if r["control_complete"]:
                check(
                    r["labels_equal"]
                    and (r["heads"] is None or head_match(r["heads"], r["nodes"])),
                    "control changed a saved prefix",
                )
            else:
                h = r["heads"]
                check(
                    h
                    and h["different_heads"] == h["reference_only"] == 0
                    and h["prefixes"] + h["trial_only"] == r["nodes"],
                    "incompatible extension",
                )
            item["status"] = "singleton"
        elif r["reference"] not in controls:
            item["status"] = "unpaired"
        else:
            name = controls[r["reference"]]
            ref = trials[name]
            check(ref["complete"] and same_task(ref, r), "changed input or model")
            equal = (
                r["labels_equal"]
                and r["heads_equal"]
                and labels["same"] == r["points"]
                and labels["verdict_different"] == "0"
                and head_match(r["heads"], ref["nodes"])
                and all(r[k] == ref[k] for k in ("nodes", "answers", "max_output"))
            )
            item.update(status="matched" if equal else "different", reference=name)
            if equal:
                item.update(
                    ratio=ref["map_s"] / r["map_s"], total_ratio=ref["total_s"] / r["total_s"]
                )
        status[key] = item
    return status


def setup_checks():
    platforms = json.loads((ROOT / "api.json").read_bytes())
    for os_name, key in [("linux", "api28b"), ("windows", "win-cli")]:
        r = platforms[os_name]
        pair = json.loads((ROOT / "verified" / (key + ".json")).read_bytes())
        check(
            r["prior_nodes"] == r["resumed_at"] == 100 and r["attempts"] == 2, "CLI did not resume"
        )
        check(
            r["profile"]["physical_kv_rows"] == 256 and r["profile"]["cuda_tree"] == "grouped",
            "CLI profile changed",
        )
        check(
            all(r[k] == pair[k] for k in ("trial", "reference", "points"))
            and r["heads"] == pair["prefixes"]
            and r["answers"] == pair["leaves"],
            "recovery disagreement",
        )
    check(
        platforms["windows"]["draws"] != platforms["linux"]["draws"], "unexpected draw comparison"
    )
    shards = records(ROOT / "q4-shards.jsonl")
    check([s["threads"] for s in shards] == [1, 2, 2, 1], "hash trial order")
    check(
        all(s["hashes"] == shards[0]["hashes"] and s["bytes"] == 32036540704 for s in shards),
        "hash workload changed",
    )
    ctrl, serial, parallel = records(ROOT / "q4-cpu-lanes.jsonl")
    check(shards[0]["hashes"] == ctrl["profile"]["shard_sha256"], "wrong shard set")
    check(
        serial["rows"] == parallel["rows"] == 17
        and serial["microbatch"] == 1
        and parallel["microbatch"] == 2
        and serial["different"] == 0
        and parallel["different"] == 16,
        "CPU hybrid control changed",
    )
    return {
        "resume": {k: r["heads"] for k, r in platforms.items()},
        "shard_seconds": {
            str(w): statistics.median(s["elapsed"] for s in shards if s["threads"] == w)
            for w in (1, 2)
        },
    }


def report():
    trials = {p.stem: json.loads(p.read_bytes()) for p in sorted((ROOT / "trials").glob("*.json"))}
    verified = compare(trials)
    for key, item in verified.items():
        if item["status"] != "matched":
            continue
        certificate = json.loads((ROOT / "verified" / (key + ".json")).read_bytes())
        trial = trials[key]
        check(
            certificate["trial"] == trial["digest"]
            and certificate["reference"] == trial["reference"]
            and certificate["points"] == trial["points"]
            and certificate["prefixes"] == trial["nodes"]
            and certificate["leaves"] == trial["answers"],
            "offline tree does not match timing input",
        )
        item["tree"] = certificate["ordered_tree"]
    return {
        "setup": setup_checks(),
        "routing": routing(),
        "streams": {p.stem: widths(p) for p in sorted(ROOT.glob("width*.jsonl"))},
        "projections": {p.stem: projections(p) for p in sorted(ROOT.glob("proj*.jsonl"))},
        "trials": verified,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = report()
    out = ROOT / "throughput.json"
    if args.check:
        check(json.loads(out.read_bytes()) == result, "changed throughput report")
        print("Verified", len(result["trials"]), "trials")
    else:
        out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        for key, row in result["trials"].items():
            print(key, row["status"], round(row["time"], 2), round(row.get("ratio", 0), 3))
