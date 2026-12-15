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


def attention(folder):
    results = {}
    controls = {}
    for path in sorted(folder.glob("*.jsonl")):
        rows = records(path)
        check(rows, "empty attention experiment")
        for r in rows:
            length = r["length"]
            n = r["width"]
            check(
                length > 0
                and n > 0
                and r["rows"] == (length + 255) // 256 * 256
                and r["elements"] == n * 48 * 128
                and 0 <= r["changed"] <= r["elements"]
                and r["median_us"] > 0
                and r["repeats"] > 0,
                "inconsistent attention geometry",
            )
            key = (length, n)
            check(
                controls.setdefault(key, r["oracle_check"]) == r["oracle_check"],
                "different scalar attention result",
            )
        results[path.stem] = {
            "launch_groups": len(rows),
            "elements": sum(r["elements"] for r in rows),
            "changed": sum(r["changed"] for r in rows),
        }
    return results


def diagnostic_checks():
    before = records(ROOT / "q4-wide-layers.jsonl")
    after = records(ROOT / "q4-gate-repair.jsonl")
    check(len(after) == 6 and len(before) > 6, "incomplete wide controls")
    for b, a in zip(before[:6], after, strict=True):
        check(
            b["order"] == a["order"]
            and b["duplicate"] == a["duplicate"]
            and b["first"] == [1] * 10
            and a["first"] == [None] * 10
            and a["mismatches"] == [[]] * 10
            and a["steps"] == 24,
            "expert fusion comparison changed",
        )
    cuts = {r["cut"]: r for r in records(ROOT / "q4-wide-cuts.jsonl")}
    gate = cuts["ffn_moe_swiglu-0"]
    check(
        gate["batch_unchanged"]
        and gate["single_unchanged"]
        and gate["differences"][0]["changed"] == 512
        and all(
            not cuts[n]["differences"]
            for n in ("ffn_moe_logits-0", "ffn_moe_topk-0", "ffn_moe_weights_norm-0")
        ),
        "first expert difference changed",
    )
    order = json.loads((ROOT / "reduction.json").read_text())
    check(
        order["full"]["rounded_before_barrier"] is False
        and order["abbreviated"]["rounded_before_barrier"] is True,
        "unexpected PTX order",
    )
    result = {}
    for name, reference, n in [("trace47", "q4gridref", 6526), ("trace50", "refledger", 163670)]:
        src = json.loads((ROOT / name / "source.json").read_text())
        detail = json.loads((ROOT / name / "detail.json").read_text())
        ref = json.loads((ROOT / "trials" / (reference + ".json")).read_text())
        check(
            src["checked"] == n
            and not src["mismatches"]
            and src["source"] == ref["digest"]
            and len(src["ns_per_round"]) == src["steps"]
            and src["capture"]
            and sum(detail["categories_ns"].values()) == detail["sum_activity_ns"]
            and detail["kernel_busy_ns"] <= detail["busy_ns"] <= detail["span_ns"],
            "changed profiling input",
        )
        result[name] = {
            k: v / detail["sum_activity_ns"] for k, v in detail["categories_ns"].items()
        }
    return result


def certificate_checks(trials):
    results = {}
    for tag, ref in [("anchor38", "refbox38"), ("anchor76", "refbox76")]:
        r = json.loads((ROOT / "certificates" / (tag + ".json")).read_bytes())
        t = trials[ref]
        grades = json.loads((ROOT / "extensions" / (ref + ".json")).read_bytes())
        token = grades["stability"]["token"]
        check(
            r["source"] == t["digest"] == grades["measured"]
            and r["domain"] == t["points"]
            and r["status"] == token["status"] == "exact"
            and r["distance"] == token["upper_exact"] == token["lower_exact"]
            and r["full_nodes"] == t["nodes"]
            and r["incremental"] + 1 == r["heads"] == r["tokens"]
            and 1 <= r["max_live_boxes"] <= 7
            and r["directions_and_joint"] == 7
            and 0 < r["compute_and_save_s"] <= r["total_s"],
            "compact query or trajectory changed",
        )
        results[tag] = {
            "prefixes": r["heads"],
            "full_prefixes": t["nodes"],
            "prefix_ratio": t["nodes"] / r["heads"],
            "radius": r["distance"],
        }
    return results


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
                and not any(
                    r["profile"].get(k)
                    for k in (
                        "branch_slots",
                        "pool_rows",
                        "fork_mib",
                        "shortlist",
                        "hybrid_streams",
                    )
                ),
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
                if r.get("projected_reference"):
                    check(
                        r["projected_heads"] == h["prefixes"]
                        and r["case"]
                        in {
                            "q4-grid129",
                            "q4-grid76",
                            "nan-box38",
                            "q4-box76",
                            "nan-fan38",
                            "q4-fan76",
                            "q4-fan129",
                        },
                        "different source projection",
                    )
                check(
                    h
                    and h["different_heads"] == 0
                    and h["reference_only"] == r.get("excluded_heads", 0)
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
            counters = r["backend"]
            if r["profile"].get("shortlist"):
                check(
                    counters.get("compact_score_rows", 0) + counters.get("raw_score_rows", 0)
                    == counters["decode_tokens"],
                    "lost raw or compact score rows",
                )
            if r["profile"].get("fork_mib"):
                check(
                    counters.get("snapshot_hits", 0) == counters.get("snapshot_checks", 0)
                    and counters.get("snapshot_peak_bytes", 0) <= r["profile"]["fork_mib"] * 2**20,
                    "incomplete host-state verification or budget violation",
                )
            for policy in ("deferred", "growth"):
                budget = r["profile"].get(policy + "_mib", 0)
                peak_key = "growth_host_peak_bytes" if policy == "growth" else "deferred_peak_bytes"
                check(counters.get(peak_key, 0) <= budget * (1 << 20), "state budget exceeded")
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


def intervention_checks():
    score = records(ROOT / "device-shortlist.jsonl")
    outcomes = Counter(r["result"] for r in score)
    check(outcomes == {1: 14, -1: 3, -2: 2, -3: 3}, "shortlist control changed")
    for r in score:
        expect = {
            "overflow": -2,
            "ties-overflow": -2,
            "guard": -3,
            "internal": -3,
            "signed-zero-tie": -3,
            "negative-infinity": -1,
            "positive-infinity": -1,
            "nan": -1,
        }.get(r["case"], 1)
        check(r["result"] == expect, "unexpected guarded readback")
    cpu = records(ROOT / "q4-host-cpu.jsonl")
    check(
        [r["depth"] for r in cpu] == [8, 17]
        and all(r["matched"] and r["control"] == r["candidate"] for r in cpu),
        "hybrid state changed",
    )
    before = records(ROOT / "q4-bf16-track.jsonl")
    after = records(ROOT / "q4-rope.jsonl")
    check(len(after) == 6 and len(before) >= 6, "missing lane permutations")
    for b, a in zip(before[:6], after, strict=True):
        check(
            b["order"] == a["order"]
            and b["duplicate"] == a["duplicate"]
            and b["flags"] == 983075
            and a["flags"] == b["flags"] + (1 << 23)
            and a["steps"] == 96
            and a["mismatches"] == [[], [], []],
            "changed reduction diagnostic",
        )
        order = b["order"] if not b["duplicate"] else [b["order"][0]] * 3
        check(b["first"] == [(5, 9, 2)[i] for i in order], "different first divergence")
    q = records(ROOT / "q4-gather.jsonl")[-1]
    check(
        q["level"] == 5
        and q["control_unchanged"]
        and not q["label_match"]
        and q["comparable"] == 50
        and q["first"][0]["name"] == "query-1"
        and q["first"][0]["changed"] == 568,
        "inconsistent sparse attention trace",
    )
    paths = records(ROOT / "paths42.jsonl")
    reference = json.loads((ROOT / "trials/refledger.json").read_bytes())
    check(
        [r["chunked"] for r in paths] == [False, True, True, False]
        and all(
            r["prefixes"] == reference["nodes"]
            and r["leaves"] == reference["answers"]
            and r["source"] == reference["digest"]
            for r in paths
        ),
        "different histories in the path microbenchmark",
    )
    return {
        "guarded_readback": {str(k): v for k, v in outcomes.items()},
        "hybrid_rows": sum(r["steps"] * len(r["order"]) for r in after),
        "history_seconds": {
            name: statistics.median(r["seconds"] for r in paths if r["chunked"] == flag)
            for name, flag in [("tuple", False), ("chunked", True)]
        },
    }


def setup_checks():
    cli = json.loads((ROOT / "cli-q4.json").read_bytes())
    independent = json.loads((ROOT / "verified" / "cli61.json").read_bytes())
    check(
        cli == independent
        and cli["prefixes"] == 514
        and cli["leaves"] == 1
        and cli["points"] == "28659590127469298",
        "Qwen4 CLI verification changed",
    )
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
            and trials[item["reference"]]["digest"] == certificate["reference"]
            and certificate["points"] == trial["points"]
            and certificate["prefixes"] == trial["nodes"]
            and certificate["leaves"] == trial["answers"],
            "offline tree does not match timing input",
        )
        item["tree"] = certificate["ordered_tree"]
    return {
        "setup": setup_checks(),
        "interventions": intervention_checks(),
        "profiles": diagnostic_checks(),
        "certificates": certificate_checks(trials),
        "attention": attention(ROOT / "attention"),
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
