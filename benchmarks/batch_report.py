"""Recompute the aggregate branch-parallelism and execution controls."""

from __future__ import annotations

import argparse
import json
import statistics
from math import prod
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "research/data"
ROOT = DATA / "compute"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def probe(item):
    size = item["heads"]
    by_width = item["widths"]
    require(sum(s["n"] for s in by_width.values()) == size, "incomplete batch diagnostic")
    require(
        sum(s["different"] for s in by_width.values()) == item["different"], "wrong mismatch count"
    )
    for s in by_width.values():
        require(
            0 <= s["top"] <= s["candidate_order"] <= s["different"] <= s["n"],
            "inconsistent diagnostic",
        )
    require(item["stats"]["stream_tokens"] + 1 == size, "missing results or missing prefill")
    return {
        "payloads": size,
        "different": item["different"],
        "first": item["first"],
        "top": sum(s["top"] for s in by_width.values()),
        "microbatch": item["profile"].get("stream_width", item["profile"]["parallel"]),
    }


def opportunities():
    records = rows(DATA / "thinking/parallelism.jsonl")
    result = {}
    require(len(records) == 8, "wrong workload count")
    for r in records:
        v = r["heads"]
        hist = {int(k): n for k, n in r["width_histogram"].items()}
        height = sum(hist.values())
        require(
            height == r["chain"] and sum(k * n for k, n in hist.items()) == v,
            "inconsistent prefix histogram",
        )
        for b, rounds in r["level_order"].items():
            c = int(b)
            expected = sum(((k + c - 1) // c) * n for k, n in hist.items())
            require(
                expected == rounds >= r["rounds_lower"][b] == max(height, (v + c - 1) // c),
                "wrong bound",
            )
        for draft in r["drafts"].values():
            require(
                draft["rounds"] + draft["accepted"] == draft["heads"] == v
                and draft["accepted"] <= draft["proposed"],
                "impossible draft",
            )
        result[r["name"]] = {
            "prefixes": v,
            "critical_path": height,
            "decode_share": r["forward_s"] / r["source_s"],
            "unbounded_round_ratio": v / height,
            "round_ratios": {b: v / t for b, t in r["level_order"].items()},
            "draft_rounds": {k: v / d["rounds"] for k, d in r["drafts"].items()},
            "draft_work": {k: (d["rounds"] + d["proposed"]) / v for k, d in r["drafts"].items()},
        }
    return result


def controls():
    result = {}
    for full, split in (
        ("cpu-f16", "cpu-f16-serial"),
        ("cpu-q4_0", "cpu-q4_0-serial"),
        ("win-stock", "win-duo"),
    ):
        ref, trial = rows(ROOT / (full + ".jsonl"))
        (paired,) = rows(ROOT / (split + ".jsonl"))
        require(
            ref["control_heads"] == trial["heads"] == paired["heads"]
            and trial["sha256"] == paired["sha256"],
            "different control workloads",
        )
        require(
            ref["profile"]["kv"] == trial["profile"]["kv"] == paired["profile"]["kv"],
            "KV profile changed",
        )
        result[full] = probe(trial)
        result[split] = probe(paired)
    ref, trial = rows(ROOT / "win-duolong.jsonl")
    require(ref["control_heads"] == trial["heads"] == 199, "incomplete extended probe")
    result["win-duolong"] = probe(trial)
    for file, control in [("win-patched", "win-stock"), ("win-patchedlong", "win-duolong")]:
        original = rows(ROOT / (control + ".jsonl"))[-1]
        for r in rows(ROOT / (file + ".jsonl")):
            require(
                r["sha256"] == original["sha256"] and r["heads"] == original["heads"],
                "patched diagnostic uses a different input",
            )
            result[file + "-" + str(r["mode"])] = probe(r)
    return result


def restores():
    result = {}
    for label in ("cpu-spill-f16", "cpu-spill-q4_0", "win-spill"):
        row = json.loads((ROOT / (label + ".json")).read_text())
        stats = row["stats"]
        require(
            row["requests"] == stats["stream_tokens"] == 23
            and len(row["differences"]) == stats["stream_restarts"] == 9
            and not any(row["differences"]),
            "unexpected result after restoration",
        )
        result[label] = {
            "requests": row["requests"],
            "distinct": row["distinct"],
            "replayed": stats["replayed_tokens"],
            "replay_calls": stats["replay_calls"],
            "copies": stats["copies"],
            "rollbacks": stats["rollbacks"],
        }
    return result


def independent_workers():
    trials = [r for r in rows(ROOT / "processes.jsonl") if r["event"] == "trial"]
    require([r["workers"] for r in trials] == [1, 2, 4, 4, 2, 1], "worker order or missing trials")
    for r in trials:
        require(
            r["all_match"] and r["resident"] == 4 and len(r["items"]) == 4,
            "incomplete worker comparison",
        )
        require(
            {t["task"] for t in r["items"]} == {"he129", "he115", "schedule", "math50"},
            "different task set",
        )
        for item in r["items"]:
            require(
                item["tokens"] == 1024 and item["token_mismatch"] == item["head_mismatch"] == 0,
                "worker changed a reference",
            )
    result = {}
    for w in (1, 2, 4):
        subset = [r for r in trials if r["workers"] == w]
        result[str(w)] = {
            "median_s": statistics.median(r["elapsed"] for r in subset),
            "median_ids_s": statistics.median(r["ids_s"] for r in subset),
            "peak_resident": max(r["resident_device"] for r in subset),
        }
    return result


def temperature_controls():
    controls = rows(ROOT / "temperatures.jsonl")
    require([v["kind"] for v in controls] == ["zero", "mixed", "wide"], "temperature controls")
    result = {}
    for item in controls:
        sizes = []
        for axis in item["domain"].values():
            if "range" in axis:
                lo, hi = axis["range"]
                sizes.append(hi - lo + 1)
            else:
                sizes.append(len(axis["grid"]))
        require(
            item["complete"]
            and item["unknown"] == "0"
            and item["unresolved_probes"] == 0
            and prod(sizes) == int(item["settings"]) == sum(map(int, item["verdicts"].values())),
            "incomplete temperature control",
        )
        result[item["kind"]] = {
            k: item[k] for k in ("answers", "reference_checks", "settings", "nodes", "regions")
        }
    return result


def audits():
    result = {}
    for stem, n in [("q4", 2937), ("window", 47792)]:
        path = ROOT / f"audit-{stem}.jsonl"
        if not path.exists():
            continue
        (item,) = rows(path)
        probes = item["probes"]
        require(
            item["status"] == "verified"
            and item["source_complete"]
            and len(probes) == item["checked_probes"] == item["planned_probes"],
            "missing native probes",
        )
        require(
            n == item["heads"] == item["verified_heads"] == probes[-1]["new_total"],
            "incomplete native head cover",
        )
        require(
            sum(p["native_ids"] for p in probes)
            == item["observations"]
            == item["planned_observations"]
            and all(p["terminal"] and p["native_ids"] == p["prefix_length"] for p in probes),
            "short probe",
        )
        result[stem] = {
            k: item[k] for k in ("verified_heads", "observations", "checked_probes", "seconds")
        }
    return result


def sm89():
    ref, base = rows(ROOT / "sm89-stock.jsonl")
    (serial,) = rows(ROOT / "sm89-serial.jsonl")
    result = {"stock": probe(base), "serial": probe(serial)}
    require(base["sha256"] == serial["sha256"] and ref["control_heads"] == 220, "SM89 coverage")
    for label in ("lab", "packs", "tile", "keys"):
        path = ROOT / f"sm89-{label}.jsonl"
        if not path.exists():
            continue
        for r in rows(path):
            require(r["sha256"] == base["sha256"] and r["heads"] == 220, "different SM89 trace")
            result[f"{label}-{r['mode']}"] = probe(r)
    return result


def traces():
    result = {}
    for name in ("nanbeige", "qwen4_35b"):
        for depth in (128, 2048):
            stem = f"{name}-{depth}"
            trace, control, detail = [
                json.loads((ROOT / f"{stem}-{suffix}.json").read_text())
                for suffix in ("trace", "control", "detail")
            ]
            require(trace["captured"] and not control["captured"], "incorrect capture")
            require(
                all(trace[k] == control[k] for k in ("library", "weights", "trace")),
                "profile control mismatch",
            )
            for row in (trace, control):
                require(
                    row["steps"] == row["stats"]["decode_calls"] == 64
                    and row["different"] == 0
                    and row["payloads"] == depth + 65
                    and row["model"] == name
                    and row["depth"] == depth,
                    "wrong profile depth or changed scores",
                )
            kernels = detail["launches"]
            require(
                sum(r["ns"] for r in kernels) == sum(detail["kernels_ns"].values())
                and 0 < detail["kernel_busy_ns"] <= detail["busy_ns"] <= detail["span_ns"],
                "profile accounting",
            )
            categories = detail["categories_ns"]
            total = sum(categories.values())
            require(total == detail["sum_activity_ns"], "invalid activity denominator")
            mm = [r for r in kernels if r["symbol"].startswith("void mul_mat_vec_q<")]
            require(sum(r["ns"] for r in mm) == categories["mmvq"], "incomplete matvec groups")
            result[stem] = {
                "plain_ms": control["elapsed"] * 1000 / control["steps"],
                "profile_ms": trace["elapsed"] * 1000 / trace["steps"],
                "work_share": {k: v / total for k, v in categories.items()},
                "q4_k_share": sum(r["ns"] for r in mm if "(ggml_type)12," in r["symbol"]) / total,
                "eight_channel_share": sum(r["ns"] for r in mm if r["grid"][1] == 8) / total,
                "time_in_activity": detail["busy_ns"] / detail["span_ns"],
            }
    return result


def report():
    return {
        "opportunities": opportunities(),
        "controls": controls(),
        "restores": restores(),
        "processes": independent_workers(),
        "temperatures": temperature_controls(),
        "audit": audits(),
        "sm89": sm89(),
        "traces": traces(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = report()
    output = ROOT / "report.json"
    if args.check:
        require(json.loads(output.read_text()) == result, "changed batch report")
        print("Verified", list(result))
    else:
        output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print("Computed", list(result))
