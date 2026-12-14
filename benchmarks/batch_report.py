"""Recompute the aggregate branch-parallelism and execution controls."""

from __future__ import annotations

import argparse
import json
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
    return result


def report():
    return {"opportunities": opportunities(), "controls": controls()}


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
