"""Replay a strict head recording on a separate CPU installation. No model is loaded."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Domain, SamplingMap, _core, replay
from sampling_maps.backends import file_hash
from sampling_maps.storage import require

CENTER = (0.6, 0.95, 0.0)


def signature(r):
    return [r["upper_exact"]] + [
        r["axes"][axis][side]["upper_exact"]
        for axis in ("temperature", "top_p", "min_p")
        for side in ("lower", "upper")
    ]


def compare_sets(a, b):
    require(a.counts[0] == b.counts[0], "unknown count changed")
    result = a.compare(b)
    require(
        a.counts[0] + int(result["same"]) == a.domain.count, "changed label or unobserved subset"
    )


def trial(checkpoint, source, control, reference, out):
    old = SamplingMap.open(source)
    goal = SamplingMap.open(control)
    start = time.perf_counter()
    expansion = replay(checkpoint, Domain(), anchor=CENTER, max_regions=3000000)
    elapsed = time.perf_counter() - start
    for k in ("thinking", "thinking_opened", "example", "template_sha256"):
        if k in old.metadata:
            expansion.metadata[k] = old.metadata[k]
    compare_sets(expansion, goal)
    for k in ("certificates", "core_sha256", "draws_sha256"):
        require(expansion.metadata[k] == goal.metadata[k], "changed numerical environment")
    require("frontier_lcp" in expansion.metadata, "missing pending history descriptors")
    require(expansion.metadata["stats"]["model_calls"] == 0, "unexpected model call")
    expansion.save(out)
    reopened = SamplingMap.open(out)
    t = reopened.stability(*CENTER)["token"]
    require(signature(t) == signature(reference), "anchor radius or directional distances differ")
    require(t["first_difference"] == reference["first_difference"], "anchor divergence differs")
    for d in [t] + [s for sides in t["axes"].values() for s in sides.values()]:
        require(d["status"] in ("unchanged", "exact"), "unsupported bound")
    return {
        "work": checkpoint.stem,
        "head_count": expansion.metadata["stats"]["recorded_heads"],
        "inference_calls": expansion.metadata["stats"]["model_calls"],
        "answers": len(expansion.answers),
        "known": str(expansion.domain.count - expansion.counts[0]),
        "comparison": "identical partition labels and unknown complement",
        "seconds": elapsed,
        "anchor_distances": signature(t),
        "first": t["first_difference"],
        "certificate_bytes": len(
            json.dumps(expansion.metadata["frontier_lcp"], separators=(",", ":"))
        ),
        "destination_sha256": file_hash(out),
    }


def scans(path):
    return {
        r["task"]: r["compact"]["token"]
        for r in map(json.loads, path.read_text().splitlines())
        if r["alias"] == "nanbeige"
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    records = {"binary": file_hash(_core.__file__), "tests": []}
    refs = Path(__file__).resolve().parents[1] / "research" / "data" / "thinking"
    active = scans(refs / "scan.jsonl")
    disabled = scans(refs / "plain-scan.jsonl")
    _core.calibrate(False)
    _core.calibrate(True)
    for task, reference in disabled.items():
        name = "nanbeige-" + task
        r = trial(
            a.root / "plaingrid" / (name + ".lsmwork"),
            a.root / "plaingrid" / (name + ".lsmap"),
            a.root / "replayplain" / (name + ".lsmap"),
            reference,
            a.out / (name + ".lsmap"),
        )
        records["tests"].append(r)
        print(name, r["known"], r["seconds"], flush=True)
    root = a.root / "reconstruct"
    r = trial(
        root / "window.lsmwork",
        root / "nanbeige-he129.lsmap",
        root / "replay.lsmap",
        active["he129"],
        a.out / "window.lsmap",
    )
    records["tests"].append(r)
    print("window", r["known"], r["seconds"], flush=True)
    a.report.write_text(json.dumps(records, indent=2) + "\n")
