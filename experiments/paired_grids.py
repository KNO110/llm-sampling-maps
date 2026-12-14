"""Compare the two prompt templates at identical finite coordinates."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.storage import require

TASKS = ("he129", "he115", "schedule", "math9", "math50", "ledger")


def compare_pair(a, b):
    require(a.domain.spec() == b.domain.spec() and a.domain.count == 27, "different grids")
    require(a.metadata["thinking"] and not b.metadata["thinking"], "incorrect template order")
    for field in ("seed", "top_k", "max_tokens", "rng", "mode", "draws_sha256", "core_sha256"):
        require(a.metadata[field] == b.metadata[field], f"different {field}")
    for field in ("revision", "model_sha256", "adapter", "context", "kv", "parallel", "batch"):
        require(a.metadata["profile"][field] == b.metadata["profile"][field], f"changed {field}")
    require(a.metadata["prompt_sha256"] != b.metadata["prompt_sha256"], "template did not change")
    verdict = a.compare(b, allow_different_profiles=True, field="verdict")
    final = a.compare(b, allow_different_profiles=True, field="final_text")
    counts = Counter()
    matrix = Counter()
    common = changed = 0
    axes = [range(q.size) for q in a.domain.axes]
    for q in itertools.product(*axes):
        x = a.domain.values(q)
        pairs = [m.lookup(*x) for m in (a, b)]
        grades = [r.get("verdict", "unknown") for r in pairs]
        matrix["-".join(grade or "unknown" for grade in grades)] += 1
        texts = [r.get("final_text") for r in pairs]
        if all(texts):
            common += texts[0] == texts[1]
            changed += texts[0] != texts[1]
        if all(v in ("pass", "fail") for v in grades):
            counts["-".join(grades)] += 1
        else:
            counts["unevaluated"] += 1
    require(
        counts["pass-pass"] + counts["fail-fail"] == int(verdict["same"]), "paired grades differ"
    )
    require(
        counts["pass-fail"] + counts["fail-pass"] == int(verdict["different"]), "unpaired grade"
    )
    require(counts["unevaluated"] == int(verdict["unknown"]), "unreported grading gap")
    require(common == int(final["same"]) and changed == int(final["different"]), "final mismatch")
    return {
        "enabled_disabled": dict(counts),
        "all_grades": dict(matrix),
        "final_same": common,
        "final_different": changed,
        "final_unknown": 27 - common - changed,
    }


def run(root, output):
    rows = []
    for task in TASKS:
        files = [root / g / f"nanbeige-{task}.lsmap" for g in ("longgrid", "plaingrid")]
        if not all(f.is_file() for f in files):
            continue
        r = {"task": task, **compare_pair(*(SamplingMap.open(f) for f in files))}
        rows.append(r)
        print(r)
    require(rows, "no pairs")
    output.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.root, a.output)
