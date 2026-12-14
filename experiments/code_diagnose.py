"""Separate full-suite failures from submissions that do not load a callable."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from code_check import IMAGE, isolated
from deep_grade import extract_code, suite
from sampling_maps import SamplingMap
from sampling_maps.storage import require, sha


def audit(data, root, dest, context):
    controls = suite(data)
    rows = []
    known = {}
    if dest.exists():
        previous = [json.loads(s) for s in dest.read_text().splitlines()]
        for x in previous:
            known[(x["digest"], x["suite"], x["image"])] = (x["callable"], x["rerun"])
    for group in ("longgrid", "plaingrid"):
        for task, (name, ref, test) in controls.items():
            f = root / group / ("nanbeige-" + task + ".lsmap")
            if not f.exists():
                continue
            m = SamplingMap.open(f)
            records = json.loads(f.with_suffix(".json").read_text())["results"]
            for j, (answer, program) in enumerate(zip(m.answers, records, strict=True), 1):
                if answer["verdict"] != "fail":
                    continue
                final = m.completion(j).final
                require(final and answer["stop"] == "eog", "no completed submission")
                source = extract_code(final, name)
                digest = sha(source.encode())
                require(digest == program["program"], "extraction changed")
                load = f"assert callable({name})"
                key = (digest, sha((load + "\n" + test).encode()), IMAGE)
                if key not in known:
                    loaded = isolated([{"code": source, "test": load}], context)
                    grade = isolated([{"code": source, "test": test}], context)
                    known[key] = (loaded, grade)
                loaded, grade = known[key]
                syntax = (
                    "pass"
                    if loaded == "pass"
                    else isolated(
                        [
                            {
                                "code": "compile(" + repr(source) + ",'candidate.py','exec')",
                                "test": "",
                            }
                        ],
                        context,
                    )
                )
                rows.append(
                    {
                        "study": group,
                        "task": task,
                        "label": j,
                        "digest": digest,
                        "suite": key[1],
                        "image": IMAGE,
                        "callable": loaded,
                        "compiles": syntax,
                        "rerun": grade,
                        "points": str(m.counts[j]),
                    }
                )
            print(group, task, len(rows), flush=True)
    dest.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    print(Counter((a, b) for a, b in known.values()))
    require(all(v["rerun"] == "fail" for v in rows), "rerun differs, investigate before reporting")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("datasets", type=Path)
    p.add_argument("graded", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--context")
    a = p.parse_args()
    audit(a.datasets, a.graded, a.output, a.context)
