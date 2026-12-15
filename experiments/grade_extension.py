"""Grade the large HumanEval/38 exports while preserving their execution mode."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from code_check import IMAGE
from deep_grade import Evaluator, extract_code
from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.cli import html
from sampling_maps.storage import require, sha

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/compute"


def grade(path, evaluator, task, mode):
    source = path / "run.lsmap"
    report = json.loads((path / "coverage.json").read_bytes())
    target = json.loads((DATA / "fanout.json").read_bytes())["nan-fan38"]
    m = SamplingMap.open(source)
    original = SamplingMap.open(ROOT / "runs/long/speed/refbox38.lsmap")
    require(
        file_hash(source) == report["digest"] and report["input"] == target["file"], "wrong source"
    )
    require(
        m.domain.spec() == target["domain"]
        and m.metadata["mode"] == mode
        and m.metadata["thinking"]
        and m.metadata["seed"] == 137,
        "wrong study",
    )
    for k in ("draws_sha256", "prompt_sha256", "top_k", "max_tokens"):
        require(m.metadata[k] == original.metadata[k], "different task")
    for k in ("model_sha256", "prompt_token_sha256", "kv", "context"):
        require(m.metadata["profile"][k] == original.metadata["profile"][k], "different model")
    fn = task["entry_point"]
    test = task["test"] + "\ncheck(" + fn + ")\n"
    require(
        evaluator.execute(task["prompt"] + task["canonical_solution"], test) == "pass",
        "positive control failed",
    )
    require(evaluator.execute("pass", test) == "fail", "negative control failed")
    checks = []
    for j, a in enumerate(m.answers, 1):
        response = m.completion(j)
        program = extract_code(response.final, fn) if response.final else None
        outcome = evaluator.execute(program, test) if program else "ungraded"
        checks.append(
            {
                "label": j,
                "tokens": len(a["ids"]),
                "stop": a["stop"],
                "verdict": outcome,
                "program_sha": sha(program.encode()) if program else None,
                "points": str(m.counts[j]),
            }
        )
        a["verdict"] = outcome
    m.metadata["checker"] = {"type": "final_only", "task": "he38", "image": IMAGE}
    m.metadata["example"] = {"alias": "nanbeige", "task": "he38"}
    m.metadata["extension_source"] = report["digest"]
    dest = ROOT / "runs/graded/extension" / (mode + ".lsmap")
    dest.parent.mkdir(parents=True, exist_ok=True)
    m.save(dest)
    require(SamplingMap.open(dest).counts == m.counts, "changed coverage")
    outcome = {
        "mode": mode,
        "map": report["digest"],
        "complete": m.complete,
        "image": IMAGE,
        "unknown": str(m.counts[0]),
        "grades": dict(Counter(x["verdict"] for x in checks)),
        "results": checks,
    }
    (DATA / "extensions" / (path.name + ".json")).write_text(json.dumps(outcome, indent=2) + "\n")
    print(mode, report["prefixes"], len(m.answers), outcome["grades"], flush=True)
    return dest


def main(context):
    spec = json.loads((ROOT / "benchmarks/datasets.json").read_bytes())
    folder = ROOT / "runs/datasets"
    path = folder / "humaneval.parquet"
    require(file_hash(path) == spec["humaneval"]["sha256"], "changed HumanEval test file")
    task = pq.read_table(path).to_pylist()[38]
    ev = Evaluator(folder, ROOT / "runs/grade-cache.sqlite3", context)
    files, names = [], []
    try:
        for key, mode in (("reffan38", "strict"), ("fastfan38", "fast")):
            src = ROOT / "runs/replica/runs" / key
            if not (src / "coverage.json").exists():
                continue
            f = grade(src, ev, task, mode)
            files.append(f)
            names.append(
                f"HumanEval 38 · {mode} · "
                + ("complete" if SamplingMap.open(f).complete else "partial")
            )
    finally:
        ev.cache.close()
    require(bool(files), "missing private maps")
    html(files[0], ROOT / "out/collections/large-extension.html", files[1:], display_names=names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--context")
    main(p.parse_args().context)
