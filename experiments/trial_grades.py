"""Join engineering trials to the grading evidence for exactly matching program inputs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pyarrow.parquet as pq
from code_holdout import CENTER
from code_review import review
from deep_grade import Evaluator
from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.storage import require

LABELS = {
    "nan-fan38": "holdout/he38-137",
    "q4-fan76": "q4holdout/he76-137",
    "q4-fan129": "arch/qwen4_35b-he129",
    "nan-box38": "holdout/he38-137",
    "q4-box76": "q4holdout/he76-137",
    "nan-window": "wide/nanbeige-he129-numeric",
    "nan-wide16": "temperatures/nanbeige-wide",
    "nan-he115": "longgrid/nanbeige-he115",
    "nan-he129": "longgrid/nanbeige-he129",
    "nan-math50": "longgrid/nanbeige-math50",
    "nan-ledger": "longgrid/nanbeige-ledger",
    "nan-he4": "holdout/he4-71",
    "nan-he37": "holdout/he37-71",
    "nan-he96": "holdout/he96-71",
    "nan-he76": "holdout/he76-71",
    "nan-he117": "holdout/he117-137",
    "nan-he154": "holdout/he154-71",
    "q4-window": "arch/qwen4_35b-he129",
    "q4-he76": "q4holdout/he76-137",
    "q4-he154": "q4holdout/he154-137",
    "q4-grid129": "arch/qwen4_35b-he129",
    "q4-grid76": "q4holdout/he76-137",
}
DATA = Path(__file__).resolve().parents[1] / "research/data/compute"


def identity(m, old, grid=None):
    for field in ("prompt_sha256", "seed", "top_k", "max_tokens", "draws_sha256"):
        require(m.metadata[field] == old.metadata[field], "different task: " + field)
    for field in ("prompt_token_sha256", "model_sha256", "context", "kv", "revision"):
        require(
            m.metadata["profile"][field] == old.metadata["profile"][field],
            "different profile: " + field,
        )
    if grid is not None:
        require(m.domain.spec() == grid, "different target grid")
        center = m.lookup(*CENTER)
        known = old.lookup(*CENTER)
        require(
            (center["ids"], center["stop"]) == (known["ids"], known["stop"]),
            "shared anchor disagrees",
        )
        return
    require(m.domain.spec() == old.domain.spec(), "different sampling domain")
    cmp = m.compare(old, allow_different_profiles=True)
    require(int(cmp["same"]) == m.domain.count - old.counts[0], "changed known map labels")


def check_truncation(m, old, trial):
    target = json.loads((DATA / "targets.json").read_text())[trial["case"]]
    limit = target["limit"]
    require(
        m.domain.spec() == old.domain.spec()
        and m.domain.count == 27
        and trial["control"] == target["file"]
        and trial["limit"] == m.metadata["max_tokens"] == limit
        and trial["nodes"] == target["heads"]
        and len(m.answers) == target["answers"]
        and all(m.metadata[k] == old.metadata[k] for k in ("seed", "top_k", "prompt_sha256"))
        and all(
            m.metadata["profile"][k] == old.metadata["profile"][k]
            for k in ("prompt_token_sha256", "model_sha256", "context", "kv", "revision")
        ),
        "different length or ledger source",
    )
    for xyz in itertools.product(range(3), repeat=3):
        point = m.domain.values(xyz)
        a = m.lookup(*point)
        b = old.lookup(*point)
        require(
            len(b["ids"]) > limit and a["ids"] == b["ids"][:limit] and a["stop"] == "limit",
            "changed or completed trajectory in truncated control",
        )
    for answer in m.answers:
        answer["verdict"] = "ungraded"
    m.metadata["checker"] = None


def label(args, key):
    trial = json.loads((DATA / "trials" / (key + ".json")).read_text())
    src = args.runs / "long/speed" / (key + ".lsmap")
    require(file_hash(src) == trial["digest"] and trial["complete"], "wrong or partial trial")
    cropped = trial["case"].startswith("nan-ledger") and trial["case"] != "nan-ledger"
    filename = LABELS["nan-ledger" if cropped else trial["case"]]
    old = SamplingMap.open(args.runs / "graded" / (filename + ".lsmap"))
    m = SamplingMap.open(src)
    grid = None
    if trial.get("projected_reference"):
        extended = trial["case"] in {"nan-box38", "q4-box76"}
        fanout = "-fan" in trial["case"]
        path = DATA / ("fanout.json" if fanout else "larger.json" if extended else "targets.json")
        points = "462045257865129840" if extended else "27"
        if fanout:
            points = "2894960426385766748" if trial["case"] == "nan-fan38" else "20"
        target = json.loads(path.read_text())[trial["case"]]
        require(
            trial["control"] == target["file"] and trial["points"] == target["points"] == points,
            "different projected control",
        )
        grid = target["domain"]
    if cropped:
        check_truncation(m, old, trial)
    else:
        identity(m, old, grid)
    for tag in ("template_sha256", "example"):
        if tag in old.metadata:
            m.metadata[tag] = old.metadata[tag]
    m.metadata["measurement"] = {
        k: trial[k] for k in ("case", "digest", "map_s", "total_s", "flags")
    }
    dest = args.runs / "graded" / "speed"
    dest.mkdir(exist_ok=True, parents=True)
    if trial["mode"] == "fast":
        check = json.loads((DATA / "verified" / (key + ".json")).read_text())
        require(
            check["trial"] == trial["digest"] and check["reference"] == trial["reference"],
            "no paired audit",
        )
        baseline = next(
            (
                r
                for r in (json.loads(p.read_bytes()) for p in (DATA / "trials").glob("*.json"))
                if r["digest"] == check["reference"]
            ),
            None,
        )
        require(
            baseline and baseline["mode"] == "strict" and baseline["complete"], "missing control"
        )
        m.metadata["measurement"].update(
            reference_time=baseline["map_s"],
            reference_total=baseline["total_s"],
            reference=check["reference"],
            ordered_tree=check["ordered_tree"],
            compared_prefixes=check["prefixes"],
        )
        if not old.complete or grid is not None:
            annotated = next(
                (
                    p
                    for p in dest.glob("*.lsmap")
                    if SamplingMap.open(p).metadata.get("measurement", {}).get("digest")
                    == trial["reference"]
                ),
                None,
            )
            require(annotated, "first grade the complete singleton")
            old = SamplingMap.open(annotated)
            identity(m, old)
            grid = None
    if cropped:
        pass  # The limit was reached during reasoning. No grade is inherited.
    elif old.complete and grid is None:
        grades = {(tuple(a["ids"]), a["stop"]): a["verdict"] for a in old.answers}
        for a in m.answers:
            a["verdict"] = grades[(tuple(a["ids"]), a["stop"])]
        m.metadata["checker"] = old.metadata.get("checker")
    else:
        require(
            m.metadata["mode"] == "strict", "only a verified reference can extend the graded set"
        )
        name = (
            f"{m.metadata['example']['task']}-{trial['seed']}"
            if grid is not None
            else filename.split("/")[-1]
        )
        task_id = int(name.split("-")[0][2:])
        spec = json.loads((DATA.parents[2] / "benchmarks/datasets.json").read_text())
        folder = args.runs / "datasets"
        path = folder / "humaneval.parquet"
        require(file_hash(path) == spec["humaneval"]["sha256"], "wrong HumanEval test file")
        task = pq.read_table(path).to_pylist()[task_id]
        row = {
            "alias": m.metadata["example"]["alias"],
            "name": name,
            "seed": trial["seed"],
            "complete": True,
            "unknown": "0",
            "template_sha256": m.metadata["template_sha256"],
            "answers": len(m.answers),
            "nodes": trial["nodes"],
            "token": m.stability(*CENTER)["token"]["upper_exact"],
        }
        evals = Evaluator(folder, args.runs / "grade-cache.sqlite3", args.context)
        try:
            result = review(m, row, task, evals, grid=grid)
        finally:
            evals.cache.close()
        result["measured"] = trial["digest"]
        result["control"] = trial["control"]
        report = DATA / "extensions"
        report.mkdir(exist_ok=True, parents=True)
        (report / (key + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(name, result["grades"], result["stability"]["verdict"], flush=True)
    known = {(tuple(a["ids"]), a["stop"]): a["verdict"] for a in m.answers}
    require(
        all(
            known[tuple(a["ids"]), a["stop"]] == a["verdict"]
            for a in old.answers
            if not cropped and (grid is None or (tuple(a["ids"]), a["stop"]) in known)
        ),
        "old grade changed",
    )
    out = dest / f"{trial['case']}-{trial['mode']}-{key}.lsmap"
    m.save(out)
    require(SamplingMap.open(out).compare(m)["same"] == trial["points"], "save altered labels")
    print(out.name, len(m.answers), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+")
    p.add_argument("--context")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args = p.parse_args()
    for item in args.keys:
        label(args, item)
