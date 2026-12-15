"""Reproduce an observed grade change and its binary32 neighbors with native decoding."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from sampling_maps import LlamaCpp, SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from verify_program_boundary import check_prefixes


def run(a):
    source = Path("runs/fastfan38")
    file = source / "run.lsmap"
    work = source / "run.lsmwork"
    config = json.loads(a.points.read_bytes())
    require(file_hash(file) == config["source"], "different source")
    task = CheckpointStore.read_manifest(work)["task"]
    m = SamplingMap.open(file)
    model = LlamaCpp("models/nanbeige.gguf", context=m.metadata["profile"]["context"])
    info = model.prepare(task["prompt"], task["top_k"], task["max_tokens"])
    for field in ("prompt_token_sha256", "model_sha256", "threads", "context", "kv", "revision"):
        require(info[field] == m.metadata["profile"][field], "different numerical target")
    uri = (work / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db, a.out.open("x") as sink:
        db.execute("PRAGMA trusted_schema=OFF")
        for case in config["controls"]:
            point = case["point"]
            ref = m.lookup(*point)
            require(ref["label"] == case["label"], "different label")
            if time.time() + len(ref["ids"]) * 0.012 + 5 >= a.until:
                break
            start = time.perf_counter()
            ids, heads = model.reference(
                task["prompt"], task["seed"], task["top_k"], task["max_tokens"], point
            )
            elapsed = time.perf_counter() - start
            same = list(ids) == ref["ids"] and model.eog(ids[-1]) == (ref["stop"] == "eog")
            checked = None
            if same:
                try:
                    checked = check_prefixes(db, ids, heads)
                except ValueError:
                    checked = None
            row = {
                **case,
                "source": config["source"],
                "tokens": len(ids),
                "equal_answer": same,
                "head_hash": checked,
                "elapsed": elapsed,
            }
            print(json.dumps(row, separators=(",", ":")), file=sink, flush=True)
            print(case["name"], len(ids), same, bool(checked), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("points", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=int, required=True)
    run(p.parse_args())
