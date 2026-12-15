"""Time a single-trajectory certificate and verify each head against a complete tree."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from sampling_maps import LlamaCpp, MapBuilder, SamplingMap, _core
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import canonical, require
from verify_program_boundary import check_prefixes


def verify_bounds(m, point, cert):
    exact = m.stability(*point)["token"]
    anchor = m.lookup(*point)["ids"]
    pairs = [(cert, exact)] + [
        (cert["axes"][axis][side], exact["axes"][axis][side])
        for axis in exact["axes"]
        for side in ("lower", "upper")
    ]
    for candidate, reference in pairs:
        for field in ("status", "lower_exact", "upper_exact"):
            require(candidate[field] == reference[field], "wrong radius")
        if candidate["status"] == "exact":
            other = m.lookup(*candidate["point"])["ids"]
            n = candidate["first_difference"]
            require(anchor[:n] == other[:n] and anchor[n] != other[n], "wrong divergence")
    return len(pairs)


def run(args):
    path = args.reference / "run.lsmap"
    tree = args.reference / "run.lsmwork"
    task = CheckpointStore.read_manifest(tree)["task"]
    original = SamplingMap.open(path)
    require(original.complete and original.metadata["mode"] == "strict", "full control required")
    point = task["anchor"]
    args.out.mkdir(exist_ok=False, parents=True)
    dest = args.out / "certificate.lsmap"
    heads = []
    start = time.perf_counter()
    _core.calibrate(False)
    _core.calibrate(True)
    engine = LlamaCpp(args.model, context=original.metadata["profile"]["context"])
    engine.reference(task["prompt"], task["seed"], 20, 16, point)
    b = MapBuilder(engine, original.domain, thinking=True)
    begin = time.perf_counter()
    result = b.stability(
        task["prompt"],
        seed=task["seed"],
        top_k=20,
        max_tokens=task["max_tokens"],
        compact=True,
        anchor=point,
        record_head=lambda _, head: heads.append(head),
        max_seconds=min(300, args.until - time.time() - 15),
    )
    b.last_map.save(dest)
    saved = time.perf_counter()
    restored = SamplingMap.open(dest)
    end = time.perf_counter()
    require(result["status"] == "known", "incomplete anchor")
    require(
        canonical(restored.metadata["profile"]) == canonical(original.metadata["profile"]),
        "changed inference profile",
    )
    require(
        restored.metadata["draws_sha256"] == original.metadata["draws_sha256"], "different draws"
    )
    answer = original.lookup(*point)
    ids = result["answer"]["ids"]
    require(
        ids == answer["ids"] and answer["stop"] == result["answer"]["stop"],
        "different anchor or stop",
    )
    bounds = restored.stability(*point)["token"]
    compared = verify_bounds(original, point, bounds)
    uri = (tree / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        checksum = check_prefixes(db, ids, heads)
    stats = restored.metadata["stats"]
    row = {
        "source": file_hash(path),
        "digest": file_hash(dest),
        "tokens": len(ids),
        "heads": len(heads),
        "head_hash": checksum,
        "directions_and_joint": compared,
        "domain": str(original.domain.count),
        "max_live_boxes": stats["max_live_boxes"],
        "full_nodes": original.metadata["stats"]["nodes"],
        "incremental": stats["last_backend"].get("incremental_steps", 0),
        "status": bounds["status"],
        "distance": bounds["upper_exact"],
        "witness": bounds["point"],
        "first_difference": bounds["first_difference"],
        "compute_and_save_s": saved - begin,
        "total_s": end - start,
    }
    require(row["incremental"] + 1 == row["heads"] == row["tokens"], "trajectory changed")
    (args.out / "timing.json").write_text(json.dumps(row, indent=2) + "\n")
    print(row["heads"], row["distance"], row["compute_and_save_s"], row["total_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--until", type=int, required=True)
    run(p.parse_args())
