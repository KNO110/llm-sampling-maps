"""Fresh native rollouts at the HumanEval 76 and 154 grade boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
import time
from contextlib import closing
from pathlib import Path

from sampling_maps import LlamaCpp, SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import canonical, require, sha


def targets(m, data, case="he76"):
    certificate = data["stability"]["verdict"]
    require(certificate["status"] == "exact", "a finite nearest change is required")
    point = certificate["point"]
    center = m.domain.index(*point)
    yield "nearest", point
    if case == "he154":
        for i, name in ((0, "temperature_after"), (1, "top_p_after")):
            p = list(center)
            p[i] += 1
            yield name, m.domain.values(p)
        # Choose the earliest failing interval on the temperature line,
        # independently of the position of the distance witness.
        first = min(
            b[0]
            for b in m.regions
            if b[2] <= center[1] < b[3]
            and b[4] <= center[2] < b[5]
            and b[6] > 0
            and data["details"][b[6] - 1]["verdict"] == "fail"
        )
        for shift, label in (
            (-1, "island_before"),
            (0, "island_start"),
            (1, "island_last"),
            (2, "island_after"),
        ):
            yield label, m.domain.values((first + shift, center[1], center[2]))
        return
    for name, i, step in [
        ("temperature_before", 0, -1),
        ("temperature_after", 0, 1),
        ("min_p_before", 2, -1),
    ]:
        other = list(center)
        other[i] += step
        yield name, m.domain.values(other)
    first = m.lookup(*point)["label"]
    for i, desc in enumerate(data["details"], 1):
        if desc["verdict"] == "fail" and i != first:
            box = next(b for b in m.regions if b[6] == i)
            yield "other_failure", m.domain.values(box[:6:2])


def check_prefixes(db, ids, heads):
    parent = 0
    digest = hashlib.sha256()
    for y, h in zip(ids, heads, strict=True):
        payload = h.pack()
        row = db.execute(
            "SELECT h.payload,n.id FROM heads h JOIN nodes n ON h.id=n.parent "
            "WHERE h.id=? AND n.token=?",
            (parent, y),
        ).fetchone()
        require(row and row[0] == payload, "reference payload changed")
        parent = row[1]
        digest.update(struct.pack("<I", y))
        digest.update(payload)
    return digest.hexdigest()


def run(args):
    record = args.source / "run.lsmwork"
    saved = CheckpointStore.read_manifest(record)
    task = saved["task"]
    file = args.source / "run.lsmap"
    data = json.loads(args.grades.read_text())
    require(file_hash(file) == data["measured"], "different grade source")
    m = SamplingMap.open(file)
    require(m.complete and m.metadata["mode"] == "strict", "incomplete control")
    engine = LlamaCpp(args.model, context=m.metadata["profile"]["context"])
    profile = engine.prepare(task["prompt"], 20, task["max_tokens"])
    require(canonical(profile) == canonical(m.metadata["profile"]), "reference profile differs")
    queries = list(targets(m, data, args.case))
    uri = (record / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db, args.out.open("x") as sink:
        db.execute("PRAGMA trusted_schema=OFF")
        for name, point in queries:
            if time.time() > args.until - 125:
                break
            ref = m.lookup(*point)
            label = ref["label"]
            detail = data["details"][label - 1]
            require(
                sha(m.completion(label).final.encode()) == detail["final_sha"],
                "different source text",
            )
            start = time.perf_counter()
            ids, heads = engine.reference(
                task["prompt"], task["seed"], 20, task["max_tokens"], point
            )
            elapsed = time.perf_counter() - start
            require(
                list(ids) == ref["ids"] and engine.eog(ids[-1]) == (ref["stop"] == "eog"),
                "different native answer",
            )
            record_hash = check_prefixes(db, ids, heads)
            row = {
                "name": name,
                "point": point,
                "label": label,
                "tokens": len(ids),
                "elapsed": elapsed,
                "verdict": detail["verdict"],
                "program_sha": detail["program_sha"],
                "head_hash": record_hash,
                "source": data["measured"],
            }
            print(json.dumps(row, separators=(",", ":")), file=sink, flush=True)
            print(name, label, len(ids), detail["verdict"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("grades", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--case", choices=("he76", "he154"), default="he76")
    p.add_argument("--until", type=int, required=True)
    run(p.parse_args())
