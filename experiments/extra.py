"""Targeted follow-up to the external test, preserving the initial partial map."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from sampling_maps import Checker, Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from sampling_maps.backends import file_hash
from tasks import ANCHOR, INTEGER, chat
from tasks_external import OTHER

MATH_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH_HASH = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"


def check(m, engine, heads, prompt, limit, point):
    anchor = m.lookup(*point)
    if anchor["status"] != "known":
        return False
    ids, trace = engine.reference(prompt, 42, 20, limit, point)
    if tuple(anchor["ids"]) != ids or any(
        heads.get(ids[:t]) != h.pack() for t, h in enumerate(trace)
    ):
        raise ValueError("native control mismatch")
    return True


def extended(engine, oldfile, folder):
    name, user, kind, answer = OTHER[2]
    prompt = chat("nanbeige", user, "Follow the user instructions.")
    b = MapBuilder(engine, Domain(), checker=Checker(kind, answer), strategy="volume")
    old = SamplingMap.open(oldfile)
    heads = {}
    start = time.perf_counter()
    m = b.build(
        prompt,
        seed=42,
        max_tokens=32,
        max_nodes=50000,
        max_seconds=420,
        record_head=lambda p, h: heads.setdefault(p, h.pack()),
        checkpoint=folder / "uk.lsmwork",
    )
    cost = time.perf_counter() - start
    m.save(folder / "uk.lsmap")
    matches = check(m, engine, heads, prompt, 32, ANCHOR)
    diff = m.compare(old, allow_different_profiles=True)
    if int(diff["different"]) != 0:
        raise ValueError("the extended map changed a previously known result")
    return {
        "name": name,
        "seconds": cost,
        "verified": matches,
        "comparison": diff,
        "complete": m.complete,
        "nodes": m.summary()["stats"]["nodes"],
        "answers": len(m.answers),
        "unknown": str(m.counts[0]),
        "anchor_grade": m.lookup().get("verdict"),
        "reason": m.metadata["stats"]["reason"],
    }


def math(engine, source, folder):
    if file_hash(source) != MATH_HASH:
        raise ValueError("incorrect MATH-500 source")
    rows = list(map(json.loads, source.read_text().splitlines()))
    eligible = [
        i
        for i, r in enumerate(rows)
        if re.fullmatch(r"-?\d+", r["answer"]) and len(r["problem"]) <= 850
    ]
    selected = random.Random(409013).sample(eligible, 16)
    for i in selected:
        r = rows[i]
        prompt = chat("nanbeige", r["problem"], INTEGER)
        b = MapBuilder(engine, Domain(), checker=Checker("integer", int(r["answer"])))
        heads = {}
        start = time.perf_counter()
        m = b.build(
            prompt,
            42,
            max_tokens=16,
            max_nodes=6000,
            max_seconds=45,
            record_head=lambda p, h, dst=heads: dst.setdefault(p, h.pack()),
        )
        cost = time.perf_counter() - start
        m.save(folder / f"math-{i}.lsmap")
        verified = check(m, engine, heads, prompt, 16, ANCHOR)
        yield {
            "dataset": "MATH-500",
            "index": i,
            "eligible": len(eligible),
            "seconds": cost,
            "nodes": m.metadata["stats"]["nodes"],
            "answers": len(m.answers),
            "complete": m.complete,
            "unknown": str(m.counts[0]),
            "verified": verified,
            "anchor_grade": m.lookup().get("verdict"),
            "passing": sum(a["verdict"] == "pass" for a in m.answers),
            "reason": m.metadata["stats"]["reason"],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("math", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir()
    engine = LlamaCpp(args.model)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    with (args.out / "math.jsonl").open("x") as f:
        for record in math(engine, args.math, args.out):
            print(json.dumps(record), file=f, flush=True)
            print(record["index"], record["nodes"], record["complete"], flush=True)
    result = extended(engine, args.old, args.out)
    (args.out / "uk.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
