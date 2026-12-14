"""Check a reviewed llama.cpp revision or compare host and backend top-k selection."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from tasks import ANCHOR, DEVELOPMENT, integer_task


def check_revision(model, profile, alias, reference, out):
    engine = LlamaCpp(model, profile=profile)
    print(json.dumps(engine.id), flush=True)
    for task in DEVELOPMENT:
        name, prompt, checker = integer_task(alias, task)
        heads = {}
        b = MapBuilder(engine, Domain(), checker=checker)
        result = b.build(prompt, 42, max_tokens=16, record_head=heads.setdefault, max_nodes=5000)
        if not result.complete:
            raise RuntimeError("unexpected partial run")
        for pt in (ANCHOR, (0.5, 0.9, 0.0), (1.5, 1.0, 0.1)):
            ids, trace = engine.reference(prompt, 42, 20, 16, pt)
            if tuple(result.lookup(*pt)["ids"]) != ids or any(
                heads.get(ids[:i]) != h for i, h in enumerate(trace)
            ):
                raise RuntimeError("native reference mismatch")
        src = SamplingMap.open(reference / f"{alias}-{name}-42-16.lsmap")
        comparison = src.compare(result, allow_different_profiles=True)
        r = {
            "task": name,
            "alias": alias,
            "revision": engine.id["revision"],
            "checks": 3,
            "comparison": comparison,
            "nodes": result.metadata["stats"]["nodes"],
            "answers": len(result.answers),
        }
        print(json.dumps(r), file=out, flush=True)
        print(name, r["nodes"], comparison["different"], flush=True)


def check_device(model, alias, out):
    rng = random.Random(137)
    engines = {device: LlamaCpp(model, device_top_k=device) for device in [False, True]}
    for e in engines.values():
        e.reference("One, two,", 35183, 20, 8, ANCHOR)
    for rep in range(2):
        for task in DEVELOPMENT:
            name, prompt, checker = integer_task(alias, task)
            order = [False, True]
            rng.shuffle(order)
            results = {}
            headers = {}
            rows = []
            for device in order:
                engine = engines[device]
                heads = {}
                b = MapBuilder(
                    engine,
                    Domain(),
                    checker=checker,
                    mode="fast" if device else "strict",
                    strategy="dfs",
                )
                start = time.perf_counter()
                m = b.build(prompt, 42, max_tokens=16, record_head=heads.setdefault, max_nodes=5000)
                cost = time.perf_counter() - start
                rows.append(
                    {
                        "device": device,
                        "seconds": cost,
                        "nodes": m.metadata["stats"]["nodes"],
                        "complete": m.complete,
                        "stats": engine.stats(),
                    }
                )
                results[device] = m
                headers[device] = heads
            common = headers[False].keys() & headers[True].keys()
            same = sum(headers[False][p].pack() == headers[True][p].pack() for p in common)
            comparison = results[False].compare(results[True], allow_different_profiles=True)
            print(
                json.dumps(
                    {
                        "alias": alias,
                        "task": name,
                        "rep": rep,
                        "common": len(common),
                        "same_heads": same,
                        "comparison": comparison,
                        "runs": rows,
                    }
                ),
                file=out,
                flush=True,
            )
            print(alias, rep, name, same, len(common), comparison["different"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", default="llama-2b4e7f6")
    p.add_argument("--reference", type=Path)
    p.add_argument("--aliases", nargs="+", default=["nanbeige", "qwen06"])
    args = p.parse_args()
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    with args.out.open("x") as f:
        for name in args.aliases:
            model = args.models / (name + ".gguf")
            if args.reference:
                check_revision(model, args.profile, name, args.reference, f)
            else:
                check_device(model, name, f)
