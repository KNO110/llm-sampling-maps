"""Interleaved full-map, token-certificate and verdict-search experiment on new tasks."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from sampling_maps.analysis import divergence
from sampling_maps.backends import file_hash
from tasks import ANCHOR, DEVELOPMENT, HELD_OUT, integer_task


def summarize(method, builder, report, seconds):
    stats = builder.last_map.metadata["stats"]
    token = report.get("token") or {}
    verdict = report.get("verdict") or {}
    return {
        "method": method,
        "seconds": seconds,
        "nodes": stats["nodes"],
        "classified": builder.last_map.complete,
        "unknown": str(builder.last_map.counts[0]),
        "split_s": stats["split_s"],
        "reason": stats["reason"],
        "boxes": stats["regions"],
        "peak_rss": stats["peak_rss"],
        "backend": stats["last_backend"],
        "token_status": token.get("status"),
        "token_radius": token.get("upper_exact"),
        "verdict_status": verdict.get("status"),
        "verdict_radius": verdict.get("upper_exact"),
    }


def one(engine, alias, task, seed, limit, cap, seconds, folder, methods, order):
    name, prompt, checker = integer_task(alias, task)
    d = Domain()
    labels = {"alias": alias, "task": name, "seed": seed, "limit": limit, "top_k": 20}
    result = dict(labels, methods=[], checks=[], model=engine.id["model_sha256"])
    reports = {}
    order.shuffle(methods)
    # A mispredicted anchor still has a valid fail-to-pass search problem.
    for method in methods:
        # Preserve the registered baseline even if the product default changes.
        builder = MapBuilder(
            engine, d, checker=checker, strategy="nearest" if method == "search" else "dfs"
        )
        heads = {}
        start = time.perf_counter()
        obj = getattr(builder, method)(
            prompt,
            seed=seed,
            top_k=20,
            max_tokens=limit,
            max_nodes=cap,
            max_seconds=seconds,
            anchor=ANCHOR,
            record_head=heads.setdefault,
        )
        elapsed = time.perf_counter() - start
        if method == "build":
            obj.metadata["example"] = dict(labels, question=task[1], target=task[2])
            path = folder / f"{alias}-{name}-{seed}-{limit}.lsmap"
            phase = time.perf_counter()
            obj.save(path)
            result["write_s"] = time.perf_counter() - phase
            result["bytes"] = path.stat().st_size
            result["sha"] = file_hash(path)
            phase = time.perf_counter()
            obj = SamplingMap.open(path)
            result["open_s"] = time.perf_counter() - phase
            report = obj.stability(*ANCHOR)
        else:
            report = obj
        reports[method] = report
        result["methods"].append(summarize(method, builder, report, elapsed))
        if report["status"] == "known":
            ans = builder.last_map.lookup(*ANCHOR)
            result["anchor"] = {
                "length": len(ans["ids"]),
                "stop": ans["stop"],
                "verdict": ans["verdict"],
            }
            queries = [("anchor", ANCHOR, limit)]
            for key in ("token", "verdict"):
                r = report.get(key)
                if r and r["point"]:
                    queries.append(
                        (key, r["point"], r["first_difference"] + 1 if key == "token" else limit)
                    )
            for key, point, n in queries:
                t = time.perf_counter()
                ids, trace = engine.reference(prompt, seed, 20, n, point)
                cost = time.perf_counter() - t
                mismatch = divergence(ids, ans["ids"])
                match = all(heads.get(ids[:i]) == h for i, h in enumerate(trace))
                if key == "anchor":
                    same = ids == tuple(ans["ids"])
                elif key == "token":
                    same = mismatch == report[key]["first_difference"]
                else:
                    other = builder.last_map.lookup(*point)
                    same = (
                        ids == tuple(other["ids"]) and checker(engine.decode(ids)) != ans["verdict"]
                    )
                result["checks"].append(
                    {"key": key, "method": method, "ids": same, "heads": match, "time": cost}
                )
                if not match or not same:
                    raise RuntimeError(f"strict mismatch on {labels} {method} {key}")
        del obj, builder, heads
    for target in ("token", "verdict"):
        defined = [
            r[target]
            for r in reports.values()
            if r.get(target) and r[target]["status"] != "bounded"
        ]
        if len({(r["status"], r["upper_exact"]) for r in defined}) > 1:
            raise RuntimeError(f"contradictory {target} certificates for {labels}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--aliases", nargs="+", default=["nanbeige"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--context", type=int, default=3072)
    p.add_argument("--tasks", type=int, nargs="+")
    p.add_argument("--held-out", action="store_true")
    p.add_argument("--methods", nargs="+", default=["build", "search", "stability"])
    p.add_argument("--kv", default="q4_0")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    order = random.Random(409013)
    names = HELD_OUT if args.held_out else DEVELOPMENT
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    with (args.out / "summary.jsonl").open("x") as f:
        for alias in args.aliases:
            engine = LlamaCpp(args.models / (alias + ".gguf"), context=args.context, kv=args.kv)
            (args.out / (alias + "-profile.json")).write_text(json.dumps(engine.id, indent=2))
            engine.reference("One, two,", 35183, 20, 8, ANCHOR)
            for i in args.tasks if args.tasks is not None else range(len(names)):
                for seed in args.seeds:
                    r = one(
                        engine,
                        alias,
                        names[i],
                        seed,
                        args.limit,
                        args.cap,
                        args.seconds,
                        args.out,
                        list(args.methods),
                        order,
                    )
                    print(json.dumps(r), file=f, flush=True)
                    print(
                        alias,
                        names[i][0],
                        seed,
                        [(m["method"], m["nodes"], m["reason"]) for m in r["methods"]],
                        flush=True,
                    )
            del engine
            gc.collect()


if __name__ == "__main__":
    main()
