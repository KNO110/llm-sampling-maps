"""Measure complete narrow maps and budgeted wide maps with explicit native checks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, PrefixCache, _core
from tasks import ANCHOR, DEVELOPMENT, LONG, SEEDS, chat, integer_task


def scaling(model, out):
    d0 = Domain((0.99992, 1.00008), (0.949992, 0.950008), (0.049992, 0.050008))
    d1 = Domain()
    for i in [1, 3]:
        name, user = LONG[i]
        prompt = chat("nanbeige", user, "Follow the user instructions completely.")
        for width, d in [("narrow", d0), ("wide", d1)]:
            for cap in (
                [16, 32, 64, 128, 256, 512, 1024, 2048]
                if width == "narrow"
                else [16, 64, 256, 1024, 2048]
            ):
                b = MapBuilder(model, d)
                heads = {}
                t = time.perf_counter()
                m = b.build(
                    prompt,
                    71,
                    max_tokens=cap,
                    max_seconds=50,
                    max_nodes=5000 if width == "narrow" else 2048,
                    max_regions=500000,
                    record_head=heads.setdefault,
                )
                seconds = time.perf_counter() - t
                stats = m.metadata["stats"]
                record = {
                    "task": name,
                    "width": width,
                    "limit": cap,
                    "points": str(d.count),
                    "unknown": str(m.counts[0]),
                    "complete": m.complete,
                    "nodes": stats["nodes"],
                    "depth": max(map(int, stats["depths"]), default=-1) + 1,
                    "seconds": seconds,
                    "reason": stats["reason"],
                    "answers": len(m.answers),
                    "boxes": len(m.regions),
                    "peak_rss": stats["peak_rss"],
                    "device": stats["last_backend"].get("peak_device_bytes"),
                    "checked": False,
                    "max_answer": max((len(a["ids"]) for a in m.answers), default=0),
                }
                if m.answers:
                    anchor = m.lookup(*ANCHOR)
                    if anchor["status"] == "known":
                        point = ANCHOR
                    else:
                        p = next(r for r in m.regions if r[-1])
                        point = d.values(p[:6:2])
                    ids, trace = model.reference(prompt, 71, 20, cap, point)
                    if ids != tuple(m.lookup(*point)["ids"]) or not all(
                        heads.get(ids[:i]) == h for i, h in enumerate(trace)
                    ):
                        raise ValueError(f"control mismatch: {record}")
                    record["checked"] = True
                print(json.dumps(record), file=out, flush=True)
                print(
                    name,
                    width,
                    cap,
                    record["nodes"],
                    record["answers"],
                    record["reason"],
                    flush=True,
                )


def caching(model, out):
    for i in [0, 1, 7]:
        name, prompt, checker = integer_task("nanbeige", DEVELOPMENT[i])
        with PrefixCache(model) as cached:
            for length in (8, 16):
                for seed in SEEDS:
                    ref = None
                    record = {"task": name, "seed": seed, "limit": length}
                    for key, engine in (
                        [("cold", model), ("reuse", cached)]
                        if (seed + length) % 2
                        else [("reuse", cached), ("cold", model)]
                    ):
                        b = MapBuilder(engine, Domain(), checker=checker)
                        start = time.perf_counter()
                        m = b.build(prompt, seed, max_tokens=length, max_nodes=5000)
                        cost = time.perf_counter() - start
                        stats = m.metadata["stats"]
                        record[key] = {
                            "seconds": cost,
                            "nodes": stats["nodes"],
                            "complete": m.complete,
                            "backend": stats["last_backend"],
                        }
                        if ref is None:
                            ref = m
                        else:
                            record["comparison"] = m.compare(ref)
                            if record["comparison"]["different"] != "0":
                                raise RuntimeError("changed answer under reuse")
                    print(json.dumps(record), file=out, flush=True)
                    print(name, seed, length, record["reuse"]["backend"]["cache_hits"], flush=True)


def compact(model, out):
    for name, user in LONG:
        prompt = chat("nanbeige", user, "Follow the user instructions completely.")
        for length in (16, 128, 1024, 2048):
            b = MapBuilder(model, Domain())
            t = time.perf_counter()
            cert = b.stability(prompt, 71, max_tokens=length, compact=True)
            elapsed = time.perf_counter() - t
            token = cert["token"]
            stats = cert["summary"]["stats"]
            r = {
                "task": name,
                "limit": length,
                "seconds": elapsed,
                "nodes": stats["nodes"],
                "token_radius": token["upper"],
                "exact": token["upper_exact"],
                "position": token["first_difference"],
                "max_live_boxes": stats["max_live_boxes"],
                "fragments": stats["fragments"],
                "visits": stats["visits"],
            }
            if token["point"]:
                j = token["first_difference"]
                ids, _ = model.reference(prompt, 71, 20, j + 1, token["point"])
                if list(ids[:j]) != cert["answer"]["ids"][:j] or ids[j] == cert["answer"]["ids"][j]:
                    raise RuntimeError("incorrect compact witness")
            print(json.dumps(r), file=out, flush=True)
            print(name, length, elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["scaling", "caching", "compact"])
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    engine = LlamaCpp(args.model, context=6144)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    engine.reference("One, two,", 35183, 20, 8, ANCHOR)
    with args.output.open("x") as f:
        {"scaling": scaling, "caching": caching, "compact": compact}[args.study](engine, f)
