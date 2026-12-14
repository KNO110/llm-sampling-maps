"""Actual token stability and fresh native controls across generation limits."""

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, _core
from tasks import ANCHOR, LONG, chat


def run(model, alias, path, caps, tasks):
    engine = LlamaCpp(model, context=6144)
    print(json.dumps(engine.id), flush=True)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    b = MapBuilder(engine, Domain())
    engine.reference("One, two,", 71, 20, 8, ANCHOR)
    with path.open("x") as f:
        for i in tasks:
            name, user = LONG[i]
            prompt = chat(alias, user, "Follow the user instructions completely.")
            previous = ()
            for limit in caps:
                heads = {}
                begin = time.perf_counter()
                result = b.stability(
                    prompt,
                    seed=71,
                    top_k=20,
                    max_tokens=limit,
                    record_head=lambda p, h, dst=heads: dst.setdefault(len(p), h),
                )
                elapsed = time.perf_counter() - begin
                if "answer" not in result:
                    print(
                        json.dumps(
                            {
                                "alias": alias,
                                "task": name,
                                "limit": limit,
                                "status": "incomplete",
                                "reason": result["summary"]["stats"]["reason"],
                            }
                        ),
                        file=f,
                        flush=True,
                    )
                    continue
                ids = tuple(result["answer"]["ids"])
                control = time.perf_counter()
                native, trace = engine.reference(prompt, 71, 20, limit, ANCHOR)
                direct = time.perf_counter() - control
                same = (
                    ids == native
                    and len(trace) == len(heads)
                    and all(heads[j] == h for j, h in enumerate(trace))
                )
                r = result["token"]
                witness = None
                if r["point"]:
                    j = r["first_difference"]
                    other, _ = engine.reference(prompt, 71, 20, j + 1, r["point"])
                    witness = other[:j] == ids[:j] and other[j] != ids[j]
                stats = result["summary"]["stats"]
                record = {
                    "alias": alias,
                    "task": name,
                    "limit": limit,
                    "tokens": len(ids),
                    "node_count": stats["nodes"],
                    "stop": result["answer"]["stop"],
                    "seconds": elapsed,
                    "reference_seconds": direct,
                    "token_radius": r["upper"],
                    "position": r["first_difference"],
                    "witness_match": witness,
                    "same_heads_and_ids": same,
                    "previous_prefix": ids[: len(previous)] == previous,
                    "boxes": stats["regions"],
                    "peak_rss": stats["peak_rss"],
                    "visits": stats["visits"],
                }
                print(json.dumps(record), file=f, flush=True)
                print(name, limit, len(ids), same, witness, round(elapsed, 3), flush=True)
                if not same or witness is False or not record["previous_prefix"]:
                    raise ValueError("control mismatch")
                previous = ids


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("alias")
    p.add_argument("output", type=Path)
    p.add_argument("--tasks", type=int, nargs="+", default=[0, 1])
    p.add_argument("--caps", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024, 2048])
    a = p.parse_args()
    run(a.model, a.alias, a.output, a.caps, a.tasks)
