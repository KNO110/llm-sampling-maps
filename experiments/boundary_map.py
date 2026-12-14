"""Targeted long maps. Endpoints depend on an already observed change, so this is not a blind sample."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, _core
from sampling_maps.domain import bits, value
from tasks import ANCHOR, LONG, chat

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir()
    engine = LlamaCpp(args.model, context=6144)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    with (args.out / "summary.jsonl").open("x") as f:
        for i in [1, 3]:
            name, user = LONG[i]
            prompt = chat("nanbeige", user, "Follow the user instructions completely.")
            limit = 2048
            search = MapBuilder(engine, Domain())
            cert = search.stability(prompt, seed=71, max_tokens=limit, compact=True)
            point = cert["token"]["point"]
            if not point:
                continue
            # Include the anchor and witness, padding fixed axes by 32 binary32 steps.
            specs = []
            for a, x in zip(ANCHOR, point):
                lo, hi = sorted([bits(a), bits(x)])
                specs.append(
                    (value(lo), value(hi)) if lo != hi else (value(lo - 16), value(hi + 16))
                )
            d = Domain(*specs)
            builder = MapBuilder(engine, d)
            heads = {}
            start = time.perf_counter()
            result = builder.build(
                prompt,
                seed=71,
                max_tokens=limit,
                max_nodes=12000,
                max_seconds=130,
                record_head=heads.setdefault,
                checkpoint=args.out / (name + ".lsmwork"),
            )
            seconds = time.perf_counter() - start
            result.save(args.out / (name + ".lsmap"))
            matches = 0
            for q in (ANCHOR, point):
                y = result.lookup(*q)
                if y["status"] == "known":
                    ids, trace = engine.reference(prompt, 71, 20, limit, q)
                    if list(ids) != y["ids"] or any(
                        heads[ids[:t]] != h for t, h in enumerate(trace)
                    ):
                        raise ValueError("native control mismatch")
                    matches += 1
            r = result.summary()
            print(
                json.dumps(
                    {
                        "task": name,
                        "limit": limit,
                        "domain": d.spec(),
                        "seconds": seconds,
                        "checks": matches,
                        "complete": r["complete"],
                        "nodes": r["stats"]["nodes"],
                        "answers": r["answers"],
                        "regions": r["regions"],
                        "points": r["points"],
                        "unknown": r["unknown"],
                        "lengths": [len(a["ids"]) for a in result.answers],
                        "witness": point,
                        "first": cert["token"]["first_difference"],
                    }
                ),
                file=f,
                flush=True,
            )
            print(
                name,
                r["nodes"] if "nodes" in r else r["stats"]["nodes"],
                r["answers"],
                r["unknown"],
                matches,
                flush=True,
            )
