"""Check both token analyses against complete archived maps, including directional radii."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from archive import load, require
from sampling_maps import MapBuilder, SamplingMap, _core


def signature(token):
    items = [token] + [s for a in token["axes"].values() for s in a.values()]
    return [(v["status"], v["upper_exact"]) for v in items]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    prompts = {
        (x["group"], x["i"]): x["prompt"]
        for x in json.loads((args.root / "requests.json").read_text())
    }
    _core.calibrate(False)
    rng = random.Random(137)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for group, n in (("dense", 32), ("long", 4)):
            for i in range(n):
                meta, m, d, regions, v = load(args.root, group, i)
                answers = [
                    {
                        "text": a["text"],
                        "ids": a["ids"],
                        "stop": "eog" if a["eos"] else "limit",
                        "verdict": "pass" if v[tuple(a["ids"])] == "pass" else "fail",
                    }
                    for a in meta["leaves"]
                ]
                ref = SamplingMap(
                    d,
                    answers,
                    [(*b[:6], b[6] + 1) for b in regions],
                    {
                        "mode": "strict",
                        "profile": m.identity,
                        "seed": meta["seed"],
                        "top_k": 20,
                        "max_tokens": meta["limit"],
                        "prompt_sha256": meta["prompt"],
                        "rng": "libstdc++",
                    },
                )
                if args.save:
                    ref.save(args.save / f"{group}-{i}.lsmap")
                query = ref.stability()
                builder = MapBuilder(m, d)
                trials = []
                for repeat in range(args.repeats):
                    order = [False, True]
                    rng.shuffle(order)
                    for compact in order:
                        now = time.perf_counter()
                        got = builder.stability(
                            prompts[group, i],
                            seed=meta["seed"],
                            max_tokens=meta["limit"],
                            compact=compact,
                        )
                        seconds = time.perf_counter() - now
                        require(
                            signature(got["token"]) == signature(query["token"]), "incorrect radius"
                        )
                        if got["token"]["point"]:
                            pt = got["token"]["point"]
                            idx = got["token"]["first_difference"]
                            x = ref.lookup(*pt)["ids"]
                            y = ref.lookup()["ids"]
                            require(
                                x[:idx] == y[:idx] and x[idx] != y[idx], "wrong first changed token"
                            )
                        stats = got["summary"]["stats"]
                        trials.append(
                            {
                                "compact": compact,
                                "repeat": repeat,
                                "seconds": seconds,
                                "visits": stats["visits"],
                                "fragments": stats["fragments"],
                                "nodes": stats["nodes"],
                                "weights": stats["weights"],
                                "max_live_boxes": stats.get("max_live_boxes"),
                            }
                        )
                print(
                    json.dumps(
                        {
                            "group": group,
                            "i": i,
                            "map_nodes": meta["nodes"],
                            "token": query["token"]["upper"],
                            "verdict": query["verdict"]["upper"],
                            "trials": trials,
                        }
                    ),
                    file=f,
                    flush=True,
                )
                print(group, i, flush=True)


if __name__ == "__main__":
    main()
