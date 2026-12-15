"""Time prefix extensions on paths from a complete map, without inference."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import TokenPath
from sampling_maps.storage import require


def schedule(answers):
    """Keep distinct full histories, even if they have the same last token."""
    layer = [tuple(range(len(answers)))]
    schedule_depth = 0
    while layer:
        children = []
        leaves = []
        for parent, candidates in enumerate(layer):
            by_token = {}
            for i in candidates:
                token = answers[i]["ids"][schedule_depth]
                by_token.setdefault(token, []).append(i)
            for token, members in by_token.items():
                if len(answers[members[0]]["ids"]) == schedule_depth + 1:
                    require(len(members) == 1, "overlapping leaf")
                    leaves.append((parent, token, members[0]))
                else:
                    children.append((parent, token, members))
        yield [(p, t) for p, t, _ in children], leaves
        layer = [members for _, _, members in children]
        schedule_depth += 1


def measure(plan, answers, chunked):
    active = [()]
    complete = {}
    steps = 0
    before = time.perf_counter()
    for edges, leaves in plan:
        steps += len(active)
        for parent, token, i in leaves:
            complete[i] = tuple(active[parent]) + (token,)
        if chunked:
            active = [TokenPath.extend(active[p], token) for p, token in edges]
        else:
            active = [active[p] + (token,) for p, token in edges]
    elapsed = time.perf_counter() - before
    require(len(complete) == len(answers) and not active, "incomplete traversal")
    require(all(list(s) == answers[i]["ids"] for i, s in complete.items()), "history mismatch")
    return {"chunked": chunked, "prefixes": steps, "leaves": len(complete), "seconds": elapsed}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = SamplingMap.open(args.map)
    require(data.complete, "complete source needed")
    plan = list(schedule(data.answers))
    digest = file_hash(args.map)
    with args.output.open("x") as out:
        for kind in (False, True, True, False):
            gc.collect()
            result = measure(plan, data.answers, kind)
            require(result["prefixes"] == data.metadata["stats"]["nodes"], "wrong node count")
            print(json.dumps({**result, "source": digest}), file=out, flush=True)
            print(result, flush=True)
