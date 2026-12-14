"""Equivalent-work finite-grid controls. All methods use the same head and native draw profile."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, _core
from tasks import ANCHOR, DEVELOPMENT, integer_task


def grid(n):
    return Domain(
        *[
            [a + (b - a) * i / (n - 1) for i in range(n)]
            for a, b in [(0.5, 1.5), (0.9, 1.0), (0.0, 0.1)]
        ]
    )


def run(model, d, prompt, seed, k, limit, method):
    points = list(itertools.product(*(range(a.size) for a in d.axes)))
    coords = {q: d.values(q) for q in points}
    work = 0
    answers = {}
    heads = {}

    def track(p, h):
        nonlocal work
        work += 1
        if heads.setdefault(p, h.pack()) != h.pack():
            raise AssertionError("same prefix yielded different head bits")

    started = time.perf_counter()
    if method == "map":
        b = MapBuilder(model, d)
        m = b.build(prompt, seed, k, limit, record_head=track)
        if not m.complete:
            raise RuntimeError("unexpected partial grid")
        for q in points:
            answers[q] = tuple(m.lookup(*coords[q])["ids"])
    elif method in ("direct", "shared"):
        if method == "shared":
            model.prepare(prompt, k, limit)
        for q in points:
            if method == "direct":
                ids, trace = model.reference(prompt, seed, k, limit, coords[q])
            else:
                ids, trace = model.direct(seed, limit, coords[q])
            for i, h in enumerate(trace):
                track(ids[:i], h)
            answers[q] = ids
    elif method == "grouped":
        model.prepare(prompt, k, limit)
        draws = _core.draws(seed, limit)
        stack = [((), points)]
        while stack:
            prefix, subset = stack.pop()
            h = model.head(prefix)
            track(prefix, h)
            children = {}
            for q in subset:
                node = _core.select(h.scores, draws[len(prefix)], *coords[q])
                token = h.ids[node]
                if len(prefix) + 1 == limit or model.eog(token):
                    answers[q] = prefix + (token,)
                else:
                    children.setdefault(token, []).append(q)
            for token, group in children.items():
                stack.append((prefix + (token,), group))
    else:
        raise ValueError(method)
    cost = time.perf_counter() - started
    if len(answers) != len(points):
        raise AssertionError("missing points")
    return (
        answers,
        heads,
        {
            "method": method,
            "heads": work,
            "unique": len(heads),
            "seconds": cost,
            "answers": len(set(answers.values())),
            "points": len(points),
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--aliases", nargs="+", default=["nanbeige", "qwen06"])
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--sides", nargs="+", type=int, default=[3])
    parser.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 3, 7])
    parser.add_argument("--ks", nargs="+", type=int, default=[20])
    parser.add_argument("--kv", default="q4_0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--methods", nargs="+", default=["map", "grouped", "direct", "shared"])
    args = parser.parse_args()
    rng = random.Random(409013)
    with args.out.open("x") as f:
        for alias in args.aliases:
            engine = LlamaCpp(args.models / (alias + ".gguf"), kv=args.kv)
            engine.reference("One, two,", 35183, 20, 8, ANCHOR)
            for rep, i, k, n in itertools.product(
                range(args.repeat), args.tasks, args.ks, args.sides
            ):
                name, prompt, _ = integer_task(alias, DEVELOPMENT[i])
                methods = list(args.methods)
                rng.shuffle(methods)
                ref = None
                outputs = []
                for method in methods:
                    answers, heads, r = run(
                        engine, grid(n), prompt, args.seed, k, args.limit, method
                    )
                    if ref is None:
                        ref = answers, heads
                    if (answers, heads) != ref:
                        raise AssertionError(f"mismatch in {method} {name} k={k}")
                    outputs.append(r)
                print(
                    json.dumps(
                        {
                            "alias": alias,
                            "task": name,
                            "k": k,
                            "kv": args.kv,
                            "rep": rep,
                            "side": n,
                            "seed": args.seed,
                            "limit": args.limit,
                            "runs": outputs,
                        }
                    ),
                    file=f,
                    flush=True,
                )
                print(
                    alias,
                    rep,
                    n,
                    k,
                    name,
                    [(r["method"], round(r["seconds"], 3)) for r in outputs],
                    flush=True,
                )
            del engine


if __name__ == "__main__":
    main()
