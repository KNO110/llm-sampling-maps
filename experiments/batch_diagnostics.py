"""Distinguish changes in compute geometry from failures to restore a prefix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sampling_maps import LlamaCpp
from tasks import DEVELOPMENT, integer_task


def diff(a, b):
    lhs = dict(zip(a.ids, a.scores))
    rhs = dict(zip(b.ids, b.scores))
    shared = lhs.keys() & rhs.keys()
    return {
        "exact": a.pack() == b.pack(),
        "shared": len(shared),
        "top": a.ids[0] == b.ids[0],
        "max_error": max((abs(lhs[i] - rhs[i]) for i in shared), default=None),
    }


def measure(model, alias, capacity, kv):
    _, prompt, _ = integer_task(alias, DEVELOPMENT[3])
    main = LlamaCpp(model, context=512, kv=kv)
    main.prepare(prompt, 20, 16)
    root = main.head(())
    tokens = root.ids[:8]
    singles = [main.head((t,)) for t in tokens]
    del main
    parallel = LlamaCpp(model, context=512, kv=kv, parallel=capacity)
    parallel.prepare(prompt, 20, 16)
    root_check = diff(root, parallel.head(()))
    # Every singleton gets fresh prefill and just one copied prompt. No branch replay.
    copied = []
    for t in tokens:
        parallel.prepare(prompt, 20, 16)
        copied.append(parallel.head((t,)))
    size = min(capacity, len(tokens))
    first = [(t,) for t in tokens[:size]]

    def fresh(prefixes):
        parallel.prepare(prompt, 20, 16)
        return parallel.batch(prefixes)

    simultaneous = fresh(first)
    repeated = fresh(first)
    reverse = list(reversed(fresh(list(reversed(first)))))
    clones = fresh([first[0]] * size)
    # Follow the same prefixes after disturbing all slots. Force rollback, eviction and copy.
    parallel.batch([(t, tokens[-1], tokens[1]) for t in tokens[:size]])
    restored = parallel.batch(first)
    # A two-token prompt continuation reuses the already computed parents.
    fresh(first)
    deeper = [(t, tokens[0]) for t in tokens[:size]]
    children = parallel.batch(deeper)
    replayed = fresh(deeper)
    return {
        "alias": alias,
        "capacity": capacity,
        "kv": kv,
        "root": root_check,
        "singleton_copy": [diff(a, b) for a, b in zip(singles, copied)],
        "batch_vs_single": [diff(a, b) for a, b in zip(copied, simultaneous)],
        "duplicate": [diff(clones[0], x) for x in clones],
        "repeat": [diff(a, b) for a, b in zip(simultaneous, repeated)],
        "reorder": [diff(a, b) for a, b in zip(simultaneous, reverse)],
        "restore": [diff(a, b) for a, b in zip(simultaneous, restored)],
        "replay": [diff(a, b) for a, b in zip(children, replayed)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x") as f:
        for alias in ("nanbeige", "qwen06"):
            for capacity in (2, 8, 64):
                for kv in ("q4_0", "f16"):
                    r = measure(args.models / (alias + ".gguf"), alias, capacity, kv)
                    print(json.dumps(r), file=f, flush=True)
                    print(
                        alias,
                        capacity,
                        kv,
                        [
                            (k, sum(x["exact"] for x in v), len(v))
                            for k, v in r.items()
                            if isinstance(v, list)
                        ],
                        flush=True,
                    )
