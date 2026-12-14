"""Exploratory cross-model finite-grid comparison with exact grouped-prefix controls."""

import argparse
import gc
import json
import random
from pathlib import Path

from controls import grid
from density import compute, verify
from sampling_maps import LlamaCpp, _core
from tasks import ANCHOR, HELD_OUT, integer_task

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--aliases", nargs="+", default=["nanbeige", "qwen06", "phi", "smol", "mistral"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 71])
    p.add_argument("--sides", type=int, nargs="+", default=[129, 257])
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(0, 24, 3)))
    args = p.parse_args()
    order = random.Random(137)
    print(_core.calibrate(False), flush=True)
    with args.out.open("x") as f:
        for alias in args.aliases:
            engine = LlamaCpp(args.models / (alias + ".gguf"))
            engine.reference("One, two,", 35183, 20, 8, ANCHOR)
            for i in args.tasks:
                name, prompt, _ = integer_task(alias, HELD_OUT[i])
                for seed in args.seeds:
                    for side in args.sides:
                        methods = ["ranges", "reuse"]
                        order.shuffle(methods)
                        d = grid(side)
                        runs = {k: compute(engine, d, k, prompt, seed) for k in methods}
                        verify(d, runs)
                        print(
                            json.dumps(
                                {
                                    "alias": alias,
                                    "task": name,
                                    "seed": seed,
                                    "side": side,
                                    "points": d.count,
                                    "runs": [r[0] for r in runs.values()],
                                }
                            ),
                            file=f,
                            flush=True,
                        )
                        print(
                            alias,
                            name,
                            seed,
                            side,
                            [round(r[0]["seconds"], 3) for r in runs.values()],
                            flush=True,
                        )
                        del runs
            del engine
            gc.collect()
