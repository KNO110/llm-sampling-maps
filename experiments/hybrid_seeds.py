"""CPU-only ablation of two hybrid state slots. Full control on each of eight seeds."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from hybrid_state import detail
from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap
from sampling_maps.storage import require

SEEDS = (42, 71, 137, 2027, 8191, 65537, 409013, 104729)


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    model_path = args.models / ("qwen4_35b" if args.alias == "qwen4_35b" else "qwen35hybrid.gguf")
    limit = 20 if args.alias == "qwen4_35b" else 30
    domain = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    with (out / "results.jsonl").open("x") as sink:
        for mode, slots in (("reference", 0), ("geometry", 2), ("copy", 2)):
            if time.time() > args.until - 180:
                return
            engine = LlamaCpp(model_path, context=512, threads=3, gpu_layers=0, branch_slots=slots)
            if mode == "geometry":
                del engine.retain_branch
            prompt = engine.render_chat("Give the sum of 412 and 385.", thinking=True)
            for seed in SEEDS:
                if time.time() > args.until - 180:
                    return
                builder = MapBuilder(
                    engine,
                    domain,
                    mode="fast" if slots else "strict",
                    strategy="progressive",
                    thinking=True,
                )
                trail = out / f"{mode}-{seed}.lsmwork"
                start = time.perf_counter()
                m = builder.build(
                    prompt, seed, 20, limit, checkpoint=trail, record_heads=True, max_nodes=None
                )
                seconds = time.perf_counter() - start
                require(m.complete, "incomplete CPU trial")
                m.save(out / f"{mode}-{seed}.lsmap")
                r = {
                    "alias": args.alias,
                    "seed": seed,
                    "limit": limit,
                    "method": mode,
                    "answers": len(m.answers),
                    "heads": m.metadata["stats"]["nodes"],
                    "time": seconds,
                    "backend": engine.stats(),
                }
                for other in ("reference", "geometry"):
                    if mode == other:
                        break
                    prior = SamplingMap.open(out / f"{other}-{seed}.lsmap")
                    r[other] = {
                        "pairs": detail(out / f"{other}-{seed}.lsmwork", trail),
                        "labels": m.compare(prior, allow_different_profiles=True),
                    }
                print(json.dumps(r, separators=(",", ":")), file=sink, flush=True)
                print(
                    mode,
                    seed,
                    r["heads"],
                    r.get("reference", {}).get("pairs", {}).get("different_heads"),
                    flush=True,
                )
                del builder
            del engine
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("alias", choices=("qwen4_35b", "qwen35hybrid"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--until", type=int, required=True)
    run(p.parse_args())
