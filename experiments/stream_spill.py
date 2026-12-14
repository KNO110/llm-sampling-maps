"""Check stream compaction and rollback to older depth on a fixed tree walk."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

from sampling_maps import LlamaCpp
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_probe import mode_switch


def exercise(history):
    # Histories with common ancestors, a fork after compaction and a return
    # to the dormant third slot. No model output is used as executable code.
    a = tuple(history)
    b = a[:3] + (a[4],) + a[4:]
    c = a[:5] + (a[6],) + a[6:]
    d = a[:2] + (a[7],) + a[3:]
    return [
        [a[:7], b[:7], c[:7]],
        [b[:8], a[:8]],
        [c[:9], b[:9], a[:9]],
        [a[:5], a[:5], d[:5]],
        [b[:6], c[:6], a[:6]],
        [a[:8]],
        [c[:7], b[:7]],
        [d[:9], d[:9], b[:9]],
        [a[:4], d[:4], b[:4]],
    ]


def run(args):
    input_dir = args.runs / "reconstruct/window.lsmwork"
    prompt = CheckpointStore.read_manifest(input_dir)["task"]["prompt"]
    opts = {"context": 512, "gpu_layers": 0 if args.cpu else 99, "threads": 3, "kv": args.kv}
    engine = LlamaCpp(args.model, **opts)
    engine.prepare(prompt, 20, 20)
    walk = exercise(engine.head(()).ids[:9])
    unique = sorted({p for batch in walk for p in batch})
    control = {p: engine.head(p).pack() for p in unique}
    original = engine.id
    del engine
    gc.collect()
    if args.flags >= 0:
        mode_switch(0)
    parallel = LlamaCpp(
        args.model,
        parallel=3,
        stream_kv=True,
        reuse_prompt_slot=args.reclaim,
        stream_width=args.microbatch,
        guarded_top_k=True,
        **opts,
    )
    parallel.prepare(prompt, 20, 20)
    if args.flags >= 0:
        mode_switch(args.flags)
    differences = []
    for group in walk:
        heads = parallel.batch(group)
        differences.append(sum(control[p] != h.pack() for p, h in zip(group, heads, strict=True)))
    result = {
        "profile": parallel.id,
        "original": original,
        "flags": args.flags,
        "requests": sum(map(len, walk)),
        "distinct": len(unique),
        "control_sha256": hashlib.sha256(b"".join(control[p] for p in unique)).hexdigest(),
        "differences": differences,
        "stats": parallel.stats(),
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("differences", differences, "stats", parallel.stats(), flush=True)
    require(not any(differences), "inconsistent stream restore")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--reclaim", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--kv", default="q4_0")
    p.add_argument("--flags", type=int, default=-1)
    run(p.parse_args())
