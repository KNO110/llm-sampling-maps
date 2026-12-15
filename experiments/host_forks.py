"""Round-trip a full hybrid fork in host memory and check a different child."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

from profile_decode import source
from sampling_maps import LlamaCpp
from sampling_maps.backends import Head
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require


def exercise(model, prompt, history, other, depth):
    model.prepare(prompt, 20, len(history) + 2)
    before = time.perf_counter()
    model.head(history[:depth])
    model.engine.retain_branch(history[:depth])
    model.head(history[: depth + 3])
    target = history[:depth] + (other,)
    head = model.head(target)
    duration = time.perf_counter() - before
    info = model.stats()
    model.prepare(prompt, 20, len(history) + 2)
    direct = model.head(target)
    return {
        "depth": depth,
        "matched": head.pack() == direct.pack(),
        "stats": info,
        "duration": duration,
        "control": hashlib.sha256(direct.pack()).hexdigest(),
        "candidate": hashlib.sha256(head.pack()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--depths", type=int, nargs="+", default=[8, 17])
    p.add_argument("--until", type=int, required=True)
    args = p.parse_args()
    file, original, path = source("qwen4_35b")
    prompt = CheckpointStore.read_manifest(original)["task"]["prompt"]
    data = path.read_bytes()
    limit = max(args.depths) + 4
    require(limit * 164 < len(data), "not enough control rows")
    history = tuple(struct.unpack_from("<I", data, i * 164)[0] for i in range(limit))
    model = LlamaCpp(
        file,
        gpu_layers=0 if args.cpu else 99,
        threads=5 if args.cpu else 4,
        context=1024 if args.cpu else 18432,
    )
    model.engine.configure_forks(1024)
    with args.out.open("x") as f:
        for depth in args.depths:
            if time.time() > args.until - 100:
                break
            candidate = Head.unpack(data[depth * 164 + 4 : depth * 164 + 164])
            alternative = next(i for i in candidate.ids if i != history[depth])
            r = exercise(model, prompt, history, alternative, depth)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            print(
                depth,
                r["matched"],
                r["stats"].get("snapshot_hits"),
                r["stats"].get("snapshot_checks"),
                flush=True,
            )
            require(
                r["matched"]
                and r["stats"].get("snapshot_hits") == r["stats"].get("snapshot_checks") == 1,
                "state round trip lost a prefix",
            )
