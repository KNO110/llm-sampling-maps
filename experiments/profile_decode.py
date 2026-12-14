"""Profile a fixed live decode interval. Use Nsight Systems capture-range=cudaProfilerApi."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import struct
import time
from pathlib import Path

from sampling_maps import LlamaCpp
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require


def source(alias):
    if alias == "nanbeige":
        return (
            Path("models/nanbeige.gguf"),
            Path("runs/reconstruct/window.lsmwork"),
            Path("runs/thinking/nanbeige-he129.bin"),
        )
    folder = Path("runs/arch-repeat/qwen4_35b/")
    return (
        Path("models/qwen4_35b"),
        folder / "qwen4_35b-he129.lsmwork",
        folder / "qwen4_35b-he129.bin",
    )


def difference(old, new):
    return {
        k: v - old.get(k, 0)
        for k, v in new.items()
        if isinstance(v, (int, float)) and k.endswith(("_s", "_calls", "_tokens"))
    }


def trial(args):
    model_path, checkpoint, reference = source(args.alias)
    task = CheckpointStore.read_manifest(checkpoint)["task"]
    record = reference.read_bytes()
    require(len(record) % 164 == 0 and task["top_k"] == 20, "bad control")
    count = len(record) // 164
    lo = args.depth
    hi = lo + args.steps
    require(0 < lo < hi < count, "outside the saved single-sequence trajectory")
    ids = tuple(struct.unpack_from("<I", record, 164 * i)[0] for i in range(hi))
    engine = LlamaCpp(model_path, context=18432)
    engine.prepare(task["prompt"], 20, task["max_tokens"])
    runtime = ctypes.CDLL("libcudart.so") if args.capture else None
    h = engine.head(())
    failures = 0
    before = None
    for i in range(hi):
        failures += h.pack() != record[164 * i + 4 : 164 * i + 164]
        if i == lo:
            before = engine.engine.stats()
            if runtime:
                require(runtime.cudaProfilerStart() == 0, "could not start CUDA profiling")
            start = time.perf_counter()
        h = engine.advance(ids[i], i + 1)
    elapsed = time.perf_counter() - start
    if runtime:
        require(runtime.cudaProfilerStop() == 0, "could not stop CUDA profiling")
    failures += h.pack() != record[164 * hi + 4 : 164 * hi + 164]
    row = {
        "model": args.alias,
        "depth": lo,
        "steps": args.steps,
        "trace": hashlib.sha256(record).hexdigest(),
        "payloads": hi + 1,
        "different": failures,
        "captured": args.capture,
        "elapsed": elapsed,
        "stats": difference(before, engine.engine.stats()),
        "library": engine.id["libraries"],
        "weights": engine.id["model_sha256"],
        "peak_device_bytes": engine.stats()["peak_device_bytes"],
    }
    args.out.write_text(json.dumps(row, indent=2) + "\n")
    print(
        args.alias,
        lo,
        args.steps,
        "errors",
        failures,
        "ms/step",
        round(1000 * elapsed / args.steps, 4),
        flush=True,
    )
    require(failures == 0, "profiled path differs from saved singleton")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("alias", choices=("nanbeige", "qwen4_35b"))
    p.add_argument("out", type=Path)
    p.add_argument("--depth", type=int, default=2048)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--capture", action="store_true")
    trial(p.parse_args())
