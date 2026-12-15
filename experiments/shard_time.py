"""Check parallel SHA-256 over an already staged split model. No model loads."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sampling_maps.backends import file_hash
from sampling_maps.llama import model_files
from sampling_maps.storage import require


def measured(files, threads):
    before = [(f.stat().st_size, f.stat().st_mtime_ns) for f in files]
    start = time.perf_counter()
    if threads == 1:
        hashes = [file_hash(p) for p in files]
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            hashes = list(pool.map(file_hash, files))
    elapsed = time.perf_counter() - start
    require(before == [(f.stat().st_size, f.stat().st_mtime_ns) for f in files], "shard changed")
    return {
        "threads": threads,
        "bytes": sum(s for s, _ in before),
        "hashes": hashes,
        "elapsed": elapsed,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/qwen4_35b"))
    p.add_argument("--until", type=int, required=True)
    args = p.parse_args()
    files = model_files(args.model)
    require(len(files) == 2, "expected two Qwen4 shards")
    with args.out.open("x") as sink:
        first = None
        for n in (1, 2, 2, 1):
            if time.time() > args.until - 100:
                break
            result = measured(files, n)
            if first is None:
                first = result["hashes"]
            require(first == result["hashes"], "hash mismatch")
            print(json.dumps(result), file=sink, flush=True)
            print(n, round(result["elapsed"], 3), flush=True)
