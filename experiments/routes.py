"""Report equal-depth expert overlap on active Qwen4 branches.

Capture the eight routing IDs for each down projection, once for each singleton
decode. Store only counts. Repeated visits to an identical input are controls.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sampling_maps import LlamaCpp, SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require

TASKS = {
    "window": "arch-repeat/qwen4_35b/qwen4_35b-he129",
    "he76": "q4holdout/he76-137",
    "he38": "q4holdout/he38-137",
}


class Routes:
    def __init__(self):
        self.library = ctypes.CDLL("libggml-cuda.so.1")
        self.request = self.library.lsm_route_buffer
        self.request.argtypes = [ctypes.c_int, ctypes.c_void_p]
        self.request.restype = ctypes.c_int

    def __enter__(self):
        require(self.request(1, None) == 0, "could not allocate the routing observer")
        return self

    def __exit__(self, *args):
        require(self.request(0, None) == 0, "could not release the routing observer")

    def read(self, discard=False):
        data = np.empty((40, 8), dtype=np.int32)
        require(self.request(2, data.ctypes.data) == 0, "expert route copy failed")
        if discard:
            return
        if data.min() < 0 or data.max() >= 256:
            valid = (data.min(axis=1) >= 0) & (data.max(axis=1) < 256)
            raise ValueError(f"captured {valid.sum()} of 40 complete layers")
        require(
            bool(np.all(np.diff(np.sort(data, axis=1), axis=1) > 0)),
            "duplicate experts on a single row",
        )
        return data.astype(np.uint8)


def counts(routes):
    # The input is [histories, layer, selected expert]. Equal expert indices
    # at different layers refer to unrelated weight matrices.
    rows, layers, k = routes.shape
    experts = np.sort(routes.transpose(1, 0, 2).reshape(layers, rows * k), axis=1)
    distinct = 1 + np.count_nonzero(np.diff(experts, axis=1), axis=1)
    return rows * layers * k, distinct


def describe(levels):
    widths = Counter()
    possible = distinct = multi = multi_distinct = 0
    by_layer = np.zeros(40, dtype=np.int64)
    matched = 0
    for paths in levels.values():
        w = len(paths)
        widths[w] += 1
        total, required = counts(np.array(list(paths.values())))
        n = int(required.sum())
        possible += total
        distinct += n
        if w > 1:
            multi += total
            multi_distinct += n
            by_layer += w * 8 - required
            matched += int((required < w * 8).sum())
    return {
        "levels": len(levels),
        "widths": dict(widths),
        "requested": possible,
        "unique": distinct,
        "concurrent": multi,
        "unique_concurrent": multi_distinct,
        "with_overlap": matched,
        "redundant_by_layer": by_layer.tolist(),
    }


def scan(engine, reader, case, base, limit):
    checkpoint = base.with_suffix(".lsmwork")
    task = CheckpointStore.read_manifest(checkpoint)["task"]
    file = base.with_suffix(".lsmap")
    original = SamplingMap.open(file)
    require(
        original.complete
        and original.metadata["profile"]["model_sha256"] == engine.id["model_sha256"],
        "different model or incomplete reference",
    )
    uri = (checkpoint / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        tree = {
            (parent, token): (n, payload)
            for n, parent, token, payload in db.execute(
                "SELECT id,parent,token,payload FROM nodes JOIN heads USING(id)"
            )
        }
    root = next(v for (parent, _), v in tree.items() if parent < 0)
    levels = defaultdict(dict)
    repeated = checked = 0
    start = time.perf_counter()
    for answer in original.answers:
        if time.time() > limit - 50:
            raise TimeoutError("remaining budget")
        ids = answer["ids"]
        engine.prepare(task["prompt"], 20, task["max_tokens"])
        parent, expected = root
        require(engine.head(()).pack() == expected, "prefill changed")
        reader.read(discard=True)
        for depth, token in enumerate(ids[:-1], 1):
            parent, expected = tree[(parent, token)]
            head = engine.advance(token, depth)
            require(head.pack() == expected, f"changed payload at depth {depth}")
            checked += 1
            r = reader.read()
            if parent in levels[depth]:
                repeated += 1
                require(
                    np.array_equal(levels[depth][parent], r), "routing changed at repeated prefix"
                )
            else:
                levels[depth][parent] = r
    coverage = describe(levels)
    require(
        checked - repeated + 1 == original.metadata["stats"]["nodes"], "incomplete branch coverage"
    )
    return {
        "case": case,
        "control": file_hash(file),
        "model": engine.id["model_sha256"],
        "libraries": engine.id["libraries"],
        "checked": checked,
        "repeated": repeated,
        "elapsed": time.perf_counter() - start,
        **coverage,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cases", nargs="+", choices=TASKS, default=["window", "he76", "he38"])
    p.add_argument("--until", type=int, required=True)
    args = p.parse_args()
    model = LlamaCpp("models/qwen4_35b", context=18432)
    with Routes() as capture, args.out.open("x") as sink:
        for name in args.cases:
            if time.time() > args.until - 100:
                break
            row = scan(model, capture, name, Path("runs") / TASKS[name], args.until)
            print(json.dumps(row, separators=(",", ":")), file=sink, flush=True)
            print(name, row["checked"], row["requested"], row["unique"], flush=True)
