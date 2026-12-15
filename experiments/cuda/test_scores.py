"""Check compact score extraction on the device, including required full-copy fallbacks."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np


def probe(runtime, name, values, expected):
    a = np.require(values, dtype=np.float32, requirements=["C"])
    rows, vocab = a.shape
    ids = np.full((rows, 20), -1, dtype=np.int32)
    scores = np.full((rows, 20), np.nan, dtype=np.float32)
    result = runtime(a.ctypes.data, vocab, rows, ids.ctypes.data, scores.ctypes.data)
    if result != expected:
        raise ValueError(f"{name} returned {result} instead of {expected}")
    if expected == 1:
        for i in range(rows):
            top = np.argsort(-a[i], kind="stable")[:20]
            if not np.array_equal(ids[i], top) or not np.array_equal(
                scores[i].view(np.uint32), a[i, top].view(np.uint32)
            ):
                raise ValueError(f"mismatch on row {i}")
    return {"case": name, "result": result, "rows": rows, "vocab": vocab}


def run():
    lib = ctypes.CDLL("libggml-cuda.so.1")
    f = lib.lsm_test_scores
    f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    f.restype = ctypes.c_int
    rng = np.random.default_rng(952193)
    for n in (8192, 166144, 248320):
        for size in (1, 3, 16):
            matrix = np.stack([rng.permutation(n) for _ in range(size)]).astype(np.float32)
            matrix -= np.float32(n / 2)
            yield probe(f, "permutation", matrix, 1)
        matrix.fill(-5)
        matrix[:, ::256] = (
            np.arange(matrix.shape[1] // 256, dtype=np.float32)
            if n % 256 == 0
            else np.arange((n + 255) // 256, dtype=np.float32)
        )
        yield probe(f, "striped", matrix, 1)
    n = 8192
    # Subnormals are ordered by their raw bits on the device. Each group
    # gets the same number of contenders but the ranked scores are unique.
    for sign in (0, 0x80000000):
        x = (rng.permutation(n).astype(np.uint32) | np.uint32(sign)).view(np.float32)
        yield probe(f, f"subnormal-{sign}", x[None, :], 1)
    x = np.arange(n, dtype=np.float32)
    # A monotonic ramp can place many high scores in the same 256-value
    # group. The buffer must fall back rather than prune a true candidate.
    yield probe(f, "overflow", x[None, :], -2)
    x.fill(1)
    yield probe(f, "ties-overflow", x[None, :], -2)
    x = np.arange(n, dtype=np.float32)
    x = rng.permutation(x)
    order = np.argsort(-x)
    for label, i in (("internal", 2), ("guard", 19)):
        copy = x.copy()
        copy[order[i]] = copy[order[i + 1]]
        yield probe(f, label, copy[None, :], -3)
    for value, name in (
        (np.nan, "nan"),
        (np.inf, "positive-infinity"),
        (-np.inf, "negative-infinity"),
    ):
        copy = x.copy()
        copy[order[-1]] = value
        yield probe(f, name, copy[None, :], -1)
    x = np.arange(n, dtype=np.float32) * -1.0
    x[x == 0] = np.float32(-0.0)
    x[256] = 0
    # Make the cutoff reproducibly finite while keeping the zero tie.
    x[::256] = np.arange(-32, 0, dtype=np.float32)
    x[1] = -0.0
    x[255] = 0
    yield probe(f, "signed-zero-tie", x[None, :], -3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x") as sink:
        for row in run():
            print(json.dumps(row), file=sink, flush=True)
            print(row["case"], row["result"], flush=True)
