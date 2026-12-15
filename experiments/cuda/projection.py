"""Check individual quantized projection kernels on reproducible synthetic inputs.

The reference is the original per-column dispatch in the same build. Timings
are CUDA event intervals excluding input quantization, allocation and transfer.
"""

from __future__ import annotations

import argparse
import ctypes as c
import json
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

BLOCKS = {
    "q4_K": (12, 256, 144, 0, 4),
    "q5_K": (13, 256, 176, 0, 4),
    "q6_K": (14, 256, 210, 208, 2),
    "q8_0": (8, 32, 34, 0, 2),
}


def checked(ret):
    if ret != 0:
        raise RuntimeError(f"CUDA or lab error {ret}")


class Device:
    def __init__(self):
        if os.name == "nt":
            path = Path(os.environ["LSM_LLAMA_LIB"]).resolve()
            self.directory = os.add_dll_directory(str(path))
            self.cu = c.CDLL(str(path / "cudart64_12.dll"))
            self.lab = c.CDLL(str(path / "ggml-cuda.dll"))
        else:
            self.cu = c.CDLL("libcudart.so")
            self.lab = c.CDLL("libggml-cuda.so.1")
        self.cu.cudaMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
        self.cu.cudaFree.argtypes = [c.c_void_p]
        self.cu.cudaMemset.argtypes = [c.c_void_p, c.c_int, c.c_size_t]
        self.cu.cudaMemcpy.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int]
        self.launch = self.lab.lsm_projection
        self.launch.argtypes = [c.c_int] * 6 + [c.c_void_p] * 3 + [c.POINTER(c.c_float)]
        self.launch.restype = c.c_int
        checked(self.cu.cudaSetDevice(0))

    @contextmanager
    def upload(self, array):
        if not array.flags.c_contiguous:
            raise ValueError("contiguous inputs required")
        p = c.c_void_p()
        checked(self.cu.cudaMalloc(c.byref(p), array.nbytes))
        try:
            checked(self.cu.cudaMemcpy(p, array.ctypes.data, array.nbytes, 1))
            yield p
        finally:
            checked(self.cu.cudaFree(p))


def inputs(kind, k, m, n, seed):
    _, group, size, offset, length = BLOCKS[kind]
    if k % 256 or k < 256 or k > 65536 or not 1 <= m <= 262144 or m % 4 or not 1 <= n <= 64:
        raise ValueError("invalid test shape")
    r = np.random.default_rng(seed)
    w = r.integers(0, 256, (m * k // group, size), dtype=np.uint8)
    scales = r.uniform(0.0001, 0.07, (len(w), length // 2)).astype("<f2")
    w[:, offset : offset + length] = scales.view(np.uint8)
    x = r.integers(0, 256, (n * k // 32, 36), dtype=np.uint8)
    d = r.uniform(0.00025, 0.125, len(x)).astype("<f2")
    s = (x[:, 4:].view(np.int8).sum(axis=1) * d.astype(np.float32)).astype("<f2")
    x[:, :4] = np.column_stack((d, s)).view(np.uint8)
    return w, x


def compare(device, out, kind, k, m, n, flags, reps, seed, repeat):
    w, x = inputs(kind, k, m, n, seed)
    y = np.zeros((n, m), dtype="<f4")
    with ExitStack() as stack:
        buffers = [stack.enter_context(device.upload(arr)) for arr in (w, x, y)]
        code = BLOCKS[kind][0]
        baseline = None
        modes = [0] + ([-1] if n <= 8 else []) + flags
        for turn in range(repeat):
            for flag in modes[:: 1 if turn % 2 == 0 else -1]:
                elapsed = c.c_float()
                # Poison the output before each trial to reveal missing rows.
                checked(device.cu.cudaMemset(buffers[2], 255, y.nbytes))
                checked(device.cu.cudaDeviceSynchronize())
                checked(device.launch(code, k, m, n, flag, reps, *buffers, c.byref(elapsed)))
                checked(device.cu.cudaMemcpy(y.ctypes.data, buffers[2], y.nbytes, 2))
                if not np.isfinite(y).all():
                    raise RuntimeError("nonfinite dot products")
                if baseline is None:
                    baseline = y.copy()
                diff = int(np.count_nonzero(y.view("<u4") != baseline.view("<u4")))
                row = {
                    "type": kind,
                    "k": k,
                    "rows": m,
                    "cols": n,
                    "reps": reps,
                    "seed": seed,
                    "turn": turn,
                    "mode": flag,
                    "different": diff,
                    "peak_delta": float(np.max(np.abs(y - baseline))),
                    "milliseconds": elapsed.value / reps,
                    "weight_bytes": w.nbytes,
                }
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
                if flag == 0 and diff:
                    raise RuntimeError("singleton result not repeatable")
    print(kind, k, m, n, flush=True)


def run(args):
    device = Device()
    cases = [
        ("q4_K", 3072),
        ("q5_K", 3072),
        ("q6_K", 3072),
        ("q8_0", 3072),
        ("q4_K", 10752),
        ("q6_K", 10752),
        ("q6_K", 6144),
        ("q4_K", 6144),
    ]
    if not 1 <= args.reps <= 100 or not 1 <= args.repeat <= 8:
        raise ValueError("invalid repetition count")
    if not 0 <= args.weight_mib <= 320:
        raise ValueError("invalid weight size")
    for mode in args.modes:
        if mode < 1 or ((mode >> 8) & 31) not in (0, 1, 2, 3, 4, 6, 8, 12, 16):
            raise ValueError("invalid pack")
    with args.out.open("x") as f:
        for i, (kind, k) in enumerate(cases):
            if kind not in args.types:
                continue
            for n in args.sizes:
                if time.time() > args.until - 15:
                    print("deadline", flush=True)
                    return
                rows = args.rows or max(4096, 32768 * 3072 // k // 256 * 256)
                if args.weight_mib:
                    _, group, size, _, _ = BLOCKS[kind]
                    chunk = 256 * k // group * size
                    rows = ((args.weight_mib << 20) + chunk - 1) // chunk * 256
                compare(device, f, kind, k, rows, n, args.modes, args.reps, 41009 + i, args.repeat)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=int, required=True)
    p.add_argument(
        "--modes", type=int, nargs="+", default=[3, 7, 1027, 1031, 2051, 2055, 3075, 4099]
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16])
    m = p.add_mutually_exclusive_group()
    m.add_argument("--rows", type=int)
    m.add_argument("--weight-mib", type=int, default=0)
    p.add_argument("--types", choices=BLOCKS, nargs="+", default=list(BLOCKS))
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--repeat", type=int, default=2)
    run(p.parse_args())
