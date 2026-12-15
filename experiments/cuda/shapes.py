"""Time the dense projections observed in the pinned Qwen4 backbone."""

import argparse
import time
from pathlib import Path

from projection import Device, compare

SHAPES = (
    ("q8_0", 8192, 260),
    ("q6_K", 256, 8192),
    ("q8_0", 2048, 64),
    ("q8_0", 2048, 512),
    ("q8_0", 512, 2048),
    ("q8_0", 4096, 2048),
    ("q5_K", 2048, 12288),
    ("q6_K", 2048, 248320),
)


def run(args):
    device = Device()
    with args.out.open("x") as f:
        for i, (kind, k, m) in enumerate(SHAPES):
            for n in args.sizes:
                if time.time() >= args.until - 40:
                    return
                methods = [3, 35, 7, 8227]
                for cols in (2, 4, 6, 8, 12, 16):
                    if cols < n:
                        methods.extend(cols * 256 + j for j in (3, 35))
                compare(device, f, kind, k, m, n, methods, 4 if m > 16384 else 64, 48103 + i, 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[2, 3, 4, 5, 6, 8, 12, 15, 20])
    run(p.parse_args())
