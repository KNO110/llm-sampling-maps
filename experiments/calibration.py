"""Check serial and parallel startup across isolated processes on the same host."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", nargs="+", type=int, default=[4, 1, 4, 1])
    args = parser.parse_args()
    fingerprints = None
    with args.out.open("x") as f:
        for workers in args.workers:
            row = json.loads(
                subprocess.check_output(
                    [sys.executable, "-m", "sampling_maps", "calibrate"],
                    env={**os.environ, "LSM_SCAN_THREADS": str(workers)},
                )
            )
            tag = [
                {k: v for k, v in row[name].items() if k != "seconds"} for name in ("expf", "logf")
            ]
            if fingerprints is None:
                fingerprints = tag
            if tag != fingerprints:
                raise RuntimeError("arithmetic changed when the worker count changed")
            row["workers"] = workers
            row["os"] = platform.system()
            print(json.dumps(row), file=f, flush=True)
            print(workers, row["expf"]["seconds"], row["logf"]["seconds"], flush=True)


if __name__ == "__main__":
    main()
