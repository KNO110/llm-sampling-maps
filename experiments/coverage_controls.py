"""Independent head verification with a fixed deadline and untouched source checkpoints."""

import argparse
import json
import time
from pathlib import Path

from sampling_maps import LlamaCpp
from sampling_maps.audit import audit_heads
from sampling_maps.checkpoint import CheckpointStore


def run(args):
    with args.out.open("x") as f:
        engine = None
        for path in args.paths:
            reference = CheckpointStore.read_manifest(path)["identity"]["profile"]
            plan = audit_heads(path)
            budget = int(args.until - time.time() - 180)
            needed = plan["planned_observations"] / args.minimum_rate + 65
            print(
                path.name, plan["planned_probes"], plan["planned_observations"], budget, flush=True
            )
            if budget <= needed:
                plan["status"] = "time_reserve"
                r = plan
            else:
                if engine is None:
                    engine = LlamaCpp(
                        args.model,
                        context=reference["context"],
                        kv=reference["kv"],
                        gpu_layers=reference["gpu_layers"],
                        threads=reference["threads"],
                    )
                r = audit_heads(
                    path,
                    engine,
                    max_seconds=args.until - time.time() - 160,
                    progress=lambda row: print(
                        "verified", row["new_total"], round(row["native_s"], 3), flush=True
                    ),
                )
            print(json.dumps({"name": path.stem, **r}, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--minimum-rate", type=float, default=80)
    run(p.parse_args())
