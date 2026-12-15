"""Extend two local reasoning boxes in all three binary32 dimensions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sampling_maps import Domain, SamplingMap, replay
from sampling_maps.backends import file_hash
from sampling_maps.storage import require

CASES = {"nan-box38": "holdout/he38-137", "q4-box76": "q4holdout/he76-137"}
FANOUT = {
    "nan-fan38": "holdout/he38-137",
    "q4-fan76": "q4holdout/he76-137",
    "q4-fan129": "arch-repeat/qwen4_35b/qwen4_35b-he129",
}


def prepare(root: Path, fanout=False):
    out = root / "targets"
    out.mkdir(exist_ok=True)
    results = {}
    for label, src in (FANOUT if fanout else CASES).items():
        if not fanout:
            domain = Domain((0.598, 0.602), (0.9498, 0.9502), (0.0, 0.04))
        elif label.startswith("nan-"):
            domain = Domain((0.595, 0.605), (0.9495, 0.9505), (0.0, 0.05))
        else:
            domain = Domain([0.50, 0.55, 0.60, 0.65, 0.70], [0.95, 0.98], [0.0, 0.08])
        base = root / src
        old = SamplingMap.open(base.with_suffix(".lsmap"))
        seed = 42 if label == "q4-fan129" else 137
        require(old.complete and old.metadata["seed"] == seed, "unexpected pilot")
        partial = replay(base.with_suffix(".lsmwork"), domain, anchor=old.metadata["anchor"])
        require(partial.metadata["stats"]["model_calls"] == 0, "replay performed inference")
        require(
            old.lookup(*old.metadata["anchor"])["ids"]
            == partial.lookup(*old.metadata["anchor"])["ids"],
            "changed original anchor",
        )
        path = out / (label + ".lsmap")
        require(not path.exists(), "target already prepared")
        partial.save(path)
        results[label] = {
            "file": file_hash(path),
            "base": file_hash(base.with_suffix(".lsmap")),
            "domain": domain.spec(),
            "points": str(domain.count),
            "unknown": str(partial.counts[0]),
            "read": partial.metadata["stats"]["recorded_heads"],
            "source_heads": old.metadata["stats"]["nodes"],
        }
        print(label, domain.count, partial.counts[0], len(partial.answers), flush=True)
    (out / ("fanout.json" if fanout else "larger.json")).write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--fanout", action="store_true")
    args = p.parse_args()
    prepare(args.root, args.fanout)
