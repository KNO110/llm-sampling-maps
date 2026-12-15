"""Freeze independent point sets and length controls before timing new builds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sampling_maps import SamplingMap, checkpoint_map, replay
from sampling_maps.backends import file_hash
from sampling_maps.storage import require


def prepare(root, weights):
    targets = root / "targets"
    targets.mkdir(exist_ok=True)
    layout = SamplingMap.open(root / "longgrid/nanbeige-he129.lsmap")
    out = {}
    for title, source in (
        ("q4-grid129", "arch-repeat/qwen4_35b/qwen4_35b-he129"),
        ("q4-grid76", "q4holdout/he76-137"),
    ):
        path = root / source
        original = SamplingMap.open(path.with_suffix(".lsmap"))
        partial = replay(
            path.with_suffix(".lsmwork"), layout.domain, anchor=original.metadata["anchor"]
        )
        ctr = partial.lookup(*original.metadata["anchor"])
        require(
            ctr["ids"] == original.lookup(*original.metadata["anchor"])["ids"], "anchor changed"
        )
        require(
            partial.metadata["stats"]["model_calls"] == 0 and not partial.complete, "wrong source"
        )
        file = targets / (title + ".lsmap")
        partial.save(file)
        out[title] = {
            "file": file_hash(file),
            "base": file_hash(path.with_suffix(".lsmap")),
            "domain": partial.domain.spec(),
            "points": str(partial.domain.count),
            "unknown": str(partial.counts[0]),
            "read": partial.metadata["stats"]["recorded_heads"],
            "source_heads": original.metadata["stats"]["nodes"],
        }
    path = root / "refledger/run"
    full = SamplingMap.open(path.with_suffix(".lsmap"))
    require(full.complete, "long control incomplete")
    for limit in (1024, 2048, 4096):
        m = checkpoint_map(path.with_suffix(".lsmwork"), model=weights, limit=limit)
        count = sum(n for d, n in full.metadata["stats"]["depths"].items() if int(d) < limit)
        m.metadata["stats"] = {"nodes": count, "source": "logical prefix count from longer tree"}
        require(m.complete and all(len(a["ids"]) <= limit for a in m.answers), "wrong snapshot")
        title = f"nan-ledger{limit}"
        file = targets / (title + ".lsmap")
        m.save(file)
        out[title] = {
            "file": file_hash(file),
            "base": file_hash(path.with_suffix(".lsmap")),
            "points": str(m.domain.count),
            "heads": count,
            "answers": len(m.answers),
            "limit": limit,
        }
    (targets / "targets.json").write_text(json.dumps(out, indent=2) + "\n")
    for label, q in out.items():
        print(label, q.get("heads"), q.get("answers"), q.get("unknown"), q.get("read"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--weights", type=Path, default=Path("models/nanbeige.gguf"))
    args = p.parse_args()
    prepare(args.root, args.weights)
