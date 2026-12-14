"""Transfer local verdicts to a replay only after matching full histories and final text."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.storage import canonical, require

ANCHOR = (0.6, 0.95, 0)


def transfer(source, projection, dest):
    old = SamplingMap.open(source)
    m = SamplingMap.open(projection)
    for k in (
        "mode",
        "profile",
        "seed",
        "prompt_sha256",
        "top_k",
        "max_tokens",
        "rng",
        "native",
        "draws_sha256",
        "core_sha256",
        "thinking",
        "thinking_opened",
    ):
        require(canonical(old.metadata[k]) == canonical(m.metadata[k]), "profile mismatch")
    require(
        old.metadata["mode"] == "strict" and m.metadata["goal"] == "replay",
        "expected a strict replay",
    )
    require(len(m.answers) == len(old.answers) and old.complete, "incomplete dictionary")
    saved = {(tuple(a["ids"]), a["stop"]): a for a in old.answers}
    for a in m.answers:
        other = saved[(tuple(a["ids"]), a["stop"])]
        require(other["text"] == a["text"], "different decoding")
        a["verdict"] = other["verdict"]
    m.metadata["checker"] = old.metadata["checker"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    m.save(dest)
    final = SamplingMap.open(dest)
    for p in itertools.product(*(range(a.size) for a in old.domain.axes)):
        x = old.domain.values(p)
        first = old.lookup(*x)
        second = final.lookup(*x)
        require(
            all(first[k] == second[k] for k in ("ids", "stop", "text", "verdict")),
            "source point changed",
        )
    result = m.stability(*ANCHOR)
    return {
        k: {u: r[u] for u in ("status", "first_difference", "lower_exact", "upper_exact")}
        if r
        else None
        for k, r in result.items()
        if k in ("token", "final_text", "verdict")
    }


def main(a):
    rows = []
    for f in sorted(a.source.glob("nanbeige-*.lsmap")):
        if f.stem.endswith(("-numeric", "-points", "-radius", "-window")):
            continue
        path = a.projection / f.name
        meta = json.loads(path.with_suffix(".json").read_text())
        require(meta["full"]["digest"] == file_hash(path), "different replay")
        selected = path
        if a.portable:
            selected = a.portable / f.name
            x, y = SamplingMap.open(path), SamplingMap.open(selected)
            overlap = x.compare(y)
            require(
                x.counts[0] == y.counts[0] and int(overlap["same"]) + x.counts[0] == x.domain.count,
                "different resolved set",
            )
        info = transfer(f, selected, a.out / f.name)
        r = {
            "name": meta["name"],
            "grid_checks": meta["checked_grid_points"],
            "source": meta["source"]["points"],
            "recorded": meta["source"]["stats"]["recorded_heads"],
            "seconds": meta["full"]["elapsed"],
            "answers": meta["full"]["answers"],
            "covered": meta["full"]["covered"],
            "unknown": meta["full"]["unknown"],
            "regions": meta["full"]["regions"],
            "numeric": meta["full"]["numeric_exact"],
            "model_calls": meta["full"]["stats"]["model_calls"],
            "storage": meta["storage"],
            "stability": info,
            "digest": meta["full"]["digest"],
        }
        print(r["name"], r["answers"], r["covered"], round(r["seconds"], 3), flush=True)
        rows.append(r)
    require(len(rows) == 6, "missing paired projections")
    a.report.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("projection", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--portable", type=Path)
    main(p.parse_args())
