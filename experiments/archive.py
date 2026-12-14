"""Read the original private three/ study and compare independently constructed partitions.

Only aggregated metrics are suitable for inclusion with the source distribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from zipfile import ZipFile

from sampling_maps import _core
from sampling_maps.backends import Head, Recorded
from sampling_maps.domain import Domain, volume


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(root, phase, index, method):
    name = f"case-{index}-{method}"
    with ZipFile(root / (phase + ".zip")) as z:
        meta = json.loads(z.read(name + ".json"))
        head = z.read(name + ".head")
        labels = z.read(name + ".labels")
    require(
        sha(head) == meta["header"] and sha(labels) == meta["labels"], "failed recording checksum"
    )
    require(meta["i"] == index and meta["mode"] == method, "invalid recording")
    require(len(head) == 160 * meta["nodes"], "invalid head width")
    return meta, head, labels


def grid(side):
    d = side - 1
    return Domain(
        top_p=[(9 * d + i) / (10 * d) for i in range(side)],
        min_p=[i / (10 * d) for i in range(side)],
    )


def load(root, group, index):
    phase = "extended" if group == "dense" and index in (3, 4) else "box-" + group
    meta, raw, labels = read(root, phase, index, "box")
    require(meta["unknown"] == 0, "incomplete recording")
    side = meta["side"]
    d = grid(side)
    heads = {}
    outputs = {}
    eog = set()
    grades = {
        r["j"]: r
        for r in map(json.loads, (root / (phase + "-grades.jsonl")).read_text().splitlines())
        if r["i"] == index
    }
    leaves = meta["leaves"]
    verdicts = {}
    for j, leaf in enumerate(leaves):
        ids = tuple(leaf["ids"])
        require(len(ids) == len(leaf["path"]) and ids not in outputs, "invalid path")
        for t, h in enumerate(leaf["path"]):
            row = Head.unpack(raw[160 * h : 160 * (h + 1)])
            require(
                heads.setdefault(ids[:t], row) == row and ids[t] in row.ids, "inconsistent prefix"
            )
        if leaf["eos"]:
            eog.add(ids[-1])
        outputs[ids] = leaf["text"]
        require(grades[j]["sha"] == sha(leaf["text"].encode()), "grade checksum mismatch")
        verdicts[ids] = grades[j]["verdict"]
    require(len(heads) == meta["nodes"], "unreferenced heads")
    regions = [
        (a, b, x, y, side - w, side - v, i - 1)
        for x, y, v, w, a, b, i in struct.iter_unpack("<7I", labels)
    ]
    base = d.axes[0].start
    regions = [(a - base, b - base, x, y, v, w, i) for a, b, x, y, v, w, i in regions]
    counts = [0] * len(leaves)
    for r in regions:
        require(0 <= r[-1] < len(counts), "bad label")
        counts[r[-1]] += volume(r)
    require(
        counts == [l["count"] for l in leaves] and sum(counts) == meta["total"] == d.count,
        "volume mismatch",
    )
    model = Recorded(
        heads, outputs, eog, {"id": meta["id"], "sha": sha(raw)}, prompt_hash=meta["prompt"]
    )
    return meta, model, d, regions, verdicts


def audit_controls(root, group, i, meta, model, d, regions):
    import numpy as np

    idx = _core.RegionIndex(d.full, [b[:6] for b in regions])

    def control(phase, method):
        r, h, labels = read(root, phase, i, method)
        require(r["prompt"] == meta["prompt"] and r["seed"] == meta["seed"], "control changed")
        return r, h, np.frombuffer(labels, "<u4")

    def check(r, h, a, b):
        leaf = r["leaves"][int(a) - 1]
        ids = tuple(leaf["ids"][: meta["limit"]])
        require(ids == tuple(meta["leaves"][int(b)]["ids"]), "tokens differ")
        for t, row in enumerate(leaf["path"][: len(ids)]):
            require(
                h[row * 160 : row * 160 + 160] == model.head(ids[:t]).pack(), "top-k bits differ"
            )

    r, h, labels = control("scan-short" if group == "dense" else "scan-long", "direct")
    side = meta["side"]
    for j, t in enumerate((0.5, 0.61, 0.75, 0.9, 1.0, 1.05, 1.125, 1.35, 1.5)):
        q = (d.axes[0].native.index(t), j // 3 * (side // 2), side - 1 - j % 3 * (side // 2))
        check(r, h, labels[j], regions[idx.lookup(q)][-1])
    method = "areas" if group == "dense" else "direct"
    r, h, labels = control(method, method)
    one = np.full((side, side), -1, dtype=np.int32)
    t = d.axes[0].native.index(1.0)
    for a, b, p0, p1, m0, m1, label in regions:
        if a <= t < b:
            one[p0:p1, side - m1 : side - m0] = label
    n = len(meta["leaves"])
    require(one.min() >= 0 and labels.size == side * side, "missing slice")
    for pair in np.flatnonzero(np.bincount(labels.astype(np.int64) * n + one.ravel())):
        check(r, h, pair // n, pair % n)
    return {"direct": 9, "slice": side * side}


def replay(meta, model, d, regions, joint=True, tight=True):
    solver = _core.IntervalSolver(d.native, joint=joint, tight=tight)
    index = _core.RegionIndex(d.full, [b[:6] for b in regions])
    draws = _core.draws(meta["seed"], meta["limit"], model.rng)
    tasks = [((), [d.full])]
    stats = {"nodes": 0, "answers": 0, "boxes": 0}
    begin = time.perf_counter()
    while tasks:
        prefix, pop = tasks.pop()
        h = model.head(prefix)
        split, counts = solver.split(h.scores, draws[len(prefix)], pop)
        stats["nodes"] += 1
        for k, v in counts.items():
            stats[k] = stats.get(k, 0) + v
        for rank, child in split.items():
            ids = prefix + (h.ids[rank],)
            if model.eog(ids[-1]) or len(ids) == meta["limit"]:
                stats["answers"] += 1
                stats["boxes"] += len(child)
                for b in child:
                    overlap = index.intersect(b)
                    require(
                        overlap
                        and all(
                            tuple(meta["leaves"][regions[n][-1]]["ids"]) == ids for n in overlap
                        ),
                        f"replayed region differs at {b} for {meta['id']}",
                    )
            else:
                tasks.append((ids, child))
    require(
        stats["nodes"] == meta["nodes"] and stats["answers"] == len(meta["leaves"]),
        "replay counts differ",
    )
    stats["seconds"] = time.perf_counter() - begin
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Recompute all decisions using host libm (requires matching arithmetic)",
    )
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = json.loads((args.root / "server.json").read_text())
    for name in ("box-dense", "extended", "box-long", "scan-short", "scan-long", "areas", "direct"):
        f = name + ".zip"
        require(
            sha((args.root / f).read_bytes()) == source["files"][f], "archive checksum mismatch"
        )
    if args.replay:
        print(_core.calibrate(False), flush=True)
    records = []
    for group, n in (("dense", 32), ("long", 4)):
        for i in range(n):
            meta, model, d, regions, _ = load(args.root, group, i)
            r = {
                "group": group,
                "i": i,
                "nodes": meta["nodes"],
                "answers": len(meta["leaves"]),
                "boxes": len(regions),
            }
            r.update(audit_controls(args.root, group, i, meta, model, d, regions))
            if args.replay:
                for j, t in (
                    [(True, True), (False, True), (True, False), (False, False)]
                    if args.ablate
                    else [(True, True)]
                ):
                    r[f"joint{int(j)}_tight{int(t)}"] = replay(meta, model, d, regions, j, t)
            records.append(r)
            print(group, i, r["nodes"], r["answers"], flush=True)
    if args.out:
        args.out.write_text(json.dumps(records, indent=2) + "\n")
    print({k: sum(r[k] for r in records) for k in ("nodes", "answers", "boxes", "direct", "slice")})


if __name__ == "__main__":
    main()
