"""Link private maps to public, text-free measurements and verify every result."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.analysis import divergence
from sampling_maps.backends import file_hash
from sampling_maps.domain import volume

ANCHOR = (0.6, 0.95, 0.0)


def digest(ids):
    import struct

    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row):
    return row["alias"], row["task"]


def matched(source):
    a, b = (
        {key(v): v for v in read(source / f) if v["alias"] == "nanbeige"}
        for f in ("scan.jsonl", "plain-scan.jsonl")
    )
    if not (a.keys() == b.keys() and len(a) == 6):
        raise ValueError("unpaired trajectories")
    rows = []
    for depth in (16, 64, 256, 1024, 2048, 4096, 8192):
        pairs = []
        for k, r in a.items():
            first = {v["depth"]: v["radius"] for v in r["compact"]["milestones"]}
            second = {v["depth"]: v["radius"] for v in b[k]["compact"]["milestones"]}
            if depth not in first or depth not in second:
                continue
            pairs.append((first[depth], second[depth]))
        if pairs:
            scored = [
                (
                    float(Fraction(x)) if x else float("inf"),
                    float(Fraction(y)) if y else float("inf"),
                )
                for x, y in pairs
            ]
            rows.append(
                {
                    "depth": depth,
                    "pairs": len(pairs),
                    "smaller": sum(x < y for x, y in scored),
                    "larger": sum(x > y for x, y in scored),
                    "median_enabled": statistics.median(x for x, y in scored),
                    "median_disabled": statistics.median(y for x, y in scored),
                }
            )
    return rows


def summary(source, graded, output, anchors, aliases):
    rows = []
    for rec in read(source / "summary.jsonl"):
        if rec["alias"] not in aliases:
            continue
        name = f"{rec['alias']}-{rec['task']}"
        dest = graded / (name + ".json")
        if not dest.exists():
            continue
        result = json.loads(dest.read_text())
        m = SamplingMap.open(graded / (name + ".lsmap"))
        ref = anchors[key(rec)]
        if len(result["results"]) != len(m.answers) or len(m.answers) != rec["answers"]:
            raise ValueError("answer count differs")
        if m.domain.count != int(rec["points"]) or str(m.counts[0]) != rec["unknown"]:
            raise ValueError("coverage changed")
        anchor = m.lookup(*ANCHOR)
        if rec["known_anchor"]:
            if digest(anchor["ids"]) != ref["sequence"]:
                raise RuntimeError("native anchor differs")
        elif rec["complete"]:
            raise RuntimeError("missing anchor on complete map")
        if (
            rec["kind"] in ("progressive", "local")
            and rec["known_anchor"]
            and rec["checked_heads"] != ref["tokens"]
        ):
            raise RuntimeError("incomplete anchor-head check")
        report = m.stability(*ANCHOR)
        history = m.growth() if m.complete else []
        if history and (
            history[-1]["prefixes"] != rec["nodes"] or history[-1]["answers"] != rec["answers"]
        ):
            raise RuntimeError("trace count disagrees with prefix traversal")
        status = Counter()
        for b in m.regions:
            grade = m.answers[b[-1] - 1]["verdict"] if b[-1] else "unknown"
            status[grade] += volume(b)
        results = result["results"]
        finished = [r for r in results if r["eog"] and r["final"]]
        active = [r for r in results if r["thinking"] == "active"]
        detail = [
            {
                "settings": str(m.counts[j]),
                "tokens": len(a["ids"]),
                "stop": a["stop"],
                "thinking": r["thinking"],
                "verdict": r["verdict"],
                "through_close": p["through_close"],
                "first": divergence(anchor["ids"], a["ids"]) if rec["known_anchor"] else None,
                "final_chars": r["final_chars"],
            }
            for j, (a, r, p) in enumerate(zip(m.answers, results, rec["leaves"], strict=True), 1)
        ]
        row = {
            k: v
            for k, v in rec.items()
            if k not in ("leaves", "passing", "distinct_finals", "closed", "finished")
        }
        row.update(
            growth=history,
            anchor_grade=anchor.get("verdict"),
            states=dict(Counter(r["thinking"] for r in results)),
            finished=len(finished),
            active=len(active),
            distinct_finals=len({r["final"] for r in finished}),
            distinct_programs=len({r["program"] for r in finished if r.get("program")}),
            grades=dict(Counter(r["verdict"] for r in results)),
            counts={k: str(v) for k, v in status.items()},
            details=detail,
            anchor_length=len(anchor.get("ids", [])),
            answer_lengths=[len(a["ids"]) for a in m.answers],
            earliest={
                k: {
                    "status": v["status"],
                    "first": v["first_difference"],
                    "lower": v["lower_exact"],
                    "upper": v["upper_exact"],
                }
                for k, v in ((k, report.get(k)) for k in ("token", "final_text", "verdict"))
                if v
            },
            raw_digest=file_hash(source / (name + ".lsmap")),
        )
        if rec["kind"] == "progressive" and rec["known_anchor"]:
            variants = {}
            for shape in ("radius", "numeric", "points"):
                w = m.completed_window(ANCHOR, shape=shape, max_seconds=60)
                if not w.complete:
                    raise RuntimeError("invalid extraction")
                w.save(graded / (name + "-" + shape + ".lsmap"))
                variants[shape] = {
                    "points": str(w.domain.count),
                    "answers": len(w.answers),
                    "area": w.domain.spec(),
                    "window": w.metadata["window"],
                    "regions": len(w.regions),
                }
            row["windows"] = variants
        if source.name == "maxlength" and rec["task"] == "ledger":
            short = SamplingMap.open(graded.parent / "thermal" / (name + ".lsmap"))
            limit = short.metadata["max_tokens"]
            require_match = (
                short.domain.spec() == m.domain.spec()
                and short.complete
                and m.complete
                and all(a["stop"] == "limit" for a in short.answers)
                and all(len(a["ids"]) > limit for a in m.answers)
            )
            if not require_match:
                raise ValueError("the two length studies do not have matching domains and caps")
            seq = [digest(a["ids"][:limit]) for a in m.answers]
            old = [digest(a["ids"]) for a in short.answers]
            agree = 0
            for b in m.regions:
                for j in short.index.intersect(b[:6]):
                    r = short.regions[j]
                    if seq[b[-1] - 1] == old[r[-1] - 1]:
                        overlap = tuple((min if i % 2 else max)(b[i], r[i]) for i in range(6))
                        agree += volume(overlap)
            row["shorter_run"] = {
                "limit": limit,
                "old_context": short.metadata["profile"]["context"],
                "new_context": m.metadata["profile"]["context"],
                "matched_points": str(agree),
                "old_prefix_hashes": old,
                "long_prefix_hashes": seq,
            }
        rows.append(row)
    if not rows:
        raise ValueError("no locally graded maps")
    output.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("graded", type=Path)
    p.add_argument("group")
    p.add_argument("--out", type=Path, default=Path("research/data/thinking"))
    p.add_argument("--anchors", default="anchors.jsonl")
    p.add_argument("--aliases", nargs="+", default=["nanbeige"])
    a = p.parse_args()
    anchors = {key(r): r for r in read(a.out / a.anchors)}
    data = summary(
        a.raw / a.group,
        a.graded / a.group,
        a.out / (a.group + "-verified.jsonl"),
        anchors,
        a.aliases,
    )
    (a.out / "equal-depth.json").write_text(
        json.dumps(matched(a.out), indent=2, allow_nan=False) + "\n"
    )
    print(
        len(data),
        sum(r["complete"] for r in data),
        sum(r["nodes"] for r in data),
        sum(r["answers"] for r in data),
        sum(r["finished"] for r in data),
        sum(r["active"] for r in data),
    )
