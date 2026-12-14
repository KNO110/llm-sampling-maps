"""Verify pending prefix descriptors against the original private histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sampling_maps import SamplingMap, checkpoint_map
from sampling_maps.analysis import divergence
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.domain import volume
from sampling_maps.storage import canonical, require, sha


def bounds(report):
    tok = report["token"]
    return [tok] + [r for sides in tok["axes"].values() for r in sides.values()]


def check(source, graded, out):
    _, nodes, _ = CheckpointStore.snapshot(source)
    raw = SamplingMap.open(graded)
    upgraded = checkpoint_map(source, partial=True)
    require(not upgraded.complete and upgraded.answers, "need a partial map with known answers")
    require(
        len(raw.answers) == len(upgraded.answers)
        and all(
            a["ids"] == b["ids"] and a["text"] == b["text"] and a["stop"] == b["stop"]
            for a, b in zip(raw.answers, upgraded.answers)
        ),
        "inconsistent records",
    )
    runs = upgraded.metadata["frontier_lcp"]
    upgraded.metadata = {**raw.metadata, "frontier_lcp": runs}
    upgraded.answers = raw.answers
    overlap = raw.compare(upgraded)
    require(
        int(overlap["same"]) + raw.counts[0] == raw.domain.count
        and raw.counts[0] == upgraded.counts[0],
        "resolutions changed",
    )
    upgraded.save(out)
    upgraded = SamplingMap.open(out)
    row = compared = part = 0
    lengths = []
    for node in nodes:
        if node.answer is None:
            lengths.append(len(node.prefix))
            while runs[part][1] <= row:
                part += 1
            lo, hi, rep, h = runs[part]
            require(lo <= row and row + len(node.regions) <= hi, "incorrect row bounds")
            proxy = raw.answers[rep - 1]["ids"]
            for answer in raw.answers:
                a = answer["ids"]
                n = divergence(proxy, a)
                predicted = h if n is None else min(n, h)
                require(predicted == divergence(node.prefix, a), "incorrect first difference")
                compared += 1
        row += len(node.regions)
    queries = []
    for label in range(1, len(raw.answers) + 1):
        region = max((r for r in raw.regions if r[-1] == label), key=volume)
        xyz = raw.domain.values(tuple((region[k] + region[k + 1] - 1) // 2 for k in (0, 2, 4)))
        old = raw.stability(*xyz)
        new = upgraded.stability(*xyz)
        for key in ("verdict", "final_text"):
            if old[key] and new[key]:
                require(
                    (old[key]["lower_exact"], old[key]["upper_exact"])
                    == (new[key]["lower_exact"], new[key]["upper_exact"]),
                    "unproved evidence",
                )
        require(all(b["status"] != "bounded" for b in bounds(new)), "unresolved token direction")
        queries.append(
            {
                "label": label,
                "point": xyz,
                "previous": old["token"]["status"],
                "current": new["token"]["status"],
                "resolved": sum(b["status"] == "bounded" for b in bounds(old)),
                "first": new["token"]["first_difference"],
                "distance": new["token"]["upper_exact"],
            }
        )
    data = {
        "answers": len(raw.answers),
        "pending": len(lengths),
        "pairs": compared,
        "pending_token_ids": sum(lengths),
        "prefix_descriptors": len(runs),
        "bytes_json": len(canonical(runs)),
        "descriptor_sha256": sha(canonical(runs)),
        "newly_resolved": sum(r["resolved"] for r in queries),
        "queries": queries,
    }
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("graded", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    result = check(args.checkpoint, args.graded, args.out)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "queries"})
