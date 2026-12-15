"""Reconcile local copies of the large-box runs without equating their costs."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.storage import require

if __package__:
    from .verify_tree_pair import walk
else:
    from verify_tree_pair import walk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/compute"


def overlap_counts(left, right):
    """Merge two ordered prefix traversals including unresolved leaf edges."""
    first, second = iter(left), iter(right)
    a, b = next(first, None), next(second, None)
    mismatched = tokens = shared = only_a = only_b = 0
    while a is not None or b is not None:
        # A deeper record is still inside a subtree that the other iterator
        # has already left. At equal depths compare increasing sibling IDs.
        if b is None or (a is not None and (a[0] > b[0] or (a[0] == b[0] and a[1] < b[1]))):
            only_a += bool(a[2])
            a = next(first, None)
        elif a is None or b[0] > a[0] or b[1] < a[1]:
            only_b += bool(b[2])
            b = next(second, None)
        else:
            require(a[:2] == b[:2], "inconsistent traversal order")
            if a[2] and b[2]:
                require(len(a[2]) == len(b[2]) and len(a[2]) % 8 == 0, "unequal score width")
                shared += 1
                if a[2] != b[2]:
                    mismatched += 1
                    tokens += any(
                        a[2][i : i + 4] != b[2][i : i + 4] for i in range(0, len(a[2]), 8)
                    )
            else:
                only_a += bool(a[2])
                only_b += bool(b[2])
            a, b = next(first, None), next(second, None)
    return {
        "prefixes": shared,
        "reference_only": only_a,
        "trial_only": only_b,
        "different_heads": mismatched,
        "different_candidate_lists": tokens,
    }


def summarize(folder):
    results = {}
    maps = {}
    for kind, name in (("tree", "fastfan38"), ("extend", "reffan38")):
        path = folder / name
        if not (path / "coverage.json").is_file():
            continue
        report = json.loads((path / "coverage.json").read_bytes())
        report["input_sha256"] = report.pop("input")
        file = path / "run.lsmap"
        m = maps[kind] = SamplingMap.open(file)
        require(file_hash(file) == report["digest"] and report["method"] == kind, "input changed")
        require(
            m.metadata["stats"]["nodes"] == report["prefixes"]
            and len(m.answers) == report["answers"]
            and str(m.counts[0]) == report["unknown"]
            and m.metadata["mode"] == ("strict" if kind == "extend" else "fast"),
            "unexpected map contents",
        )
        values = m.measures()
        unknown = values.get(0, {"numeric_fraction": "0"})
        report["known_numeric_fraction"] = str(1 - Fraction(unknown["numeric_fraction"]))
        report["known_coordinate_fraction"] = str(1 - Fraction(m.counts[0], m.domain.count))
        results[kind] = report
    if "extend" in maps and "tree" in maps:
        a, b = maps["extend"], maps["tree"]
        require(a.domain.spec() == b.domain.spec(), "mismatched boxes")
        for field in ("draws_sha256", "prompt_sha256", "seed", "max_tokens", "top_k"):
            require(a.metadata[field] == b.metadata[field], "different input")
        actual = a.compare(b, allow_different_profiles=True)
        require(actual == results["extend"]["comparison"], "different comparison after transfer")
        observed = overlap_counts(
            walk(folder / "reffan38/run.lsmwork"), walk(folder / "fastfan38/run.lsmwork")
        )
        require(observed == results["extend"]["heads"], "different head comparison after transfer")
        results["extend"]["local_traversal"] = observed
    return results


def check(results):
    spec = json.loads((DATA / "fanout.json").read_bytes())["nan-fan38"]
    src = json.loads((DATA / "trials/refbox38.json").read_bytes())
    require(results and set(results) <= {"tree", "extend"}, "missing run")
    for kind, r in results.items():
        require(r["method"] == kind and spec["file"] == r["input_sha256"], "wrong input")
        require(
            r["points"] == spec["points"]
            and r["complete"] == (int(r["unknown"]) == 0)
            and r["prefixes"] == r["hits"] + r["misses"]
            and r["profile"]["model_sha256"] == src["profile"]["model_sha256"]
            and r["ended"] <= r["answers"]
            and 0 <= int(r["unknown"]) <= int(r["points"])
            and Fraction(r["known_coordinate_fraction"])
            == 1 - Fraction(int(r["unknown"]), int(r["points"]))
            and 0 <= Fraction(r["known_numeric_fraction"]) <= 1,
            "inconsistent coverage or counters",
        )
        if kind == "extend":
            require(
                r["reuse_source"] == src["digest"] and r["hits"] <= src["nodes"],
                "wrong warm source",
            )
        else:
            require(r["hits"] == 0 and not r["reuse_source"], "unexpected reuse in the cold run")
    if len(results) == 2:
        left, right = results["extend"], results["tree"]
        heads, overlap = left["heads"], left["comparison"]
        if left["complete"] and right["complete"] and overlap["different"] == "0":
            receipt = DATA / "verified" / "fastfan38.json"
            proof = json.loads(receipt.read_bytes())
            require(
                left["digest"] == proof["reference"]
                and right["digest"] == proof["trial"]
                and proof["prefixes"] == left["prefixes"] == right["prefixes"] == heads["prefixes"]
                and proof["leaves"] == left["answers"] == right["answers"]
                and proof["points"] == left["points"] == right["points"] == overlap["same"]
                and heads["different_heads"] == 0,
                "mismatched complete-tree receipt",
            )
        require(
            left["other"] == right["digest"]
            and left["local_traversal"] == heads
            and heads["prefixes"] + heads["reference_only"] == left["prefixes"]
            and heads["prefixes"] + heads["trial_only"] == right["prefixes"]
            and 0
            <= heads["different_candidate_lists"]
            <= heads["different_heads"]
            <= heads["prefixes"]
            and sum(int(overlap[k]) for k in ("same", "different", "unknown"))
            == int(left["points"]),
            "inconsistent intersection",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "runs/replica/runs")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = DATA / "large-extension.json"
    result = json.loads(path.read_bytes()) if args.check else summarize(args.root)
    check(result)
    if not args.check:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for method, row in result.items():
        print(
            method,
            row["complete"],
            row["prefixes"],
            row["answers"],
            float(Fraction(row["known_numeric_fraction"])),
        )
