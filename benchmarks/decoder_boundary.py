"""Verify point labels, input counts and independent decoder checks."""

from __future__ import annotations

import argparse
import itertools
import json
import struct
from collections import Counter
from fractions import Fraction
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.domain import Metric
from sampling_maps.storage import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/compute"
EXT = DATA / "extensions"


def bits(point):
    return struct.unpack("<III", struct.pack("<fff", *point))


def measure():
    m = SamplingMap.open(ROOT / "runs/graded/extension/fast.lsmap")
    require(m.complete and m.metadata["mode"] == "fast", "complete experimental map required")
    anchor = m.metadata["anchor"]
    verdict = m.stability(*anchor)["verdict"]
    require(verdict["status"] == "exact", "missing experimental witness")
    metric = Metric(m.domain, m.domain.index(*anchor))
    point = verdict["point"]
    index = m.domain.index(*point)
    label = m.lookup(*point)["label"]
    ratings = m.measures()
    controls = []
    for n in (3, 5, 9, 17, 33):
        axes = [
            [a + i * (b - a) / (n - 1) for i in range(n)]
            for a, b in ((0.595, 0.605), (0.9495, 0.9505), (0, 0.05))
        ]
        observed = Counter()
        distances = []
        for xyz in itertools.product(*axes):
            key = m.domain.index(*xyz)
            j = m.regions[m.index.lookup(key)][-1]
            result = m.answers[j - 1]["verdict"]
            observed[result] += 1
            if result == "fail":
                distances.append(metric.distance(key))
        controls.append(
            {
                "n": n,
                "counts": dict(observed),
                "distance": metric.exact(min(distances)) if distances else None,
            }
        )
    return {
        "mode": m.metadata["mode"],
        "source": m.metadata["extension_source"],
        "label": label,
        "index": index,
        "witness": point,
        "lower": verdict["lower_exact"],
        "upper": verdict["upper_exact"],
        "first_difference": verdict["first_difference"],
        "failing_measure": ratings[label],
        "directional": [
            v[side]["status"] for v in verdict["axes"].values() for side in ("lower", "upper")
        ],
        "controls": controls,
    }


def validate(row, native=False):
    report = json.loads((DATA / "large-extension.json").read_bytes())["tree"]
    grade = json.loads((EXT / "fastfan38.json").read_bytes())
    target = json.loads((EXT / "witness38.json").read_bytes())
    independent = json.loads((EXT / "independent38.json").read_bytes())
    require(
        independent["source"] == grade["map"]
        and independent["image"] == grade["image"]
        and independent["inputs"] == 9841
        and independent["seed"] == 137
        and len({c["program"] for c in independent["checks"]}) == independent["distinct"] == 206,
        "different isolated test workload",
    )
    graded = [a for a in grade["results"] if a["program_sha"]]
    require(len(graded) == len(independent["checks"]) == 226, "missing decoder check")
    for original, repeated in zip(graded, independent["checks"], strict=True):
        require(
            original["label"] == repeated["label"]
            and original["program_sha"] == repeated["program"]
            and original["verdict"]
            == repeated["observed"]
            == repeated["trusted_encoder"]
            == repeated["exhaustive"],
            "independent decoder outcome changed",
        )
        if repeated["observed"] == "fail":
            require(
                repeated["first"] == repeated["expected"] == "aaaa"
                and repeated["isolated"] == "fail",
                "missing isolated failure",
            )
    require(
        row["mode"] == grade["mode"] == "fast"
        and row["source"] == grade["map"] == report["digest"] == target["source"]
        and report["complete"]
        and len(grade["results"]) == report["answers"] == 227,
        "changed measurement source",
    )
    require(Counter(a["verdict"] for a in grade["results"]) == grade["grades"], "invalid counts")
    require(
        row["lower"] == row["upper"] == "66521/167772"
        and row["directional"] == ["unchanged"] * 6
        and row["first_difference"] == 70,
        "changed measured boundary",
    )
    measure = row["failing_measure"]
    require(
        Fraction(measure["coordinate_fraction"])
        == Fraction(int(measure["points"]), int(report["points"])),
        "incorrect coordinate mass",
    )
    require([r["n"] for r in row["controls"]] == [3, 5, 9, 17, 33], "different grids")
    for c in row["controls"]:
        require(
            sum(c["counts"].values()) == c["n"] ** 3
            and Fraction(c["distance"]) > Fraction(row["upper"]),
            "grid result changed",
        )
    desired = {
        "witness": ((0, 0, 0), "fail"),
        "temperature_lower": ((-1, 0, 0), "pass"),
        "temperature_higher": ((1, 0, 0), "pass"),
        "minimum_lower": ((0, 0, -1), "pass"),
    }
    require({c["name"] for c in target["controls"]} == set(desired), "different probes")
    for r in target["controls"]:
        delta = tuple(a - b for a, b in zip(bits(r["point"]), bits(row["witness"]), strict=True))
        entry = grade["results"][r["label"] - 1]
        require(
            (delta, r["verdict"]) == desired[r["name"]]
            and r["verdict"] == entry["verdict"]
            and r["program_sha"] == entry["program_sha"],
            "wrong adjacent setting",
        )
    if native:
        rows = [json.loads(s) for s in (EXT / "controls38.jsonl").read_text().splitlines()]
        for r, planned in zip(rows, target["controls"], strict=True):
            require(
                all(r[k] == v for k, v in planned.items())
                and r["source"] == row["source"]
                and r["tokens"] == grade["results"][r["label"] - 1]["tokens"]
                and r["equal_answer"]
                and r["head_hash"]
                and len(r["head_hash"]) == 64,
                "native control disagreement",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    file = EXT / "boundary38.json"
    data = json.loads(file.read_bytes()) if args.check else measure()
    validate(data, args.native)
    if not args.check:
        file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["mode"], data["upper"], data["first_difference"])
