"""Check the frozen HumanEval 76 follow-up without generated text or weights."""

from __future__ import annotations

import json
import struct
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research/data/compute"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bits(point):
    return struct.unpack("<III", struct.pack("<fff", *point))


def verify():
    e = ROOT / "extensions"
    source = json.loads((ROOT / "trials/ref76.json").read_text())
    grade = json.loads((e / "ref76.json").read_text())
    direct = [json.loads(line) for line in (e / "controls76.jsonl").read_text().splitlines()]
    probe = json.loads((e / "power76.json").read_text())
    require(
        source["digest"] == grade["measured"] == probe["source"] and source["complete"],
        "different input",
    )
    require(
        source["heads"]["prefixes"] == 38836
        and source["heads"]["trial_only"] == 11291
        and source["heads"]["reference_only"] == source["heads"]["different_heads"] == 0,
        "changed original evidence",
    )
    require(
        source["nodes"] == 50127 and len(grade["details"]) == source["answers"] == 12,
        "unexpected tree size",
    )
    found = grade["stability"]["verdict"]
    require(
        found["status"] == "exact"
        and found["lower_exact"] == found["upper_exact"] == "15490045/21474836"
        and probe["point"] == found["point"],
        "unsupported grade certificate",
    )
    require(probe["axes"] == [["unchanged", "unchanged"]] * 3, "unexpected one-axis change")
    expected = {
        "nearest": ((0, 0, 0), "fail"),
        "temperature_before": ((-1, 0, 0), "pass"),
        "temperature_after": ((1, 0, 0), "pass"),
        "min_p_before": ((0, 0, -1), "pass"),
    }
    require(
        len(direct) == 5 and {r["name"] for r in direct} == set(expected) | {"other_failure"},
        "probe set changed",
    )
    for row in direct:
        require(row["source"] == source["digest"], "wrong native source")
        origin = grade["details"][row["label"] - 1]
        require(
            (row["tokens"], row["program_sha"], row["verdict"])
            == (origin["tokens"], origin["program_sha"], origin["verdict"]),
            "incorrect program attribution",
        )
        if row["name"] in expected:
            shift, outcome = expected[row["name"]]
            delta = tuple(
                a - b for a, b in zip(bits(row["point"]), bits(probe["point"]), strict=True)
            )
            require(delta == shift and row["verdict"] == outcome, "incorrect boundary neighbor")
    failed = {r["program_sha"] for r in direct if r["verdict"] == "fail"}
    require(len(failed) == 2 and len(probe["cases"]) == 12, "missing program")
    for case, truth in zip(probe["cases"], grade["details"], strict=True):
        require(
            case["official"] == case["result"] == truth["verdict"]
            and case["program"] == truth["program_sha"],
            "independent suite and original disagree",
        )
        if case["result"] == "fail":
            require(
                case["first"] == [1, 1]
                and case["expected"]
                and case["alone"] == "fail"
                and case["program"] in failed,
                "missing isolated failure",
            )
    line = probe["temperature_runs"]
    require(
        sum(k for _, k in line) == 16778
        and sum(k for v, k in line if v == "fail") == probe["failed_temperatures"] == 4840
        and len(line) - 1 == probe["changing_edges"] == 18,
        "inconsistent slice",
    )
    require(sum(v == "fail" and k == 1 for v, k in line) == 5, "singleton count")
    for c in grade["controls"]:
        state = c["verdict"]
        require(
            state["status"] == "miss"
            or (
                state["status"] == "farther"
                and Fraction(state["distance"]) > Fraction(found["upper_exact"])
            ),
            "unexpected nearest finite query",
        )
    grid = {c["width"]: c for c in grade["controls"] if c["method"] == "grid"}
    require(
        grid[3]["verdict"]["status"] == "miss"
        and grid[9]["prefixes"] == source["nodes"]
        and grid[9]["verdict"]["distance"] == "3/4",
        "grid outcome changed",
    )
    return {
        "heads": source["nodes"],
        "native_tokens": sum(r["tokens"] for r in direct),
        "settings": source["points"],
        "distance": found["upper_exact"],
        "temperature_changes": len(line) - 1,
    }


if __name__ == "__main__":
    print(json.dumps(verify()))
