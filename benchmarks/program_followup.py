"""Check the two frozen program boundary studies without generated code or weights."""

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


def verify_rotation():
    ext = ROOT / "extensions"
    source = json.loads((ROOT / "trials/refq154.json").read_bytes())
    grade = json.loads((ext / "refq154.json").read_bytes())
    probe = json.loads((ext / "rotation154.json").read_bytes())
    observed = [json.loads(l) for l in (ext / "controls154.jsonl").read_text().splitlines()]
    h = source["heads"]
    require(
        source["digest"] == grade["measured"] == probe["source"]
        and source["complete"]
        and source["mode"] == "strict"
        and h["prefixes"] == 28570
        and h["trial_only"] == 4372
        and h["reference_only"] == h["different_heads"] == 0
        and source["nodes"] == 32942
        and source["answers"] == 7,
        "different control or partial tree",
    )
    truth = grade["stability"]["verdict"]
    token = grade["stability"]["token"]
    require(
        truth["status"] == token["status"] == "exact"
        and truth["upper_exact"] == truth["lower_exact"] == "377/839"
        and token["upper_exact"] == token["lower_exact"] == "2334/16777"
        and truth["point"] == probe["point"]
        and probe["indexes"] == [3387, 85, 0],
        "incorrect radius or point",
    )
    line = probe["lines"]["temperature"]
    require(
        len(line) == 7
        and sum(n for _, n in line) == 16778
        and sum(n for g, n in line if g == "fail") == 7330
        and line[:3] == [["pass", 3386], ["fail", 2], ["pass", 4]]
        and probe["lines"]["top_p"] == [["fail", 86], ["pass", 1593]],
        "incorrect binary32 slice",
    )
    require(
        grade["grades"] == {"pass": 6, "fail": 1}
        and probe["suite_size"] == 15876
        and len(probe["cases"]) == len(grade["details"]) == 7,
        "different program suite",
    )
    for i, (test, orig) in enumerate(zip(probe["cases"], grade["details"], strict=True), 1):
        require(
            test["label"] == i
            and test["program"] == orig["program_sha"]
            and test["result"] == test["official"] == orig["verdict"],
            "inconsistent isolated result",
        )
        if test["result"] == "fail":
            require(
                test["first"] == ["a", "aa"]
                and test["expected"] is False
                and test["alone"] == "fail",
                "missing independent counterexample",
            )
    expected = {
        "nearest": ((0, 0, 0), "fail"),
        "temperature_after": ((1, 0, 0), "pass"),
        "top_p_after": ((0, 1, 0), "pass"),
        "island_before": ((-2, 0, 0), "pass"),
        "island_start": ((-1, 0, 0), "fail"),
        "island_last": ((0, 0, 0), "fail"),
        "island_after": ((1, 0, 0), "pass"),
    }
    require(
        len(observed) == 7 and set(expected) == {r["name"] for r in observed},
        "different set of confirmations",
    )
    unique = {}
    for r in observed:
        key = bits(r["point"])
        offset = tuple(a - b for a, b in zip(key, bits(probe["point"]), strict=True))
        require(1 <= r["label"] <= 7, "unknown program")
        orig = grade["details"][r["label"] - 1]
        require(
            (offset, r["verdict"]) == expected[r["name"]]
            and r["source"] == source["digest"]
            and all(r[k] == orig[k] for k in ("program_sha", "tokens", "verdict")),
            "wrong roll-out or boundary",
        )
        require(
            unique.setdefault(key, r["head_hash"]) == r["head_hash"],
            "repeated coordinate changed",
        )
    require(len(unique) == 5, "distinct coordinate count")
    for c in grade["controls"]:
        metric = c["verdict"]
        require(
            metric["status"] == "miss"
            or (
                metric["status"] == "farther"
                and Fraction(metric["distance"]) > Fraction(truth["upper_exact"])
            ),
            "control beats the reported radius",
        )
    require(
        [r["verdict"]["distance"] for r in grade["controls"] if r["method"] == "grid"]
        == ["1/2"] * 3,
        "grid result changed",
    )
    return {
        "heads": source["nodes"],
        "native_tokens": sum(r["tokens"] for r in observed),
        "rollouts": len(observed),
        "distinct_points": len(unique),
        "distance": truth["upper_exact"],
        "settings": source["points"],
        "temperature_changes": len(line) - 1,
    }


if __name__ == "__main__":
    print(json.dumps({"nanbeige_76": verify(), "qwen4_154": verify_rotation()}))
