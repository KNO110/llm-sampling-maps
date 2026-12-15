"""Match every included map to its reviewed digest and the published trial records."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.storage import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research" / "data"
DEMOS = ROOT / "examples"
RUNS = {
    "joint-change": "wide",
    "schedule": "longgrid",
    "schedule-plain": "plaingrid",
    "ledger": "maxlength",
}
TRIALS = {
    "power": ("ref76", "ref76"),
    "power-fast": ("fast76a", "ref76"),
    "rotation": ("refq154", "refq154"),
    "decode-fast": ("dense72", "refbox38"),
}


def read(path):
    return json.loads((DATA / path).read_bytes())


def rows(path):
    return map(json.loads, (DATA / path).read_bytes().splitlines())


def check_details(m, details):
    expected = Counter(
        (r["tokens"], r["stop"], r["verdict"], int(r.get("points", r.get("settings"))))
        for r in details
    )
    actual = Counter(
        (len(a["ids"]), a["stop"], a.get("verdict"), m.counts[i])
        for i, a in enumerate(m.answers, 1)
    )
    require(actual == expected, "token lengths, stops, grades or coordinate counts differ")


def check_ledger(m, record):
    """Recompute the two response lengths and the shorter study's token digests."""
    earlier = record["shorter_run"]
    limit = earlier["limit"]
    longest = max(len(a["ids"]) for a in m.answers)
    prefixes = [
        hashlib.sha256(struct.pack(f"<{limit}I", *a["ids"][:limit])).hexdigest() for a in m.answers
    ]
    require(
        m.metadata["max_tokens"] == record["limit"] == 65536
        and limit == 16384
        and [len(a["ids"]) for a in m.answers] == [22930, 28162]
        and all(a["stop"] == "eog" for a in m.answers)
        and str(m.domain.count) == earlier["matched_points"]
        and sorted(prefixes) == sorted(earlier["old_prefix_hashes"]),
        "ledger outputs differ from the recorded short and long runs",
    )
    growth = m.growth([limit, longest])
    changes = m.stability()
    require(
        [(r["prefixes"], r["continuing"]) for r in growth] == [(30519, 2), (48843, 0)]
        and changes["token"]["first_difference"] == record["earliest"]["token"]["first"] == 2248
        and changes["verdict"]["status"] == "unchanged",
        "ledger cutoff or first difference changed",
    )


def check_programs(m):
    """Parse the original graded snippets without executing generated code."""
    cases = read("compute/extensions/power76.json")["cases"]
    errors = []
    require(len(cases) == len(m.answers) == 12, "wrong program count")
    for label, case in enumerate(cases, 1):
        blocks = re.findall(
            r"```(?:python3?|py)?[ \t]*\n(.*?)```",
            m.completion(label).final,
            re.IGNORECASE | re.DOTALL,
        )
        code = next(b.strip() for b in blocks if "def is_simple_power" in b)
        require(hashlib.sha256(code.encode()).hexdigest() == case["program"], "wrong snippet")
        try:
            ast.parse(code)
        except SyntaxError as exc:
            require("abs(x) //= abs_n" in (exc.text or ""), "unexpected syntax error")
            errors.append(label)
    require(errors == [10, 11], "unexpected syntax error labels")


def check():
    catalog = json.loads((DEMOS / "catalog.json").read_bytes())
    models = json.loads((ROOT / "benchmarks/models.json").read_bytes())
    require(
        set(catalog)
        == set(RUNS) | set(TRIALS) | {"ratio-42", "ratio-71", "primes-71", "primes-137"},
        "unreviewed map list",
    )
    maps = {}
    for key, entry in catalog.items():
        path = DEMOS / (key + ".lsmap")
        require(
            not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
            "unexpected example " + key,
        )
        m = maps[key] = SamplingMap.open(path)
        meta = m.metadata
        example = meta["example"]
        require(
            example["alias"] == entry["model"]
            and example["task"] == entry["task"]
            and meta["seed"] == entry["seed"]
            and len(m.answers) == entry["answers"]
            and meta["profile"]["model_sha256"] == models[entry["model"]]["sha"]
            and max(len(a["ids"]) for a in m.answers) == entry["max_length"]
            and m.complete == (key != "joint-change"),
            "wrong example identity or coverage",
        )
        if key in RUNS:
            record = next(
                r
                for r in rows("thinking/" + RUNS[key] + "-verified.jsonl")
                if r["alias"] == entry["model"] and r["task"] == entry["task"]
            )
            require(
                record["nodes"] == meta["stats"]["nodes"] and record["seed"] == meta["seed"],
                "wrong traversal",
            )
            check_details(m, record["details"])
            if key == "ledger":
                check_ledger(m, record)
        elif key in TRIALS:
            trial, ref = TRIALS[key]
            record = read("compute/trials/" + trial + ".json")
            require(
                meta["measurement"]["digest"] == record["digest"]
                and meta["stats"]["nodes"] == record["nodes"],
                "wrong timing record",
            )
            if trial != ref:
                proof = read("compute/verified/" + trial + ".json")
                baseline = read("compute/trials/" + ref + ".json")
                measured = meta["measurement"]
                require(
                    proof["ordered_tree"] == meta["measurement"]["ordered_tree"]
                    and proof["trial"] == record["digest"]
                    and proof["reference"] == record["reference"] == baseline["digest"]
                    and proof["prefixes"] == record["nodes"] == measured["compared_prefixes"]
                    and measured["map_s"] == record["map_s"]
                    and measured["total_s"] == record["total_s"]
                    and measured["reference_time"] == baseline["map_s"]
                    and measured["reference_total"] == baseline["total_s"],
                    "wrong comparison receipt",
                )
            check_details(m, read("compute/extensions/" + ref + ".json")["details"])
        elif key.startswith("primes-"):
            record = next(
                r
                for r in rows("code-qwen4/trials.jsonl")
                if r["name"] == "he96-" + str(entry["seed"])
            )
            check_details(m, record["details"])
        else:
            require(
                m.lookup()["text"].strip() == "540"
                and m.lookup(*m.stability()["verdict"]["point"])["text"].strip() == "126",
                "water tank witness",
            )
    check_programs(maps["power"])
    for key, pos in (("joint-change", 346), ("power", 1421), ("rotation", 4344)):
        m = maps[key]
        grade = m.stability()["verdict"]
        require(
            grade["status"] == "exact"
            and grade["first_difference"] == pos
            and m.lookup()["verdict"] == "pass"
            and m.lookup(*grade["point"])["verdict"] == "fail",
            "wrong verdict change",
        )
    require(
        maps["power"].compare(maps["power-fast"], allow_different_profiles=True)["same"]
        == str(maps["power"].domain.count),
        "different power maps",
    )

    def outcomes(a, b):
        return maps[a].compare(maps[b], allow_different_profiles=True, field="verdict")

    require(
        outcomes("primes-71", "primes-137")["different"] == str(maps["primes-71"].domain.count),
        "seed comparison",
    )
    require(
        outcomes("schedule", "schedule-plain")
        == {
            "same": "8",
            "different": "17",
            "unknown": "2",
            "graded": "25",
            "verdict_different": "17",
        },
        "schedule comparison",
    )
    return {"maps": len(maps), "answers": sum(len(m.answers) for m in maps.values())}


if __name__ == "__main__":
    print(json.dumps(check()))
