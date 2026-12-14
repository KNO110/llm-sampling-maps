"""Independent finite-set verification. Requires only the Python standard library."""

from __future__ import annotations

import itertools
import json
import math
import struct
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research" / "data" / "thinking"


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=16384)
def real(n):
    return Fraction(struct.unpack("<f", struct.pack("<I", n))[0])


def product(box):
    return math.prod(max(0, box[j + 1] - box[j]) for j in (0, 2, 4))


def overlap(x, y):
    return [(min if j % 2 else max)(x[j], y[j]) for j in range(6)]


def inside(p, box):
    return all(box[2 * i] <= x < box[2 * i + 1] for i, x in enumerate(p))


def lower_bound(lo, hi, yes):
    while lo < hi:
        mid = (lo + hi) // 2
        if yes(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def certificate():
    g = json.loads((ROOT / "resolved.json").read_text())
    w = json.loads((ROOT / "witness.json").read_text())
    evidence = json.loads((ROOT / "wide-verified.jsonl").read_text())
    d = g["domain"]
    window = g["window"]
    labels = g["labels"]
    rows = g["regions"]
    require(g["format"] == "binary32-bits-lo-inclusive-hi-exclusive", "coordinate encoding")
    require(d == [0x3F000000, 0x3FC00001, 0x3F666666, 0x3F800001, 0, 0x3DCCCCCE], "changed domain")
    require(product(d) == int(evidence["points"]), "domain cardinality")
    require(len(labels) == evidence["answers"] == len({a["sequence"] for a in labels}), "answers")
    require(len(labels) == len(evidence["details"]) == len(w["groups"]["wide"]), "missing answer")
    require(all(v == ["pass", "fail"] for v in w["controls"].values()), "invalid checker")
    grid = next(
        json.loads(s)
        for s in (ROOT / "longgrid-verified.jsonl").read_text().splitlines()
        if json.loads(s)["task"] == "he129"
    )
    require(
        grid["complete"]
        and grid["counts"] == {"pass": "27"}
        and len(w["groups"]["longgrid"]) == grid["answers"]
        and all(
            a["official"] == a["enumeration"] == a["walks"] == "pass"
            for a in w["groups"]["longgrid"]
        ),
        "finite grid grading",
    )
    for idx, (a, b, graded) in enumerate(zip(labels, evidence["details"], w["groups"]["wide"]), 1):
        require(a["id"] == idx == graded["label"] and a["tokens"] == b["tokens"], "label identity")
        require(a["stop"] == b["stop"] == "eog", "termination")
        require(
            a["grade"]
            == b["verdict"]
            == graded["official"]
            == graded["enumeration"]
            == graded["walks"],
            "inconsistent grading",
        )
    for a, b in itertools.combinations(rows, 2):
        require(product(overlap(a, b)) == 0, "known boxes overlap")
    counts = Counter()
    for b in rows:
        require(
            len(b) == 7 and 1 <= b[6] <= len(labels) and all(type(n) is int for n in b),
            "bad region",
        )
        require(product(b) > 0 and overlap(d, b) == b[:6], "invalid box bounds")
        counts[labels[b[-1] - 1]["grade"]] += product(b)
    require(sum(counts.values()) == int(evidence["covered"]), "known cardinality")
    for key in ["pass", "fail"]:
        require(counts[key] == int(evidence["counts"][key]), "grade cardinality")
    c = w["checks"]["anchor"]["bits"]
    q = w["checks"]["failure"]["bits"]
    for role, case in w["checks"].items():
        p = case["bits"]
        require([float(real(x)) for x in p] == case["coordinates"], "point conversion")
        located = [b[-1] for b in rows if inside(p, b)]
        require(located == [case["label"]], "probe outside the certified area")
        a = labels[located[0] - 1]
        require(
            a["sequence"] == case["ids_sha256"] and a["grade"] == case["verdict"], "probe mismatch"
        )
        require(a["grade"] == ("fail" if role == "failure" else "pass"), "probe grade")
    require(
        w["checks"]["temperature_inward"]["bits"] == [q[0] + 1, q[1], 0], "temperature neighbor"
    )
    require(w["checks"]["top_p_inward"]["bits"] == [q[0], q[1] - 1, 0], "top-p neighbor")
    require(w["checks"]["temperature_only"]["bits"] == [q[0], c[1], 0], "temperature-only control")
    require(w["checks"]["top_p_only"]["bits"] == [c[0], q[1], 0], "top-p-only control")
    require([a - b for a, b in zip(q, c)] == w["point_delta"], "relative steps")
    widths = [real(d[i + 1] - 1) - real(d[i]) for i in (0, 2, 4)]

    def cube(radius, closed):
        bounds = []
        for i, k in enumerate(c):
            x = real(k)
            delta = widths[i] * radius
            left = lower_bound(
                d[2 * i],
                k,
                lambda n, bound=x - delta: real(n) >= bound if closed else real(n) > bound,
            )
            right = lower_bound(
                k,
                d[2 * i + 1],
                lambda n, bound=x + delta: real(n) > bound if closed else real(n) >= bound,
            )
            bounds.extend([left, right])
        return bounds

    def missing(box):
        return product(box) - sum(product(overlap(box, b)) for b in rows)

    distance = max(abs(real(i) - real(j)) / width for i, j, width in zip(c, q, widths))
    require(
        distance == Fraction(w["radius"]) == Fraction(evidence["earliest"]["verdict"]["upper"]),
        "wrong verdict radius",
    )
    unknown = Fraction(w["first_unknown"])
    require(distance < unknown, "unknown may change the result")
    require(missing(cube(unknown, False)) == 0, "hole in open ball")
    require(missing(cube(unknown, True)) > 0, "unknown boundary was not reached")
    required = cube(distance, False)
    certified = sum(
        product(overlap(required, b)) for b in rows if labels[b[-1] - 1]["grade"] == "pass"
    )
    require(product(required) == certified, "point below radius is missing or fails")
    require(
        product(window) == int(evidence["windows"]["numeric"]["points"]) and missing(window) == 0,
        "incomplete window",
    )
    require(inside(c, window) and inside(q, window), "window omits the witness")
    for i in range(3):
        line = [n for x in c for n in (x, x + 1)]
        line[2 * i : 2 * i + 2] = window[2 * i : 2 * i + 2]
        require(
            not any(
                product(overlap(line, b)) for b in rows if labels[b[-1] - 1]["grade"] == "fail"
            ),
            "univariate failure within window",
        )
    strip = []
    total_tokens = 0
    for j in range(-128, 128):
        x = [q[0] + j, q[1], q[2]]
        found = [b[-1] for b in rows if inside(x, b)]
        require(len(found) == 1, "unknown strip label")
        a = labels[found[0] - 1]
        strip.append("P" if a["grade"] == "pass" else "F")
        total_tokens += a["tokens"]
    flips = sum(a != b for a, b in itertools.pairwise(strip))
    require(flips == 53 and strip.count("F") == 78, "different temperature strip")
    trace = ROOT / "strip.json"
    require(trace.is_file(), "native strip record missing")
    if trace.exists():
        control = json.loads(trace.read_text())
        require(
            control["temperature_bits"] == q[0]
            and control["top_p_bits"] == q[1]
            and control["sequence"] == "".join(strip)
            and control["changes"] == flips
            and control["first"] + 1 == control["shared_heads"] == 1401
            and control["subtract_first_changes"] == control["binary64_changes"] == 1
            and control["retained"] == 7
            and control["tokens"] == total_tokens,
            "native replay differs from saved boxes",
        )
    controls = ROOT / "witness-controls.jsonl"
    require(controls.is_file(), "native witness rollouts missing")
    if controls.exists():
        checks = [json.loads(s) for s in controls.read_text().splitlines()]
        require(
            len(checks) == len(w["checks"]) == len({r["name"] for r in checks}), "missing control"
        )
        for r in checks:
            target = w["checks"][r["name"]]
            require(
                r["tokens"] == target["tokens"]
                and r["sequence"] == target["ids_sha256"]
                and r["settings"] == target["coordinates"]
                and r["native"]
                and r["scalar"]
                and r["eog"],
                "native witness differs",
            )
    return {
        "certified_pass_points": str(certified),
        "radius": str(distance),
        "first_unknown": str(unknown),
        "window": str(product(window)),
        "boxes": len(rows),
        "distinct_grid_programs_passing": len(w["groups"]["longgrid"]),
        "strip_changes": flips,
        "strip_samples": total_tokens,
        "has_native_replay": trace.exists(),
        "has_native_rollouts": controls.exists(),
    }


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2))
