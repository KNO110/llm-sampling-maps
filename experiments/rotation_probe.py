"""Check nonempty binary strings independently of the official HumanEval tests."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from code_check import IMAGE, isolated
from deep_grade import extract_code
from sampling_maps import SamplingMap
from sampling_maps.storage import require, sha

LIMIT = 6
N = 2 ** (LIMIT + 1) - 2
REF = """def cycpattern_check(a, b):
    return any(b[i:]+b[:i] in a for i in range(len(b)))
"""


def grade(program, context, end=N * N, start=0):
    # A same-length substring of b+b is a cyclic rotation of nonempty b.
    test = f"""def verify(candidate):
    import itertools
    words=[''.join(t) for d in range(1,{LIMIT + 1}) for t in itertools.product('ab',repeat=d)]
    for index in range({start},{end}):
        i,j=divmod(index,len(words))
        a,b=words[i],words[j]
        expected=any(a[k:k+len(b)] in b+b for k in range(len(a)-len(b)+1))
        assert candidate(a,b)==expected
verify(cycpattern_check)
"""
    return isolated([{"code": program, "test": test}], context)


def probe(program, context):
    outcome = grade(program, context)
    if outcome != "fail":
        return {"result": outcome}
    lo, hi = 0, N * N
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        status = grade(program, context, mid)
        if status not in ("pass", "fail"):
            return {"result": "fail", "isolation": status}
        if status == "pass":
            lo = mid
        else:
            hi = mid
    words = ["".join(t) for d in range(1, LIMIT + 1) for t in itertools.product("ab", repeat=d)]
    i, j = divmod(lo, len(words))
    a, b = words[i], words[j]
    return {
        "result": "fail",
        "first": [a, b],
        "alone": grade(program, context, hi, lo),
        "expected": any(b[k:] + b[:k] in a for k in range(len(b))),
    }


def run(args):
    m = SamplingMap.open(args.map)
    require(m.complete and m.metadata["mode"] == "strict", "unverified reference")
    center = m.metadata["anchor"]
    v = m.stability(*center)["verdict"]
    require(v["status"] == "exact", "a certified change is required")
    t, p, u = m.domain.index(*v["point"])
    lines = {}
    for axis, limit in zip(
        ("temperature", "top_p"), (m.domain.full[1], m.domain.full[3]), strict=True
    ):
        line = [
            m.lookup(*m.domain.values((j, p, u) if axis == "temperature" else (t, j, u)))["verdict"]
            for j in range(limit)
        ]
        lines[axis] = [[k, len(list(w))] for k, w in itertools.groupby(line)]
    require(grade(REF, args.context) == "pass", "positive control rejected")
    require(
        grade("def cycpattern_check(a,b): return b in a", args.context) == "fail",
        "wrong solution accepted",
    )
    cases = []
    for j, a in enumerate(m.answers, 1):
        block = m.completion(j)
        program = extract_code(block.final, "cycpattern_check") if block.final else None
        require(program, "unavailable program")
        side = probe(program, args.context)
        cases.append(
            {"label": j, "program": sha(program.encode()), "official": a["verdict"], **side}
        )
        print(j, a["verdict"], side, flush=True)
    return {
        "source": m.metadata["measurement"]["digest"],
        "image": IMAGE,
        "suite_size": N * N,
        "anchor": center,
        "point": v["point"],
        "indexes": [t, p, u],
        "axes": [[a[side]["status"] for side in ("lower", "upper")] for a in v["axes"].values()],
        "lines": lines,
        "cases": cases,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--context")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")
