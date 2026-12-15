"""Check the HumanEval 76 boundary and an independent range of positive inputs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from code_check import IMAGE, isolated
from deep_grade import extract_code
from sampling_maps import SamplingMap
from sampling_maps.storage import require, sha

REF = """def is_simple_power(x,n):
    if n==1:
        return x==1
    while x>1 and x%n==0:
        x//=n
    return x==1
"""


def grade(program, context, end=4096, begin=0):
    test = f"""def check(f):
    for i in range({begin},{end}):
        x,n=i//16+1,i%16+1
        expected=any(n**j==x for j in range(9))
        assert f(x,n)==expected
check(is_simple_power)
"""
    return isolated([{"code": program, "test": test}], context)


def probe(program, context):
    result = grade(program, context)
    if result != "fail":
        return {"result": result}
    lo, hi = 0, 4096
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        status = grade(program, context, mid)
        if status not in ("pass", "fail"):
            return {"result": "fail", "isolation": status}
        if status == "pass":
            lo = mid
        else:
            hi = mid
    x, n = lo // 16 + 1, lo % 16 + 1
    single = grade(program, context, hi, lo)
    return {
        "result": "fail",
        "first": [x, n],
        "alone": single,
        "expected": any(n**j == x for j in range(9)),
    }


def run(args):
    m = SamplingMap.open(args.map)
    require(m.complete and m.metadata["mode"] == "strict", "wrong reference")
    center = m.metadata["anchor"]
    v = m.stability(*center)["verdict"]
    require(v["status"] == "exact", "a certified change is required")
    t, p, u = m.domain.index(*v["point"])
    line = [m.lookup(*m.domain.values((i, p, u))) for i in range(m.domain.full[1])]
    spans = []
    for verdict, group in itertools.groupby(line, key=lambda r: r["verdict"]):
        spans.append([verdict, len(list(group))])
    require(
        [a["verdict"] for a in line[t - 1 : t + 2]] == ["pass", "fail", "pass"],
        "no single-cell failure",
    )
    require(grade(REF, args.context) == "pass", "positive control failed")
    require(
        grade("def is_simple_power(x,n): return True", args.context) == "fail",
        "invalid control accepted",
    )
    cases = []
    for j, a in enumerate(m.answers, 1):
        block = m.completion(j)
        program = extract_code(block.final, "is_simple_power") if block.final else None
        require(program, "unavailable program")
        side = probe(program, args.context)
        cases.append(
            {"label": j, "program": sha(program.encode()), "official": a["verdict"], **side}
        )
        print(j, a["verdict"], side, flush=True)
    return {
        "source": m.metadata["measurement"]["digest"],
        "image": IMAGE,
        "anchor": center,
        "point": v["point"],
        "index": t,
        "axes": [[a[side]["status"] for side in ("lower", "upper")] for a in v["axes"].values()],
        "temperature_runs": spans,
        "changing_edges": len(spans) - 1,
        "failed_temperatures": sum(a["verdict"] == "fail" for a in line),
        "cases": cases,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--context")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")
