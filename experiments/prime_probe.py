"""Independent bounded-integer test for the fixed-domain HumanEval 96 pair."""

import argparse
import json
from pathlib import Path

from code_check import IMAGE, isolated
from deep_grade import extract_code
from sampling_maps import SamplingMap
from sampling_maps.storage import require, sha

REF = """def count_up_to(n):
    from math import isqrt
    return [i for i in range(2,n) if all(i%d for d in range(2,isqrt(i)+1))]
"""


def bound(program, context):
    def grade(n):
        test = f"""def verify(candidate):
    for limit in range({n}+1):
        primes=[i for i in range(2,limit) if not any(i%d==0 for d in range(2,i))]
        assert candidate(limit)==primes
verify(count_up_to)
"""
        result = isolated([{"code": program, "test": test}], context)
        require(result in ("pass", "fail"), "invalid checker state")
        return result == "pass"

    if grade(256):
        return None
    lo, hi = -1, 256
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if grade(mid):
            lo = mid
        else:
            hi = mid
    require(not grade(hi) and (hi == 0 or grade(hi - 1)), "nonreproducible first failure")
    return hi


def evaluate(root, context):
    require(bound(REF, context) is None, "reference failed")
    require(bound("def count_up_to(n): return []", context) == 3, "mutant was not rejected")
    results = {}
    for seed in (71, 137):
        m = SamplingMap.open(root / f"he96-{seed}.lsmap")
        require(m.complete and len(m.answers) == 1, "expected one label at every setting")
        code = extract_code(m.completion(1).final, "count_up_to")
        require(
            isolated([{"code": code, "test": "assert callable(count_up_to)"}], context) == "pass",
            "not a callable",
        )
        first = bound(code, context)
        results[str(seed)] = {
            "program_sha": sha(code.encode()),
            "first_failure": first,
            "settings": str(m.domain.count),
            "official": m.answers[0]["verdict"],
        }
        print(seed, first, m.answers[0]["verdict"], flush=True)
    return {"limit": 256, "image": IMAGE, "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--context")
    a = p.parse_args()
    a.out.write_text(json.dumps(evaluate(a.root, a.context), indent=2) + "\n")
