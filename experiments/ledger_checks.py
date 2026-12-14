"""Small independent probes to localize failures on the two long ledger answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code_check import IMAGE, isolated
from deep_grade import LEDGER_REF, LEDGER_TEST, extract_code
from sampling_maps import SamplingMap
from sampling_maps.storage import require, sha

CASES = {
    "load": "assert callable(ledger)",
    "prompt": "assert ledger(5,[('add',0,1,4,2),('add',1,3,5,-1),('add',0,0,1,7),('sum',1,0,5),('sum',2,2,5),('diff',2,3,0,5)])==[6,2,3]",
    "empty": "assert ledger(1,[('add',0,0,0,5),('add',1,0,1,-1),('sum',0,0,1),('diff',2,0,0,1)])==[0,1]",
    "branch": "assert ledger(7,[('add',0,0,7,3),('add',1,2,5,7),('add',1,0,2,2),('sum',1,0,7),('sum',2,1,4),('sum',3,2,5),('diff',2,3,0,7)])==[21,23,9,-17]",
    "large": "assert ledger(10**9,[('add',0,0,10**9,10**9),('sum',1,0,10**9),('sum',0,0,10**9)])==[10**18,0]",
    "suite": LEDGER_TEST,
}


def check(m, context):
    controls = {}
    for name, test in CASES.items():
        ref = isolated([{"code": LEDGER_REF, "test": test}], context)
        fail = isolated([{"code": "pass", "test": test}], context)
        require(ref == "pass" and fail == "fail", f"broken control for {name}")
        controls[name] = {"reference": ref, "missing": fail}
    rows = []
    for j, a in enumerate(m.answers, 1):
        block = m.completion(j)
        require(a["stop"] == "eog" and block.state == "active" and block.final, "incomplete answer")
        code = extract_code(block.final, "ledger")
        result = {k: isolated([{"code": code, "test": test}], context) for k, test in CASES.items()}
        require(result["suite"] == a["verdict"], "inconsistent suite result")
        rows.append({"tokens": len(a["ids"]), "program": sha(code.encode()), "probes": result})
        print(len(a["ids"]), result, flush=True)
    return {"controls": controls, "image": IMAGE, "results": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--context")
    args = p.parse_args()
    args.out.write_text(
        json.dumps(check(SamplingMap.open(args.map), args.context), indent=2) + "\n"
    )
