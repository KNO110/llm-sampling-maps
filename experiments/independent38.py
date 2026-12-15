"""Recheck the decoder using a trusted encoder and a deterministic input set."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from code_check import IMAGE
from deep_grade import Evaluator, extract_code
from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.storage import require, sha

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/compute/extensions"
COUNT = sum(3**k for k in range(9))


def direct(first=0, stop=COUNT):
    return f"""
def verify_decoder(f):
    import itertools
    seq = (''.join(t) for d in range(9) for t in itertools.product('abc',repeat=d))
    for word in itertools.islice(seq, {first}, {stop}):
        # Direct inverse permutation on a candidate input.
        n = len(word) - len(word)%3
        expected = ''.join(word[i+2]+word[i:i+2] for i in range(0,n,3)) + word[n:]
        assert f(word) == expected
verify_decoder(decode_cyclic)
"""


def probe(program, ev):
    outcome = ev.execute(program, direct())
    if outcome != "fail":
        return {"exhaustive": outcome}
    low, high = 0, COUNT
    while low + 1 < high:
        mid = (low + high) // 2
        status = ev.execute(program, direct(0, mid))
        require(status in ("pass", "fail"), "probe timed out")
        if status == "fail":
            high = mid
        else:
            low = mid
    words = ("".join(t) for d in range(9) for t in itertools.product("abc", repeat=d))
    word = next(itertools.islice(words, low, high))
    n = len(word) - len(word) % 3
    expected = "".join(word[i + 2] + word[i : i + 2] for i in range(0, n, 3)) + word[n:]
    return {
        "exhaustive": outcome,
        "first": word,
        "expected": expected,
        "isolated": ev.execute(program, direct(low, high)),
    }


def run(context):
    folder = ROOT / "runs/datasets"
    path = folder / "humaneval.parquet"
    spec = json.loads((ROOT / "benchmarks/datasets.json").read_bytes())
    require(file_hash(path) == spec["humaneval"]["sha256"], "unexpected dataset")
    task = pq.read_table(path).to_pylist()[38]
    require(task["entry_point"] == "decode_cyclic", "unexpected task")
    encoder = task["prompt"].split("def decode_cyclic", 1)[0]
    suite = (
        "\nimport random\nrandom.seed(137)\n" + encoder + task["test"] + "\ncheck(decode_cyclic)\n"
    )
    ev = Evaluator(folder, ROOT / "runs/grade-cache.sqlite3", context)
    m = SamplingMap.open(ROOT / "runs/graded/extension/fast.lsmap")
    cohort = json.loads((DATA / "fastfan38.json").read_bytes())
    rows = []
    try:
        for tests in (suite, direct()):
            require(
                ev.execute(task["prompt"] + task["canonical_solution"], tests) == "pass",
                "reference rejected",
            )
            require(
                ev.execute("def decode_cyclic(x): return x", tests) == "fail", "identity passed"
            )
        # Test the original failure first, preserving the original map labels.
        todo = sorted(cohort["results"], key=lambda a: a["verdict"] != "fail")
        for info in todo:
            if not info["program_sha"]:
                continue
            j = info["label"]
            program = extract_code(m.completion(j).final, "decode_cyclic")
            require(sha(program.encode()) == info["program_sha"], "changed program")
            row = {
                "label": j,
                "program": info["program_sha"],
                "observed": info["verdict"],
                "trusted_encoder": ev.execute(program, suite),
                **probe(program, ev),
            }
            rows.append(row)
            if len(rows) == 1 or len(rows) % 50 == 0:
                print("checked", len(rows), row["trusted_encoder"], row["exhaustive"], flush=True)
    finally:
        ev.cache.close()
    result = {
        "source": cohort["map"],
        "image": IMAGE,
        "inputs": COUNT,
        "seed": 137,
        "distinct": len({r["program"] for r in rows}),
        "trusted_encoder": dict(Counter(r["trusted_encoder"] for r in rows)),
        "exhaustive": dict(Counter(r["exhaustive"] for r in rows)),
        "checks": sorted(rows, key=lambda a: a["label"]),
    }
    (DATA / "independent38.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["distinct"], result["trusted_encoder"], result["exhaustive"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--context")
    run(p.parse_args().context)
