"""Check HumanEval and MBPP responses inside disposable local containers only.

Never import, evaluate, or run candidate code in the host process. The entire
test harness and the completed source are delivered on stdin without mounts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import uuid
from pathlib import Path

import pyarrow.parquet as pq
from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash

IMAGE = "python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
HARNESS = """
import sys,json,signal,contextlib,os
def expire(*args):
    raise TimeoutError
signal.signal(signal.SIGALRM,expire)
report=[]
for data in json.load(sys.stdin):
    grade="fail"
    signal.setitimer(signal.ITIMER_REAL,1.8)
    try:
        g={"__name__":"solution"}
        with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            exec(compile(data["code"],"candidate.py","exec"),g)
            exec(compile(data["test"],"checks.py","exec"),g)
        grade="pass"
    except TimeoutError:
        grade="timeout"
    except BaseException:
        grade="fail"
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    report.append(grade)
print(json.dumps(report))
"""


def isolated(rows, context):
    docker = ["docker"] + (["--context", context] if context else [])
    name = "sampling-maps-" + uuid.uuid4().hex
    require_one = len(rows) == 1
    if not require_one:
        raise ValueError("use one fresh sandbox per candidate")
    args = [
        *docker,
        "run",
        "--rm",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--memory=256m",
        "--memory-swap=256m",
        "--cpus=1",
        "--pids-limit=16",
        "--ulimit",
        "nofile=64:64",
        "--ulimit",
        "cpu=3:4",
        "--log-driver=none",
        "-i",
        IMAGE,
        "python",
        "-I",
        "-B",
        "-c",
        HARNESS,
    ]
    try:
        p = subprocess.run(
            args, input=json.dumps(rows), text=True, capture_output=True, timeout=15, check=False
        )
    except subprocess.TimeoutExpired:
        subprocess.run([*docker, "rm", "-f", name], capture_output=True, timeout=15, check=False)
        return "error"
    if p.returncode != 0 or len(p.stdout) > 64:
        return "error"
    try:
        result = json.loads(p.stdout)
    except ValueError:
        return "error"
    return result[0] if result in (["pass"], ["fail"], ["timeout"]) else "error"


def code_block(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[0].strip() if blocks else text.strip()


def cases(root):
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "datasets.json").read_text()
    )
    for name in ("humaneval", "mbpp"):
        path = root / (name + ".parquet")
        if file_hash(path) != spec[name]["sha256"]:
            raise ValueError("unexpected test dataset")
        records = pq.read_table(path).to_pylist()
        for i in random.Random(409013).sample(range(len(records)), 4):
            task = records[i]
            if name == "humaneval":
                ref = task["prompt"] + task["canonical_solution"]
                test = task["test"] + "\ncheck(" + task["entry_point"] + ")\n"
            else:
                ref = task["code"]
                test = "\n".join(task["test_imports"] + task["test_list"])
            yield name, i, ref, test


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("datasets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--maps", type=Path)
    p.add_argument("--context")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    file = args.out / ("grades.jsonl" if args.maps else "references.jsonl")
    with file.open("x") as f:
        for name, i, ref, test in cases(args.datasets):

            def grade(source, checker=test):
                return isolated([{"code": source, "test": checker}], args.context)

            if grade(ref) != "pass" or grade("pass") != "fail":
                raise RuntimeError(f"unreliable reference for {name} case {i}")
            row = {
                "dataset": name,
                "index": i,
                "reference": "pass",
                "empty": "fail",
                "image": IMAGE,
            }
            if args.maps:
                m = SamplingMap.open(args.maps / f"{name}-{i}.lsmap")
                results = {}
                for a in m.answers:
                    source = code_block(a["text"])
                    key = hashlib.sha256(source.encode()).hexdigest()
                    if key not in results:
                        results[key] = grade(source)
                    a["verdict"] = results[key]
                m.metadata["checker"] = {
                    "type": "container",
                    "dataset": name,
                    "row": i,
                    "image": IMAGE,
                }
                m.save(args.out / f"{name}-{i}.lsmap")
                row["unique_programs"] = len(results)
                row["verdicts"] = [a["verdict"] for a in m.answers]
                row["anchor_verdict"] = m.lookup().get("verdict")
                row["nearest"] = m.stability().get("verdict")
            print(json.dumps(row), file=f, flush=True)
            print(name, i, row.get("unique_programs"), flush=True)
