"""Check final answers on the isolated grading machine. Never print model reasoning."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

import pyarrow.parquet as pq
from code_check import IMAGE, isolated
from sampling_maps import Checker, SamplingMap
from sampling_maps.backends import file_hash

CENTER = (0.6, 0.95, 0.0)
MATH = {"math9": 4, "math50": 203}
SCHEDULE_REF = """
def schedule(jobs):
    from bisect import bisect_right
    a=sorted(jobs,key=lambda t:t[1])
    right=[v[1] for v in a]
    dp=[(0,0,1)]
    for i,(l,r,w) in enumerate(a):
        s,k,c=dp[bisect_right(right,l,0,i)]
        cand=s+w,k-1
        old=dp[-1][:2]
        if cand>old: dp.append((*cand,c))
        elif cand<old: dp.append(dp[-1])
        else: dp.append((*cand,(c+dp[-1][-1])%1000000007))
    s,k,c=dp[-1]
    return s,-k,c
"""
SCHEDULE_TEST = """
def verify(candidate):
    import itertools,random
    assert candidate([])==(0,0,1)
    assert candidate([(0,2,5),(2,4,5),(0,4,10),(0,4,10)])==(10,1,2)
    assert candidate([(0,7,0),(7,8,0),(0,8,-2)])==(0,0,1)
    rng=random.Random(137)
    for n in range(1,11):
        for i in range(7):
            a=[]
            for j in range(n):
                left=rng.randrange(12)
                a.append((left,left+rng.randint(1,6),rng.randint(-3,6)))
            values=[]
            for mask in range(1<<n):
                selected=sorted(a[j] for j in range(n) if mask>>j&1)
                if all(x[1]<=y[0] for x,y in zip(selected,selected[1:])):
                    values.append((sum(x[2] for x in selected),-len(selected)))
            score,size=max(values)
            assert candidate(list(a))==(score,-size,values.count((score,size)))
    a=[(j,j+1,1) for j in range(200) for _ in range(3)]
    assert candidate(a)==(200,200,pow(3,200,1000000007))
    assert candidate([(j,j+1,10**9) for j in range(100000)])==(10**14,100000,1)
verify(schedule)
"""
LEDGER_REF = """
def ledger(n,ops):
    versions=[[]];result=[]
    for op in ops:
        if op[0]=='add':
            versions.append(versions[op[1]]+[op[2:]])
        else:
            def total(i):
                return sum(max(0,min(r,op[-1])-max(l,op[-2]))*d for l,r,d in versions[i])
            result.append(total(op[1]) if op[0]=='sum' else total(op[2])-total(op[1]))
    return result
"""
LEDGER_TEST = """
def verify(candidate):
    import random
    assert candidate(5,[('add',0,1,4,2),('add',1,3,5,-1),('add',0,0,1,7),
        ('sum',1,2,4),('sum',1,0,5),('sum',2,2,5),('diff',2,3,0,5)])==[4,6,2,3]
    assert candidate(1,[('add',0,0,0,5),('add',1,0,1,-1),('sum',0,0,1),('diff',2,0,0,1)])==[0,1]
    rng=random.Random(137)
    for n in (1,9,47):
        versions=[[0]*n];ops=[];expected=[]
        for i in range(650):
            l,r=sorted((rng.randrange(n+1),rng.randrange(n+1)))
            base=rng.randrange(len(versions));v=versions[base]
            if i%4 in (0,1):
                delta=rng.randint(-10**9,10**9)
                ops.append(('add',base,l,r,delta))
                versions.append([x+(delta if l<=j<r else 0) for j,x in enumerate(v)])
            elif i%4==2:
                ops.append(('sum',base,l,r));expected.append(sum(v[l:r]))
            else:
                other=rng.randrange(len(versions))
                ops.append(('diff',base,other,l,r));expected.append(sum(versions[other][l:r])-sum(v[l:r]))
        assert candidate(n,ops)==expected
    n=10**9
    ops=[('add',0,0,n,10**9),('add',1,n-3,n,-7),('add',0,1,n-2,21),
         ('diff',1,2,0,n),('sum',1,0,n),('sum',0,3,n),('sum',3,0,n)]
    assert candidate(n,ops)==[-21,10**18,0,(n-3)*21]
    ops=[('add',0,j,j+1,j+1) for j in range(1,2001)]
    ops += [('sum',i,0,n) for i in range(1,2001)]
    assert candidate(n,ops)==list(range(2,2002))
verify(ledger)
"""


def suite(root):
    path = root / "humaneval.parquet"
    meta = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "datasets.json").read_text()
    )
    if file_hash(path) != meta["humaneval"]["sha256"]:
        raise ValueError("unexpected test inputs")
    tasks = pq.read_table(path).to_pylist()
    tests = {
        "schedule": ("schedule", SCHEDULE_REF, SCHEDULE_TEST),
        "ledger": ("ledger", LEDGER_REF, LEDGER_TEST),
    }
    for i in [115, 129]:
        r = tasks[i]
        tests["he" + str(i)] = (
            r["entry_point"],
            r["prompt"] + r["canonical_solution"],
            r["test"] + "\ncheck(" + r["entry_point"] + ")",
        )
    return tests


def extract_code(text, name):
    blocks = re.findall(
        r"```(?:python3?|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
    for block in blocks:
        if re.search(r"(?m)^\s*def\s+" + re.escape(name) + r"\s*\(", block):
            return block.strip()
    return blocks[0].strip() if blocks else text.strip()


def split(text, enabled, alias):
    if not enabled:
        return "disabled", text.strip()
    if "</think>" not in text:
        if alias.startswith("qwen") and not text.lstrip().startswith("<think>"):
            return "absent", text.strip()
        return "unfinished", None
    first, final = text.split("</think>", 1)
    active = bool(first.strip().removeprefix("<think>").strip())
    return ("active" if active else "empty"), final.strip()


class Evaluator:
    def __init__(self, root, cache, context):
        self.tests = suite(root)
        self.cache = sqlite3.connect(cache)
        self.cache.execute(
            "CREATE TABLE IF NOT EXISTS verdicts (digest TEXT PRIMARY KEY, grade TEXT)"
        )
        self.context = context

    def execute(self, source, checks):
        key = hashlib.sha256(
            json.dumps([source, checks, IMAGE], ensure_ascii=False).encode()
        ).hexdigest()
        row = self.cache.execute("SELECT grade FROM verdicts WHERE digest=?", (key,)).fetchone()
        if row:
            return row[0]
        result = isolated([{"code": source, "test": checks}], self.context)
        if result in ("pass", "fail"):
            self.cache.execute("INSERT OR REPLACE INTO verdicts VALUES(?,?)", (key, result))
            self.cache.commit()
        return result

    def controls(self):
        for name, (_, ref, test) in self.tests.items():
            pos = self.execute(ref, test)
            neg = self.execute("pass", test)
            if (pos, neg) != ("pass", "fail"):
                raise RuntimeError(f"unreliable reference {name}: {pos} / {neg}")

    def check(self, alias, task, enabled, text, finished):
        kind, final = split(text, enabled, alias)
        sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
        row = {
            "thinking": kind,
            "final": sha(final) if final else None,
            "final_chars": len(final or ""),
            "verdict": "ungraded",
            "eog": finished,
        }
        if not final or not finished:
            return row
        if task in MATH:
            row["verdict"] = Checker("gsm8k", MATH[task])(final)
        else:
            fn, _, test = self.tests[task]
            code = extract_code(final, fn)
            row["program"] = sha(code)
            row["verdict"] = self.execute(code, test)
        return row


def baselines(root, evaluator, output):
    with output.open("x") as f:
        for folder in root.iterdir():
            if not (folder / "summary.jsonl").exists():
                continue
            for r in map(json.loads, (folder / "summary.jsonl").read_text().splitlines()):
                alias, task = r["alias"], r["task"]
                text = (folder / f"{alias}-{task}.bin.text").read_bytes().decode("utf8", "replace")
                result = evaluator.check(alias, task, r["enabled"], text, r["eog"])
                if result["final"] != r["final_sha"]:
                    raise ValueError("wrong final-text extraction")
                print(
                    json.dumps(dict(alias=alias, task=task, tokens=r["tokens"], **result)),
                    file=f,
                    flush=True,
                )
                print(alias, task, result["thinking"], result["verdict"], flush=True)


def maps(root, evaluator, out):
    out.mkdir(exist_ok=True, parents=True)
    for file in sorted(root.glob("*.lsmap")):
        if file.name.startswith("qwen17-"):
            continue
        dest = out / (file.stem + ".json")
        if dest.exists():
            continue
        m = SamplingMap.open(file)
        alias = m.metadata["example"]["alias"]
        task = m.metadata["example"]["task"]
        m.metadata.setdefault(
            "thinking_opened", bool(m.metadata["thinking"] and alias.startswith("nanbeige"))
        )
        rows = []
        for answer in m.answers:
            r = evaluator.check(
                alias, task, m.metadata["thinking"], answer["text"], answer["stop"] == "eog"
            )
            rows.append(r)
            answer["verdict"] = r["verdict"]
        m.metadata["checker"] = {
            "type": "final_only",
            "task": task,
            "image": IMAGE if task not in MATH else None,
        }
        m.save(out / file.name)
        summary = m.stability(*CENTER)
        details = {
            "alias": alias,
            "task": task,
            "name": file.name,
            "points": str(m.domain.count),
            "complete": m.complete,
            "results": rows,
            "anchor": m.lookup(*CENTER).get("verdict"),
            "verdict": summary.get("verdict"),
        }
        dest.write_text(json.dumps(details, indent=2) + "\n")
        print(file.name, len(rows), sum(r["verdict"] == "pass" for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("datasets", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--context")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--baselines", action="store_true")
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    ev = Evaluator(args.datasets, args.cache, args.context)
    ev.controls()
    if args.baselines:
        baselines(args.source, ev, args.out)
    else:
        maps(args.source, ev, args.out)
