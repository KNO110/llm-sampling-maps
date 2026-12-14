"""Long-context tasks with the GGUF's own chat template. Keep the token traces private."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import pyarrow.parquet as pq
from sampling_maps import LlamaCpp
from sampling_maps.backends import file_hash
from sampling_maps.thinking import template_environment, thinking_opened

CENTER = (0.6, 0.95, 0.0)
SEED = 42
LIMIT = 16384
CONTEXT = 18432
TASKS = ("he129", "math9", "schedule", "he115", "math50", "ledger")
SYSTEM_CODE = "Solve the full programming task. Give a brief complexity justification and a complete Python 3 implementation inside a single Markdown code block. The evaluation calls the requested functions. Use only the standard library."
CUSTOM = {
    "schedule": """Implement schedule(jobs). Input is a list of up to 100000 triples (start, end, value) with integer endpoints 0 <= start < end <= 10**12 and signed integer values of absolute value <= 10**9. Choose a subset of nonoverlapping half-open intervals with maximum sum of values, allowing the empty set. Among all maximizers minimize the number of chosen jobs. Return a tuple (best_sum, minimum_count, ways) where ways counts the distinct subsets attaining both objectives modulo 1000000007. Jobs with identical input triples but different list indices are distinct. Adjacent intervals are compatible. Avoid recursion proportional to the input length. The required complexity is O(n log n) time and O(n) additional memory. For example, schedule([(0,2,5),(2,4,5),(0,4,10),(0,4,10)]) must return (10,1,2).""",
    "ledger": """Write the function ledger(n, operations). An array of n signed integers initially contains zeros. A version is an immutable complete array. Version zero is the initial one. Each operation is a tuple. ('add', base, left, right, delta) appends a new version derived from version base by adding delta throughout [left, right). Previous versions remain unchanged and only add operations allocate a version ID. ('sum', version, left, right) asks for that version's range sum. ('diff', a, b, left, right) asks for the range sum of version b minus the range sum of version a. Return the list of query answers in order. All references are valid. 1 <= n <= 10**9, 0 <= left <= right <= n, -10**9 <= delta <= 10**9. There can be 30000 operations and many forks from old versions. Cover empty ranges and overlapping updates. Use O(log n) worst-case work and additional space per operation or better, without materializing an array of length n or copying a whole version. Example: ledger(5,[('add',0,1,4,2),('add',1,3,5,-1),('add',0,0,1,7),('sum',1,0,5),('sum',2,2,5),('diff',2,3,0,5)]) returns [6,2,3].""",
}


def content(task, data):
    if task in CUSTOM:
        return SYSTEM_CODE, CUSTOM[task], None
    if task.startswith("he"):
        row = pq.read_table(data / "humaneval.parquet").to_pylist()[int(task[2:])]
        return SYSTEM_CODE, row["prompt"], None
    if task.startswith("math"):
        row = json.loads((data / "math500.jsonl").read_text().splitlines()[int(task[4:])])
        if str(row["level"]) != "5":
            raise ValueError("expected a level 5 item")
        return (
            "Solve this math problem rigorously. After the solution give one separate final line beginning with #### followed by the integer result.",
            row["problem"],
            int(row["answer"]),
        )
    raise KeyError(task)


def template_source(path):
    with path.open("rb") as f:
        raw = f.read(20000000)
    i = raw.index(b"tokenizer.chat_template") + len(b"tokenizer.chat_template")
    kind, n = struct.unpack_from("<IQ", raw, i)
    if kind != 8 or n > 100000:
        raise ValueError("missing string template")
    src = raw[i + 12 : i + 12 + n]
    if len(src) != n:
        raise ValueError("truncated chat template")
    return src.decode("utf8")


def template(path):
    src = template_source(path)
    return template_environment(src), hashlib.sha256(src.encode()).hexdigest()


def render(fmt, task, data, thinking=True):
    system, user, answer = content(task, data)
    result = fmt.render(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        tools=None,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    if not (
        result.rstrip().endswith(("<think>", "<|im_start|>assistant"))
        if thinking
        else result.rstrip().endswith("</think>")
    ):
        raise ValueError("unexpected template suffix")
    return result, answer


def split_text(prompt, text):
    if thinking_opened(prompt) or text.lstrip().startswith("<think>"):
        if "</think>" not in text:
            return False, None
        return True, text.split("</think>", 1)[1].strip()
    return False, text.strip()


def report(engine, prompt, ids):
    text = engine.decode(ids)
    closed, final = split_text(prompt, text)
    before = None
    if closed:
        lo, hi = 0, len(ids)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if "</think>" in engine.decode(ids[:mid]):
                hi = mid
            else:
                lo = mid
        before = hi
    return {
        "tokens": len(ids),
        "eog": engine.eog(ids[-1]),
        "closed": closed,
        "through_close": before,
        "final_chars": None if final is None else len(final),
        "sequence": hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
        "final_sha": None if not final else hashlib.sha256(final.encode()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--aliases", nargs="+", default=["nanbeige"])
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--limit", type=int, default=LIMIT)
    p.add_argument("--context", type=int, default=CONTEXT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no-thinking", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "summary.jsonl").open("x") as f:
        for name in args.aliases:
            path = args.models / (name + ".gguf")
            fmt, digest = template(path)
            engine = LlamaCpp(path, context=args.context)
            (args.out / (name + "-profile.json")).write_text(json.dumps(engine.id, indent=2))
            engine.reference("One, two,", 35183, 20, 8, CENTER)
            for task in args.tasks:
                prompt, _ = render(fmt, task, args.data, not args.no_thinking)
                begin = time.perf_counter()
                ids, heads = engine.reference(prompt, args.seed, 20, args.limit, CENTER)
                seconds = time.perf_counter() - begin
                r = report(engine, prompt, ids)
                info = dict(
                    alias=name,
                    task=task,
                    template=digest,
                    seed=args.seed,
                    limit=args.limit,
                    enabled=not args.no_thinking,
                    prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),
                    seconds=seconds,
                    **r,
                )
                dest = args.out / f"{name}-{task}.bin"
                with dest.open("wb") as s:
                    for token, h in zip(ids, heads):
                        s.write(struct.pack("<I", token))
                        s.write(h.pack())
                info["trace"] = file_hash(dest)
                print(json.dumps(info), file=f, flush=True)
                print(
                    name,
                    task,
                    r["tokens"],
                    r["eog"],
                    r["through_close"],
                    round(seconds, 2),
                    flush=True,
                )
            del engine


if __name__ == "__main__":
    main()
