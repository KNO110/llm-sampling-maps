"""Distance-first code search with a checker on a separate, isolated host.

The inference process writes only extracted final answers to a private spool.
A trusted transport can synchronize the two folders. The worker always uses
a fixed local task, image and test suite. No executable instructions, paths
or container arguments come from the request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from sampling_maps import Domain, FinalChecker, LlamaCpp, MapBuilder, _core
from sampling_maps.storage import canonical, require, sha
from sampling_maps.thinking import thinking_opened

TASK = "he129"


def recipe():
    root = Path(__file__).resolve().parent
    dg = hashlib.sha256(TASK.encode())
    for name in ("code_check.py", "deep_grade.py"):
        dg.update((root / name).read_text(encoding="utf-8").encode())
    return dg.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(canonical(obj))
    os.replace(tmp, path)


def request(text):
    item = {"suite": recipe(), "final": text}
    return {**item, "id": sha(canonical(item))}


class Mailbox:
    """One inference writer and one local worker, with atomic hand-off."""

    def __init__(self, path, *, until, timeout=90):
        self.path = path
        self.until = until
        self.timeout = timeout
        self.path.mkdir(exist_ok=True, parents=True)
        self.calls = []

    def spec(self):
        return {"kind": "separate_program_checker", "task": TASK, "recipe": recipe()}

    def __call__(self, text):
        item = request(text)
        i = item["id"]
        start = time.monotonic()
        result = self.path / (i + ".answer")
        write(self.path / "current.json", item)
        verdict = "timeout"
        while time.monotonic() - start < self.timeout and time.time() < self.until - 5:
            if result.is_file():
                reply = json.loads(result.read_bytes())
                require(
                    reply["id"] == i and reply["suite"] == item["suite"], "wrong grade identity"
                )
                verdict = reply["verdict"]
                require(verdict in ("pass", "fail", "timeout", "error"), "invalid response")
                break
            time.sleep(0.1)
        self.calls.append({"id": i, "verdict": verdict, "elapsed": time.monotonic() - start})
        print("grade", len(self.calls), verdict, round(self.calls[-1]["elapsed"], 3), flush=True)
        return verdict


class Grader:
    def __init__(self, datasets, context):
        from code_check import isolated
        from deep_grade import suite

        self.context = context
        self.fn, ref, self.test = suite(datasets)[TASK]
        for program, expected in [(ref, "pass"), ("pass", "fail")]:
            result = isolated([{"code": program, "test": self.test}], context)
            require(result == expected, "grader self-test failed")

    def grade(self, item):
        from code_check import isolated
        from deep_grade import extract_code

        require(
            isinstance(item.get("final"), str) and 0 < len(item["final"]) <= 262144,
            "invalid program size",
        )
        require(item == request(item["final"]), "invalid job or recipe")
        program = extract_code(item["final"], self.fn)
        start = time.perf_counter()
        verdict = isolated([{"code": program, "test": self.test}], self.context)
        return {
            "suite": recipe(),
            "id": item["id"],
            "verdict": verdict,
            "elapsed": time.perf_counter() - start,
            "program_sha256": sha(program.encode()),
        }


def worker(grader, folder, until):
    pending = folder / "current.json"
    while time.time() < until and not (folder / "finished.json").exists():
        if pending.is_file():
            item = json.loads(pending.read_bytes())
            require(item == request(item["final"]), "incorrect job identity")
            dest = folder / (item["id"] + ".answer")
            if not dest.is_file():
                write(dest, grader.grade(item))
        time.sleep(0.2)


def search(args):
    from thinking import CENTER, CONTEXT, LIMIT, SEED, render, template

    path = args.root
    path.mkdir(parents=True, exist_ok=False)
    spool = path / "spool"
    judge = Mailbox(spool, until=args.until)
    try:
        fmt, template_hash = template(args.model)
        prompt, _ = render(fmt, TASK, args.datasets, True)
        checker = FinalChecker(judge, enabled=True, opened=thinking_opened(prompt))
        stamp = time.perf_counter()
        _core.calibrate(False)
        _core.calibrate(True)
        calibration = time.perf_counter() - stamp
        engine = LlamaCpp(args.model, context=CONTEXT)
        budget = min(args.seconds, int(args.until - time.time() - 180))
        require(budget > 0, "insufficient time")
        builder = MapBuilder(
            engine, Domain(), thinking=True, checker=checker, strategy="progressive"
        )
        start = time.perf_counter()

        def report(stats):
            print("live", stats["nodes"], stats["pending"], round(stats["seconds"], 1), flush=True)

        answer = builder.search(
            prompt,
            SEED,
            20,
            LIMIT,
            anchor=CENTER,
            max_nodes=None,
            max_seconds=budget,
            checkpoint=path / "query.lsmwork",
            max_regions=3000000,
            record_heads=True,
            progress=report,
        )
        elapsed = time.perf_counter() - start
        m = builder.last_map
        m.metadata.update(
            example={"task": TASK, "alias": "nanbeige"}, template_sha256=template_hash
        )
        m.save(path / "search.lsmap")
        # Independent check from the answer boxes alone, ignoring any cached certificate.
        for k in ("token_certificate", "verdict_certificate"):
            m.metadata.pop(k, None)
        geometry = m.stability(*CENTER)
        row = {
            "elapsed": elapsed,
            "calibration_s": calibration,
            "model_load_s": engine.load_seconds,
            "calls": judge.calls,
            "summary": answer["summary"],
            "template": template_hash,
            "checkpoint_bytes": (path / "query.lsmwork" / "tree.sqlite3").stat().st_size,
            "token": answer["token"],
            "verdict": answer["verdict"],
            "geometric_verdict": geometry["verdict"],
        }
        write(path / "result.json", row)
        require(
            geometry["verdict"] and geometry["verdict"]["status"] == "exact",
            "verdict search left an unresolved gap",
        )
        require(
            geometry["verdict"]["upper_exact"] == answer["verdict"]["upper_exact"], "radius changed"
        )
        print("exact", answer["verdict"]["upper_exact"], elapsed, flush=True)
    finally:
        write(spool / "finished.json", {"done": True, "grades": len(judge.calls)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=("search", "grade"))
    p.add_argument("root", type=Path)
    p.add_argument("--datasets", type=Path, default=Path("datasets"))
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--context")
    p.add_argument("--until", type=float, required=True)
    p.add_argument("--seconds", type=int, default=850)
    a = p.parse_args()
    if a.role == "search":
        search(a)
    else:
        worker(Grader(a.datasets, a.context), a.root, a.until)
