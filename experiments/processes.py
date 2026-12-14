"""Independent single-sequence workers sharing one GPU. Do not modify driver settings."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import struct
import time
from pathlib import Path

from sampling_maps import LlamaCpp
from sampling_maps.backends import file_hash
from sampling_maps.resources import memory
from sampling_maps.storage import require
from thinking import CENTER, CONTEXT, render, template

COHORT = ("he129", "he115", "schedule", "math50")
N = 1024


def inputs(root, model, data):
    refs = {
        v["task"]: v
        for v in map(json.loads, (root / "summary.jsonl").read_text().splitlines())
        if v["alias"] == "nanbeige"
    }
    fmt, dg = template(model)
    result = []
    for task in COHORT:
        r = refs[task]
        prompt, _ = render(fmt, task, data, True)
        path = root / ("nanbeige-" + task + ".bin")
        require(
            r["tokens"] >= N
            and r["seed"] == 42
            and dg == r["template"]
            and hashlib.sha256(prompt.encode()).hexdigest() == r["prompt_sha"]
            and file_hash(path) == r["trace"],
            "wrong native control",
        )
        with path.open("rb") as f:
            trace = f.read(164 * N)
        result.append((task, prompt, trace))
    return result


def worker(conn, records, model):
    try:
        engine = LlamaCpp(model, context=CONTEXT)
        engine.reference(records[0][1], 42, 20, 64, CENTER)
        conn.send({"ready": True, "load": engine.load_seconds})
        while True:
            batch = conn.recv()
            if batch is None:
                break
            rows = []
            for j in batch:
                task, prompt, baseline = records[j]
                t = time.perf_counter()
                ids, heads = engine.reference(prompt, 42, 20, N, CENTER)
                seconds = time.perf_counter() - t
                token_errors = head_errors = 0
                for pos, (token, h) in enumerate(zip(ids, heads, strict=True)):
                    off = pos * 164
                    token_errors += token != struct.unpack_from("<I", baseline, off)[0]
                    head_errors += h.pack() != baseline[off + 4 : off + 164]
                rows.append(
                    {
                        "task": task,
                        "tokens": len(ids),
                        "native_s": seconds,
                        "token_mismatch": token_errors,
                        "head_mismatch": head_errors,
                    }
                )
            conn.send({"rows": rows})
    except (EOFError, BrokenPipeError):
        return
    except Exception as error:
        conn.send({"error": type(error).__name__})
        raise
    finally:
        conn.close()


def receive(conn, until):
    require(conn.poll(min(220, max(0, until - time.time() - 5))), "worker timeout")
    result = conn.recv()
    require("error" not in result, "worker exception")
    return result


def run(args, out):
    records = inputs(args.source, args.model, args.datasets)
    free, used, total = memory(allow_cli=True)
    budget = used + int(free * 0.90)
    ctx = mp.get_context("spawn")
    active = []
    pipes = []
    reserve = 0
    try:
        for i in range(4):
            previous = memory(allow_cli=True)[1]
            if previous + reserve > budget or time.time() > args.until - 180:
                break
            conn, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(child, records, args.model))
            p.start()
            child.close()
            active.append(p)
            pipes.append(conn)
            signal = receive(conn, args.until)
            after = memory(allow_cli=True)[1]
            reserve = max(reserve, after - previous)
            print(
                json.dumps(
                    {
                        "event": "load",
                        "workers": len(active),
                        "device": after,
                        "total": total,
                        "budget": budget,
                        **signal,
                    }
                ),
                file=out,
                flush=True,
            )
            require(after <= budget, "insufficient VRAM headroom")
            print("worker", i + 1, after, flush=True)
        for turn, width in enumerate((1, 2, 4, 4, 2, 1)):
            if width > len(active) or time.time() > args.until - 245:
                continue
            t = time.perf_counter()
            for j in range(width):
                pipes[j].send(list(range(j, 4, width)))
            trial = [r for c in pipes[:width] for r in receive(c, args.until)["rows"]]
            elapsed = time.perf_counter() - t
            same = all(
                r["tokens"] == N and not r["token_mismatch"] and not r["head_mismatch"]
                for r in trial
            )
            require(sorted(r["task"] for r in trial) == sorted(COHORT), "unbalanced batch")
            row = {
                "event": "trial",
                "turn": turn,
                "workers": width,
                "resident": len(active),
                "all_match": same,
                "elapsed": elapsed,
                "ids_s": sum(r["tokens"] for r in trial) / elapsed,
                "resident_device": memory(allow_cli=True)[1],
                "items": trial,
            }
            print(json.dumps(row), file=out, flush=True)
            print(
                "result", turn, width, same, round(elapsed, 3), round(row["ids_s"], 1), flush=True
            )
            if not same:
                break
    finally:
        for c in pipes:
            try:
                c.send(None)
            except (EOFError, BrokenPipeError):
                pass
            c.close()
        for p in active:
            p.join(6)
            if p.is_alive():
                p.terminate()
                p.join(5)
            if p.is_alive():
                p.kill()
                p.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--datasets", type=Path, default=Path("datasets"))
    p.add_argument("--source", type=Path, default=Path("runs/thinking"))
    p.add_argument("--until", type=int, required=True)
    a = p.parse_args()
    with a.out.open("x") as f:
        run(a, f)
