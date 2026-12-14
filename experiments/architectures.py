"""Check larger and structurally different models in independent processes."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

from controls import grid
from deep_maps import trial
from sampling_maps import LlamaCpp, MapBuilder, _core
from sampling_maps.backends import file_hash
from sampling_maps.llama import model_files
from thinking import CENTER, CONTEXT, LIMIT, SEED, render, report, template
from thinking_scan import scan


def study(alias, model, data, out, deadline, kv, *, layers=99, seconds=900, profile="llama-b13171"):
    model = model_files(model)[0]
    fmt, sha = template(model)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    engine = LlamaCpp(model, context=CONTEXT, kv=kv, gpu_layers=layers, profile=profile)
    catalog = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "models.json").read_text()
    )
    if engine.id["model_sha256"] != catalog[alias]["sha"]:
        raise ValueError("unrecognized model content")
    (out / "profile.json").write_text(json.dumps(engine.id, indent=2))
    print("model", alias, engine.stats(), flush=True)
    task = "he129"
    prompt, _ = render(fmt, task, data, True)
    if prompt != engine.render_chat(render_input(task, data)[1], render_input(task, data)[0], True):
        raise ValueError("model template differs")
    # Independent small-grid control including actual rollbacks.
    d = grid(3)
    heads = {}
    short = MapBuilder(engine, d).build(prompt, SEED, 20, 16, record_head=heads.setdefault)
    if not short.complete:
        raise RuntimeError("unexpected short-budget gap")
    checks = 0
    for t, p, m in ((0.5, 0.9, 0.0), (1.0, 0.95, 0.05), (1.5, 1.0, 0.1)):
        ids, rows = engine.reference(prompt, SEED, 20, 16, (t, p, m))
        if list(ids) != short.lookup(t, p, m)["ids"] or any(
            heads[ids[:j]] != h for j, h in enumerate(rows)
        ):
            raise ValueError("short native mismatch")
        checks += 1
    print("grid", checks, short.summary()["stats"]["nodes"], flush=True)
    start = time.perf_counter()
    ids, rows = engine.reference(prompt, SEED, 20, LIMIT, CENTER)
    cost = time.perf_counter() - start
    path = out / (alias + "-" + task + ".bin")
    with path.open("wb") as stream:
        for i, h in zip(ids, rows):
            stream.write(struct.pack("<I", i) + h.pack())
    text = engine.decode(ids)
    (out / (path.name + ".text")).write_text(text)
    record = dict(
        alias=alias,
        task=task,
        enabled=True,
        limit=LIMIT,
        seed=SEED,
        template=sha,
        prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),
        trace=file_hash(path),
        seconds=cost,
        **report(engine, prompt, ids),
    )
    (out / "anchor.json").write_text(json.dumps(record, indent=2))
    print("native", alias, len(ids), record["through_close"], cost, flush=True)
    compact = scan(path, record, True)
    scan_ref = {"compact": compact}
    (out / "radius.json").write_text(json.dumps(compact, indent=2))
    if not compact["token"]["upper_exact"]:
        raise RuntimeError("no anchor change in domain")
    budget = min(seconds, int(deadline - time.time() - 180))
    if budget <= 0:
        return
    row = trial(
        engine,
        alias,
        fmt,
        task,
        record,
        path,
        scan_ref,
        out,
        data,
        "local",
        budget,
        check_more=True,
    )
    row["short_control"] = {
        "points": checks,
        "nodes": short.metadata["stats"]["nodes"],
        "answers": len(short.answers),
    }
    (out / "summary.jsonl").write_text(json.dumps(row) + "\n")
    print(
        "complete", row["complete"], row["nodes"], row["answers"], row["extra_checks"], flush=True
    )


def render_input(task, data):
    from thinking import content

    return content(task, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("alias")
    p.add_argument("models", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--kv", default="q4_0")
    p.add_argument("--layers", type=int, default=99)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--profile", default="llama-b13171")
    args = p.parse_args()
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "models.json").read_text()
    )[args.alias]
    if spec.get("status") == "historical":
        p.error("retired model is not included in new studies")
    args.out.mkdir(exist_ok=False, parents=True)
    study(
        args.alias,
        args.models / (args.alias if "shards" in spec else args.alias + ".gguf"),
        args.data,
        args.out,
        args.until,
        args.kv,
        layers=args.layers,
        seconds=args.seconds,
        profile=args.profile,
    )
