"""Prospective local-domain HumanEval study. No generation or execution of tests here."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from fractions import Fraction
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import head_checksum, progress
from sampling_maps.domain import Metric, volume
from sampling_maps.llama import model_files
from sampling_maps.storage import require
from thinking import CENTER, CONTEXT, LIMIT, render, report, template

EXCLUDE = {53, 88, 112, 115, 129, 146}
CHOSEN = [96, 37, 76, 104, 4, 154, 38, 117]
SEEDS = (71, 137)
MORE = (42, 2027, 8191, 65537, 409013, 104729)
DOMAIN = Domain((0.5995, 0.6005), (0.94995, 0.95005), (0, 0.02))
BUDGET = 300


def schedule(extended):
    def rank(i):
        return hashlib.sha256(f"lsm-code-v1/{i}".encode()).digest()

    require(sorted(set(range(164)) - EXCLUDE, key=rank)[:8] == CHOSEN, "cohort changed")
    require(DOMAIN.count == 28659590127469298, "domain changed")
    for seed in SEEDS:
        for i in CHOSEN:
            yield i, seed, "primary"
    if extended:
        for seed in MORE:
            for i in CHOSEN[:2]:
                yield i, seed, "extension"


def check_anchor(path, ids, heads):
    conn = sqlite3.connect((path / "tree.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    dg = hashlib.sha256()
    try:
        conn.execute("PRAGMA trusted_schema=OFF")
        i = 0
        for y, h in zip(ids, heads, strict=True):
            row = conn.execute("SELECT payload,digest FROM heads WHERE id=?", (i,)).fetchone()
            require(
                row and row[1] == head_checksum(i, row[0]) and row[0] == h.pack(),
                "anchor head or order differs",
            )
            dg.update(row[0])
            nxt = conn.execute("SELECT id FROM nodes WHERE parent=? AND token=?", (i, y)).fetchone()
            require(nxt, "anchor edge is missing")
            i = nxt[0]
    finally:
        conn.close()
    return dg.hexdigest()


def central_boxes(m):
    metric = Metric(m.domain, m.domain.index(*CENTER))
    rows = {}
    for fraction in (Fraction(1, 8), Fraction(1, 4), Fraction(1, 2)):
        box = metric.interior(int(fraction * metric.denominator) + 1)
        missing = 0
        for j in m.index.intersect(box):
            b = m.regions[j]
            if b[-1] == 0:
                cut = tuple((min if i % 2 else max)(box[i], b[i]) for i in range(6))
                missing += volume(cut)
        rows[str(fraction)] = {
            "complete": missing == 0,
            "points": str(volume(box)),
            "unknown": str(missing),
            "parent_share": str(m.domain.measure(box)),
        }
    return rows


def run(engine, fmt, fmt_hash, data, root, number, seed, group, alias):
    task = "he" + str(number)
    key = f"{task}-{seed}"
    checkpoint = root / (key + ".lsmwork")
    start = time.perf_counter()
    prompt, _ = render(fmt, task, data, True)
    stamp = time.perf_counter()
    ids, heads = engine.reference(prompt, seed, 20, LIMIT, CENTER)
    cost = time.perf_counter() - stamp
    direct = report(engine, prompt, ids)
    require(
        all(
            h.ids[_core.select(h.scores, u, *CENTER)] == y
            for y, h, u in zip(ids, heads, _core.draws(seed, len(ids)), strict=True)
        ),
        "native scalar mismatch",
    )
    print("anchor", key, len(ids), direct["eog"], round(cost, 3), flush=True)
    b = MapBuilder(engine, DOMAIN, strategy="progressive", thinking=True)

    def notify(stats):
        if stats["nodes"] % 5000 == 0:
            print(
                "building",
                key,
                stats["nodes"],
                stats["pending"],
                round(stats["seconds"], 1),
                flush=True,
            )

    stamp = time.perf_counter()
    if checkpoint.exists():
        spent = progress(checkpoint)["seconds"]
        m = b.resume(
            checkpoint, max_seconds=max(0, BUDGET - spent), progress=notify, max_regions=3000000
        )
    else:
        m = b.build(
            prompt,
            seed,
            20,
            LIMIT,
            anchor=CENTER,
            checkpoint=checkpoint,
            max_nodes=None,
            max_seconds=BUDGET,
            record_heads=True,
            max_regions=3000000,
            progress=notify,
        )
    construction = time.perf_counter() - stamp
    m.metadata.update(example={"task": task, "alias": alias}, template_sha256=fmt_hash)
    path = root / (key + ".lsmap")
    stamp = time.perf_counter()
    m.save(path)
    write_s = time.perf_counter() - stamp
    m = SamplingMap.open(path)
    a = m.lookup(*CENTER)
    require(
        a["status"] == "known" and list(ids) == a["ids"] and direct["eog"] == (a["stop"] == "eog"),
        "different native sequence or stop",
    )
    scores = check_anchor(checkpoint, ids, heads)
    mass = m.measures()
    numeric = sum((Fraction(v["numeric_fraction"]) for j, v in mass.items() if j), Fraction(0))
    stats = m.metadata["stats"]
    token = m.stability(*CENTER)["token"]
    require(token["status"] in ("exact", "unchanged"), "incomplete token evidence")
    row = {
        "name": key,
        "group": group,
        "index": number,
        "seed": seed,
        "alias": alias,
        "model_sha256": engine.id["model_sha256"],
        "template_sha256": fmt_hash,
        "direct": direct,
        "direct_s": cost,
        "checked_heads": len(ids),
        "head_digest": scores,
        "complete": m.complete,
        "unknown": str(m.counts[0]),
        "points": str(m.domain.count),
        "answers": len(m.answers),
        "regions": len(m.regions),
        "nodes": stats["nodes"],
        "reason": stats["reason"],
        "map_s": construction,
        "write_s": write_s,
        "construction_s": stats["seconds"],
        "map_bytes": path.stat().st_size,
        "digest": file_hash(path),
        "work_bytes": (checkpoint / "tree.sqlite3").stat().st_size,
        "numeric_share": str(numeric),
        "boxes": central_boxes(m),
        "prompt_digest": m.metadata["prompt_sha256"],
        "token": token["upper_exact"],
        "token_first": token["first_difference"],
        "peak_rss": stats["peak_rss"],
        "backend": stats["last_backend"],
        "split_s": stats["split_s"],
        "attempts": stats["attempts"],
    }
    row["wall_s"] = time.perf_counter() - start
    return row


def main(args):
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "datasets.json").read_text()
    )
    require(
        file_hash(args.data / "humaneval.parquet") == spec["humaneval"]["sha256"], "wrong dataset"
    )
    require(args.until > time.time(), "expired allocation")
    args.out.mkdir(exist_ok=True, parents=True)
    file = args.out / "summary.jsonl"
    observed = (
        {r["name"] for r in map(json.loads, file.read_text().splitlines())}
        if file.exists()
        else set()
    )
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "models.json").read_text()
    )[args.alias]
    model = model_files(
        args.model or Path("models") / (args.alias if "shards" in spec else args.alias + ".gguf")
    )[0]
    fmt, digest = template(model)
    _core.calibrate(False)
    _core.calibrate(True)
    engine = LlamaCpp(
        model, context=CONTEXT, kv=args.kv, gpu_layers=args.layers, profile=args.profile
    )
    require(engine.id["model_sha256"] == spec["sha"], "model digest differs")
    if file.exists():
        require(
            all(
                r.get("alias") == args.alias for r in map(json.loads, file.read_text().splitlines())
            ),
            "use a separate folder for each model",
        )
    engine.reference("One, two,", 35183, 20, 8, CENTER)
    (args.out / "profile.json").write_text(json.dumps(engine.id, indent=2))
    with file.open("a") as sink:
        for i, seed, cohort in schedule(args.extended):
            if time.time() > args.until - 540:
                print("allocation boundary", flush=True)
                break
            key = f"he{i}-{seed}"
            if key in observed:
                continue
            try:
                result = run(engine, fmt, digest, args.data, args.out, i, seed, cohort, args.alias)
            except Exception as e:
                print(
                    json.dumps(
                        {
                            "name": key,
                            "alias": args.alias,
                            "group": cohort,
                            "index": i,
                            "seed": seed,
                            "error": type(e).__name__,
                        }
                    ),
                    file=sink,
                    flush=True,
                )
                raise
            print(json.dumps(result, separators=(",", ":")), file=sink, flush=True)
            print(
                "done",
                key,
                result["nodes"],
                result["complete"],
                result["answers"],
                round(result["wall_s"], 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--alias", choices=("nanbeige", "qwen4_35b"), default="nanbeige")
    p.add_argument("--model", type=Path)
    p.add_argument("--profile", default="llama-b13171")
    p.add_argument("--kv", default="q4_0")
    p.add_argument("--layers", type=int, default=99)
    p.add_argument("--data", type=Path, default=Path("datasets"))
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--extended", action="store_true")
    main(p.parse_args())
