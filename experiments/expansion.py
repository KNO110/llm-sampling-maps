"""Rebuild one discovered full-length window, then lift its labels to the parent domain."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, ReusedHeads, SamplingMap, _core, replay
from sampling_maps.backends import file_hash
from sampling_maps.storage import require
from thinking import CENTER, CONTEXT, render, template
from witness import FILE


def identity(a, b):
    report = a.compare(b)
    require(
        a.counts[0] == b.counts[0] and int(report["same"]) + a.counts[0] == a.domain.count,
        "known labels or unknown complement changed",
    )
    return report


def project(source, original, path, domain, expected=None):
    before = time.perf_counter()
    m = replay(source, domain, anchor=CENTER, max_regions=3000000)
    cost = time.perf_counter() - before
    for name in ("example", "template_sha256", "thinking", "thinking_opened"):
        if name in original.metadata:
            m.metadata[name] = original.metadata[name]
    if expected is not None:
        identity(m, expected)
    path.parent.mkdir(exist_ok=True, parents=True)
    m.save(path)
    summary = m.summary()
    stats = summary["stats"]
    require(
        not stats["budget_refusals"] and not stats["region_refusals"],
        "a solver limit prevented full projection",
    )
    known = 1 - m.measures().get(0, {"numeric_share": 0})["numeric_share"]
    # Also retain the exact volume when the unknown fraction is nearly one.
    from fractions import Fraction

    total = sum(
        (Fraction(info["numeric_fraction"]) for j, info in m.measures().items() if j), Fraction(0)
    )
    record = dict(
        elapsed=cost,
        numeric_share=float(total),
        numeric_exact=str(total),
        arithmetic_complement=known,
        digest=file_hash(path),
        **summary,
    )
    return m, record


def verify_anchors(old, new):
    # The source grid and the expanded domain need not have the same endpoints.
    from itertools import product

    count = 0
    for p in product(*(range(a.size) for a in old.domain.axes)):
        v = old.domain.values(p)
        original = old.lookup(*v)
        candidate = new.lookup(*v)
        if original["status"] == "known":
            require(
                candidate["status"] == "known"
                and candidate["ids"] == original["ids"]
                and candidate["stop"] == original["stop"],
                "grid answer changed",
            )
            count += 1
    return count


def offline(folder, out, stem):
    source = folder / (stem + ".lsmwork")
    original = SamplingMap.open(folder / (stem + ".lsmap"))
    require(original.domain.count <= 100000, "only use a source grid here")
    _, own = project(source, original, out / "same" / (stem + ".lsmap"), original.domain, original)
    full, wide = project(source, original, out / (stem + ".lsmap"), Domain())
    count = verify_anchors(original, full)
    require(len(original.answers) == len(full.answers), "did not reach all grid labels")
    local = full.completed_window(CENTER, shape="numeric", max_seconds=60)
    if local:
        local.save(out / (stem + "-window.lsmap"))
    return {
        "name": stem,
        "source": own,
        "full": wide,
        "checked_grid_points": count,
        "window": local.metadata["window"] if local else None,
        "storage": (source / "tree.sqlite3").stat().st_size,
    }


def generation(model, data, raw, out, until):
    _core.calibrate(False)
    _core.calibrate(True)
    old = SamplingMap.open(raw)
    window = old.completed_window(CENTER, shape="numeric", max_seconds=90)
    require(window.complete and window.metadata["window"]["optimal"], "incomplete source window")
    require(len(window.answers) == len(old.answers), "source window is missing answers")
    fmt, sha = template(model)
    prompt, _ = render(fmt, "he129", data, True)
    require(sha == old.metadata["template_sha256"], "different template")
    engine = LlamaCpp(model, context=CONTEXT)
    out.mkdir(exist_ok=True, parents=True)
    path = out / "window.lsmwork"
    budget = min(1200, int(until - time.time() - 180))
    require(budget > 0, "time exhausted")
    args = (prompt, old.metadata["seed"], 20, old.metadata["max_tokens"])

    def report(stats):
        print("progress", stats["nodes"], stats["pending"], round(stats["seconds"], 1), flush=True)

    builder = MapBuilder(engine, window.domain, thinking=True)
    start = time.perf_counter()
    limits = {"max_seconds": budget, "max_nodes": None, "progress": report}
    if path.exists():
        result = builder.resume(path, **limits)
    else:
        result = builder.build(*args, checkpoint=path, record_heads=True, anchor=CENTER, **limits)
    elapsed = time.perf_counter() - start
    result.metadata.update(example=old.metadata["example"], template_sha256=sha)
    result.save(out / FILE)
    require(result.complete, "window unfinished")
    fixed = identity(result, window)
    print("complete", len(result.answers), elapsed, flush=True)
    _, own = project(path, result, out / "same.lsmap", window.domain, result)
    _, whole = project(path, result, out / "replay.lsmap", old.domain, old)
    print("projected", whole["covered"], whole["elapsed"], flush=True)
    # Check the model-backed path on a different finite target embedded in the window.
    grid = Domain(
        *[[a.native.at(i) for i in (0, a.size // 2, a.size - 1)] for a in window.domain.axes]
    )
    start = time.perf_counter()
    with ReusedHeads(engine, path) as cache:
        got = MapBuilder(cache, grid).build(*args, max_seconds=120)
        require(got.complete and cache.misses == 0, "unexpected model request inside recorded set")
        checked = verify_anchors(got, window)
        reuse = {
            "checked": checked,
            "hits": cache.hits,
            "misses": cache.misses,
            "elapsed": time.perf_counter() - start,
            "backend": cache.stats(),
        }
    return {
        "source": old.summary(),
        "target": window.domain.spec(),
        "output": result.summary(),
        "elapsed": elapsed,
        "fixed": fixed,
        "self_replay": own,
        "global_replay": whole,
        "reuse": reuse,
        "file_size": (path / "tree.sqlite3").stat().st_size,
        "raw": file_hash(raw),
        "reconstruction": file_hash(out / FILE),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--datasets", type=Path, default=Path("datasets"))
    p.add_argument("--raw", type=Path, default=Path("runs/wide") / FILE)
    p.add_argument("--until", type=float)
    p.add_argument("--offline", type=Path)
    a = p.parse_args()
    if a.offline:
        a.out.mkdir(exist_ok=True, parents=True)
        for f in sorted(a.offline.glob("nanbeige-*.lsmwork")):
            if not (a.offline / (f.stem + ".lsmap")).exists():
                continue
            dest = a.out / (f.stem + ".json")
            if not dest.exists():
                row = offline(a.offline, a.out, f.stem)
                dest.write_text(json.dumps(row, indent=2) + "\n")
                print(f.stem, row["full"]["covered"], row["full"]["answers"], flush=True)
    else:
        if not a.until:
            p.error("provide a GPU deadline or an offline grid folder")
        row = generation(a.model, a.datasets, a.raw, a.out, a.until)
        (a.out / "report.json").write_text(json.dumps(row, indent=2) + "\n")
        print("verified", row["output"]["answers"], row["reuse"]["hits"])
