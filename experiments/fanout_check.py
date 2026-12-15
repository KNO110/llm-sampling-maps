"""Extend the HumanEval/38 box using a new tree and an independent warm control."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

from kv_snapshots import compare_heads
from sampling_maps import LlamaCpp, MapBuilder, ReusedHeads, SamplingMap, _core
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require


def build(a):
    source = Path("runs/refbox38")
    target_file = Path("runs/targets/nan-fan38.lsmap")
    target = SamplingMap.open(target_file)
    task = CheckpointStore.read_manifest(source / "run.lsmwork")["task"]
    require(
        target.metadata["prompt_sha256"]
        == SamplingMap.open(source / "run.lsmap").metadata["prompt_sha256"],
        "different input",
    )
    require(task["max_tokens"] == 16384 and task["seed"] == 137, "unexpected profile")
    fast = a.method == "tree"
    a.out.mkdir(exist_ok=a.resume, parents=True)
    dest = a.out / "run.lsmap"
    work = a.out / "run.lsmwork"
    previous = None
    if a.resume:
        previous = json.loads((a.out / "coverage.json").read_bytes())
        require(
            previous["method"] == a.method
            and not previous["complete"]
            and previous["digest"] == file_hash(dest),
            "expected the unmodified partial export",
        )
        require(not (a.out / "first.lsmap").exists(), "continuation was already attempted")
        shutil.copyfile(dest, a.out / "first.lsmap")
        shutil.copyfile(a.out / "coverage.json", a.out / "first.json")
    start = time.perf_counter()
    _core.calibrate(False)
    _core.calibrate(True)
    if fast:
        from sampling_maps import CudaTree

        model = CudaTree(
            "models/nanbeige.gguf",
            kernel="shared",
            context=18432,
            parallel=a.width,
            stream_width=min(64, a.width),
            reuse_prompt_slot=True,
            physical_kv_rows=a.rows,
            grow_cache=True,
            growth_mib=14336,
            deferred_mib=15360,
            shortlist=True,
        )
    else:
        model = LlamaCpp("models/nanbeige.gguf", context=18432)
    model.reference(task["prompt"], task["seed"], 20, 16, task["anchor"])
    options = (
        {"mode": "fast", "strategy": "frontier"} if fast else {"mode": "strict", "strategy": "dfs"}
    )
    adapter = nullcontext(model) if fast else ReusedHeads(model, source / "run.lsmwork")
    with adapter as engine:
        builder = MapBuilder(engine, target.domain, thinking=True, **options)
        limit = min(a.seconds, a.until - time.time() - 45)
        require(limit >= 15, "insufficient time for the measurement and export")
        begin = time.perf_counter()
        m = builder.build(
            task["prompt"],
            task["seed"],
            20,
            16384,
            checkpoint=work,
            anchor=task["anchor"],
            record_heads=True,
            max_seconds=limit,
            resume=a.resume,
        )
        m.save(dest)
        saved = time.perf_counter()
        restored = SamplingMap.open(dest)
        end = time.perf_counter()
        hits = 0 if fast else engine.hits
        misses = m.metadata["stats"]["nodes"] if fast else engine.misses
        if previous and not fast:
            hits += previous["hits"]
            misses += previous["misses"]
    require(
        m.domain.spec() == target.domain.spec() and restored.counts == m.counts,
        "different exported domain",
    )
    stats = m.metadata["stats"]
    require(hits + misses == stats["nodes"], "inconsistent prefix accounting")
    info = {
        "method": a.method,
        "digest": file_hash(dest),
        "input": file_hash(target_file),
        "reuse_source": None if fast else file_hash(source / "run.lsmap"),
        "profile": model.id,
        "prefixes": stats["nodes"],
        "hits": hits,
        "misses": misses,
        "complete": m.complete,
        "reason": stats["reason"],
        "points": str(m.domain.count),
        "unknown": str(m.counts[0]),
        "answers": len(m.answers),
        "ended": sum(x["stop"] == "eog" for x in m.answers),
        "peak_width": max(stats["depths"].values(), default=0),
        "regions": len(m.regions),
        "map_s": saved - begin,
        "total_s": end - start,
        "backend": stats["last_backend"],
    }
    if previous:
        info["first"] = previous["digest"]
        info["map_s"] += previous["map_s"]
        info["total_s"] += previous["total_s"]
        info["restored_prefixes"] = previous["prefixes"]
        info["first_backend"] = previous["backend"]
    report = a.out / "coverage.json"
    report.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(
        a.method, stats["nodes"], len(m.answers), m.complete, m.counts[0], saved - begin, flush=True
    )
    if not fast and a.other and (a.other / "run.lsmap").is_file():
        other = SamplingMap.open(a.other / "run.lsmap")
        info["other"] = file_hash(a.other / "run.lsmap")
        info["comparison"] = m.compare(other, allow_different_profiles=True)
        info["heads"] = compare_heads(work, a.other / "run.lsmwork")
        report.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        print(info["comparison"], info["heads"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=("tree", "extend"))
    p.add_argument("out", type=Path)
    p.add_argument("--other", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--width", type=int, default=112)
    p.add_argument("--rows", type=int, default=2816)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--until", type=int, required=True)
    build(p.parse_args())
