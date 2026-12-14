"""Fresh full trajectories with an explicit numerical control for every prefix.

The saved pilot supplies the target domain and the experimental controls. Model
calls may consume only the input prompt and newly generated token histories.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from kv_snapshots import compare_heads
from sampling_maps import Checker, LlamaCpp, MapBuilder, SamplingMap, _core
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_probe import mode_switch

CASES = {
    "nan-wide16": "temperatures/nanbeige-wide",
    "nan-window": "reconstruct/nanbeige-he129",
    "nan-he4": "holdout/he4-71",
    "nan-he37": "holdout/he37-71",
    "nan-he96": "holdout/he96-71",
    "nan-he115": "longgrid/nanbeige-he115",
    "nan-he129": "longgrid/nanbeige-he129",
    "nan-math50": "longgrid/nanbeige-math50",
    "nan-ledger": "longgrid/nanbeige-ledger",
    "q4-window": "arch-repeat/qwen4_35b/qwen4_35b-he129",
    "q4-he76": "q4holdout/he76-137",
}


class LabModel(LlamaCpp):
    """The modified kernels are enabled only for decode in this process."""

    def __init__(self, *args, flags, **options):
        mode_switch(0)
        super().__init__(*args, **options)
        self.flags = flags
        self.id["cuda_lab_flags"] = flags
        self.experimental = True

    def prepare(self, *args, **kwargs):
        mode_switch(0)
        profile = super().prepare(*args, **kwargs)
        mode_switch(self.flags)
        return profile


def reusable_heads(source):
    uri = (source / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        return bool(
            db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='heads'").fetchone()
        )


def trial(args):
    q4 = args.case.startswith("q4-")
    short = args.case == "nan-wide16"
    model_path = args.models / ("qwen4_35b" if q4 else "nanbeige.gguf")
    base = args.runs / CASES[args.case]
    source = base.with_name("window") if args.case == "nan-window" else base
    if short:
        source = base.with_name("wide")
    tree = source.with_suffix(".lsmwork")
    task = CheckpointStore.read_manifest(tree)["task"]
    old = SamplingMap.open(base.with_suffix(".lsmap"))
    require(old.complete and old.metadata["mode"] == "strict", "expected a complete reference")
    require(
        task["max_tokens"] == old.metadata["max_tokens"] == (16 if short else 16384)
        and task["top_k"] == 20,
        "different target",
    )
    require(task["seed"] == old.metadata["seed"], "different seed")
    require(args.flags < 0 or not q4, "dense CUDA experiment does not cover the hybrid model")
    if args.reference:
        tree = args.reference / "run.lsmwork"
    elif not reusable_heads(tree):
        tree = None
    options = {
        "parallel": args.width,
        "context": old.metadata["profile"]["context"],
        "kv": old.metadata["profile"]["kv"],
        "guarded_top_k": args.guarded,
        "stream_kv": args.width > 1,
        "stream_width": args.microbatch,
        "branch_slots": args.slots,
    }
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    checkpoint = out / "run.lsmwork"
    file = out / "run.lsmap"
    started = time.perf_counter()
    _core.calibrate(False)
    _core.calibrate(True)
    if short:
        _core.calibrate_tail()
    calibrated = time.perf_counter()
    engine = (
        LabModel(model_path, flags=args.flags, **options)
        if args.flags >= 0
        else LlamaCpp(model_path, **options)
    )
    loaded = time.perf_counter()
    if args.flags < 0:
        require(
            engine.id["libraries"] == old.metadata["profile"]["libraries"],
            "unexpected library change",
        )
    for field in ("model_sha256", "context", "kv", "gpu_layers", "revision", "threads"):
        require(
            engine.id[field] == old.metadata["profile"][field], "different model profile: " + field
        )
    require(args.until > time.time() + 25, "deadline too close")
    if args.warmup:
        engine.reference(task["prompt"], task["seed"], 20, 16, task["anchor"] or (0.6, 0.95, 0))
    mode = "fast" if engine.experimental or args.width > 1 else "strict"
    strategy = "frontier" if args.width > 1 else "dfs"
    checker = Checker(**old.metadata["checker"]) if short else None
    builder = MapBuilder(
        engine,
        old.domain,
        mode=mode,
        strategy=strategy,
        thinking=old.metadata.get("thinking"),
        checker=checker,
    )
    last = 0

    def progress(stats):
        nonlocal last
        if stats["nodes"] >= last + 5000:
            print(
                "building",
                args.case,
                stats["nodes"],
                round(stats["seconds"], 2),
                stats["pending"],
                flush=True,
            )
            last = stats["nodes"]

    begin = time.perf_counter()
    m = builder.build(
        task["prompt"],
        task["seed"],
        20,
        task["max_tokens"],
        max_nodes=None,
        checkpoint=checkpoint,
        anchor=task["anchor"],
        record_heads=True,
        progress=progress,
        max_seconds=min(args.seconds, args.until - time.time() - 20),
    )
    built = time.perf_counter()
    m.save(file)
    saved = time.perf_counter()
    restored = SamplingMap.open(file)
    done = time.perf_counter()
    for field in ("prompt_sha256", "draws_sha256", "max_tokens", "seed", "top_k"):
        require(restored.metadata[field] == old.metadata[field], "input mismatch: " + field)
    require(
        restored.metadata["profile"]["prompt_token_sha256"]
        == old.metadata["profile"]["prompt_token_sha256"],
        "tokenization mismatch",
    )
    stats = m.metadata["stats"]
    match = m.compare(old, allow_different_profiles=True)
    prior = None
    heads = None
    if tree:
        heads = compare_heads(tree, checkpoint)
    if args.reference:
        ref = SamplingMap.open(args.reference / "run.lsmap")
        require(ref.complete and ref.metadata["mode"] == "strict", "wrong reference")
        prior = file_hash(args.reference / "run.lsmap")
        require(m.compare(ref, allow_different_profiles=True) == match, "reference disagreement")
    labels_equal = m.complete and str(m.domain.count) == match["same"]
    if short:
        labels_equal = (
            labels_equal and match["verdict_different"] == "0" and match["graded"] == match["same"]
        )
    head_equal = bool(
        heads
        and m.complete
        and heads["prefixes"] == stats["nodes"] == old.metadata["stats"]["nodes"]
        and all(
            heads[k] == 0
            for k in (
                "trial_only",
                "reference_only",
                "different_heads",
                "different_candidate_lists",
            )
        )
    )
    row = {
        "case": args.case,
        "control": file_hash(base.with_suffix(".lsmap")),
        "reference": prior,
        "profile": engine.id,
        "mode": mode,
        "strategy": strategy,
        "flags": args.flags,
        "points": str(m.domain.count),
        "seed": task["seed"],
        "limit": task["max_tokens"],
        "warmup": args.warmup,
        "complete": m.complete,
        "reason": stats["reason"],
        "answers": len(m.answers),
        "regions": len(m.regions),
        "max_output": max((len(a["ids"]) for a in m.answers), default=0),
        "heads": heads,
        "labels": match,
        "labels_equal": labels_equal,
        "heads_equal": head_equal,
        "nodes": stats["nodes"],
        "peak_rss": stats["peak_rss"],
        "backend": engine.stats(),
        "split_s": stats["split_s"],
        "calibration_s": calibrated - started,
        "load_s": loaded - calibrated,
        "setup_s": begin - loaded,
        "build_s": built - begin,
        "write_s": saved - built,
        "read_s": done - saved,
        "map_s": saved - begin,
        "checked_map_s": done - begin,
        "total_s": done - started,
        "bytes": file.stat().st_size,
        "digest": file_hash(file),
    }
    (out / "trial.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(
        args.case,
        mode,
        "nodes",
        row["nodes"],
        "complete",
        m.complete,
        "map_s",
        round(row["map_s"], 4),
        "labels",
        match["same"],
        "heads",
        heads,
        flush=True,
    )
    if mode == "strict" and m.complete:
        require(labels_equal and (not tree or head_equal), "singleton control disagrees")
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=CASES)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--reference", type=Path)
    p.add_argument("--flags", type=int, default=-1)
    p.add_argument("--width", type=int, default=1)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--guarded", action="store_true")
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--slots", type=int, default=0)
    p.add_argument("--seconds", type=int, default=1200)
    p.add_argument("--until", type=int, required=True)
    trial(p.parse_args())
