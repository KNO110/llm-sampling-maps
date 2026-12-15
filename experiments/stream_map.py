"""Fresh full trajectories with an explicit numerical control for every prefix.

The saved pilot supplies the target domain and the experimental controls. Model
calls may consume only the input prompt and newly generated token histories.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sqlite3
import time
from pathlib import Path

from kv_snapshots import compare_heads
from larger_box import CASES as BOXES
from larger_box import FANOUT
from sampling_maps import Checker, LlamaCpp, MapBuilder, SamplingMap, _core
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_probe import mode_switch

CASES = {
    **{key: "targets/" + key for key in (*BOXES, *FANOUT)},
    "q4-grid129": "targets/q4-grid129",
    "q4-grid76": "targets/q4-grid76",
    "nan-ledger1024": "targets/nan-ledger1024",
    "nan-ledger2048": "targets/nan-ledger2048",
    "nan-ledger4096": "targets/nan-ledger4096",
    "nan-wide16": "temperatures/nanbeige-wide",
    "nan-window": "reconstruct/nanbeige-he129",
    "nan-he4": "holdout/he4-71",
    "nan-he37": "holdout/he37-71",
    "nan-he96": "holdout/he96-71",
    "nan-he76": "holdout/he76-71",
    "nan-he117": "holdout/he117-137",
    "nan-he154": "holdout/he154-71",
    "nan-he115": "longgrid/nanbeige-he115",
    "nan-he129": "longgrid/nanbeige-he129",
    "nan-math50": "longgrid/nanbeige-math50",
    "nan-ledger": "longgrid/nanbeige-ledger",
    "q4-window": "arch-repeat/qwen4_35b/qwen4_35b-he129",
    "q4-he76": "q4holdout/he76-137",
    "q4-he154": "q4holdout/he154-137",
}


class LabModel(LlamaCpp):
    """The modified kernels are enabled only for decode in this process."""

    def __init__(self, *args, flags, physical_rows=0, **options):
        mode_switch(0)
        if physical_rows:
            library = ctypes.CDLL("libllama.so.1")
            configure = library.lsm_kv_capacity
            configure.argtypes = [ctypes.c_int]
            configure.restype = ctypes.c_int
            configure(physical_rows)
        try:
            super().__init__(*args, **options)
            if physical_rows:
                require(configure(-1) == physical_rows, "cache size override was not applied")
                self.id["physical_kv_rows"] = physical_rows
        finally:
            if physical_rows:
                configure(0)
        self.flags = flags
        self.capacity_rows = physical_rows
        self.id["cuda_lab_flags"] = flags
        self.experimental = True

    def prepare(self, prompt, top_k, max_tokens):
        mode_switch(0)
        profile = super().prepare(prompt, top_k, max_tokens)
        if self.capacity_rows:
            require(
                profile["prompt_token_count"] + max_tokens <= self.capacity_rows,
                "KV buffer too short",
            )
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
    projected = args.case.startswith("q4-grid") or args.case in BOXES or args.case in FANOUT
    snapshot = args.case.startswith("nan-ledger") and args.case != "nan-ledger"
    if args.case in BOXES or args.case in FANOUT:
        source = args.runs / (BOXES | FANOUT)[args.case]
    elif projected:
        source = args.runs / CASES["q4-window" if args.case == "q4-grid129" else "q4-he76"]
    if snapshot:
        source = args.runs / "refledger/run"
    tree = source.with_suffix(".lsmwork")
    task = CheckpointStore.read_manifest(tree)["task"]
    limit = int(args.case.removeprefix("nan-ledger")) if snapshot else 16 if short else 16384
    if snapshot:
        require(task["max_tokens"] == 16384 and limit in (1024, 2048, 4096), "wrong long source")
        task["max_tokens"] = limit
    old = SamplingMap.open(base.with_suffix(".lsmap"))
    require(old.metadata["mode"] == "strict", "expected a strict source")
    if not old.complete:
        require(
            args.reference
            or (args.flags < 0 and args.width == 1 and not args.slots and not args.guarded),
            "first obtain a full singleton run for the partial target",
        )
    require(
        task["max_tokens"] == old.metadata["max_tokens"] == limit and task["top_k"] == 20,
        "different target",
    )
    require(task["seed"] == old.metadata["seed"], "different seed")
    require(
        args.flags < 0
        or not q4
        or (args.hybrid and 1 <= args.width <= (24 if args.pool_rows else 8)),
        "use an explicit whole-state profile for the hybrid model",
    )
    require(
        not args.hybrid or (q4 and args.flags >= 0 and not args.reclaim and not args.compact),
        "invalid hybrid configuration",
    )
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
    physical_rows = 0
    if args.pool_rows:
        require(q4 and args.hybrid and args.width >= 2, "wrong unified KV profile")
        options["pool_rows"] = args.pool_rows
    if args.compact or args.reclaim:
        require(
            args.flags >= 0 and args.width > 1, "compact allocation requires the stream lab profile"
        )
    if args.reclaim:
        options["reuse_prompt_slot"] = True
    if args.compact:
        required = old.metadata["profile"]["prompt_token_count"] + task["max_tokens"]
        physical_rows = (required + 255) // 256 * 256
    if args.initial_rows:
        require(
            args.preset in ("adaptive", "shared") and args.reclaim and not args.compact,
            "growth requires the reclaimed adaptive API",
        )
        physical_rows = args.initial_rows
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
    if args.preset:
        from sampling_maps import CudaTree

        require(
            args.width > 1
            and args.guarded
            and not args.slots
            and not args.fork_mib
            and ((args.preset in ("qwen4", "qwen4-wide")) == q4),
            "wrong preset for this trial",
        )
        growth = {"grow_cache": True, "growth_mib": args.growth_mib} if args.initial_rows else {}
        if args.deferred_mib:
            growth["deferred_mib"] = args.deferred_mib
        engine = CudaTree(
            model_path,
            kernel=args.preset,
            context=options["context"],
            kv=options["kv"],
            parallel=args.width,
            stream_width=args.microbatch,
            reuse_prompt_slot=args.reclaim,
            physical_kv_rows=physical_rows or None,
            shortlist=args.shortlist,
            pool_rows=args.pool_rows,
            **growth,
        )
        require(engine.id["cuda_lab_flags"] == args.flags, "preset changed")
    elif args.flags >= 0:
        engine = LabModel(model_path, flags=args.flags, physical_rows=physical_rows, **options)
    else:
        engine = LlamaCpp(model_path, **options)
    loaded = time.perf_counter()
    if args.hybrid:
        engine.id["hybrid_streams"] = True
    if args.fork_mib:
        require(q4 and args.width == 1 and not args.slots, "unsupported host storage policy")
        engine.engine.configure_forks(args.fork_mib)
        engine.retain_branch = engine.engine.retain_branch
        engine.id["fork_mib"] = args.fork_mib
        engine.experimental = True
    if args.shortlist and not args.preset:
        require(
            args.flags >= 0 and args.guarded, "shortlist requires the experimental guarded adapter"
        )
        engine.engine.enable_shortlist()
        engine.id["shortlist"] = True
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
        thinking=True if projected else old.metadata.get("thinking"),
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
    original_labels = restored.compare(old, allow_different_profiles=True)
    match = original_labels
    prior = None
    heads = None
    if tree:
        heads = compare_heads(tree, checkpoint, max_depth=limit if snapshot else None)
    target = old
    if args.reference:
        ref = SamplingMap.open(args.reference / "run.lsmap")
        require(ref.complete and ref.metadata["mode"] == "strict", "wrong reference")
        for field in ("prompt_sha256", "draws_sha256", "seed", "top_k", "max_tokens"):
            require(ref.metadata[field] == old.metadata[field], "different reference: " + field)
        require(
            ref.metadata["profile"]["model_sha256"] == engine.id["model_sha256"],
            "different reference weights",
        )
        prior = file_hash(args.reference / "run.lsmap")
        match = restored.compare(ref, allow_different_profiles=True)
        if old.complete:
            require(original_labels == match, "reference disagreement")
        target = ref
    agrees_with_source = (
        original_labels["different"] == "0"
        and int(original_labels["same"]) == m.domain.count - old.counts[0]
    )
    labels_equal = (
        target.complete
        and m.complete
        and agrees_with_source
        and str(m.domain.count) == match["same"]
    )
    if short:
        labels_equal = (
            labels_equal and match["verdict_different"] == "0" and match["graded"] == match["same"]
        )
    head_equal = bool(
        heads
        and m.complete
        and target.complete
        and heads["prefixes"] == stats["nodes"] == target.metadata["stats"]["nodes"]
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
        "control_complete": old.complete,
        "projected_reference": projected,
        "projected_heads": old.metadata["stats"]["nodes"] if projected else None,
        "excluded_heads": old.metadata["stats"]["off_domain"] if projected else 0,
        "control_labels": original_labels,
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
        "process_peak_rss": stats.get("process_peak_rss"),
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
        if target.complete:
            require(labels_equal and (not tree or head_equal), "singleton control disagrees")
        else:
            require(
                agrees_with_source
                and heads
                and heads["reference_only"] == row["excluded_heads"]
                and heads["different_heads"] == 0
                and heads["prefixes"] == old.metadata["stats"]["nodes"],
                "strict extension changed the previously resolved part",
            )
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
    p.add_argument("--compact", action="store_true")
    p.add_argument("--reclaim", action="store_true")
    p.add_argument("--shortlist", action="store_true")
    p.add_argument("--preset", choices=("adaptive", "shared", "qwen4", "qwen4-wide"))
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--fork-mib", type=int, default=0)
    p.add_argument("--pool-rows", type=int, default=0)
    p.add_argument("--initial-rows", type=int)
    p.add_argument("--growth-mib", type=int, default=0)
    p.add_argument("--deferred-mib", type=int, default=0)
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--slots", type=int, default=0)
    p.add_argument("--seconds", type=int, default=1200)
    p.add_argument("--until", type=int, required=True)
    trial(p.parse_args())
