"""Long exact maps. No cap on visited prefixes. Never run candidate code here."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from fractions import Fraction
from pathlib import Path

from sampling_maps import Checker, Domain, LlamaCpp, MapBuilder, _core
from sampling_maps.backends import file_hash
from sampling_maps.domain import Metric
from sampling_maps.thinking import thinking_opened
from thinking import CENTER, CONTEXT, TASKS, render, report, split_text, template


def challenge(d, ref, scale):
    metric = Metric(d, d.index(*CENTER))
    r = Fraction(ref["compact"]["token"]["upper_exact"])
    numerator = r * metric.denominator * scale
    window = metric.interior(math.floor(numerator) + 1)
    return Domain(
        *[
            (a.native.at(window[2 * i]), a.native.at(window[2 * i + 1] - 1))
            for i, a in enumerate(d.axes)
        ]
    )


def choose_domain(kind, scan):
    if kind == "progressive":
        return Domain()
    if kind == "local":
        return challenge(Domain(), scan, Fraction(5, 4))
    if kind == "grid":
        return Domain([0.55, 0.6, 0.65], [0.93, 0.95, 0.97], [0.0, 0.01, 0.03])
    if kind == "paired":
        return Domain([0.59, 0.6, 0.61], [0.945, 0.95, 0.955], [0.0, 0.005, 0.01])
    raise ValueError(kind)


def raw_token_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def analyze(engine, m, prompt, answer, ref):
    obs = []
    outputs = set()
    for a in m.answers:
        r = report(engine, prompt, a["ids"])
        if r["final_sha"]:
            outputs.add(r["final_sha"])
        _, text = split_text(prompt, a["text"])
        verdict = None
        if answer is not None:
            verdict = Checker("gsm8k", answer)(text) if r["eog"] and text else "ungraded"
            a["verdict"] = verdict
        obs.append(
            {
                "n": r["tokens"],
                "through_close": r["through_close"],
                "eog": r["eog"],
                "grade": verdict,
                "final_chars": r["final_chars"],
            }
        )
    result = m.lookup(*CENTER)
    if result["status"] == "known" and raw_token_hash(result["ids"]) != ref["sequence"]:
        raise RuntimeError("anchor differs from independent native run")
    return {
        "answers": len(obs),
        "closed": sum(t["through_close"] is not None for t in obs),
        "finished": sum(t["eog"] and t["through_close"] is not None for t in obs),
        "distinct_finals": len(outputs),
        "passing": sum(t["grade"] == "pass" for t in obs) if answer is not None else None,
        "known_anchor": result["status"] == "known",
        "leaves": obs,
    }


def trial(
    engine,
    alias,
    fmt,
    task,
    ref,
    trace,
    scan,
    folder,
    data,
    kind,
    seconds,
    resume=False,
    check_more=False,
):
    key = f"{alias}-{task}"
    prompt, target = render(fmt, task, data, ref["enabled"])
    if (
        hashlib.sha256(prompt.encode()).hexdigest() != ref["prompt_sha"]
        or file_hash(trace) != ref["trace"]
    ):
        raise ValueError("prompt or trace changed")
    d = choose_domain(kind, scan)
    strategy = "progressive" if kind in ("progressive", "local") else "dfs"
    b = MapBuilder(engine, d, strategy=strategy)
    native = trace.read_bytes()
    check_count = 0
    tracking = not resume

    def audit(prefix, h):
        nonlocal check_count, tracking
        if not tracking:
            return
        j = len(prefix)
        if j > check_count or j >= ref["tokens"]:
            tracking = False
            return
        # The first uninterrupted chain of a progressive traversal follows CENTER.
        if j and struct.unpack_from("<I", native, 164 * (j - 1))[0] != prefix[-1]:
            tracking = False
            return
        if j != check_count:
            tracking = False
            return
        if h.pack() != native[164 * j + 4 : 164 * j + 164]:
            raise RuntimeError("native head changed")
        check_count += 1

    t = time.perf_counter()

    def progress(stats):
        print(
            "progress",
            key,
            stats["nodes"],
            stats["pending"],
            stats["regions"],
            round(time.perf_counter() - t),
            flush=True,
        )

    checkpoint = folder / (key + ".lsmwork")
    limits = {
        "max_nodes": None,
        "max_seconds": seconds,
        "max_regions": 3000000,
        "max_ram_gib": 48,
        "record_head": audit,
        "record_heads": None if resume else True,
        "progress": progress,
    }
    if resume:
        m = b.resume(checkpoint, **limits)
    else:
        m = b.build(
            prompt, ref["seed"], 20, ref["limit"], checkpoint=checkpoint, anchor=CENTER, **limits
        )
    elapsed = time.perf_counter() - t
    m.metadata["thinking"] = ref["enabled"]
    m.metadata["thinking_opened"] = thinking_opened(prompt)
    m.metadata["template_sha256"] = ref["template"]
    m.metadata["example"] = {"alias": alias, "task": task}
    result = analyze(engine, m, prompt, target, ref)
    m.save(folder / (key + ".lsmap"))
    region = m.completed_window(CENTER)
    window = None
    if region is not None:
        region.save(folder / (key + "-window.lsmap"))
        bounds = region.metadata["window"]
        window = {
            "points": str(region.domain.count),
            "answers": len(region.answers),
            "regions": len(region.regions),
            "domain": region.domain.spec(),
            "first_unknown": bounds["first_unknown"],
        }
    checks = 0
    checked = []
    if check_more and region is not None:
        for i in sorted({len(region.answers), 1}):
            a = region.answers[i - 1]
            if raw_token_hash(a["ids"]) == ref["sequence"]:
                continue
            r = next(r for r in region.regions if r[-1] == i)
            point = region.domain.values(r[:6:2])
            ids, _ = engine.reference(prompt, ref["seed"], 20, ref["limit"], point)
            if list(ids) != a["ids"]:
                raise RuntimeError("direct alternative mismatch")
            checks += 1
            checked.append(point)
    stats = m.metadata["stats"]
    return dict(
        alias=alias,
        task=task,
        enabled=ref["enabled"],
        kind=kind,
        limit=ref["limit"],
        seed=ref["seed"],
        area=d.spec(),
        points=str(d.count),
        covered=str(d.count - m.counts[0]),
        unknown=str(m.counts[0]),
        complete=m.complete,
        nodes=stats["nodes"],
        pending=stats["pending"],
        reason=stats["reason"],
        elapsed_s=elapsed,
        total_s=stats["seconds"],
        split_s=stats["split_s"],
        backend=stats["last_backend"],
        peak_rss=stats["peak_rss"],
        regions=len(m.regions),
        recorded_heads=bool(
            json.loads((checkpoint / "manifest.json").read_text()).get("record_heads")
        ),
        window=window,
        checked_heads=check_count,
        extra_checks=checks,
        checked_points=checked,
        **result,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("scan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--aliases", nargs="+", default=["nanbeige"])
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--kind", choices=["grid", "local", "progressive", "paired"], required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-more", action="store_true")
    p.add_argument("--until", type=int)
    p.add_argument("--context", type=int, default=CONTEXT)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    refs = {
        (r["alias"], r["task"]): r
        for r in map(json.loads, (args.baseline / "summary.jsonl").read_text().splitlines())
    }
    scans = {
        (r["alias"], r["task"]): r for r in map(json.loads, args.scan.read_text().splitlines())
    }
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    out = args.out / "summary.jsonl"
    with out.open("a") as f:
        for name in args.aliases:
            path = args.models / (name + ".gguf")
            fmt, digest = template(path)
            engine = LlamaCpp(path, context=args.context)
            for task in args.tasks:
                key = (name, task)
                rec = refs[key]
                if digest != rec["template"]:
                    raise ValueError("template mismatch")
                dest = args.out / (name + "-" + task + ".lsmwork")
                if dest.exists() and not args.resume:
                    print("already exists", name, task, flush=True)
                    continue
                budget = (
                    args.seconds
                    if not args.until
                    else min(args.seconds, int(args.until - time.time() - 180))
                )
                if budget <= 0:
                    return
                r = trial(
                    engine,
                    name,
                    fmt,
                    task,
                    rec,
                    args.baseline / f"{name}-{task}.bin",
                    scans[key],
                    args.out,
                    args.data,
                    args.kind,
                    budget,
                    args.resume,
                    args.check_more,
                )
                print(json.dumps(r), file=f, flush=True)
                print(
                    "case",
                    name,
                    task,
                    r["nodes"],
                    r["answers"],
                    r["finished"],
                    r["reason"],
                    r["elapsed_s"],
                    flush=True,
                )
            del engine


if __name__ == "__main__":
    main()
