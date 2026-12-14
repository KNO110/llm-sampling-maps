"""Short native comparisons including a separate zero and high temperatures."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Checker, Domain, LlamaCpp, MapBuilder, _core
from sampling_maps.cli import config_file
from sampling_maps.domain import value
from sampling_maps.storage import require


def cases():
    yield "zero", Domain(0, (value(1), 1), (0, 1)), (0, 0.95, 0)
    yield (
        "mixed",
        Domain([0, 0.01, 0.03125, 0.125, 0.25, 0.5, 1, 1.5, 2, 4], [0.9, 0.95, 1], [0, 0.05, 0.1]),
        (0, 0.95, 0),
    )
    yield "wide", Domain((0.03125, 4), (0.9, 1), (0, 0.1)), (1, 0.95, 0.05)


def run(model, out, until):
    if time.time() > until - 380:
        raise TimeoutError("not enough time for the planned check")
    task = config_file(Path(__file__).resolve().parents[1] / "examples" / "nanbeige.toml")
    prompt = task["generation"]["prompt"]
    for fn in (lambda: _core.calibrate(False), lambda: _core.calibrate(True), _core.calibrate_tail):
        print(fn(), flush=True)
    engine = LlamaCpp(model, context=3072)
    engine.reference(prompt, 42, 20, 16, (1, 0.95, 0.05))
    out.mkdir(exist_ok=False, parents=True)
    with (out / "summary.jsonl").open("x") as f:
        for name, domain, anchor in cases():
            b = MapBuilder(
                engine, domain, checker=Checker(**task["checker"]), strategy="progressive"
            )
            start = time.perf_counter()
            m = b.build(
                prompt,
                42,
                20,
                16,
                max_nodes=None,
                max_seconds=240,
                checkpoint=out / (name + ".lsmwork"),
                anchor=anchor,
            )
            seconds = time.perf_counter() - start
            m.metadata["example"] = {"alias": "nanbeige", "task": "notebooks"}
            m.save(out / ("nanbeige-" + name + ".lsmap"))
            if name == "zero":
                require(m.complete and len(m.answers) == 1, "greedy must be constant")
            points = [anchor]
            for t in (0.0, 0.01, 0.03125, 0.125, 0.25, 0.5, 1, 1.5, 2, 4):
                try:
                    domain.index(t, 0.95, 0)
                except ValueError:
                    continue
                points.extend([(t, 0.9, 0), (t, 1.0, 0.1)])
            if name == "zero":
                points.extend([(0.0, value(1), 1), (0.0, 1.0, 0)])
            hits = skipped = 0
            for point in sorted(set(points)):
                a = m.lookup(*point)
                if a["status"] != "known":
                    skipped += 1
                    continue
                ids, _ = engine.reference(prompt, 42, 20, 16, point)
                require(
                    a["ids"] == list(ids) and engine.eog(ids[-1]) == (a["stop"] == "eog"),
                    "native mismatch",
                )
                hits += 1
            r = m.summary()
            info = {
                "kind": name,
                "domain": domain.spec(),
                "elapsed_s": seconds,
                "reference_checks": hits,
                "unresolved_probes": skipped,
                "complete": m.complete,
                "settings": r["points"],
                "unknown": r["unknown"],
                "nodes": r["stats"]["nodes"],
                "reason": r["stats"]["reason"],
                "regions": r["regions"],
                "answers": len(m.answers),
                "verdicts": {
                    k: str(
                        sum(m.counts[j] for j, a in enumerate(m.answers, 1) if a["verdict"] == k)
                    )
                    for k in ("pass", "fail")
                },
            }
            print(json.dumps(info), file=f, flush=True)
            print(name, len(m.answers), hits, skipped, round(seconds, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--until", type=int, required=True)
    args = p.parse_args()
    run(args.model, args.out, args.until)
