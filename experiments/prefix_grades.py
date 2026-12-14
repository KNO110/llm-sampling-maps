"""Examine exact same-verdict prefix elimination against previously completed maps."""

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from tasks import ANCHOR, HELD_OUT, integer_task


def signature(verdict):
    return verdict["status"], verdict["upper_exact"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("recovery", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    engine = LlamaCpp(a.model)
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    engine.reference("One, two,", 35183, 20, 8, ANCHOR)
    with a.out.open("x") as f:
        for line in (a.folder / "summary.jsonl").read_text().splitlines():
            item = json.loads(line)
            name, prompt, checker = integer_task(
                "nanbeige", next(t for t in HELD_OUT if t[0] == item["task"])
            )
            seed = item["seed"]
            file = f"nanbeige-{name}-{seed}-16.lsmap"
            ref = SamplingMap.open(a.folder / file)
            if not ref.complete:
                ref = SamplingMap.open(a.recovery / file)
            if not ref.complete:
                raise RuntimeError("no independent complete reference")
            baseline = ref.stability()
            b = MapBuilder(
                engine, Domain(), checker=checker, strategy="bounded_dfs", prefix_pruning=True
            )
            heads = {}
            start = time.perf_counter()
            cert = b.search(
                prompt,
                seed,
                max_tokens=16,
                max_nodes=12000,
                max_seconds=130,
                record_head=heads.setdefault,
            )
            seconds = time.perf_counter() - start
            if signature(cert["verdict"]) != signature(baseline["verdict"]):
                raise ValueError(f"verdict mismatch on {name}, {seed}")
            checks = 0
            for point in (ANCHOR, cert["verdict"]["point"]):
                if point:
                    ids, trace = engine.reference(prompt, seed, 20, 16, point)
                    if list(ids) != ref.lookup(*point)["ids"] or any(
                        heads.get(ids[:i]) != h for i, h in enumerate(trace)
                    ):
                        raise ValueError(f"reference mismatch on {name}, {seed}")
                    checks += 1
            stats = cert["summary"]["stats"]
            r = {
                "task": name,
                "seed": seed,
                "seconds": seconds,
                "checks": checks,
                "status": cert["verdict"]["status"],
                "radius": cert["verdict"]["upper_exact"],
                "reason": stats["reason"],
                "nodes": stats["nodes"],
                "pruned": stats["matching_grade_prefixes"],
                "full_nodes": ref.metadata["stats"]["nodes"],
                "grade": ref.lookup()["verdict"],
                "peak_rss": stats["peak_rss"],
            }
            print(json.dumps(r), file=f, flush=True)
            print(name, seed, r["nodes"], r["pruned"], r["status"], flush=True)
