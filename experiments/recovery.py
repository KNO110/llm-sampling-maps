"""Recheck censored runs with a larger cap and explicit mid-map recovery."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Domain, LlamaCpp, MapBuilder, SamplingMap, _core
from tasks import ANCHOR, HELD_OUT, integer_task

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir()
    engine = LlamaCpp(args.model)
    _core.calibrate(False)
    _core.calibrate(True)
    with (args.output / "summary.jsonl").open("x") as out:
        for line in (args.folder / "summary.jsonl").read_text().splitlines():
            item = json.loads(line)
            if not any("limit" in r["reason"] for r in item["methods"]):
                continue
            name, prompt, checker = integer_task(
                "nanbeige", next(t for t in HELD_OUT if t[0] == item["task"])
            )
            seed = item["seed"]
            file = f"nanbeige-{name}-{seed}-16.lsmap"
            old = SamplingMap.open(args.folder / file)
            rec = {"task": name, "seed": seed, "old_unknown": str(old.counts[0])}
            if not old.complete:
                b = MapBuilder(engine, Domain(), checker=checker)
                path = args.output / (name + ".lsmwork")
                t = time.perf_counter()
                part = b.build(prompt, seed, checkpoint=path, max_nodes=2048)
                rec["partial_s"] = time.perf_counter() - t
                rec["partial_unknown"] = str(part.counts[0])
                t = time.perf_counter()
                m = b.resume(path, max_nodes=18000, max_seconds=180)
                rec["resume_s"] = time.perf_counter() - t
                rec["resumed_nodes"] = m.summary()["stats"]["nodes"]
                m.save(args.output / file)
                del b
                b = MapBuilder(engine, Domain(), checker=checker)
                clean = b.build(prompt, seed, max_nodes=18000, max_seconds=180)
                rec["vs_clean"] = m.compare(clean)
                rec["vs_old"] = m.compare(old)
                rec["vs_partial"] = m.compare(part)
                if (
                    any(rec[k]["different"] != "0" for k in ("vs_clean", "vs_old", "vs_partial"))
                    or not m.complete
                ):
                    raise RuntimeError(
                        "restart changed an established answer or row still incomplete"
                    )
            else:
                m = old
            ref = m.stability()
            b = MapBuilder(engine, Domain(), checker=checker, strategy="bounded_dfs")
            heads = {}
            t = time.perf_counter()
            cert = b.search(
                prompt, seed, max_nodes=18000, max_seconds=180, record_head=heads.setdefault
            )
            rec["search_s"] = time.perf_counter() - t
            rec["search_nodes"] = cert["summary"]["stats"]["nodes"]
            rec["status"] = cert["verdict"]["status"]
            rec["radius"] = cert["verdict"]["upper_exact"]
            if (
                rec["status"] != ref["verdict"]["status"]
                or rec["radius"] != ref["verdict"]["upper_exact"]
            ):
                raise RuntimeError("verdict radius differs")
            for point in (ANCHOR, cert["verdict"]["point"]):
                if point:
                    ids, trace = engine.reference(prompt, seed, 20, 16, point)
                    if ids != tuple(m.lookup(*point)["ids"]) or not all(
                        heads.get(ids[:i]) == h for i, h in enumerate(trace)
                    ):
                        raise RuntimeError("native replay mismatch")
            print(json.dumps(rec), file=out, flush=True)
            print(name, rec["search_nodes"], rec["status"], flush=True)
