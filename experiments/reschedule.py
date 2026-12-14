"""Resume the volume-first checkpoint with nearby prefixes kept together."""

import argparse
import json
import time
from pathlib import Path

from sampling_maps import Checker, Domain, LlamaCpp, MapBuilder, SamplingMap
from tasks import ANCHOR, chat
from tasks_external import OTHER

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--seconds", type=int, default=800)
    args = p.parse_args()
    _, user, kind, answer = OTHER[2]
    engine = LlamaCpp(args.model)
    prompt = chat("nanbeige", user, "Follow the user instructions.")
    b = MapBuilder(engine, Domain(), checker=Checker(kind, answer), strategy="volume")
    old = SamplingMap.open(args.path / "uk.lsmap")
    t = time.perf_counter()
    m = b.resume(
        args.path / "uk.lsmwork",
        max_nodes=120000,
        max_seconds=args.seconds,
        resume_order="prefix_order",
    )
    elapsed = time.perf_counter() - t
    comparison = m.compare(old)
    if comparison["different"] != "0":
        raise RuntimeError("known output changed")
    m.save(args.path / "uk-resumed.lsmap")
    points = [ANCHOR, (0.5, 0.9, 0), (1.5, 1, 0.1), (0.85, 0.96, 0.04), (0.95, 0.99, 0.02)]
    verified = 0
    for point in points:
        r = m.lookup(*point)
        if r["status"] == "known":
            ids, _ = engine.reference(prompt, 42, 20, 32, point)
            if list(ids) != r["ids"]:
                raise RuntimeError("control mismatch")
            verified += 1
    row = {
        "complete": m.complete,
        "unknown": str(m.counts[0]),
        "elapsed": elapsed,
        "verified": verified,
        "summary": m.summary(),
        "matches": comparison,
        "passing": sum(a["verdict"] == "pass" for a in m.answers),
    }
    print(m.complete, verified, elapsed, flush=True)
    (args.path / "resumed.json").write_text(json.dumps(row, indent=2) + "\n")
