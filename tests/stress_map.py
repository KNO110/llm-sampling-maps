"""Generate a known, opaque 64³ partition to test browser and native agreement."""

import argparse
from pathlib import Path

from sampling_maps import Checker, Domain, MapBuilder, SamplingMap, Synthetic

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=64)
    args = p.parse_args()
    n = args.size
    axes = (
        [a + (b - a) * i / (n - 1) for i in range(n)]
        for a, b in [(0.5, 1.5), (0.9, 1.0), (0.0, 0.1)]
    )
    d = Domain(*axes)
    answers = [
        {"text": f"Sample {i}", "ids": [i], "stop": "eog", "verdict": "pass" if i % 2 else "fail"}
        for i in range(5)
    ]
    regions = [
        (t, t + 1, x, x + 1, y, y + 1, 1 + (t + 2 * x + 3 * y) % 5)
        for t in range(n)
        for x in range(n)
        for y in range(n)
    ]
    m = SamplingMap(
        d,
        answers,
        regions,
        {
            "mode": "strict",
            "profile": {"backend": "Synthetic stress test"},
            "seed": 42,
            "max_tokens": 1,
            "top_k": 5,
            "anchor": d.values((0, 0, 0)),
        },
    )
    m.save(args.out)
    q = SamplingMap.open(args.out)
    if q.lookup()["text"] != "Sample 0" or q.lookup(1.5, 1, 0.1)["text"] != "Sample 3":
        raise RuntimeError("incorrect stress partition")
    b = MapBuilder(
        Synthetic(4),
        Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1]),
        strategy="progressive",
        checker=Checker("contains", "Paris"),
    )
    partial = b.build("Test", max_nodes=5)
    if partial.stability()["token"]["upper_exact"] != "1/4" or partial.complete:
        raise RuntimeError("wrong prefix evidence")
    partial.save(args.out.with_name("frontier.lsmap"))
