"""Exercise the independent Transformers head provider on a local safetensors model."""

import argparse
import json
from itertools import product
from pathlib import Path

from sampling_maps import Domain, MapBuilder, Transformers
from tasks import DEVELOPMENT, integer_task

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    engine = Transformers(args.model, device=args.device)
    d = Domain([0.5, 1, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    rows = []
    for task in DEVELOPMENT[:4]:
        name, prompt, checker = integer_task("smol", task)
        heads = {}
        b = MapBuilder(engine, d, checker=checker)
        result = b.build(prompt, seed=71, max_tokens=16, record_head=heads.setdefault)
        same = 0
        for point in product(*[[a.native.at(i) for i in range(a.size)] for a in d.axes]):
            ids, trace = engine.reference(prompt, 71, 20, 16, point)
            if list(ids) == result.lookup(*point)["ids"] and all(
                heads.get(ids[:i]) == h for i, h in enumerate(trace)
            ):
                same += 1
        if same != d.count:
            raise AssertionError("independent scalar replay mismatch")
        rows.append({"task": name, "matches": same, "summary": result.summary()})
        print(name, same, flush=True)
    args.output.write_text(
        json.dumps({"identity": engine.identity, "results": rows}, indent=2) + "\n"
    )
