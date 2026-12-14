"""Compare separately measured b13171 output files to original SHA-256 authenticated artifacts."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from archive import read, require, sha


def compare(original, reproduction):
    rows = []
    with ZipFile(reproduction) as z:
        for group, n in (("short", 32), ("long", 4)):
            for i in range(n):
                for method in ("box", "direct"):
                    tag = ("scan-" if method == "direct" else "repro-") + group
                    prefix = f"{tag}/case-{i}-{method}"
                    phase = (
                        tag
                        if method == "direct"
                        else (
                            "box-long"
                            if group == "long"
                            else "extended"
                            if i in (3, 4)
                            else "box-dense"
                        )
                    )
                    old, h, b = read(original, phase, i, method)
                    r = json.loads(z.read(prefix + ".json"))
                    head = z.read(prefix + ".head")
                    labels = z.read(prefix + ".labels")
                    require(sha(head) == r["header"] and sha(labels) == r["labels"], "bad checksum")
                    require(
                        all(old[k] == r[k] for k in ("seed", "prompt", "limit", "side", "mode")),
                        "protocol mismatch",
                    )
                    rows.append(
                        {
                            "group": group,
                            "i": i,
                            "method": method,
                            "head": h == head,
                            "labels": b == labels,
                            "leaves": old["leaves"] == r["leaves"],
                            "nodes": r["nodes"],
                            "unknown": str(r["unknown"]),
                            "seconds": r["generation_ms"] / 1000,
                        }
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = compare(args.original, args.new)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    for g in ("short", "long"):
        for m in ("box", "direct"):
            subset = [r for r in rows if r["group"] == g and r["method"] == m]
            print(
                g,
                m,
                len(subset),
                {
                    k: sum(r[k] for r in subset)
                    for k in ("head", "labels", "leaves", "nodes", "seconds")
                },
            )
    require(
        all(r["head"] and r["labels"] and r["leaves"] and int(r["unknown"]) == 0 for r in rows),
        "mismatch",
    )
