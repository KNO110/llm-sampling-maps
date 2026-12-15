"""Reconcile both execution orders against the same independently checked tree."""

from __future__ import annotations

import argparse
import json

if __package__:
    from .throughput import ROOT, check, same_task
else:
    from throughput import ROOT, check, same_task


def load(folder, key):
    return json.loads((ROOT / folder / (key + ".json")).read_bytes())


def matched_pair(base, candidate):
    reverse_base, reverse_candidate = base + "b", candidate + "b"
    order = [base, candidate, reverse_candidate, reverse_base]
    a, b, c, d = (load("trials", k) for k in order)
    receipts = [load("verified", tag) for tag in order[1:]]
    check(len({r["digest"] for r in [a, b, c, d]}) == 4, "duplicated run")
    check(a["profile"] == d["profile"] and b["profile"] == c["profile"], "profile drift")
    check([t["mode"] for t in (a, b, c, d)] == ["strict", "fast", "fast", "strict"], "wrong order")
    check(len({r["ordered_tree"] for r in receipts}) == 1, "changed traversal")
    for r, trial in zip(receipts, [b, c, d], strict=True):
        check(
            r["trial"] == trial["digest"]
            and r["reference"] == a["digest"]
            and r["prefixes"] == trial["nodes"] == a["nodes"]
            and r["leaves"] == trial["answers"] == a["answers"]
            and r["points"] == trial["points"] == a["points"]
            and trial["complete"]
            and a["complete"]
            and same_task(a, trial),
            "wrong input or incomplete pair",
        )
    result = {
        "order": order,
        "case": a["case"],
        "prefixes": a["nodes"],
        "answers": a["answers"],
        "tree": receipts[0]["ordered_tree"],
    }
    for clock in ("map_s", "total_s"):
        result[clock] = {
            "seconds": [r[clock] for r in (a, b, c, d)],
            "forward_ratio": a[clock] / b[clock],
            "reverse_ratio": d[clock] / c[clock],
            "ratio_of_sums": (a[clock] + d[clock]) / (b[clock] + c[clock]),
        }
    return result


def study():
    return [
        matched_pair("ref4096", "speed4096"),
        matched_pair("refbox38", "dense72"),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    rows = study()
    out = ROOT / "repeats.json"
    if args.check:
        check(json.loads(out.read_bytes()) == rows, "different repeated comparisons")
    else:
        out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    for row in rows:
        print(row["case"], row["map_s"]["ratio_of_sums"], row["total_s"]["ratio_of_sums"])
