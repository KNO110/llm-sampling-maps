"""Rebuild the complete public timing register from the checked trial data."""

from __future__ import annotations

import argparse
import json

if __package__:
    from .throughput import ROOT, report
else:
    from throughput import ROOT, report


def register():
    rows = report()["trials"]
    lines = [
        "# Timed construction trials",
        "",
        (
            "Each row links to one measured run. Times are seconds. The first clock covers building "
            "and writing the map. The second includes calibration, loading, warm-up and reopening. "
            "Device memory is the sampled peak in GiB. Points count settings in the requested domain. "
            "A single grid or box is one dependent workload."
        ),
        "",
        (
            "Ratios use the named depth-first single-sequence control. They appear only for a "
            "complete match that passed [independent verification](../benchmarks/verify_tree_pair.py). "
            "A different or incomplete trial retains its measured cost. The answer count includes "
            "histories that ended at a length limit. A dash indicates a comparison that does not apply."
        ),
        "",
        (
            "See [method and interpretation](throughput-extension.md), [negative results](negative-results.md) "
            "and [canonical traversal receipts](data/compute/verified/). "
            "Run `python benchmarks/run_table.py --check` to validate this file."
        ),
        "",
    ]
    for model, prefix in [("Nanbeige4.3-3B", "nan-"), ("Qwen4-35B-A3B", "q4-")]:
        lines += [
            f"## {model}",
            "",
            "| Workload | Run | Control or status | Points | Prefixes | Answers | Max tokens reached | Build | Ratio | Total | Ratio | GPU GiB |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        keys = sorted(rows, key=lambda k: (rows[k]["case"], rows[k]["status"] != "singleton", k))
        for key in keys:
            row = rows[key]
            if not row["case"].startswith(prefix):
                continue
            data = json.loads((ROOT / "trials" / (key + ".json")).read_bytes())
            control = row["status"]
            ratio = total = "—"
            if control == "matched":
                control = f"[{row['reference']}](data/compute/verified/{key}.json)"
                ratio = f"{row['ratio']:.3f}×"
                total = f"{row['total_ratio']:.3f}×"
            lines.append(
                f"| {row['case'].removeprefix(prefix)} | [{key}](data/compute/trials/{key}.json) "
                f"| {control} | {int(data['points']):,} | {row['nodes']:,} | {data['answers']:,} "
                f"| {data['max_output']:,} | {row['time']:.3f} | {ratio} | {row['total']:.3f} "
                f"| {total} | {row['device'] / 2**30:.2f} |"
            )
        lines.append("")
    if not all(r["case"].startswith(("nan-", "q4-")) for r in rows.values()):
        raise ValueError("unlisted model family")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = register()
    path = ROOT.parents[1] / "run-table.md"
    if args.check:
        if text != path.read_text(encoding="utf-8"):
            raise SystemExit("timing register changed")
    else:
        path.write_text(text, encoding="utf-8")
