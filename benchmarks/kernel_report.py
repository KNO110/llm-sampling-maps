"""Reduce a CUDA activity export to durations, counts and overlap without device identifiers."""

from __future__ import annotations

import argparse
import collections
import json
import sqlite3
from pathlib import Path


def union_ns(rows):
    total = 0
    last = -1
    for start, end in sorted(rows):
        if start > end:
            raise ValueError("invalid timestamps")
        total += max(0, end - max(start, last))
        last = max(end, last)
    return total


def classify(name):
    key = name.lower()
    for category, terms in (
        ("attention", ("flash_attn", "fattn", "flash_attention")),
        (
            "mmvq",
            (
                "mul_mat_vec_q",
                "mmvq",
                "lsm_prefix_rows",
                "lsm_centered_q6",
                "lsm_pair_rows",
                "lsm_warp_rows",
                "lsm_tile_rows",
            ),
        ),
        ("mmq", ("mul_mat_q", "mmq")),
        ("mmvf", ("mul_mat_vec_f", "mmvf")),
        ("recurrent", ("gated_delta", "ssm_", "delta_net")),
        ("routing", ("moe", "top_k", "argsort")),
        ("quantize", ("quantize", "dequantize", "convert")),
        ("normalization", ("norm",)),
        ("activation", ("glu", "silu", "gelu")),
        ("position", ("rope",)),
        ("indexing", ("set_rows", "get_rows", "gather", "scatter", "cpy_")),
    ):
        if any(s in key for s in terms):
            return category
    return "other"


def reduce(path):
    counts = collections.Counter()
    groups = collections.Counter()
    names = collections.Counter()
    spans = []
    details = []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        tables = {x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for a, b, name in db.execute(
            "SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id=k.shortName"
        ):
            spans.append((a, b))
            names[name] += b - a
            category = classify(name)
            counts[category] += 1
            groups[category] += b - a
        kernel_busy = union_ns(spans)
        columns = {x[1] for x in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        if {"demangledName", "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ"} <= columns:
            for name, gx, gy, gz, bx, by, bz, n, t in db.execute(
                "SELECT s.value,gridX,gridY,gridZ,blockX,blockY,blockZ,count(*),sum(end-start) "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName "
                "GROUP BY 1,2,3,4,5,6,7 ORDER BY 9 DESC,1,2,3,4,5,6,7"
            ):
                details.append(
                    {
                        "symbol": name.split(">(const ")[0].split("(const void")[0][:140],
                        "grid": [gx, gy, gz],
                        "block": [bx, by, bz],
                        "count": n,
                        "ns": t,
                    }
                )
            if sum(v["ns"] for v in details) != sum(names.values()):
                raise ValueError("unaccounted kernel time")
        if not spans:
            raise ValueError("no kernels collected")
        for table, label in (
            ("CUPTI_ACTIVITY_KIND_MEMCPY", "cuda_copy"),
            ("CUPTI_ACTIVITY_KIND_MEMSET", "cuda_set"),
        ):
            if table not in tables:
                continue
            for a, b in db.execute(f"SELECT start,end FROM {table}"):
                spans.append((a, b))
                groups[label] += b - a
                counts[label] += 1
    return {
        "span_ns": max(b for a, b in spans) - min(a for a, b in spans),
        "busy_ns": union_ns(spans),
        "kernel_busy_ns": kernel_busy,
        "sum_activity_ns": sum(groups.values()),
        "categories_ns": dict(groups.most_common()),
        "counts": dict(counts),
        "kernels_ns": dict(names.most_common()),
        "launches": details,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("export", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    summary = reduce(args.export)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["categories_ns"], flush=True)
