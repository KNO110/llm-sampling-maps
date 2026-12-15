"""Make a new SQLite measurement file from an explicit CUDA-column allowlist.

The original Nsight exports can contain process environment and application
metadata. Never copy their command lines, environment tables or unused strings.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

if __package__:
    from .kernel_report import reduce
else:
    from kernel_report import reduce


ACTIVITY = {
    "KERNEL": (
        "start",
        "end",
        "shortName",
        "demangledName",
        "gridX",
        "gridY",
        "gridZ",
        "blockX",
        "blockY",
        "blockZ",
        "registersPerThread",
        "staticSharedMemory",
        "dynamicSharedMemory",
        "localMemoryPerThread",
    ),
    "MEMCPY": ("start", "end", "bytes", "copyKind", "srcKind", "dstKind"),
    "MEMSET": ("start", "end", "bytes"),
}


def sanitize(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    expected = reduce(source)
    with (
        closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src,
        closing(sqlite3.connect(destination)) as dst,
    ):
        src.execute("PRAGMA trusted_schema=OFF")
        tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ids = set()
        sizes = {}
        for suffix, allowed in ACTIVITY.items():
            table = "CUPTI_ACTIVITY_KIND_" + suffix
            if table not in tables:
                continue
            existing = {r[1] for r in src.execute(f"PRAGMA table_info({table})")}
            columns = [c for c in allowed if c in existing]
            if columns[:2] != ["start", "end"]:
                raise ValueError("incomplete CUDA activity schema")
            if suffix == "KERNEL":
                if not {"shortName", "demangledName"} <= existing:
                    raise ValueError("missing kernel names")
                for col in ("shortName", "demangledName"):
                    ids.update(x[0] for x in src.execute(f"SELECT DISTINCT {col} FROM {table}"))
            definition = ", ".join(f"{col} INTEGER" for col in columns)
            dst.execute(f"CREATE TABLE {table} ({definition})")
            cursor = src.execute(f"SELECT {','.join(columns)} FROM {table}")
            insert = f"INSERT INTO {table} VALUES ({','.join('?' for _ in columns)})"

            def numbers(row):
                if not all(v is None or type(v) is int for v in row):
                    raise ValueError("unexpected data in CUDA activity fields")
                return row

            dst.executemany(insert, (numbers(row) for row in cursor))
            sizes[suffix] = dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        dst.execute("CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT NOT NULL)")
        for i in sorted(ids):
            row = src.execute("SELECT value FROM StringIds WHERE id=?", (i,)).fetchone()
            if (
                not row
                or not isinstance(row[0], str)
                or len(row[0]) > 16384
                or any(c in row[0] for c in ("/", "\\", "\n", "\r", "://"))
            ):
                raise ValueError("unexpected kernel identifier")
            dst.execute("INSERT INTO StringIds VALUES (?,?)", (i, row[0]))
        dst.commit()
    observed = reduce(destination)
    if observed != expected:
        raise ValueError("activity reduction differs after projection")
    return {
        "events": sizes,
        "symbols": len(ids),
        "sum_ns": observed["sum_activity_ns"],
        "busy_ns": observed["busy_ns"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("input", type=Path, nargs="+")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for file in args.input:
        name = file.parent.name + "-" + file.name
        print(json.dumps({"name": name, **sanitize(file, args.out / name)}), flush=True)
