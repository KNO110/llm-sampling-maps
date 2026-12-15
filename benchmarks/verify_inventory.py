"""Recheck a private result inventory offline, including maps and SQLite pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require


def verify(root: Path, manifest: Path, *, deep=False):
    root = root.resolve(strict=True)
    entries = json.loads(manifest.read_bytes())
    counts = Counter()
    errors = []
    for name, row in entries.items():
        path = (root / name).resolve()
        require(
            path.is_relative_to(root) and not Path(name).is_absolute(), "invalid inventory path"
        )
        try:
            length, digest = row[:2]
            require(path.stat().st_size == length and file_hash(path) == digest, "file checksum")
            counts["files"] += 1
            counts["bytes"] += length
            if path.suffix == ".lsmap":
                m = SamplingMap.open(path)
                require(sum(m.counts.values()) == m.domain.count, "coverage")
                counts["maps"] += 1
                counts["complete_maps" if m.complete else "partial_maps"] += 1
            if path.suffix in (".sqlite", ".sqlite3"):
                require(
                    not Path(str(path) + "-wal").exists()
                    or Path(str(path) + "-wal").stat().st_size == 0,
                    "uncommitted log",
                )
                with closing(
                    sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
                ) as db:
                    db.execute("PRAGMA trusted_schema=OFF")
                    require(
                        db.execute("PRAGMA quick_check").fetchall() == [("ok",)], "SQLite pages"
                    )
                    if path.name == "tree.sqlite3":
                        counts["trees"] += 1
                        records = db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
                        counts["prefix_records"] += records
                        if deep:
                            require(
                                (path.parent / "manifest.json").relative_to(root).as_posix()
                                in entries,
                                "missing checkpoint manifest",
                            )
                            spec, active, stats = CheckpointStore.snapshot(path.parent)
                            require(
                                records == len(active) + stats["nodes"],
                                "inconsistent prefix records",
                            )
                            counts["verified_trees"] += 1
                            if spec.get("record_heads"):
                                counts["verified_payloads"] += stats["nodes"]
                    counts["databases"] += 1
        except Exception as exc:  # noqa: BLE001 - return a complete accounting
            errors.append({"file": name, "error": type(exc).__name__})
    return {
        "inventory_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "listed": len(entries),
        **counts,
        "errors": errors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--deep", action="store_true", help="check internal node and head digests")
    args = p.parse_args()
    result = verify(args.root, args.manifest, deep=args.deep)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({**result, "errors": len(result["errors"])}))
    if result["errors"]:
        raise SystemExit(1)
