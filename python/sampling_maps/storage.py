"""Version 1 container with individually addressable and checksummed blocks."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

import zstandard as zstd

HEADER = struct.Struct("<8sI32s")
RECORD = struct.Struct("<7I")
MAGIC = b"LSMAP001"
DIRECTORY_LIMIT = 8 << 20
BLOCK_LIMIT = 256 << 20
TOTAL_LIMIT = 2 << 30
CHUNK = 65536


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _bad_number(s):
    raise ValueError(f"invalid JSON number {s}")


def parse(data):
    return json.loads(data.decode("utf8"), parse_constant=_bad_number)


def check_destination(path, *, sources=(), checkpoints=(), html=False):
    """Keep exports separate from inputs and all SQLite state, including live sidecars."""
    target = Path(path).resolve()
    if target.is_dir():
        raise IsADirectoryError(f"Expected an output file, got the directory {target}")
    protected = {Path(p).resolve() for p in sources if p}
    require(target not in protected, "choose an output file separate from the input")
    work = {Path(p).resolve() for p in checkpoints if p}
    require(target not in work, "choose an output file separate from the checkpoint")
    reserved = {
        "manifest.json",
        "tree.sqlite3",
        "tree.sqlite3-wal",
        "tree.sqlite3-shm",
        "tree.sqlite3-journal",
    }
    if target.name.lower() in reserved and (
        target.parent in work
        or target.parent.suffix.lower() == ".lsmwork"
        or (target.parent / "tree.sqlite3").exists()
    ):
        raise ValueError(
            "choose a separate output file outside the checkpoint database and manifest"
        )
    if target.exists():
        require(target.is_file(), "expected a regular output file")
        # Refuse to replace an unrelated file even if the caller used a misleading extension.
        with target.open("rb") as f:
            prefix = f.read(128)
        if prefix:
            valid = (
                prefix.lstrip().lower().startswith((b"<!doctype html", b"<html"))
                if html
                else prefix.startswith(MAGIC)
            )
            require(valid, f"refusing to overwrite an unrelated file: {target.name}")
    return target


def write(path, meta, answers, regions, compress=True):
    check_destination(path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    compressor = zstd.ZstdCompressor(level=5, write_content_size=True, write_checksum=True)
    with tempfile.TemporaryFile(dir=path.parent) as spool:

        def add(kind, raw):
            require(0 < len(raw) <= BLOCK_LIMIT, "invalid block length")
            payload = compressor.compress(raw) if compress else raw
            blocks.append(
                {
                    "kind": kind,
                    "offset": spool.tell(),
                    "size": len(payload),
                    "raw": len(raw),
                    "codec": "zstd" if compress else "raw",
                    "sha256": sha(raw),
                }
            )
            spool.write(payload)

        add("manifest", canonical(meta))
        for i in range(0, len(answers), 4096):
            add("answers", canonical(answers[i : i + 4096]))
        for i in range(0, len(regions), CHUNK):
            add("regions", b"".join(RECORD.pack(*r) for r in regions[i : i + CHUNK]))
        directory = canonical(blocks)
        require(
            len(directory) <= DIRECTORY_LIMIT and sum(b["raw"] for b in blocks) <= TOTAL_LIMIT,
            "map exceeds v1 limits",
        )
        spool.seek(0)
        fd, dest = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(HEADER.pack(MAGIC, len(directory), hashlib.sha256(directory).digest()))
                out.write(directory)
                while part := spool.read(1 << 20):
                    out.write(part)
                out.flush()
                os.fsync(out.fileno())
            os.replace(dest, path)
        finally:
            Path(dest).unlink(missing_ok=True)


class MapReader:
    """Inspect a manifest or selected blocks without inflating the entire map."""

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            header = f.read(HEADER.size)
            require(len(header) == HEADER.size, "truncated header")
            magic, n, checksum = HEADER.unpack(header)
            require(
                magic == MAGIC and 0 < n <= DIRECTORY_LIMIT,
                "unknown format or invalid directory size",
            )
            raw = f.read(n)
            require(
                len(raw) == n and hashlib.sha256(raw).digest() == checksum,
                "invalid directory checksum",
            )
            self.base = f.tell()
            self.blocks = parse(raw)
            require(isinstance(self.blocks, list) and self.blocks, "missing blocks")
            size = os.fstat(f.fileno()).st_size
        offset = total = 0
        for i, b in enumerate(self.blocks):
            require(
                isinstance(b, dict)
                and set(b) == {"kind", "offset", "size", "raw", "codec", "sha256"},
                "invalid directory entry",
            )
            require(
                (i == 0 and b["kind"] == "manifest")
                or (i > 0 and b["kind"] in ("answers", "regions")),
                "invalid block type",
            )
            require(
                all(type(b[k]) is int for k in ("offset", "size", "raw"))
                and b["offset"] == offset
                and 0 < b["size"] <= BLOCK_LIMIT + (2 << 20)
                and 0 < b["raw"] <= BLOCK_LIMIT
                and b["codec"] in ("raw", "zstd"),
                "bad block bounds",
            )
            require(isinstance(b["sha256"], str) and len(b["sha256"]) == 64, "invalid checksum")
            offset += b["size"]
            total += b["raw"]
        require(
            self.base + offset == size and total <= TOTAL_LIMIT, "truncated or oversized container"
        )
        self.meta = parse(self.block(0))
        require(
            isinstance(self.meta, dict) and self.meta.get("format") == 1, "unsupported manifest"
        )

    def block(self, i):
        b = self.blocks[i]
        with self.path.open("rb") as f:
            f.seek(self.base + b["offset"])
            raw = f.read(b["size"])
        if b["codec"] == "zstd":
            try:
                require(zstd.frame_content_size(raw) == b["raw"], "invalid Zstandard frame length")
                raw = zstd.ZstdDecompressor(max_window_size=BLOCK_LIMIT // 1024).decompress(
                    raw, max_output_size=b["raw"], allow_extra_data=False
                )
            except zstd.ZstdError as e:
                raise ValueError("invalid compressed block") from e
        require(len(raw) == b["raw"] and sha(raw) == b["sha256"], "invalid block checksum")
        return raw

    def load(self):
        answers = []
        regions = []
        for i, b in enumerate(self.blocks[1:], 1):
            data = self.block(i)
            if b["kind"] == "answers":
                chunk = parse(data)
                require(isinstance(chunk, list), "invalid answers")
                answers.extend(chunk)
            else:
                require(len(data) % RECORD.size == 0, "truncated region")
                regions.extend(RECORD.iter_unpack(data))
        return self.meta, answers, regions
