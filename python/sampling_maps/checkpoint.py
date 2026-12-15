"""Transactional persistence of the prefix tree and active partition."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import time
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from .storage import canonical, parse, require, sha

BOX = struct.Struct("<6I")


class TokenPath:
    """Persistent chunks for live histories that usually require just the last token."""

    __slots__ = ("depth", "previous", "tail")
    CHUNK = 64

    def __init__(self, previous, tail, depth):
        self.previous = previous
        self.tail = tail
        self.depth = depth

    @classmethod
    def extend(cls, parent, token):
        if isinstance(parent, tuple):
            if len(parent) < cls.CHUNK:
                return parent + (token,)
            # A resumed prefix can be longer than a single chunk.
            return cls(parent, (token,), len(parent) + 1)
        if len(parent.tail) == cls.CHUNK:
            return cls(parent, (token,), parent.depth + 1)
        return cls(parent.previous, parent.tail + (token,), parent.depth + 1)

    def __len__(self):
        return self.depth

    def __iter__(self):
        node = self
        chunks = []
        while isinstance(node, TokenPath):
            chunks.append(node.tail)
            node = node.previous
        return chain(node, *reversed(chunks))

    def __getitem__(self, index):
        if index == -1:
            return self.tail[-1]
        return tuple(self)[index]


@dataclass
class Node:
    id: int
    parent: int
    prefix: tuple | TokenPath
    regions: list
    answer: dict | None = None
    archived_depth: int | None = None

    def retired(self):
        # A committed internal prefix needs only the new token and parent ID.
        token = (self.prefix[-1],) if self.prefix else ()
        return Node(self.id, self.parent, token, [], archived_depth=len(self.prefix))

    def record(self):
        token = self.prefix[-1] if self.prefix else -1
        data = b"".join(BOX.pack(*b) for b in self.regions)
        answer = canonical(self.answer) if self.answer is not None else b""
        depth = len(self.prefix) if self.archived_depth is None else self.archived_depth
        digest = checksum(self.id, self.parent, token, depth, data, answer)
        return self.id, self.parent, token, depth, data, answer, digest


def checksum(i, parent, token, depth, areas, answer):
    h = hashlib.sha256(struct.pack("<qqiqQ", i, parent, token, depth, len(areas)))
    h.update(areas)
    h.update(answer)
    return h.digest()


def head_checksum(i, data):
    return hashlib.sha256(struct.pack("<Q", i) + data).digest()


class CheckpointStore:
    """One writer holds an immediate SQLite transaction between commits."""

    def __init__(self, path, manifest, resume):
        self.path = Path(path)
        self.manifest = manifest
        self.heads = {} if manifest.get("record_heads") else None
        manifest_path = self.path / "manifest.json"
        if not resume:
            self.path.mkdir(parents=True, exist_ok=False)
            with manifest_path.open("xb") as f:
                f.write(canonical(manifest))
                f.flush()
                os.fsync(f.fileno())
        else:
            require(
                canonical(self.read_manifest(path)) == canonical(manifest),
                "checkpoint profile, task, sampler or domain differs",
            )
        database = self.path / "tree.sqlite3"
        if resume:
            require(database.is_file(), "missing checkpoint database")
        self.conn = sqlite3.connect(database, timeout=0, isolation_level=None)
        try:
            self.conn.execute("PRAGMA trusted_schema=OFF")
            self.conn.execute("PRAGMA synchronous=FULL")
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("BEGIN IMMEDIATE")
            if not resume:
                self.conn.execute(
                    "CREATE TABLE nodes (id INTEGER PRIMARY KEY,parent INTEGER,token INTEGER,depth INTEGER,regions BLOB,answer BLOB,digest BLOB)"
                )
                self.conn.execute(
                    "CREATE TABLE state (id INTEGER PRIMARY KEY,data BLOB,digest TEXT)"
                )
                if self.heads is not None:
                    self.conn.execute(
                        "CREATE TABLE heads (id INTEGER PRIMARY KEY, payload BLOB NOT NULL, digest BLOB NOT NULL)"
                    )
                    self.conn.execute("CREATE UNIQUE INDEX edges ON nodes(parent,token)")
            self.saved = time.monotonic()
            self.last_nodes = 0
        except BaseException:
            self.conn.close()
            raise

    @staticmethod
    def read_manifest(path):
        return json.loads((Path(path) / "manifest.json").read_text(encoding="utf8"))

    @classmethod
    def snapshot(cls, path):
        """Read a consistent committed view without taking the writer lock."""
        reader = cls.__new__(cls)
        reader.manifest = cls.read_manifest(path)
        uri = (Path(path) / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
        reader.conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            reader.conn.execute("PRAGMA trusted_schema=OFF")
            reader.conn.execute("BEGIN")
            nodes, stats, _ = reader.load()
            return reader.manifest, nodes, stats
        finally:
            reader.close()

    def close(self):
        self.conn.close()

    def due(self, n):
        return n - self.last_nodes >= 1000 or time.monotonic() - self.saved >= 30

    def save(self, changed, stats, last_id):
        data = canonical(
            {"stats": stats, "last_id": last_id, "manifest": sha(canonical(self.manifest))}
        )
        self.conn.executemany(
            "INSERT OR REPLACE INTO nodes VALUES(?,?,?,?,?,?,?)",
            (n.record() for n in changed.values()),
        )
        if self.heads:
            self.conn.executemany(
                "INSERT INTO heads VALUES(?,?,?)",
                ((i, payload, head_checksum(i, payload)) for i, payload in self.heads.items()),
            )
        self.conn.execute("INSERT OR REPLACE INTO state VALUES(1,?,?)", (data, sha(data)))
        self.conn.execute("COMMIT")
        self.conn.execute("BEGIN IMMEDIATE")
        changed.clear()
        if self.heads is not None:
            self.heads.clear()
        self.saved = time.monotonic()
        self.last_nodes = stats["nodes"]

    def load(self):
        require(self.conn.execute("PRAGMA quick_check").fetchone() == ("ok",), "damaged database")
        row = self.conn.execute("SELECT data,digest FROM state WHERE id=1").fetchone()
        require(row and sha(row[0]) == row[1], "damaged checkpoint state")
        record = parse(row[0])
        require(record["manifest"] == sha(canonical(self.manifest)), "damaged manifest")
        parents = []
        active = []
        for i, parent, token, depth, areas, a, digest in self.conn.execute(
            "SELECT * FROM nodes ORDER BY id"
        ):
            require(
                i == len(parents) and digest == checksum(i, parent, token, depth, areas, a),
                "damaged checkpoint node",
            )
            if i:
                require(
                    0 <= parent < i and parents[parent][2] + 1 == depth and token >= 0,
                    "invalid prefix",
                )
            else:
                require((parent, token, depth) == (-1, -1, 0), "invalid root")
            parents.append((parent, token, depth))
            if not areas:
                require(not a, "terminal node missing regions")
                continue
            prefix = []
            j = i
            while j:
                j, token, _ = parents[j]
                prefix.append(token)
            active.append(
                Node(
                    i,
                    parent,
                    tuple(reversed(prefix)),
                    list(BOX.iter_unpack(areas)),
                    parse(a) if a else None,
                )
            )
        stats = record["stats"]
        if self.manifest.get("record_heads"):
            total = 0
            width = self.manifest["task"]["top_k"] * 8
            for i, payload, digest in self.conn.execute(
                "SELECT h.id,h.payload,h.digest FROM heads h JOIN nodes n USING(id) "
                "WHERE length(n.regions)=0"
            ):
                require(
                    len(payload) == width and head_checksum(i, payload) == digest, "damaged head"
                )
                total += 1
            require(total == stats["nodes"], "missing recorded head")
        require(
            record["last_id"] + 1 == len(parents) and len(active) + stats["nodes"] == len(parents),
            "inconsistent prefix counts",
        )
        self.last_nodes = stats["nodes"]
        return active, stats, record["last_id"]


def progress(path):
    """Read the latest committed frontier without materializing parent chains."""
    from .domain import Domain, volume

    meta = CheckpointStore.read_manifest(path)
    domain = Domain.parse(meta["domain"])
    limit = meta["task"]["max_tokens"]
    uri = (Path(path) / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    try:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        state = conn.execute("SELECT data,digest FROM state WHERE id=1").fetchone()
        require(state and sha(state[0]) == state[1], "damaged checkpoint state")
        data = parse(state[0])
        require(data["manifest"] == sha(canonical(meta)), "damaged manifest")
        nodes = data["stats"]["nodes"]
        unknown = finished = low = high = answers = 0
        depth = limit
        for i, parent, token, n, areas, a, digest in conn.execute(
            "SELECT * FROM nodes WHERE length(regions)>0"
        ):
            require(checksum(i, parent, token, n, areas, a) == digest, "damaged active node")
            count = sum(volume(b) for b in BOX.iter_unpack(areas))
            if a:
                finished += count
                answers += 1
            else:
                depth = min(depth, n)
                unknown += count
                low += 1
                # Each setting follows one path of at most limit-n remaining steps.
                high += count * (limit - n)
        require(
            finished + unknown == domain.count and data["last_id"] + 1 == nodes + low + answers,
            "inconsistent checkpoint counters",
        )
        return {
            "mode": meta["identity"]["mode"],
            "goal": meta["task"]["goal"],
            "complete": unknown == 0,
            "nodes": nodes,
            "answers": answers,
            "covered": str(finished),
            "unknown": str(unknown),
            "points": str(domain.count),
            "complete_through": depth,
            "pending": low,
            "seconds": data["stats"]["seconds"],
            "remaining_prefix_upper_bound": str(high),
            "remaining_distinct_prefixes_at_least": low,
            "elapsed_depth": max(map(int, data["stats"]["depths"]), default=-1) + 1,
        }
    finally:
        conn.close()
