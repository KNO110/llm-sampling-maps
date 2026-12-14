"""Optional private cache for cross-seed, length and domain extension."""

from __future__ import annotations

import hashlib
import sqlite3
import struct
from collections import OrderedDict
from pathlib import Path

from .backends import Head, ModelBackend
from .storage import canonical, require, sha


class PrefixCache(ModelBackend):
    """Cache exact ordered heads, never token choices. Use a trusted local directory only."""

    def __init__(self, model: ModelBackend, *, max_bytes=128 << 20, path=None):
        require(not getattr(model, "experimental", False), "experimental heads cannot be shared")
        require(
            model.batch_capacity == 1 or getattr(model, "batch_invariant", False),
            "cross-run reuse requires a batch-invariant model",
        )
        require(max_bytes >= 0, "invalid memory limit")
        self.base = model
        self.rng = model.rng
        self.max_bytes = max_bytes
        self.cache = OrderedDict()
        self.bytes = 0
        self.namespace = None
        self.conn = None
        self.hits = self.misses = self.disk_hits = 0
        if path is not None:
            p = Path(path)
            p.mkdir(exist_ok=True, parents=True)
            self.conn = sqlite3.connect(p / "heads.sqlite3", isolation_level=None)
            self.conn.execute("PRAGMA trusted_schema=OFF")
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS heads (key BLOB PRIMARY KEY, scores BLOB, checksum BLOB) WITHOUT ROWID"
            )

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        self.cache.clear()
        self.bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def prepare(self, prompt, top_k, max_tokens):
        identity = self.base.prepare(prompt, top_k, max_tokens)
        # ModelBackend.prepare must identify any length-sensitive changes (e.g. dynamic RoPE).
        self.namespace = hashlib.sha256(
            canonical([1, identity, sha(prompt.encode()), top_k])
        ).digest()
        self.hits = self.misses = self.disk_hits = 0
        return identity

    def _remember(self, key, payload):
        estimate = len(payload) + len(key) + 256
        if estimate > self.max_bytes:
            return
        while self.bytes + estimate > self.max_bytes:
            old, data = self.cache.popitem(last=False)
            self.bytes -= len(old) + len(data) + 256
        self.cache[key] = payload
        self.bytes += estimate

    def head(self, prefix):
        if self.namespace is None:
            raise RuntimeError("prepare the cache before lookup")
        # Use the complete sequence alongside the profile digest. No suffix equivalence.
        key = self.namespace + struct.pack(f"<{len(prefix)}I", *prefix)
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return Head.unpack(self.cache[key])
        if self.conn is not None:
            row = self.conn.execute(
                "SELECT scores,checksum FROM heads WHERE key=?", (key,)
            ).fetchone()
            if row:
                payload, digest = row
                require(hashlib.sha256(key + payload).digest() == digest, "damaged cached head")
                self._remember(key, payload)
                self.disk_hits += 1
                return Head.unpack(payload)
        h = self.base.head(prefix)
        self.misses += 1
        payload = h.pack()
        if self.conn is not None:
            self.conn.execute(
                "INSERT OR IGNORE INTO heads VALUES(?,?,?)",
                (key, payload, hashlib.sha256(key + payload).digest()),
            )
        self._remember(key, payload)
        return h

    def eog(self, token):
        return self.base.eog(token)

    def decode(self, ids):
        return self.base.decode(ids)

    def stable_text(self, prefix):
        return self.base.stable_text(prefix)

    def stats(self):
        return {
            **self.base.stats(),
            "cache_hits": self.hits,
            "disk_hits": self.disk_hits,
            "misses": self.misses,
            "cache_estimated_bytes": self.bytes,
        }

    def reference(self, *args, **kw):
        return self.base.reference(*args, **kw)
