"""Backend contract: heads contain native top-k IDs and scores before top-p."""

from __future__ import annotations

import hashlib
import struct
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import _core


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MissingPrefix(LookupError):
    """The recorded backend has no evidence for this continuation."""


@dataclass(frozen=True)
class Head:
    ids: tuple[int, ...]
    scores: tuple[float, ...]

    def __post_init__(self):
        if len(set(self.ids)) != len(self.ids) or len(self.ids) != len(self.scores):
            raise ValueError("invalid head")
        if not self.ids or any(not 0 <= i <= 0x7FFFFFFF for i in self.ids):
            raise ValueError("invalid token id")

    def pack(self):
        return b"".join(struct.pack("<If", i, z) for i, z in zip(self.ids, self.scores))

    @classmethod
    def unpack(cls, data):
        ids, scores = zip(*struct.iter_unpack("<If", data))
        return cls(ids, scores)


class ModelBackend(ABC):
    rng = "native"
    batch_capacity = 1

    @abstractmethod
    def prepare(self, prompt: str, top_k: int, max_tokens: int) -> dict:
        """Return a reproducible engine/model identity and reset model state."""

    @abstractmethod
    def head(self, prefix: tuple[int, ...]) -> Head:
        """Prefix consists only of generated IDs, excluding the prompt."""

    def batch(self, prefixes: Sequence[tuple[int, ...]]) -> list[Head]:
        return [self.head(p) for p in prefixes]

    @abstractmethod
    def eog(self, token: int) -> bool:
        """Return whether the token terminates generation."""

    @abstractmethod
    def decode(self, ids: tuple[int, ...]) -> str:
        """Decode a terminal sequence, omitting the EOG token."""

    def stats(self) -> dict:
        return {}

    def stable_text(self, prefix: tuple[int, ...]) -> str | None:
        """Return a text prefix guaranteed to persist for every possible continuation."""
        return None

    def reference(self, prompt, seed, top_k, max_tokens, point):
        self.prepare(prompt, top_k, max_tokens)
        prefix = ()
        trace = []
        for u in _core.draws(seed, max_tokens, self.rng):
            h = self.head(prefix)
            trace.append(h)
            token = h.ids[_core.select(h.scores, u, *point)]
            prefix += (token,)
            if self.eog(token):
                break
        return prefix, trace


class Synthetic(ModelBackend):
    """Small deterministic logits for reproducible examples, never a quality benchmark."""

    rng = "libstdc++"
    length_invariant = True
    batch_capacity = 64
    batch_invariant = True
    vocab = ("Paris", "Lyon", "Rome", "Berlin", "Madrid", "Lisbon", "Vienna", "Athens")

    def __init__(self, length=3):
        self.length = length

    def prepare(self, prompt, top_k, max_tokens):
        self.top_k = top_k
        self.salt = hashlib.sha256(prompt.encode()).digest()
        return {"backend": "synthetic", "version": 1, "length": self.length}

    def head(self, prefix):
        key = hashlib.sha256(self.salt + struct.pack(f"<{len(prefix)}I", *prefix)).digest()
        ids = list(range(1, 129))
        if len(prefix) >= self.length:
            ids = [0] + ids[:-1]
        elif prefix:
            shift = key[0] % 8
            ids[:8] = ids[shift:8] + ids[:shift]
        z = 4.0
        scores = []
        for j in range(self.top_k):
            scores.append(z)
            if j == 0 and len(prefix) >= self.length:
                z -= 42
            else:
                z -= (2 + key[(j + 1) % 32] % 11) / 16 if j < 7 else 1.0
        return Head(tuple(ids[: self.top_k]), tuple(scores))

    def eog(self, token):
        return token == 0

    def stable_text(self, prefix):
        return self.decode(prefix)

    def decode(self, ids):
        return " ".join(self.vocab[i - 1] if i <= 8 else f"[{i}]" for i in ids if i)


class Recorded(ModelBackend):
    """A sparse, immutable prefix-to-head table. Missing prefixes remain unknown."""

    def __init__(self, heads, outputs, eog, identity, *, rng="libstdc++", prompt_hash=None):
        self.heads = dict(heads)
        self.outputs = dict(outputs)
        self.eos = frozenset(eog)
        self.identity = identity
        self.rng = rng
        self.prompt_hash = prompt_hash

    def prepare(self, prompt, top_k, max_tokens):
        if self.prompt_hash and hashlib.sha256(prompt.encode()).hexdigest() != self.prompt_hash:
            raise ValueError("prompt does not match recording")
        if top_k != len(self.heads[()].ids):
            raise ValueError("top-k does not match recording")
        return {"backend": "recorded", "source": self.identity}

    def head(self, prefix):
        try:
            return self.heads[prefix]
        except KeyError:
            raise MissingPrefix(prefix) from None

    def eog(self, token):
        return token in self.eos

    def decode(self, ids):
        return self.outputs.get(ids, "")
