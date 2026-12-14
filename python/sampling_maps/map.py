"""Offline maps. Labels are one-based, with zero explicitly reserved for unknown."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

from . import _core
from .analysis import Bounds, divergence
from .domain import Domain, Metric, volume
from .storage import MapReader, require, write


class SamplingMap:
    def __init__(self, domain: Domain, answers, regions, metadata=None):
        self.domain = domain
        self.answers = list(answers)
        self.regions = [tuple(r) for r in regions]
        self.metadata = dict(metadata or {})
        self.verify()

    def verify(self):
        require(self.metadata.get("mode") in ("strict", "fast"), "missing arithmetic mode")
        seen = set()
        for a in self.answers:
            require(
                isinstance(a, dict)
                and isinstance(a.get("ids"), (list, tuple))
                and a["ids"]
                and all(type(i) is int and 0 <= i <= 0x7FFFFFFF for i in a["ids"]),
                "invalid output tokens",
            )
            require(
                a.get("stop") in ("eog", "limit") and isinstance(a.get("text"), str),
                "invalid terminal result",
            )
            require(
                a.get("verdict") in (None, "pass", "fail", "error", "timeout", "ungraded"),
                "invalid verdict",
            )
            key = (tuple(a["ids"]), a["stop"])
            require(key not in seen, "duplicate answer")
            seen.add(key)
        used = set()
        self.counts = Counter()
        for r in self.regions:
            require(
                len(r) == 7
                and all(type(i) is int and 0 <= i <= 0xFFFFFFFF for i in r)
                and r[-1] <= len(self.answers),
                "invalid region",
            )
            self.counts[r[-1]] += volume(r)
            if r[-1]:
                used.add(r[-1])
        require(len(used) == len(self.answers), "orphan answer")
        self.index = _core.RegionIndex(self.domain.full, [r[:6] for r in self.regions])
        return True

    @property
    def complete(self):
        return not self.counts[0]

    def summary(self):
        return {
            "mode": self.metadata["mode"],
            "complete": self.complete,
            "points": str(self.domain.count),
            "unknown": str(self.counts[0]),
            "covered": str(self.domain.count - self.counts[0]),
            "regions": len(self.regions),
            "answers": len(self.answers),
            "stats": self.metadata.get("stats", {}),
        }

    def measures(self):
        """Return exact fractions. Grids have uniform point weights, ranges use rounding cells."""
        weights = Counter()
        for r in self.regions:
            weights[r[-1]] += self.domain.measure(r)
        return {
            key: {
                "points": str(self.counts[key]),
                "coordinate_fraction": str(Fraction(self.counts[key], self.domain.count)),
                "numeric_fraction": str(val),
                "numeric_share": float(val),
            }
            for key, val in weights.items()
        }

    def lookup(self, temperature=1.0, top_p=0.95, min_p=0.05):
        q = self.domain.index(temperature, top_p, min_p)
        r = self.regions[self.index.lookup(q)]
        a = {
            "point": self.domain.values(q),
            "box": r[:6],
            "label": r[-1],
            "status": "unknown" if not r[-1] else "known",
        }
        if r[-1]:
            a.update(self.answers[r[-1] - 1])
        return a

    def stability(self, temperature=1.0, top_p=0.95, min_p=0.05):
        q = self.domain.index(temperature, top_p, min_p)
        label = self.regions[self.index.lookup(q)][-1]
        if not label:
            return {"status": "unknown_anchor", "token": None, "verdict": None}
        ref = self.answers[label - 1]
        metric = Metric(self.domain, q)
        token = Bounds(metric)
        verdict = Bounds(metric) if ref.get("verdict") in ("pass", "fail") else None
        differences = {i: divergence(ref["ids"], a["ids"]) for i, a in enumerate(self.answers, 1)}
        for b in self.regions:
            j = b[-1]
            if j == label:
                continue
            if not j:
                token.consider(b, unresolved=True)
                if verdict:
                    verdict.consider(b, unresolved=True)
                continue
            a = self.answers[j - 1]
            diff = differences[j]
            token.consider(b, diff, j)
            if verdict:
                if a.get("verdict") not in ("pass", "fail"):
                    verdict.consider(b, unresolved=True)
                elif a["verdict"] != ref["verdict"]:
                    verdict.consider(b, diff, j)
        return {
            "status": "known",
            "point": self.domain.values(q),
            "label": label,
            "token": token.report(),
            "verdict": verdict.report() if verdict else None,
        }

    def compare(self, other, *, allow_different_profiles=False):
        if self.domain.spec() != other.domain.spec():
            raise ValueError("comparison requires identical domains")
        if not allow_different_profiles:
            for field in ("mode", "profile", "seed", "prompt_sha256", "top_k", "max_tokens", "rng"):
                if self.metadata.get(field) != other.metadata.get(field):
                    raise ValueError(f"{field} differs, explicit cross-profile comparison required")
        totals = Counter()
        for r in self.regions:
            for i in other.index.intersect(r[:6]):
                b = other.regions[i]
                overlap = 1
                for j in (0, 2, 4):
                    overlap *= min(r[j + 1], b[j + 1]) - max(r[j], b[j])
                if not r[-1] or not b[-1]:
                    totals["unknown"] += overlap
                    continue
                a = self.answers[r[-1] - 1]
                c = other.answers[b[-1] - 1]
                same = tuple(a["ids"]) == tuple(c["ids"]) and a["stop"] == c["stop"]
                totals["same" if same else "different"] += overlap
                if a.get("verdict") in ("pass", "fail") and c.get("verdict") in ("pass", "fail"):
                    totals["graded"] += overlap
                    if a["verdict"] != c["verdict"]:
                        totals["verdict_different"] += overlap
        return {
            k: str(totals[k])
            for k in ("same", "different", "unknown", "graded", "verdict_different")
        }

    def save(self, path, *, compress=True):
        self.verify()
        write(
            path,
            {
                "format": 1,
                "domain": self.domain.spec(),
                "metadata": self.metadata,
                "summary": self.summary(),
            },
            self.answers,
            self.regions,
            compress,
        )

    @classmethod
    def open(cls, path):
        meta, answers, regions = MapReader(path).load()
        obj = cls(Domain.parse(meta["domain"]), answers, regions, meta["metadata"])
        require(obj.summary() == meta["summary"], "summary does not match contents")
        return obj
