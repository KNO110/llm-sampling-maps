"""Offline maps. Labels are one-based, with zero explicitly reserved for unknown."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

from . import _core
from .analysis import Bounds, divergence
from .domain import NAMES, Domain, Metric, volume
from .frontier import validate as validate_frontier
from .storage import MapReader, canonical, require, write
from .thinking import completion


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
        if "frontier_lcp" in self.metadata:
            require(self.metadata.get("mode") == "strict", "prefix evidence requires strict mode")
            validate_frontier(self.answers, self.regions, self.metadata["frontier_lcp"])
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

    def growth(self, limits=None):
        from .growth import growth

        return growth(self, limits)

    def distribution(self, **axis_weights):
        """Integrate a product measure. Override point weights for any explicit grid."""
        if not set(axis_weights).issubset(NAMES):
            raise ValueError("unknown distribution axis")
        sums = {}
        for i, axis in enumerate(self.domain.axes):
            if NAMES[i] not in axis_weights:
                continue
            weight = axis_weights[NAMES[i]]
            if axis.grid is None or len(weight) != axis.size:
                raise ValueError("supply one weight per explicit grid point")
            partial = [Fraction(0)]
            for w in weight:
                x = Fraction(str(w))
                if x < 0:
                    raise ValueError("negative weight")
                partial.append(partial[-1] + x)
            if partial[-1] == 0:
                raise ValueError("zero total weight")
            sums[i] = [x / partial[-1] for x in partial]
        result = Counter()
        for r in self.regions:
            p = Fraction(1)
            for i, axis in enumerate(self.domain.axes):
                a, b = r[2 * i : 2 * i + 2]
                p *= sums[i][b] - sums[i][a] if i in sums else axis.measure(a, b)
            result[r[-1]] += p
        return dict(result)

    def _index(self, temperature, top_p, min_p):
        if temperature is not None and top_p is not None and min_p is not None:
            return self.domain.index(temperature, top_p, min_p)
        default = self.domain.values(self.domain.anchor(self.metadata.get("anchor")))
        return self.domain.index(
            *(v if v is not None else x for v, x in zip((temperature, top_p, min_p), default))
        )

    def lookup(self, temperature=None, top_p=None, min_p=None):
        q = self._index(temperature, top_p, min_p)
        r = self.regions[self.index.lookup(q)]
        a = {
            "point": self.domain.values(q),
            "box": r[:6],
            "label": r[-1],
            "status": "unknown" if not r[-1] else "known",
        }
        if r[-1]:
            a.update(self.answers[r[-1] - 1])
            if self.metadata.get("thinking") is not None:
                parts = self.completion(r[-1])
                a.update(thinking_state=parts.state, final_text=parts.final)
        return a

    def completion(self, label):
        require(0 < label <= len(self.answers), "unknown answer")
        a = self.answers[label - 1]
        return completion(
            a["text"],
            bool(self.metadata.get("thinking")),
            opened=self.metadata.get("thinking_opened", False),
            finished=a["stop"] == "eog",
        )

    def stability(self, temperature=None, top_p=None, min_p=None):
        q = self._index(temperature, top_p, min_p)
        label = self.regions[self.index.lookup(q)][-1]
        if not label:
            return {"status": "unknown_anchor", "token": None, "verdict": None}
        ref = self.answers[label - 1]
        metric = Metric(self.domain, q)
        token = Bounds(metric)
        verdict = Bounds(metric) if ref.get("verdict") in ("pass", "fail") else None
        finals = (
            {i: self.completion(i).final for i in range(1, len(self.answers) + 1)}
            if self.metadata.get("thinking") is not None
            else {}
        )
        visible = Bounds(metric) if finals.get(label) else None
        differences = {i: divergence(ref["ids"], a["ids"]) for i, a in enumerate(self.answers, 1)}
        frontier = self.metadata.get("frontier_lcp")
        run = 0
        for index, b in enumerate(self.regions):
            j = b[-1]
            if j == label:
                continue
            if not j:
                if frontier:
                    while index >= frontier[run][1]:
                        run += 1
                    _, _, proxy, shared = frontier[run]
                    pos = differences[proxy]
                    token.consider(b, shared if pos is None else min(shared, pos))
                else:
                    token.consider(b, unresolved=True)
                if verdict:
                    verdict.consider(b, unresolved=True)
                if visible:
                    visible.consider(b, unresolved=True)
                continue
            a = self.answers[j - 1]
            diff = differences[j]
            token.consider(b, diff, j)
            if visible:
                if not finals[j]:
                    visible.consider(b, unresolved=True)
                elif finals[j] != finals[label]:
                    visible.consider(b, diff, j)
            if verdict:
                if a.get("verdict") not in ("pass", "fail"):
                    verdict.consider(b, unresolved=True)
                elif a["verdict"] != ref["verdict"]:
                    verdict.consider(b, diff, j)
        report = {
            "status": "known",
            "point": self.domain.values(q),
            "label": label,
            "token": token.report(),
            "final_text": visible.report() if visible else None,
            "verdict": verdict.report() if verdict else None,
        }
        if frontier:
            report["token_source"] = "prefix_evidence"
        # An on-line query can have additional evidence for this exact anchor.
        # Distinguish recorded evidence from what the geometric labels alone imply.
        for kind in ("token", "verdict"):
            cert = self.metadata.get(kind + "_certificate")
            if cert and cert.get("result") and self.domain.index(*cert["anchor"]) == q:
                report[kind] = cert["result"]
                report[kind + "_source"] = "recorded_certificate"
        return report

    def compare(
        self,
        other,
        *,
        allow_different_profiles=False,
        numeric=False,
        field="token",
        transitions=False,
    ):
        """Intersect the two partitions. Optional grade transitions run from self to other."""
        require(field in ("token", "final_text", "verdict"), "invalid comparison field")
        require(not transitions or field == "verdict", "transitions require a verdict comparison")
        if self.domain.spec() != other.domain.spec():
            raise ValueError("comparison requires identical domains")
        if not allow_different_profiles:
            for name in (
                "mode",
                "profile",
                "seed",
                "prompt_sha256",
                "top_k",
                "max_tokens",
                "rng",
                "native",
                "draws_sha256",
                "checker",
            ):
                if canonical(self.metadata.get(name)) != canonical(other.metadata.get(name)):
                    raise ValueError(f"{name} differs, explicit cross-profile comparison required")
        if field == "verdict" and canonical(self.metadata.get("checker")) != canonical(
            other.metadata.get("checker")
        ):
            raise ValueError("verdict comparison requires matching checkers")

        def observable(m, i):
            item = m.answers[i - 1]
            if field == "token":
                return (tuple(item["ids"]), item["stop"])
            if field == "final_text":
                return m.completion(i).final or None
            return item.get("verdict") if item.get("verdict") in ("pass", "fail") else None

        left = [None] + [observable(self, j + 1) for j in range(len(self.answers))]
        right = [None] + [observable(other, j + 1) for j in range(len(other.answers))]
        totals = Counter()
        for r in self.regions:
            for i in other.index.intersect(r[:6]):
                b = other.regions[i]
                overlap = 1
                for j in (0, 2, 4):
                    lo, hi = max(r[j], b[j]), min(r[j + 1], b[j + 1])
                    overlap *= self.domain.axes[j // 2].measure(lo, hi) if numeric else hi - lo
                if not r[-1] or not b[-1]:
                    totals["unknown"] += overlap
                    continue
                a = self.answers[r[-1] - 1]
                c = other.answers[b[-1] - 1]
                x, y = left[r[-1]], right[b[-1]]
                if x is None or y is None:
                    totals["unknown"] += overlap
                else:
                    totals["same" if x == y else "different"] += overlap
                if a.get("verdict") in ("pass", "fail") and c.get("verdict") in ("pass", "fail"):
                    totals["graded"] += overlap
                    if a["verdict"] != c["verdict"]:
                        totals["verdict_different"] += overlap
                    if transitions:
                        totals[a["verdict"] + "_to_" + c["verdict"]] += overlap
        keys = ["same", "different", "unknown", "graded", "verdict_different"]
        if transitions:
            keys.extend(("pass_to_pass", "fail_to_pass", "pass_to_fail", "fail_to_fail"))
        return {k: str(totals[k]) for k in keys}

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

    def completed_window(self, anchor=None, *, shape="radius", max_seconds=None):
        """Extract a complete anchor-centered ball or optimize the six faces independently.

        Distances use the parent domain's spans. The result is a standalone map
        that can be queried even after the private checkpoint is removed.
        """
        q = self.domain.anchor(anchor if anchor is not None else self.metadata.get("anchor"))
        metric = Metric(self.domain, q)
        distance = min((metric.lower(b) for b in self.regions if not b[-1]), default=None)
        if distance == 0:
            return None
        window = metric.interior(distance) if distance is not None else self.domain.full
        certificate = {}
        if shape != "radius":
            from .window import optimize

            window, certificate = optimize(
                metric, (r for r in self.regions if not r[-1]), window, shape, max_seconds
            )
        axes = []
        for i, a in enumerate(self.domain.axes):
            lo, hi = window[2 * i : 2 * i + 2]
            axes.append(
                [a.native.at(j) for j in range(lo, hi)]
                if a.grid
                else (a.native.at(lo), a.native.at(hi - 1))
            )
        domain = Domain(*axes)
        answers = []
        labels = {}
        regions = []
        for j in sorted(self.index.intersect(window)):
            box = self.regions[j]
            label = box[6]
            require(label > 0, "unknown box intersects a supposedly complete window")
            if label not in labels:
                answers.append(self.answers[label - 1])
                labels[label] = len(answers)
            clipped = []
            for i in (0, 2, 4):
                clipped.extend(
                    [max(box[i], window[i]) - window[i], min(box[i + 1], window[i + 1]) - window[i]]
                )
            regions.append((*clipped, labels[label]))
        meta = {
            k: v
            for k, v in self.metadata.items()
            if k not in ("token_certificate", "verdict_certificate", "frontier_lcp")
        }
        meta["anchor"] = self.domain.values(q)
        meta["window"] = {
            "parent_domain": self.domain.spec(),
            "first_unknown": metric.exact(distance),
            "parent_points": str(self.domain.count),
            "parent_unknown": str(self.counts[0]),
            "ordinal_bounds": window,
            "shape": shape,
            "numeric_share": str(self.domain.measure(window)),
            **certificate,
        }
        return SamplingMap(domain, answers, regions, meta)

    @classmethod
    def open(cls, path):
        meta, answers, regions = MapReader(path).load()
        obj = cls(Domain.parse(meta["domain"]), answers, regions, meta["metadata"])
        require(obj.summary() == meta["summary"], "summary does not match contents")
        return obj
