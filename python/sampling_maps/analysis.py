"""Exact nearest changes with explicit bounds for unfinished regions."""

from __future__ import annotations

from dataclasses import dataclass

from .domain import NAMES, Metric, project


def divergence(left, right):
    for i, (l, r) in enumerate(zip(left, right)):
        if l != r:
            return i
    return min(len(left), len(right)) if len(left) != len(right) else None


@dataclass(order=True, frozen=True)
class Witness:
    distance: int
    point: tuple
    position: int
    label: int


class Bounds:
    def __init__(self, metric: Metric):
        self.metric = metric
        self.best = None
        self.unresolved = None
        self.directions = [None] * 6
        self.unknown = [None] * 6

    def consider(self, box, position=None, label=0, unresolved=False):
        q = project(box, self.metric.anchor)
        distance = self.metric.distance(q)
        witness = Witness(distance, q, position if position is not None else -1, label)
        if unresolved:
            if self.unresolved is None or distance < self.unresolved:
                self.unresolved = distance
        elif self.best is None or witness < self.best:
            self.best = witness
        diff = [i for i in range(3) if q[i] != self.metric.anchor[i]]
        if len(diff) == 1:
            i = diff[0]
            axis = i * 2 + int(q[i] > self.metric.anchor[i])
            arr = self.unknown if unresolved else self.directions
            if arr[axis] is None or witness < arr[axis]:
                arr[axis] = witness

    def _format(self, w, unknown):
        m = self.metric
        status = "bounded" if unknown is not None else "unchanged"
        if w is not None and (unknown is None or w.distance <= unknown):
            status = "exact"
        upper = w.distance if w else None
        lower = upper if status == "exact" else unknown
        return {
            "status": status,
            "lower": m.radius(lower),
            "upper": m.radius(upper),
            "lower_exact": m.exact(lower),
            "upper_exact": m.exact(upper),
            "point": m.domain.values(w.point) if w else None,
            "first_difference": w.position if w and w.position >= 0 else None,
            "label": w.label if w and w.label else None,
        }

    def report(self):
        result = self._format(self.best, self.unresolved)
        result["axes"] = {}
        for i, name in enumerate(NAMES):
            directions = {}
            for j, side in enumerate(("lower", "upper")):
                k = 2 * i + j
                unknown = self.unknown[k]
                directions[side] = self._format(
                    self.directions[k], unknown.distance if unknown else None
                )
            result["axes"][name] = directions
        return result
