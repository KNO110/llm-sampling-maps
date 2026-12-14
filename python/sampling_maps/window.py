"""Certified rectangular extraction from an existing partially known partition."""

from __future__ import annotations

import heapq
import math
import time
from functools import lru_cache

from .domain import contains, project, volume


def optimize(metric, unknown, initial, shape, max_seconds=None):
    """Exact best-first search on the six integer faces of an anchor-containing box."""
    if shape not in ("numeric", "points"):
        raise ValueError("the objective must be numeric volume or point count")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds < 0):
        raise ValueError("invalid extraction time")
    begin = time.perf_counter()
    d = metric.domain
    anchor = metric.anchor
    outer = list(d.full)
    corners = set()
    # A rectangle containing the anchor meets an unknown region iff it
    # contains that region's coordinatewise closest point.
    for b in unknown:
        p = project(b, anchor)
        changed = [i for i in range(3) if p[i] != anchor[i]]
        if not changed:
            raise ValueError("unresolved anchor")
        if len(changed) == 1:
            i = changed[0]
            if p[i] < anchor[i]:
                outer[2 * i] = max(outer[2 * i], p[i] + 1)
            else:
                outer[2 * i + 1] = min(outer[2 * i + 1], p[i])
        else:
            corners.add(p)
    outer = tuple(outer)
    corners = sorted(
        (p for p in corners if contains(outer, p)), key=lambda p: (metric.distance(p), p)
    )

    @lru_cache(maxsize=16384)
    def width(i, a, b):
        return d.axes[i].measure(a, b)

    def objective(b):
        return (
            volume(b)
            if shape == "points"
            else math.prod(width(i, b[2 * i], b[2 * i + 1]) for i in range(3))
        )

    best = initial
    lower = objective(best)
    pending = [(-objective(outer), outer, 0)]
    visited = {outer}
    examined = 0
    while pending and -pending[0][0] > lower:
        if max_seconds is not None and time.perf_counter() - begin >= max_seconds:
            break
        neg, box, start = heapq.heappop(pending)
        examined += 1
        for j in range(start, len(corners)):
            p = corners[j]
            if contains(box, p):
                break
        else:
            best = box
            lower = -neg
            break
        # Every feasible subset must separate at least one of these axes.
        # The previous non-conflicting corners stay outside every child.
        for i in range(3):
            if p[i] == anchor[i]:
                continue
            b = list(box)
            if p[i] < anchor[i]:
                b[2 * i] = p[i] + 1
            else:
                b[2 * i + 1] = p[i]
            child = tuple(b)
            if child not in visited:
                visited.add(child)
                bound = objective(child)
                if bound > lower:
                    heapq.heappush(pending, (-bound, child, j + 1))
    upper = max(lower, -pending[0][0]) if pending else lower
    return best, {
        "optimal": lower == upper,
        "value": str(lower),
        "upper": str(upper),
        "candidates": examined,
        "corner_constraints": len(corners),
    }
