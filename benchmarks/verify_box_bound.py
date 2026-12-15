"""Check compact box bounds and the factored radius on explicit grids.

The covering search uses only integer masks. The two-logit check bounds real
exponentials by rational alternating sums, independently of native selection.
All grids here are explicit, not float32 intervals between grid coordinates.
"""

import json
import math
import struct
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

from sampling_maps import _core
from sampling_maps.analysis import Bounds
from sampling_maps.certificate import live_boxes
from sampling_maps.domain import Domain, Metric


def points(box):
    return product(*(range(a, b) for a, b in zip(box[::2], box[1::2])))


def min_cover(target, disjoint):
    """Try every budget in order. A solution must cover the chosen open point."""
    index = {q: 1 << i for i, q in enumerate(sorted(target))}
    masks = {}
    for ranges in product(combinations(range(6), 2), repeat=3):
        box = sum(ranges, ())
        cells = set(points(box))
        if cells <= target:
            masks[sum(index[q] for q in cells)] = box
    by_bit = {
        bit: sorted((m for m in masks if m & bit), key=int.bit_count, reverse=True)
        for bit in index.values()
    }
    order = sorted(by_bit, key=lambda bit: len(by_bit[bit]))

    @lru_cache(None)
    def search(remaining, budget):
        if not remaining:
            return ()
        if not budget:
            return None
        pivot = next(bit for bit in order if remaining & bit)
        for mask in by_bit[pivot]:
            if disjoint and mask & remaining != mask:
                continue
            rest = search(remaining & ~mask, budget - 1)
            if rest is not None:
                return (masks[mask],) + rest
        return None

    for k in range(1, len(target) + 1):
        witness = search(sum(index.values()), k)
        if witness is not None:
            cells = [q for box in witness for q in points(box)]
            assert set(cells) == target and (not disjoint or len(cells) == len(target))
            return {"admissible_boxes": len(masks), "minimum": k, "witness": witness}
    raise AssertionError("Singleton boxes must suffice")


def exp_bounds(x):
    # e^(-x), alternating remainder after terms 9 and 10.
    assert 0 < x <= F(11, 10)
    lo = sum((-x) ** k / math.factorial(k) for k in range(10))
    return lo, lo + x**10 / math.factorial(10)


def construction():
    axes = [
        [center + i * step for i in range(-2, 3)]
        for center, step in [(3 / 4, 1 / 16), (1 / 2, 1 / 8), (11 / 16, 1 / 8)]
    ]
    d, a = Domain(*axes), (2, 2, 2)
    z, u = (0, -11 / 16), 7 / 8
    split, _ = _core.IntervalSolver(d.native).split(z, u, [d.full])
    bounds = Bounds(Metric(d, a))
    labels = {}
    for rank, boxes in split.items():
        for box in boxes:
            if rank != 0:
                bounds.consider(box, 0)
            for q in points(box):
                assert q not in labels
                labels[q] = rank
    assert len(labels) == 125
    for q in points(d.full):
        t, p, m = map(F, d.values(q))
        # Both endpoints of each rigorous enclosure give the same decision.
        candidates = {
            int(p * (1 + w) > 1 and m <= w and F(u) * (1 + v) > 1)
            for w in exp_bounds(F(11, 16))
            for v in exp_bounds(F(11, 16) / t)
        }
        actual = _core.select(z, u, *d.values(q))
        assert candidates == {actual} and actual == labels[q] == int(q[1:] == (4, 0))
    radius = bounds.metric.exact(bounds.best.distance)
    assert radius == "1/2" and all(w is None for w in bounds.directions)
    # Open joint ball plus all six still-unresolved axis segments.
    target = {q for q in points(d.full) if max(abs(j - 2) for j in q) < 2 or q.count(2) >= 2}
    live = live_boxes(bounds)
    cells = [q for box in live for q in points(box)]
    assert len(live) == 7 and len(cells) == len(target) == 33 and set(cells) == target
    exact, cover = min_cover(target, True), min_cover(target, False)
    assert (exact["minimum"], cover["minimum"]) == (7, 4)
    assert exact["admissible_boxes"] == cover["admissible_boxes"] == 243
    return {
        "axes": axes,
        "anchor_index": a,
        "logits": z,
        "draw": u,
        "points": len(labels),
        "changed": sum(labels.values()),
        "radius": radius,
        "axis_changes": 0,
        "live_points": len(target),
        "live_boxes": live,
        "index_format": "zero-based [T0,T1,p0,p1,m0,m1], upper bounds excluded",
        "disjoint": exact,
        "overlap_allowed": cover,
    }


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def retained(z, p, m):
    """Separate filter implementation for these dyadic test inputs."""
    n = len(z)
    if p < 1:
        weights = [f32(math.exp(f32(x - z[0]))) for x in z]
        total = cumulative = 0
        for w in weights:
            total = f32(total + w)
        for j, w in enumerate(weights):
            cumulative = f32(cumulative + f32(w / total))
            if cumulative >= p:
                n = j + 1
                break
    if m:
        threshold = f32(z[0] + f32(math.log(m)))
        n = next((j for j in range(1, n) if z[j] < threshold), n)
    return n


def check_factorization(axes, draws):
    # A finite autoregressive oracle. Ranks are distinct token IDs.
    rows = [(0, -11 / 16), (2, 2, 1, 0, -3), (0,), (0, -0.5, -1, -2), (1, 1, 1)]

    def head(i, prefix):
        return rows[(i + 2 * sum(prefix)) % len(rows)]

    def run(q):
        out = []
        for i, u in enumerate(draws):
            out.append(_core.select(head(i, out), u, *q))
        return out

    traces = {q: run(q) for q in product(*axes)}
    ts, ps, ms = axes
    unavailable = infinite = comparisons = 0
    for anchor, seq in traces.items():
        dt, dp, dm = [
            {x: F(abs(x - a)) / F(axis[-1] - axis[0]) if len(axis) > 1 else F(0) for x in axis}
            for axis, a in zip(axes, anchor)
        ]
        brute = min(
            (max(dt[t], dp[p], dm[m]) for (t, p, m), out in traces.items() if out != seq),
            default=math.inf,
        )
        factored = math.inf
        for i, u in enumerate(draws):
            z = head(i, seq[:i])
            lengths = {(p, m): retained(z, p, m) for p, m in product(ps, ms)}
            ranks = {
                (n, t): _core.select(z[:n], u, t, 1, 0) for n in range(1, len(z) + 1) for t in ts
            }
            for t, p, m in traces:
                assert ranks[lengths[p, m], t] == _core.select(z, u, t, p, m)
                comparisons += 1
            for n in range(1, len(z) + 1):
                if n > 1:
                    assert all(ranks[n - 1, t] <= ranks[n, t] for t in ts)
                a = min(
                    (max(dp[p], dm[m]) for (p, m), k in lengths.items() if k == n),
                    default=math.inf,
                )
                b = min((dt[t] for t in ts if ranks[n, t] != seq[i]), default=math.inf)
                unavailable += a == math.inf
                factored = min(factored, max(a, b))
        assert factored == brute
        infinite += brute == math.inf
    return {
        "anchors": len(traces),
        "infinite_radii": infinite,
        "unattainable_lengths": unavailable,
        "rank_comparisons": comparisons,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all audit assertions execute")
    _core.validate()
    geometry = construction()
    grids = [
        geometry["axes"],
        [[0, 0.625, 0.75, 0.875, 1], [0.25, 0.75, 1], [0, 0.5, 1]],
        [[0.75], [1], [0]],
        [[0.625, 0.875], [0.25], [0, 0.5, 1]],
    ]
    checks = [
        check_factorization(grid, [7 / 8, 0.5, 0, math.nextafter(1.0, 0.0), 0.75]) for grid in grids
    ]
    assert any(c["unattainable_lengths"] for c in checks)
    assert 0 < sum(c["infinite_radii"] for c in checks) < sum(c["anchors"] for c in checks)
    result = {
        "native_profile": _core.native_profile(),
        "geometry": geometry,
        "factorization": checks,
    }
    print(json.dumps(result, indent=2))
