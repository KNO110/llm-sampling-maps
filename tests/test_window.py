from __future__ import annotations

import itertools
import random
from fractions import Fraction

import pytest
from sampling_maps import Domain, SamplingMap
from sampling_maps.domain import contains, volume


def case(d, anchor, unknown):
    rows = [
        (i, i + 1, j, j + 1, k, k + 1, 0 if (i, j, k) in unknown else 1)
        for i, j, k in itertools.product(*(range(a.size) for a in d.axes))
    ]
    return SamplingMap(
        d,
        [{"ids": [123], "text": "test", "stop": "eog"}],
        rows,
        {"mode": "strict", "anchor": d.values(anchor)},
    )


@pytest.mark.parametrize("shape", ["points", "numeric"])
def test_optimum_against_all_boxes(shape):
    from sampling_maps.domain import bits, value

    rng = random.Random(137)
    d = Domain((value(bits(1) - 2), value(bits(1) + 2)), [0.9, 0.95, 1], [0.0, 0.05, 0.1, 0.2])
    score = volume if shape == "points" else d.measure
    points = list(itertools.product(*(range(a.size) for a in d.axes)))
    for _ in range(55):
        q = rng.choice(points)
        blocked = set(rng.sample(points, rng.randint(0, len(points) - 1))) - {q}
        m = case(d, q, blocked)
        sizes = [(i, j) for i, j in enumerate(q)]
        intervals = [
            [(a, b) for a in range(v + 1) for b in range(v + 1, d.axes[i].size + 1)]
            for i, v in sizes
        ]
        candidates = [
            (a, b, c, e, f, g) for (a, b), (c, e), (f, g) in itertools.product(*intervals)
        ]
        optimum = max(score(r) for r in candidates if not any(contains(r, p) for p in blocked))
        exact = m.completed_window(shape=shape)
        info = exact.metadata["window"]
        assert exact.complete and info["optimal"]
        assert Fraction(info["value"]) == optimum
        assert score(info["ordinal_bounds"]) == optimum
        early = m.completed_window(shape=shape, max_seconds=0)
        data = early.metadata["window"]
        assert early.complete and Fraction(data["value"]) <= optimum <= Fraction(data["upper"])


def test_one_sided_cut_keeps_other_axes():
    d = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    m = case(d, (2, 1, 1), {(3, 1, 1)})
    assert m.completed_window(shape="points").domain.count == 27
    assert m.completed_window().domain.count == 1
