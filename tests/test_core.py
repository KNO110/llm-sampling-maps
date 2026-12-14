import itertools
import math
import random
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sampling_maps import Domain, _core
from sampling_maps.domain import Metric, bits, value, volume


def test_domain():
    d = Domain()
    assert [a.size for a in d.axes] == [12582913, 1677723, 1036831950]
    assert d.count == 21888188677861623013050
    assert volume(d.full) == d.count
    assert d.index(1, 1, -0.0) == d.index(1, 1, 0)
    assert d.measure(d.full) == 1
    assert Domain.parse(d.spec()).spec() == d.spec()
    m = Metric(d, d.anchor())
    assert m.distance(d.anchor()) == 0
    assert m.distance(d.index(1.0, 0.95, value(1))) < m.distance(d.index(1.0, 0.95, 0))
    assert m.radius(m.distance(d.index(0.5, 0.95, 0.05))) == 0.5
    with pytest.raises(ValueError):
        Domain(0.4)
    for x in (0, -1, float("inf"), float("nan"), 1.1):
        with pytest.raises(ValueError):
            Domain(top_p=x)
    with pytest.raises(ValueError):
        Domain(min_p=[0.05, 0.05 + 1e-14])
    with pytest.raises(ValueError):
        Domain(top_p=[0.9, 1.0]).index(1, 0.95, 0)
    with pytest.raises(ValueError):
        d.index(2, 1, 0)


def test_weights():
    d = Domain(1, 1, (0, value(3)))
    assert [d.measure((0, 1, 0, 1, i, i + 1)) for i in range(4)] == [
        Fraction(1, 6),
        Fraction(1, 3),
        Fraction(1, 3),
        Fraction(1, 6),
    ]
    assert Domain(1.0, 1.0, [0, 0.01, 0.5]).measure((0, 1, 0, 1, 0, 1)) == Fraction(1, 3)


def check_splits(scores, u, d):
    for joint, tight in ((True, True), (False, False)):
        solver = _core.IntervalSolver(d.native, joint=joint, tight=tight)
        split, _ = solver.split(scores, u, [d.full])
        records = [(r, k) for k, regions in split.items() for r in regions]
        index = _core.RegionIndex(d.full, [b for b, _ in records])
        for point in itertools.product(*(range(a.size) for a in d.axes)):
            expected = _core.select(scores, u, *d.values(point))
            assert expected == records[index.lookup(point)][1]


@settings(max_examples=80, deadline=None)
@given(
    st.lists(
        st.floats(-1000, 1000, allow_nan=False, allow_infinity=False, width=32),
        min_size=1,
        max_size=30,
    ),
    st.floats(0, math.nextafter(1.0, 0.0)),
)
def test_complete_small_domain(scores, u):
    d = Domain(
        [0.5, 0.9, value(bits(1) - 1), 1, value(bits(1) + 1), 1.5],
        [value(1), 0.01, 0.5, 0.95, value(bits(1) - 1), 1.0],
        [0.0, value(1), 0.05, 0.5, 1.0],
    )
    check_splits(sorted(scores, reverse=True), u, d)


@pytest.mark.slow
def test_full_domain_and_controls():
    d = Domain()
    c = _core.calibrate(False)
    assert c["count"] == 1124073472
    assert _core.calibrate(True)["count"] == 1065353216
    rng = random.Random(137)
    for z in (
        [3, 2, 1, 0, -1],
        [-0.1, -0.1002, -0.25, -0.6, -0.9],
        [20, 20, 19, 19, 19, 18.75],
        [0, 0, -1e-22, -1.0],
    ):
        u = rng.random()
        parts, _ = _core.IntervalSolver(d.native).split(z, u, [d.full])
        records = [(b, k) for k, boxes in parts.items() for b in boxes]
        idx = _core.RegionIndex(d.full, [b for b, _ in records])
        for box, expected in records:
            for q in itertools.product(*[(box[i], box[i + 1] - 1) for i in (0, 2, 4)]):
                assert _core.select(z, u, *d.values(q)) == expected
            for i in range(3):
                for edge in (box[2 * i] - 1, box[2 * i + 1]):
                    if 0 <= edge < d.axes[i].size:
                        q = list(box[::2])
                        q[i] = edge
                        assert _core.select(z, u, *d.values(q)) == records[idx.lookup(q)][1]
        for j in range(1000):
            q = tuple(rng.randrange(a.size) for a in d.axes)
            assert records[idx.lookup(q)][1] == _core.select(z, u, *d.values(q))


def test_overlap_even_with_equal_volume():
    with pytest.raises(ValueError, match="overlap"):
        _core.RegionIndex([0, 2, 0, 1, 0, 1], [[0, 1, 0, 1, 0, 1]] * 2)
    with pytest.raises(ValueError):
        _core.RegionIndex([0, 2, 0, 1, 0, 1], [[0, 1, 0, 1, 0, 1]])
    with pytest.raises(ValueError):
        _core.select([1, 2], 0.5, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        _core.draws(0xFFFFFFFF, 1)
    if _core.native_profile() == "libstdc++":
        assert _core.draws(71, 10000) == _core.draws(71, 10000, "libstdc++")
