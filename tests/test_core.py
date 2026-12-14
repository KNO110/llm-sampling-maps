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
    assert Domain(0.4).axes[0].size == 1
    with pytest.raises(ValueError):
        Domain(-0.4)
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


def test_greedy_ties_and_tiny_temperatures():
    from sampling_maps import MapBuilder, Synthetic

    greedy = Domain(0, (value(1), 1), (0, 1))
    for seed in (42, 71):
        run = MapBuilder(Synthetic(4), greedy).build("Test", seed=seed)
        assert run.complete and len(run.answers) == 1 and run.metadata["certificates"] == {}
        assert run.lookup(0, 1, 1)["ids"] == run.lookup(-0.0, 0.9, 0)["ids"]
    # Greedy preserves the first candidate even for a tie. A tiny positive
    # temperature still leaves two equal logits with equal weights.
    for draw in (0.0, 0.5, 0.75, math.nextafter(1.0, 0.0)):
        assert _core.select([3.0, 3.0, 1.0], draw, 0, 1, 0) == 0
    assert _core.select([3.0, 3.0, 1.0], 0.75, 0.00001, 1, 0) == 1
    for t in (value(1), value(128), value(0x700000)):
        assert _core.select([0.0, -value(1)], 0.0, t, 1, 0) == 0
    with pytest.raises(ValueError, match="overflow"):
        _core.select([1.0, 0.0], 0.5, value(1), 1, 0)
    invalid = Domain((0, 0.1), 1, 0)
    with pytest.raises(ValueError, match="overflow"):
        _core.IntervalSolver(invalid.native).split([1.0, 0.0], 0.5, [invalid.full])
    with pytest.raises(ValueError):
        _core.select([1.0, 0.0], 0.5, float("inf"), 1.0, 0.0)


def test_low_and_high_explicit_temperatures():
    axis = [
        0.0,
        1e-36,
        1e-12,
        0.0001,
        0.01,
        0.05,
        0.1,
        0.49999,
        0.5,
        1.5,
        1.75,
        4,
        20,
        1e18,
        value(0x7F7FFFFF),
    ]
    d = Domain(axis, [value(1), 0.01, 0.5, 0.95, 1], [0.0, 0.01, 0.05, 1])
    assert Domain.parse(d.spec()).spec() == d.spec()
    for u in (0, 0.5, 0.6666666666666666, 0.9, math.nextafter(1.0, 0.0)):
        check_splits([5.0, 5.0, 4.75, 0.0, -0.5, -10.0], u, d)
    all_t = Domain((0, value(0x7F7FFFFF)), 1, 0)
    assert all_t.axes[0].size == 0x7F800000
    assert all_t.index(value(0x7F7FFFFF), 1, 0)[0] == 0x7F7FFFFF


@pytest.mark.slow
def test_extended_interval_edges():
    tail = _core.calibrate_tail()
    assert tail["count"] == 0x7F800000 - bits(128.0)
    assert 0 <= tail["maximum_bits"] <= bits(1.0)
    rng = random.Random(920)
    for x in (0.0, 0.003, 0.125, 1.5, 4.0, 1e15):
        start = bits(x)
        d = Domain((value(start), value(start + 197)), [0.9, 1], [0.0, 0.1])
        scores = [0.0, 0.0, -value(5), -value(8)] if not x else [19.0, 18.75, 15.0, 0.0, -30.0]
        for u in (0.0, 0.5, rng.random()):
            check_splits(scores, u, d)
    for n in (1, 20, 128):
        d = Domain((0.015625, 4.0), 1, 0)
        z = [15.0 - j * 0.5 for j in range(n)]
        u = 0.975313
        parts, _ = _core.IntervalSolver(d.native).split(z, u, [d.full])
        records = [(r, k) for k, sub in parts.items() for r in sub]
        ix = _core.RegionIndex(d.full, [b for b, _ in records])
        for t in [rng.randrange(d.axes[0].size) for _ in range(512)] + [
            j for b, _ in records for j in (b[0], b[1] - 1)
        ]:
            p = (t, 0, 0)
            assert _core.select(z, u, *d.values(p)) == records[ix.lookup(p)][1]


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
