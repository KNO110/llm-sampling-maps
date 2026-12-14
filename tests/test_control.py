from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
from sampling_maps import Domain, MapBuilder, Synthetic, _core


def test_product_weights_and_comparison():
    d = Domain([0.5, 1, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    ma = MapBuilder(Synthetic(), d).build("Test")
    mb = MapBuilder(Synthetic(), d).build("Test", seed=100)
    projected = ma.distribution(temperature=[0, 5, 0], top_p=[0, 1, 0], min_p=[0, 1, 0])
    assert projected[ma.lookup()["label"]] == 1
    assert sum(ma.distribution().values()) == 1
    with pytest.raises(ValueError):
        ma.distribution(temperature=[-1, 2, 3])
    with pytest.raises(ValueError):
        ma.distribution(top_p=[0, 0, 0])
    by_count = ma.compare(mb, allow_different_profiles=True)
    by_measure = ma.compare(mb, allow_different_profiles=True, numeric=True)
    assert Fraction(by_measure["same"]) == Fraction(int(by_count["same"]), d.count)


def test_native_materialized_controls():
    axes = (
        [0, 0.01, 0.4, 0.5, 0.9, 1, 1.2, 1.5, 2, 4, 50],
        [0.1, 0.5, 0.75, 0.9, 0.95, 1],
        [0, 0.05, 0.1, 0.2],
    )
    d = Domain(*axes)
    group = _core.GridControl(d.native)
    scores = [20.0, 20.0, 19.0, 18.75, 18.0, 17.0, 16.0]
    for u in (0.0, 0.25, 0.5, 0.66, 0.875, 0.99999):
        for result in (group.group(scores, u, b""), group.reuse(scores, u, _core.GridPoints())):
            expected = [_core.select(scores, u, *q) for q in itertools.product(*axes)]
            if len(result) == 1 and len(next(iter(result.values()))) == 0:
                assert set(expected) == set(result)
                continue
            got = np.full(d.count, -1, dtype=np.int32)
            for key, buf in result.items():
                points = np.frombuffer(buf, np.uint32)
                got[points] = key
            np.testing.assert_array_equal(got, expected)


def test_branch_cutoff():
    d = Domain([0.5, 1.0, 1.5], [0.9, 0.95, 1.0], [0.0, 0.05, 0.1])
    b = MapBuilder(Synthetic(), d)
    r = b.stability("Test", max_nodes=1, compact=True)
    assert r["status"] == "unknown_anchor"
    assert b.last_map.counts[0] == d.count


def test_size_guard():
    with pytest.raises(ValueError):
        _core.GridControl(Domain().native)


def test_checked_in_examples():
    from pathlib import Path

    from sampling_maps import SamplingMap

    root = Path(__file__).parent.parent / "examples"
    m = SamplingMap.open(root / "ratio-71.lsmap")
    assert m.domain.count == 21888188677861623013050
    assert m.complete and len(m.answers) == 11
    r = m.stability()
    assert r["token"]["upper"] == pytest.approx(0.05375899294377874)
    assert r["verdict"]["upper"] == pytest.approx(0.08524477481842041)
    assert m.lookup(*r["verdict"]["point"])["text"] == "126"
    assert m.lookup()["text"] == "540"
    other = SamplingMap.open(root / "ratio-42.lsmap")
    assert other.complete and len(other.answers) == 14
    comparison = m.compare(other, allow_different_profiles=True, numeric=True)
    assert Fraction(comparison["different"]) + Fraction(comparison["same"]) == 1
