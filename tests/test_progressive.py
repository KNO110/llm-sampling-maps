from __future__ import annotations

import itertools
from fractions import Fraction

import pytest
from sampling_maps import Checker, Domain, MapBuilder, SamplingMap, Synthetic
from sampling_maps.domain import Metric, bits, value


@pytest.mark.parametrize("seed", [42, 71, 137, 2027, 8191, 65537, 409013, 104729])
def test_progressive_search_stops_on_a_certified_bound(tmp_path, seed):
    domain = Domain(
        [0.5, 0.6, 0.7, 0.9, 1, 1.25, 1.5], [0.9, 0.93, 0.95, 0.98, 1], [0, 0.01, 0.05, 0.1]
    )
    center = (0.6, 0.95, 0)
    checker = Checker("contains", "Paris")
    base = MapBuilder(Synthetic(7), domain, checker=checker).build("Task", seed=seed, anchor=center)
    truth = base.stability(*center)["verdict"]
    builder = MapBuilder(Synthetic(7), domain, checker=checker, strategy="progressive")
    seen = {}
    report = builder.search("Task", seed=seed, anchor=center, record_head=seen.setdefault)
    assert report["verdict"]["status"] == truth["status"]
    assert report["verdict"]["upper_exact"] == truth["upper_exact"]
    assert report["summary"]["stats"]["execution_orders"] == ["progressive"]
    assert len(seen) <= base.metadata["stats"]["nodes"]
    if truth["upper_exact"]:
        metric = Metric(domain, domain.index(*center))
        radius = Fraction(truth["upper_exact"]) * metric.denominator
        needed = set()
        for b in base.regions:
            if metric.lower(b) < radius:
                ids = tuple(base.answers[b[-1] - 1]["ids"])
                needed.update(ids[:i] for i in range(len(ids)))
        assert needed.issubset(seen)
    path = tmp_path / "work"
    builder.search("Task", seed=seed, anchor=center, checkpoint=path, max_nodes=5)
    builder.resume(path)
    assert builder.last_report["verdict"] == report["verdict"]


@pytest.mark.parametrize("seed", [42, 71, 65537])
def test_maximal_window_no_prefix_cap(seed, tmp_path):
    d = Domain([0.5, 0.51, 0.6, 0.87, 1.0, 1.15, 1.5], [0.9, 0.95, 1], [0.0, 0.01, 0.03])
    center = (0.6, 0.95, 0)
    metric = Metric(d, d.index(*center))
    model = Synthetic(5)
    builder = MapBuilder(model, d, strategy="progressive")
    whole = builder.build("A", seed=seed, anchor=center, max_nodes=None)
    assert whole.complete
    path = tmp_path / "work"
    old_count = 0
    for nodes in [1, 6, 9, 13, 16, 24, 10000]:
        if not old_count and nodes == 1:
            partial = builder.build("A", seed=seed, anchor=center, checkpoint=path, max_nodes=nodes)
        else:
            partial = builder.resume(path, max_nodes=nodes)
        window = partial.completed_window()
        q = list(itertools.product(*(range(a.size) for a in d.axes)))
        unknown = [p for p in q if partial.lookup(*d.values(p))["status"] == "unknown"]
        if metric.anchor in unknown:
            assert window is None
            continue
        assert window.complete
        radius = min((metric.distance(p) for p in unknown), default=None)
        assert window.metadata["window"]["first_unknown"] == metric.exact(radius)
        assert window.domain.count >= old_count
        old_count = window.domain.count
        for p in q:
            xyz = d.values(p)
            if radius is None or metric.distance(p) < radius:
                assert window.lookup(*xyz)["ids"] == whole.lookup(*xyz)["ids"]
            else:
                with pytest.raises(ValueError):
                    window.lookup(*xyz)
    assert old_count == d.count
    assert partial.compare(whole)["different"] == "0"


def test_restrict_raw_float_window():
    d = Domain((value(bits(1) - 4), value(bits(1) + 4)), 0.95, (0, value(4)))
    anchor = (1, 0.95, 0)
    m = SamplingMap(
        d,
        [{"ids": [9], "text": "ok", "stop": "eog"}],
        [(0, 9, 0, 1, 0, 2, 1), (0, 9, 0, 1, 2, 5, 0)],
        {"mode": "strict", "anchor": anchor},
    )
    window = m.completed_window()
    assert window.complete
    assert Fraction(window.metadata["window"]["first_unknown"]) == Fraction(1, 2)
    assert window.domain.axes[2].size == 2
    # The ULP doubles at T=1. Four smaller values and two larger ones fit.
    assert window.domain.count == 14
    assert window.lookup(*anchor)["text"] == "ok"


def test_saved_token_evidence(tmp_path):
    b = MapBuilder(Synthetic(), Domain([0.5, 1.0, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1]))
    for compact in (True, False):
        report = b.stability("Test", compact=compact)
        path = tmp_path / "m.lsmap"
        b.last_map.save(path)
        got = SamplingMap.open(path).stability()
        assert got["token_source"] == "recorded_certificate"
        assert got["token"]["upper_exact"] == report["token"]["upper_exact"]
