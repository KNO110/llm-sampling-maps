from __future__ import annotations

import itertools
from copy import deepcopy

import pytest
from sampling_maps import (
    Checker,
    Domain,
    MapBuilder,
    SamplingMap,
    Synthetic,
    checkpoint_map,
    replay,
)
from sampling_maps.analysis import divergence
from sampling_maps.frontier import encode


def compare_evidence(partial, reference):
    domain = partial.domain
    checked = prefixes = 0
    for p in itertools.product(*(range(a.size) for a in domain.axes)):
        x = domain.values(p)
        anchor = partial.lookup(*x)
        observed = partial.stability(*x)
        if anchor["status"] == "unknown":
            assert observed["status"] == "unknown_anchor"
            continue
        checked += 1
        exact = reference.stability(*x)
        assert observed["token_source"] == "prefix_evidence"

        def all_bounds(r):
            yield r["token"]
            for sides in r["token"]["axes"].values():
                yield from sides.values()

        for a, b in zip(all_bounds(observed), all_bounds(exact)):
            assert a["status"] == b["status"]
            assert a["upper_exact"] == b["upper_exact"]
            if a["point"]:
                other = reference.lookup(*a["point"])
                assert a["first_difference"] == divergence(anchor["ids"], other["ids"])
                if partial.lookup(*a["point"])["status"] == "unknown":
                    assert a["label"] is None
                    prefixes += 1
        if observed["verdict"]["status"] == "exact":
            assert observed["verdict"]["upper_exact"] == exact["verdict"]["upper_exact"]
    return checked, prefixes


@pytest.mark.parametrize("seed", [42, 71, 137])
@pytest.mark.parametrize("strategy", ["dfs", "progressive", "volume"])
def test_any_resolved_anchor(tmp_path, seed, strategy):
    grid = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])
    path = tmp_path / "work"
    b = MapBuilder(Synthetic(6), grid, strategy=strategy, checker=Checker("contains", "Paris"))
    complete = b.build("Test", seed=seed)
    assert complete.complete and len(complete.answers) > 1
    n = complete.metadata["stats"]["nodes"]
    seen = found = 0
    for budget in sorted({7, n // 2, n - 1}):
        if not path.exists():
            part = b.build("Test", seed=seed, checkpoint=path, max_nodes=budget, record_heads=True)
        else:
            part = b.resume(path, max_nodes=budget)
        if not part.answers or part.complete:
            continue
        file = tmp_path / "part.lsmap"
        part.save(file)
        for view in (SamplingMap.open(file), checkpoint_map(path, partial=True), replay(path)):
            checked, via_prefix = compare_evidence(view, complete)
            seen += checked
            found += via_prefix
    assert seen and found
    m = b.resume(path)
    assert m.complete and "frontier_lcp" not in m.metadata


def test_new_replay_edges_and_no_grade_inference(tmp_path):
    src = tmp_path / "source"
    d = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])
    checker = Checker("contains", "Paris")
    expected = MapBuilder(Synthetic(4), d, checker=checker).build("Test")
    MapBuilder(Synthetic(4), Domain(1, 0.95, 0), checker=checker).build(
        "Test", checkpoint=src, record_heads=True
    )
    wider = replay(src, d)
    assert not wider.complete
    checked, pending = compare_evidence(wider, expected)
    assert checked and pending
    a = wider.stability(1, 0.95, 0)
    assert a["token"]["status"] == "exact" and a["verdict"]["status"] == "bounded"
    window = wider.completed_window((1, 0.95, 0))
    assert window.complete and "frontier_lcp" not in window.metadata
    corrupted = deepcopy(wider.metadata)
    corrupted["frontier_lcp"][0][3] = len(wider.answers[0]["ids"])
    with pytest.raises(ValueError, match="invalid prefix reference"):
        SamplingMap(d, wider.answers, wider.regions, corrupted)
    with pytest.raises(ValueError, match="overlapping"):
        encode(wider.answers, [(0, 1, tuple(wider.answers[0]["ids"][:1]))])


def test_adjacent_dictionary_entries_suffice():
    histories = [{"ids": [0, 1, 2]}, {"ids": [0, 2, 1]}, {"ids": [0, 2, 3]}, {"ids": [5, 1]}]
    for prefix in [(0, 2, 2), (0, 1, 0), (0, 2, 8), (2, 0), (6, 2), (0, 4, 0)]:
        [(_, _, idx, h)] = encode(histories, [(0, 1, prefix)])
        representative = histories[idx - 1]["ids"]
        assert h == max(divergence(a["ids"], prefix) for a in histories)
        for a in histories:
            n = divergence(a["ids"], representative)
            assert divergence(a["ids"], prefix) == (h if n is None else min(n, h))
