"""Regression checks for the GitHub documentation and the worked distance example."""

from fractions import Fraction
from itertools import product
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.domain import Metric

ROOT = Path(__file__).resolve().parents[1]


def test_github_formula_compatibility():
    # GitHub's renderer rejects this macro even if a local MathJax preview accepts it.
    for folder in ("docs", "research"):
        for path in (ROOT / folder).rglob("*.md"):
            assert r"\operatorname" not in path.read_text(encoding="utf-8"), path


def test_readme_distance_example():
    m = SamplingMap.open(ROOT / "examples/rotation.lsmap")
    domain = m.domain
    anchor = m.lookup()
    metric = Metric(domain, domain.index(*anchor["point"]))
    axes = []
    for axis in domain.axes:
        lo, hi = axis.native.at(0), axis.native.at(axis.size - 1)
        axes.append([lo + (hi - lo) * j / 8 for j in range(9)])

    grid = {domain.index(*p): m.lookup(*p)["label"] for p in product(*axes)}
    assert len(grid) == 729
    assert set(grid.values()) == set(range(1, len(m.answers) + 1))
    candidates = [
        p for p, label in grid.items() if m.answers[label - 1]["verdict"] != anchor["verdict"]
    ]
    closest_grid = min(candidates, key=lambda p: (metric.distance(p), p))
    change = m.stability()["verdict"]
    assert change["status"] == "exact"
    closest_map = domain.index(*change["point"])
    assert grid[closest_grid] == change["label"] == 6

    def movements(point):
        return [Fraction(metric.delta(i, x), metric.denominator) for i, x in enumerate(point)]

    top_p_only = (anchor["point"][0], change["point"][1], anchor["point"][2])
    assert m.lookup(*top_p_only)["label"] == change["label"]
    sampled, full = movements(closest_grid), movements(closest_map)
    single = movements(domain.index(*top_p_only))
    assert max(sampled) == Fraction(1, 2)
    assert max(full) == max(single) == Fraction(377, 839)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for row in [sampled, full, single]:
        formatted = [f"{float(x):.2%}" if x else "0%" for x in row]
        assert " | ".join(formatted) in text
    assert f"{100 * float(max(sampled) - max(full)):.2f} percentage points" in text
