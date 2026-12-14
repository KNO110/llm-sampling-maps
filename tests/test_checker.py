from itertools import product

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sampling_maps import Checker, Domain, MapBuilder, Synthetic


@settings(max_examples=150, deadline=None)
@given(st.text(alphabet=" +-01926\n\t\r\u00a0β", max_size=12), st.text(max_size=10))
def test_prefix_evidence_survives_extensions(prefix, suffix):
    for kind, target in [
        ("integer", -126),
        ("integer", 0),
        ("integer", 126),
        ("exact", "1 2"),
        ("contains", "2"),
    ]:
        checker = Checker(kind, target)
        v = checker.prefix_verdict(prefix)
        if v:
            for tail in (suffix, "", "126", "26", "0", " "):
                assert checker(prefix + tail) == v


def test_padded_numbers_and_signs():
    for text, expected in [
        ("  +00000126  ", 126),
        (" -0000000 ", 0),
        ("-000126", -126),
        ("0" * 5000 + "1", 1),
    ]:
        c = Checker("integer", expected)
        assert c(text) == "pass"
        assert all(c.prefix_verdict(text[:i]) is None for i in [0, 1, 2, len(text) - 2, len(text)])
    assert Checker("integer", 126).prefix_verdict("54") == "fail"
    assert Checker("integer", 126).prefix_verdict("12 ") == "fail"


def test_skips_only_proven_matches():
    d = Domain([0.5, 0.9, 1, 1.1, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    for seed, checker in product(
        [42, 71, 65537],
        [Checker("integer", 126), Checker("exact", "Rome"), Checker("contains", "Lyon")],
    ):
        b = MapBuilder(Synthetic(6), d, checker=checker, prefix_pruning=True)
        a = b.build("Test", seed)
        s = b.search("Test", seed)
        assert s["verdict"]["upper_exact"] == a.stability()["verdict"]["upper_exact"]
        assert s["verdict"]["status"] == a.stability()["verdict"]["status"]
        if checker.kind == "integer":
            assert s["summary"]["stats"]["nodes"] == len(a.lookup()["ids"])


def test_deny_experimental_pruning():
    with pytest.raises(ValueError, match="strict"):
        MapBuilder(
            Synthetic(),
            Domain(1, 0.95, 0.05),
            mode="fast",
            checker=Checker("integer", 42),
            prefix_pruning=True,
        ).search("Test")
