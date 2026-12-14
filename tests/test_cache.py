import sqlite3

import pytest
from sampling_maps import Domain, MapBuilder, Synthetic
from sampling_maps.cache import PrefixCache


def test_reuse_only_identical_prefixes(tmp_path):
    d = Domain([0.5, 1, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    with PrefixCache(Synthetic(), path=tmp_path, max_bytes=1200) as cache:
        b = MapBuilder(cache, d)
        expected = b.build("A")
        assert cache.hits == cache.disk_hits == 0
        assert cache.bytes <= 1200
        got = b.build("A")
        assert got.compare(expected)["different"] == "0"
        assert cache.misses == 0
        assert cache.disk_hits > 0
        b.build("B")
        assert cache.disk_hits + cache.hits == 0
        b.build("A", top_k=10)
        assert cache.disk_hits + cache.hits == 0
    with PrefixCache(Synthetic(), path=tmp_path) as cache:
        m = MapBuilder(cache, Domain(1.0, 0.95, 0.05)).build("A", max_tokens=2)
        assert m.lookup()["ids"] == expected.lookup()["ids"][:2]
        assert cache.misses == 0
    with sqlite3.connect(tmp_path / "heads.sqlite3") as conn:
        conn.execute("UPDATE heads SET scores=X'00'")
    with (
        PrefixCache(Synthetic(), path=tmp_path) as cache,
        pytest.raises(ValueError, match="damaged"),
    ):
        MapBuilder(cache, d).build("A")
