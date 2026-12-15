from __future__ import annotations

import sqlite3

import pytest
from sampling_maps import Domain, MapBuilder, Synthetic
from sampling_maps.checkpoint import head_checksum

from benchmarks.verify_tree_pair import pair


def test_independent_comparison_is_order_free_and_checks_score_bytes(tmp_path):
    domain = Domain([0.3, 1.0, 1.6], [0.9, 1], [0.0, 0.1])
    paths = [tmp_path / "a", tmp_path / "b"]
    for folder, mode, order in zip(paths, ["strict", "fast"], ["dfs", "level"], strict=True):
        folder.mkdir()
        b = MapBuilder(Synthetic(16), domain, mode=mode, strategy=order)
        m = b.build("Test", 42, 20, 20, record_heads=True, checkpoint=folder / "run.lsmwork")
        m.save(folder / "run.lsmap")
    result = pair(*paths)
    assert result["points"] == str(domain.count)
    conn = sqlite3.connect(paths[1] / "run.lsmwork/tree.sqlite3")
    try:
        data = conn.execute("SELECT payload FROM heads WHERE id=0").fetchone()[0]
        changed = data[:4] + bytes([data[4] ^ 1]) + data[5:]
        conn.execute(
            "UPDATE heads SET payload=?, digest=? WHERE id=0", (changed, head_checksum(0, changed))
        )
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(ValueError, match="differing edge or payload"):
        pair(*paths)
