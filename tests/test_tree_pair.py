from __future__ import annotations

import random
import sqlite3

import pytest
from sampling_maps import Domain, MapBuilder, Synthetic
from sampling_maps.checkpoint import head_checksum

from benchmarks.large_extension import overlap_counts
from benchmarks.verify_tree_pair import pair


def test_partial_tree_intersection_keeps_equal_tokens_under_distinct_parents_separate():
    gen = random.Random(7119)

    def generate():
        pending = [()]
        visited = {}
        while pending:
            path = pending.pop()
            used = len(path) < 7 and gen.random() < 0.79
            visited[path] = gen.randrange(3).to_bytes(8, "little") if used else b""
            if used:
                pending.extend((*path, i) for i in gen.sample(range(3), gen.randint(1, 3)))
        return visited

    def edges(tree):
        for path, data in sorted(tree.items()):
            yield len(path), path[-1] if path else -1, data

    for _ in range(120):
        left, right = generate(), generate()
        a = {p for p, d in left.items() if d}
        b = {p for p, d in right.items() if d}
        mismatch = sum(left[k] != right[k] for k in a & b)
        assert overlap_counts(edges(left), edges(right)) == {
            "prefixes": len(a & b),
            "reference_only": len(a - b),
            "trial_only": len(b - a),
            "different_heads": mismatch,
            "different_candidate_lists": mismatch,
        }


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
