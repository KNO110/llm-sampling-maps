from __future__ import annotations

import pytest
from sampling_maps import Domain, MapBuilder, Synthetic, checkpoint_map
from sampling_maps.checkpoint import progress


def test_read_checkpoint_at_an_exact_shorter_length(tmp_path):
    d = Domain([0.5, 0.75, 1, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    path = tmp_path / "work"
    b = MapBuilder(Synthetic(9), d, strategy="level")
    snapshots = []

    def on_save(stats):
        # The writer holds an immediate WAL transaction while this reader opens.
        snapshots.append(checkpoint_map(path))
        assert progress(path)["complete_through"] == snapshots[-1].metadata["max_tokens"]

    partial = b.build("Test", max_nodes=8, checkpoint=path, progress=on_save)
    assert not partial.complete
    expected = checkpoint_map(path, partial=True)
    assert partial.regions == expected.regions or partial.compare(expected)["different"] == "0"
    assert partial.counts[0] == expected.counts[0]
    assert len(snapshots) == 1
    m = snapshots[0]
    depth = m.metadata["max_complete_depth"]
    assert depth > 0
    direct = MapBuilder(Synthetic(9), d).build("Test", max_tokens=depth)
    assert m.complete and m.compare(direct)["different"] == "0"
    with pytest.raises(ValueError, match="not fully covered"):
        checkpoint_map(path, limit=depth + 1)
    complete = b.resume(path)
    assert progress(path)["remaining_prefix_upper_bound"] == "0"
    assert complete.compare(checkpoint_map(path))["different"] == "0"


def test_reject_empty_snapshot(tmp_path):
    path = tmp_path / "work"
    MapBuilder(Synthetic(), Domain(1, 0.95, 0)).build("T", checkpoint=path, max_nodes=0)
    with pytest.raises(ValueError, match="not fully covered"):
        checkpoint_map(path)
