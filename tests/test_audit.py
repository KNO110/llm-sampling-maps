from __future__ import annotations

import pytest
from sampling_maps import Domain, Head, MapBuilder, Synthetic, audit_heads
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.cli import dispatch, parser


@pytest.mark.parametrize("budget", [1, 6, 13, None])
def test_visit_every_declared_head_with_minimal_trajectories(tmp_path, budget):
    domain = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])
    path = tmp_path / "work"
    b = MapBuilder(Synthetic(6), domain, strategy="progressive")
    m = b.build("Test", max_nodes=budget, checkpoint=path, record_heads=True)
    _, active, stats = CheckpointStore.snapshot(path)
    heads = {n.prefix[:j] for n in active for j in range(len(n.prefix))}
    maximal = heads - {p[:-1] for p in heads if p}
    plan = audit_heads(path)
    assert plan["status"] == "planned" and plan["checked_probes"] == 0
    assert plan["planned_probes"] == len(maximal)
    assert plan["planned_observations"] == sum(len(p) + 1 for p in maximal)
    skipped = audit_heads(path, Synthetic(6), max_probes=0)
    assert skipped["status"] == "partial" and skipped["verified_heads"] == 0
    result = audit_heads(path, Synthetic(6))
    assert result["status"] == "verified"
    assert result["source_complete"] == m.complete
    assert result["verified_heads"] == len(heads) == stats["nodes"]
    assert result["checked_probes"] == plan["planned_probes"]
    assert result["observations"] == plan["planned_observations"]


def test_audit_distinguishes_head_changes_without_token_changes(tmp_path):
    class Shift(Synthetic):
        def head(self, prefix):
            h = super().head(prefix)
            return Head(h.ids, tuple(z + 1 for z in h.scores))

    d = Domain([0.5, 1, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])
    path = tmp_path / "source"
    m = MapBuilder(Synthetic(), d).build("Test", max_tokens=1, checkpoint=path, record_heads=True)
    assert m.complete and len(m.answers) > 1
    assert audit_heads(path)["planned_probes"] == 1
    with pytest.raises(ValueError, match="head mismatch"):
        audit_heads(path, Shift())
    with pytest.raises(ValueError, match="provider changed"):
        audit_heads(path, Synthetic(7))
    config = tmp_path / "backend.toml"
    config.write_text('[model]\nbackend="synthetic"\n')
    r = dispatch(parser().parse_args(["audit", str(path), "--config", str(config)]))
    assert r["verified_heads"] == 1 and r["status"] == "verified"
