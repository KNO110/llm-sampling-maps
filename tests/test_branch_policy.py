from __future__ import annotations

import pytest
from sampling_maps import Domain, LlamaCpp, MapBuilder, Synthetic


class Recorder(Synthetic):
    batch_capacity = 1
    experimental = True

    def prepare(self, *args):
        self.events = []
        self.current = None
        return super().prepare(*args)

    def head(self, prefix):
        self.current = prefix
        return super().head(prefix)

    def retain_branch(self, prefix):
        assert self.current == prefix
        self.events.append(prefix)


def test_save_only_before_live_siblings():
    model = Recorder(6)
    d = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    with pytest.raises(ValueError, match="experimental"):
        MapBuilder(model, d)
    b = MapBuilder(model, d, mode="fast", strategy="progressive")
    m = b.build("Test")
    edges = {}
    for a in m.answers:
        ids = tuple(a["ids"])
        for j in range(len(ids) - 1):
            edges.setdefault(ids[:j], set()).add(ids[j])
    assert len(model.events) == len(set(model.events)) > 0
    assert set(model.events) == {p for p, v in edges.items() if len(v) > 1}
    b.build("Test", max_tokens=1)
    assert not model.events


@pytest.mark.parametrize(
    "opts",
    [
        {"branch_slots": 2, "parallel": 2},
        {"branch_slots": 1, "snapshot_mib": 1024},
        {"branch_slots": 1, "device_top_k": True},
        {"branch_slots": 9},
        {"branch_slots": True},
        {"snapshot_mib": -1},
        {"snapshot_mib": 1, "parallel": 2},
    ],
)
def test_bad_cache_options_fail_before_model_load(opts):
    with pytest.raises(ValueError):
        LlamaCpp("missing", **opts)
