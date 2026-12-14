from __future__ import annotations

import pytest
from sampling_maps import Domain, LlamaCpp, MapBuilder, Synthetic, replay

GRID = Domain([0.5, 0.6, 0.9, 1, 1.3, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])


class TracingModel(Synthetic):
    def __init__(self, width):
        super().__init__(length=25)
        self.batch_capacity = width
        self.rows = []
        self.steps = 0
        self.reloads = 0

    def batch(self, prefixes):
        self.rows = prefixes
        self.reloads += 1
        return [self.head(p) for p in prefixes]

    def advance_rows(self, parents, last_tokens, depth):
        self.steps += 1
        previous = self.rows
        self.rows = [previous[p] + (t,) for p, t in zip(parents, last_tokens, strict=True)]
        assert all(len(q) == depth for q in self.rows)
        return [self.head(q) for q in self.rows]


@pytest.mark.parametrize("order", ["level", "frontier"])
@pytest.mark.parametrize("width", [2, 8, 64])
def test_incremental_batch_order_and_resume(tmp_path, order, width):
    p = tmp_path / "trace.lsmwork"
    original = MapBuilder(Synthetic(25), GRID).build("foo", 42)
    model = TracingModel(width)
    builder = MapBuilder(model, GRID, mode="fast", strategy=order)
    first = builder.build("foo", 42, checkpoint=p, record_heads=True, max_nodes=13)
    assert not first.complete
    assert model.steps > 0
    model = TracingModel(width)
    builder = MapBuilder(model, GRID, mode="fast", strategy=order)
    final = builder.build("foo", 42, checkpoint=p, record_heads=True, resume_if_exists=True)
    assert model.reloads >= 1
    assert final.complete
    assert original.compare(final, allow_different_profiles=True)["same"] == str(GRID.count)
    with pytest.raises(ValueError, match="only strict heads"):
        replay(p)


def test_separate_stream_guardrails():
    with pytest.raises(ValueError, match="independent KV"):
        LlamaCpp("missing", reuse_prompt_slot=True, parallel=3)
    with pytest.raises(ValueError, match="fixed parallel"):
        LlamaCpp("missing", stream_kv=True, parallel=1)
    with pytest.raises(ValueError, match="fixed parallel"):
        LlamaCpp("missing", stream_kv=True, parallel=3, auto_batch=True)
    with pytest.raises(ValueError, match="host logits"):
        LlamaCpp("missing", guarded_top_k=True, device_top_k=True)
    with pytest.raises(ValueError, match="booleans"):
        LlamaCpp("missing", stream_kv=1)
