from __future__ import annotations

import pytest
from sampling_maps import Domain, LlamaCpp, MapBuilder, Synthetic, replay
from sampling_maps.checkpoint import CheckpointStore, Node, TokenPath

GRID = Domain([0.5, 0.6, 0.9, 1, 1.3, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])


class TracingModel(Synthetic):
    def __init__(self, width, length=25):
        super().__init__(length=length)
        self.batch_capacity = width
        self.rows = []
        self.steps = 0
        self.reloads = 0

    def batch(self, prefixes):
        assert all(isinstance(q, tuple) for q in prefixes)
        self.rows = prefixes
        self.reloads += 1
        return [self.head(p) for p in prefixes]

    def advance_rows(self, parents, last_tokens, depth):
        self.steps += 1
        previous = self.rows
        self.rows = [previous[p] + (t,) for p, t in zip(parents, last_tokens, strict=True)]
        assert all(len(q) == depth for q in self.rows)
        return [self.head(q) for q in self.rows]


def test_persistent_history_and_retirement():
    path = ()
    for i in range(16384):
        path = TokenPath.extend(path, i)
        if i in (0, 62, 63, 64, 127, 128, 512, 16383):
            expected = tuple(range(i + 1))
            sibling = TokenPath.extend(path, -1)
            assert tuple(sibling) == expected + (-1,)
            assert tuple(path) == expected
            assert path[-1] == i
            left = Node(i + 1, i, path, [(0, 1, 0, 0, 0, 0)])
            right = Node(i + 1, i, expected, left.regions)
            assert left.record() == right.record()
            assert left.retired() == right.retired()
    resumed = TokenPath.extend(tuple(path), 21)
    assert tuple(resumed) == (*range(16384), 21)
    assert len(resumed) == 16385


@pytest.mark.parametrize("order", ["level", "frontier"])
def test_long_batched_fork_after_recovery(tmp_path, order):
    domain = Domain([0.6, 0.9, 1.0], [0.95, 1.0], 0)
    expected = MapBuilder(Synthetic(300), domain).build("foo", 42, max_tokens=260)
    dest = tmp_path / "long.lsmwork"
    setup = {"checkpoint": dest, "record_heads": True, "max_tokens": 260}

    def engine():
        return MapBuilder(TracingModel(2, 300), domain, mode="fast", strategy=order)

    partial = engine().build("foo", 42, max_nodes=700, **setup)
    assert not partial.complete
    _, nodes, _ = CheckpointStore.snapshot(dest)
    assert any(len(n.prefix) > TokenPath.CHUNK for n in nodes)
    result = engine().build("foo", 42, resume_if_exists=True, **setup)
    assert result.complete
    assert result.compare(expected, allow_different_profiles=True)["same"] == str(domain.count)


@pytest.mark.parametrize("order", ["level", "frontier"])
def test_capacity_shrink_defers_paths_without_losing_work(tmp_path, order):
    class Shrinking(TracingModel):
        def __init__(self, width):
            super().__init__(width)
            self.sizes = []

        def lane_limit(self, depth):
            return 8 if depth < 8 else 4 if depth < 12 else 1

        def batch(self, prefixes):
            self.sizes.append(len(prefixes))
            assert len(prefixes) <= self.lane_limit(len(prefixes[0]))
            return super().batch(prefixes)

        def advance_rows(self, parents, last_tokens, depth):
            self.sizes.append(len(parents))
            assert len(parents) <= self.lane_limit(depth)
            return super().advance_rows(parents, last_tokens, depth)

    reference = MapBuilder(Synthetic(25), GRID).build("foo", 42)
    engine = Shrinking(8)
    folder = tmp_path / "pool"
    instance = MapBuilder(engine, GRID, mode="fast", strategy=order)
    partial = instance.build("foo", 42, checkpoint=folder, max_nodes=71, record_heads=True)
    assert not partial.complete
    result = instance.build("foo", 42, checkpoint=folder, resume_if_exists=True)
    assert max(engine.sizes) > 1 and engine.sizes[-1] == 1
    assert (
        result.complete
        and result.metadata["stats"]["nodes"] == reference.metadata["stats"]["nodes"]
    )
    assert result.compare(reference, allow_different_profiles=True)["same"] == str(GRID.count)


def test_cache_change_can_restart_the_active_batch():
    class Reallocated(TracingModel):
        cleared = False

        def lane_limit(self, depth):
            return 8 if self.cleared else 32

        def ensure_depth(self, depth):
            if not self.cleared and depth >= 7:
                self.cleared = True
                self.rows.clear()
                return False
            return True

    engine = Reallocated(32)
    m = MapBuilder(engine, GRID, mode="fast").build("foo", 42)
    ref = MapBuilder(Synthetic(25), GRID).build("foo", 42)
    assert engine.cleared
    assert m.compare(ref, allow_different_profiles=True)["same"] == str(GRID.count)


def test_deferred_snapshots_cover_only_reachable_parents():
    class Observed(TracingModel):
        def __init__(self):
            super().__init__(3)
            self.stored = []

        def save_deferred(self, indexes):
            assert indexes == sorted(set(indexes))
            self.stored.extend(self.rows[j] for j in indexes)

    model = Observed()
    result = MapBuilder(model, GRID, mode="fast").build("foo", 42)
    assert model.stored and result.complete
    histories = [tuple(a["ids"]) for a in result.answers]
    for parent in model.stored:
        assert any(len(q) > len(parent) and q[: len(parent)] == parent for q in histories)
    expected = MapBuilder(Synthetic(25), GRID).build("foo", 42)
    assert result.compare(expected, allow_different_profiles=True)["same"] == str(GRID.count)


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
    with pytest.raises(ValueError, match="reclaimed"):
        LlamaCpp("missing", stream_kv=True, parallel=65)
    with pytest.raises(ValueError, match="stream_width"):
        LlamaCpp("missing", stream_kv=True, parallel=72, stream_width=69, reuse_prompt_slot=True)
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
