from __future__ import annotations

import itertools
import json
import sqlite3

import pytest
from sampling_maps import Checker, Domain, MapBuilder, ReusedHeads, SamplingMap, Synthetic, replay
from sampling_maps.cli import dispatch, parser

SMALL = Domain([0.5, 1, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])
LARGER = Domain([0.5, 0.75, 1, 1.25, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])


@pytest.mark.parametrize("order", ["dfs", "level", "progressive", "volume"])
@pytest.mark.parametrize("seed", [42, 71, 65537])
def test_projection_is_exact_preimage(tmp_path, order, seed):
    source = tmp_path / "source"
    checker = Checker("contains", "Paris")
    b = MapBuilder(Synthetic(4), SMALL, strategy=order, checker=checker)
    m = b.build("Test", seed=seed, checkpoint=source, record_heads=True)
    again = replay(source)
    assert again.complete and again.compare(m)["different"] == "0"
    assert again.metadata["stats"]["model_calls"] == 0
    assert again.metadata["stats"]["recorded_heads"] == m.metadata["stats"]["nodes"]
    projected = replay(source, LARGER)
    expected = MapBuilder(Synthetic(4), LARGER, checker=checker).build("Test", seed=seed)
    known = {(tuple(a["ids"]), a["stop"]) for a in m.answers}
    for xyz in itertools.product(*(range(a.size) for a in LARGER.axes)):
        p = LARGER.values(xyz)
        a, b = expected.lookup(*p), projected.lookup(*p)
        if (tuple(a["ids"]), a["stop"]) in known:
            assert b["status"] == "known"
            assert all(a[k] == b[k] for k in ("ids", "stop", "text", "verdict"))
        else:
            assert b["status"] == "unknown"
    if seed == 42:
        assert SMALL.count < LARGER.count - projected.counts[0] < LARGER.count


def test_partial_replay_and_atomic_resume(tmp_path):
    p = tmp_path / "work"
    b = MapBuilder(Synthetic(10), SMALL)
    views = []
    first = b.build(
        "Test",
        checkpoint=p,
        record_heads=True,
        max_nodes=12,
        progress=lambda stats: views.append(replay(p)),
    )
    assert not first.complete
    assert len(views) == 1 and first.counts[0] == views[0].counts[0]
    assert first.compare(views[0])["different"] == "0"
    final = b.resume(p)
    assert final.complete
    assert replay(p).compare(final)["same"] == str(SMALL.count)
    refusal = replay(p, max_regions=1)
    assert refusal.metadata["stats"]["region_refusals"] > 0
    assert not refusal.complete
    assert refusal.compare(final)["different"] == "0"
    assert replay(p, Domain(1.0, 0.95, 0.05)).complete


def test_corrupt_head_fails_closed(tmp_path):
    path = tmp_path / "tree"
    b = MapBuilder(Synthetic(), SMALL)
    b.build("T", checkpoint=path, record_heads=True)
    with sqlite3.connect(path / "tree.sqlite3") as db:
        db.execute("UPDATE heads SET payload=zeroblob(160) WHERE id=0")
    for action in (replay, b.resume):
        with pytest.raises(ValueError, match="damaged"):
            action(path)


def test_cli_replay_and_profile(tmp_path):
    p = tmp_path / "work"
    out = tmp_path / "target.lsmap"
    cfg = tmp_path / "test.toml"
    cfg.write_text(
        '[model]\nbackend="synthetic"\n[domain]\ntemperature=1\ntop_p=0.95\nmin_p=0.0\n'
        '[generation]\nprompt="T"\n[output]\ncheckpoint="work"\n'
    )
    dispatch(parser().parse_args(["build", str(cfg), "--record-heads"]))
    target = tmp_path / "grid.toml"
    target.write_text("[domain]\ntemperature.grid=[0.99,1.0,1.01]\ntop_p=0.95\nmin_p=0.0\n")
    result = dispatch(
        parser().parse_args(["replay", str(p), "--domain", str(target), "--output", str(out)])
    )
    assert result["points"] == "3" and result["stats"]["model_calls"] == 0
    assert SamplingMap.open(out).lookup(1, 0.95, 0)["status"] == "known"
    text = json.loads((p / "manifest.json").read_text())
    text["identity"]["core_sha256"] = "0" * 64
    (p / "manifest.json").write_text(json.dumps(text))
    with pytest.raises(ValueError, match="manifest"):
        replay(p)


def test_no_implicit_logging(tmp_path):
    b = MapBuilder(Synthetic(), SMALL)
    with pytest.raises(ValueError, match="requires a checkpoint"):
        b.build("X", record_heads=True)
    b.build("Test", checkpoint=tmp_path / "source")
    with pytest.raises(ValueError, match="recorded heads"):
        replay(tmp_path / "source")
    MapBuilder(Synthetic(), SMALL, mode="fast").build(
        "X", checkpoint=tmp_path / "fast", record_heads=True
    )
    with pytest.raises(ValueError, match="only strict heads"):
        replay(tmp_path / "fast")
    with (
        pytest.raises(ValueError, match="only strict heads"),
        ReusedHeads(Synthetic(), tmp_path / "fast"),
    ):
        raise AssertionError("fast audit must never be reused")


class Stateful(Synthetic):
    batch_capacity = 1

    def prepare(self, *args):
        self.active = None
        self.calls = 0
        return super().prepare(*args)

    def head(self, prefix):
        self.active = prefix
        self.calls += 1
        return super().head(prefix)

    def advance(self, token, depth):
        assert self.active is not None and depth == len(self.active) + 1
        return self.head((*self.active, token))


def test_compact_certificate_uses_a_single_incremental_chain():
    class Tracked(Stateful):
        incremental = 0

        def advance(self, token, depth):
            self.incremental += 1
            return super().advance(token, depth)

    model = Tracked(700)
    observed = {}
    result = MapBuilder(model, SMALL).stability(
        "Test",
        seed=71,
        max_tokens=513,
        anchor=(1, 0.95, 0),
        compact=True,
        record_head=observed.setdefault,
    )
    reference = MapBuilder(Synthetic(700), SMALL).stability(
        "Test", seed=71, max_tokens=513, anchor=(1, 0.95, 0), compact=True
    )
    assert model.incremental == 512
    assert list(map(len, observed)) == list(range(513))
    assert result["token"] == reference["token"] and result["answer"] == reference["answer"]


@pytest.mark.parametrize("order", ["dfs", "prefix_order"])
def test_long_strict_resume_preserves_edges_and_partial_prefixes(tmp_path, order):
    domain = Domain([0.6, 0.9, 1.0], [0.95, 1.0], 0)
    dest = tmp_path / "long"
    setup = {"max_tokens": 270, "checkpoint": dest, "record_heads": True}
    ref = MapBuilder(Synthetic(290), domain).build("foo", 42, max_tokens=270)
    first = MapBuilder(Stateful(290), domain, strategy=order)
    partial = first.build("foo", 42, max_nodes=430, **setup)
    assert partial.answers and partial.metadata["frontier_lcp"]
    assert partial.compare(ref)["different"] == "0"
    resumed = MapBuilder(Stateful(290), domain, strategy=order)
    result = resumed.build("foo", 42, resume_if_exists=True, **setup)
    assert result.complete and result.compare(ref)["different"] == "0"
    assert replay(dest).compare(ref)["same"] == str(domain.count)


@pytest.mark.parametrize("order", ["dfs", "level", "progressive"])
@pytest.mark.parametrize("seed", [42, 71])
def test_inference_only_on_cache_misses(tmp_path, order, seed):
    source = tmp_path / "source"
    base = Stateful(8)
    visited = {}
    MapBuilder(base, SMALL).build(
        "Test", checkpoint=source, max_tokens=5, record_heads=True, record_head=visited.setdefault
    )
    expected = {}
    ref = MapBuilder(base, LARGER).build("Test", seed=seed, record_head=expected.setdefault)
    found = {}
    with ReusedHeads(base, source) as model:
        got = MapBuilder(model, LARGER, strategy=order).build(
            "Test", seed=seed, record_head=found.setdefault
        )
        assert expected == found
        assert got.complete and got.compare(ref)["different"] == "0"
        assert model.hits == len(expected.keys() & visited.keys())
        assert base.calls == model.misses == len(expected) - model.hits
        assert model.hits and model.misses
        with pytest.raises(ValueError, match="different prompt"):
            model.prepare("Other", 20, 16)
        with pytest.raises(ValueError, match="different prompt"):
            model.prepare("Test", 7, 16)
    with (
        ReusedHeads(Stateful(1), source) as incompatible,
        pytest.raises(ValueError, match="prefix oracle"),
    ):
        incompatible.prepare("Test", 20, 16)


def test_fully_cached_cli_build(tmp_path):
    path = tmp_path / "archive"
    MapBuilder(Synthetic(), SMALL).build("Test", checkpoint=path, record_heads=True)
    cfg = tmp_path / "test.toml"
    cfg.write_text(
        '[model]\nbackend="synthetic"\n[domain]\ntemperature=1\ntop_p=0.95\nmin_p=0.0\n'
        '[generation]\nprompt="Test"\n'
    )
    r = dispatch(parser().parse_args(["build", str(cfg), "--reuse", str(path)]))
    assert r["complete"]
    assert r["stats"]["last_backend"]["new_heads"] == 0
    assert r["stats"]["last_backend"]["reused_heads"] == r["stats"]["nodes"]


def test_restart_same_command_after_interruption(tmp_path):
    p = tmp_path / "a.toml"
    cfg = """[model]
backend="synthetic"
length=6
[domain]
temperature.grid=[0.6,1.0,1.5]
top_p.grid=[0.9,0.95,1.0]
min_p.grid=[0.0,0.05,0.1]
[generation]
prompt="Test"
record_heads=true
seed=42
[output]
checkpoint="work"
map="result.lsmap"
"""
    p.write_text(cfg)
    cmd = ["build", str(p), "--resume-if-exists", "--record-heads"]
    first = dispatch(parser().parse_args(cmd + ["--max-nodes", "5"]))
    assert not first["complete"]
    p.write_text(cfg.replace("seed=42", "seed=71"))
    with pytest.raises(ValueError, match="checkpoint profile"):
        dispatch(parser().parse_args(cmd))
    assert not SamplingMap.open(tmp_path / "result.lsmap").complete
    p.write_text(cfg)
    final = dispatch(parser().parse_args(cmd))
    assert final["complete"] and final["stats"]["start_nodes"] == 5
    assert final["stats"]["attempts"] == 2
    assert (
        replay(tmp_path / "work").compare(SamplingMap.open(tmp_path / "result.lsmap"))["same"]
        == "27"
    )
    with pytest.raises(ValueError, match="requires a checkpoint"):
        MapBuilder(Synthetic(), SMALL).build("Test", resume_if_exists=True)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        MapBuilder(Synthetic(), SMALL).build(
            "Test", checkpoint=tmp_path / "empty", resume_if_exists=True
        )
