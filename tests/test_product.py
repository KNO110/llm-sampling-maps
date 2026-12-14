import itertools
import json
import sqlite3
import subprocess
import sys

import pytest
from sampling_maps import Checker, Domain, MapBuilder, MapReader, SamplingMap, Synthetic
from sampling_maps.backends import MissingPrefix
from sampling_maps.domain import Metric

D = Domain([0.5, 0.8, 1, 1.2, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
C = Checker("contains", "Paris")


@pytest.mark.parametrize("seed", [42, 71, 137, 2027, 8191, 65537, 409013, 104729])
def test_three_scenarios(seed):
    backend = Synthetic(4)
    builder = MapBuilder(backend, D, checker=C)
    result = builder.build("Test", seed=seed)
    assert result.complete
    q = D.anchor()
    reference = result.lookup(*D.values(q))
    metric = Metric(D, q)
    token_distance = []
    verdict_distance = []
    for p in itertools.product(range(5), range(3), range(3)):
        v = D.values(p)
        actual = result.lookup(*v)
        ids, _ = backend.reference("Test", seed, 20, 16, v)
        assert tuple(actual["ids"]) == ids
        if actual["ids"] != reference["ids"]:
            token_distance.append(metric.distance(p))
        if actual["verdict"] != reference["verdict"]:
            verdict_distance.append(metric.distance(p))
    offline = result.stability()
    token = builder.stability("Test", seed=seed)
    compact = builder.stability("Test", seed=seed, compact=True)
    assert compact["token"]["upper_exact"] == token["token"]["upper_exact"]
    assert compact["summary"]["stats"]["max_live_boxes"] <= 7
    for a in token["token"]["axes"]:
        for side in ("lower", "upper"):
            assert (
                compact["token"]["axes"][a][side]["upper_exact"]
                == token["token"]["axes"][a][side]["upper_exact"]
            )
    search = builder.search("Test", seed=seed)
    dfs = MapBuilder(backend, D, checker=C, strategy="nearest").search("Test", seed=seed)
    assert dfs["verdict"]["upper_exact"] == search["verdict"]["upper_exact"]
    for key, source, distances in (
        ("token", token, token_distance),
        ("verdict", search, verdict_distance),
    ):
        assert (
            source[key]["upper_exact"]
            == offline[key]["upper_exact"]
            == metric.exact(min(distances, default=None))
        )
        assert source[key]["status"] == offline[key]["status"]
    assert token["token"]["axes"] == offline["token"]["axes"] or all(
        token["token"]["axes"][axis][side]["upper_exact"]
        == offline["token"]["axes"][axis][side]["upper_exact"]
        for axis in token["token"]["axes"]
        for side in ("lower", "upper")
    )
    assert token["summary"]["stats"]["nodes"] == len(reference["ids"])
    assert search["summary"]["stats"]["nodes"] <= result.summary()["stats"]["nodes"]
    assert sum(float(w["numeric_share"]) for w in result.measures().values()) == pytest.approx(1)


def test_storage_and_limits(tmp_path):
    builder = MapBuilder(Synthetic(), D, checker=C)
    expected = builder.build("Test")
    for mode in ("dfs", "level", "volume", "nearest"):
        runner = MapBuilder(Synthetic(), D, strategy=mode, checker=C)
        work = tmp_path / f"{mode}.lsmwork"
        first = runner.build("Test", checkpoint=work, max_nodes=2)
        assert not first.complete
        assert first.lookup()["status"] == "unknown"
        assert first.stability()["status"] == "unknown_anchor"
        with pytest.raises(ValueError, match="differs"):
            MapBuilder(Synthetic(4), D, strategy=mode, checker=C).resume(work)
        got = runner.resume(work)
        assert got.complete and int(expected.compare(got)["same"]) == D.count
        assert got.metadata["stats"]["attempts"] == 2
        assert runner.resume(work).regions == got.regions
    work = tmp_path / "reorder.lsmwork"
    x = MapBuilder(Synthetic(), D, strategy="volume", checker=C)
    x.build("Test", checkpoint=work, max_nodes=3)
    restored = x.resume(work, resume_order="prefix_order")
    assert restored.metadata["stats"]["execution_orders"] == ["volume", "prefix_order"]
    assert int(restored.compare(expected)["same"]) == D.count
    for compress in (False, True):
        path = tmp_path / "test.lsmap"
        expected.save(path, compress=compress)
        assert MapReader(path).meta["summary"] == expected.summary()
        assert SamplingMap.open(path).regions == expected.regions
        old = path.read_bytes()
        for bad in (
            old[:10],
            old[:-1],
            old + b"abc",
            old[:45] + bytes([old[45] ^ 1]) + old[46:],
            old[:-1] + bytes([old[-1] ^ 3]),
        ):
            path.write_bytes(bad)
            with pytest.raises(ValueError):
                SamplingMap.open(path)
    with sqlite3.connect(work / "tree.sqlite3") as conn:
        conn.execute("UPDATE nodes SET token=42 WHERE id=1")
    with pytest.raises(ValueError, match="damaged"):
        x.resume(work)
    assert builder.build("Test", max_seconds=0).counts[0] == D.count
    assert builder.build("Test", max_regions=1).counts[0] == D.count
    refusing = MapBuilder(Synthetic(), D, solver_visits=1)
    assert refusing.build("Test").counts[0] == D.count
    assert refusing.stability("Test")["status"] == "unknown_anchor"


def test_missing_recording():
    class Partial(Synthetic):
        def head(self, prefix):
            if prefix:
                raise MissingPrefix()
            return super().head(prefix)

    partial = MapBuilder(Partial(), D).build("Test")
    assert partial.counts[0] == D.count
    assert partial.metadata["stats"]["missing"] > 0


@pytest.mark.parametrize("seed", [42, 71, 65537])
def test_growth_matches_fresh_maps(seed):
    b = MapBuilder(Synthetic(8), D)
    m = b.build("growth", seed, max_tokens=16)
    for r in m.growth([1, 2, 3, 4, 8, 9, 10, 16]):
        trial = b.build("growth", seed, max_tokens=r["limit"])
        assert r["prefixes"] == trial.summary()["stats"]["nodes"]
        assert r["answers"] == len(trial.answers)
        assert int(r["eog_points"]) == sum(
            trial.counts[i + 1] for i, a in enumerate(trial.answers) if a["stop"] == "eog"
        )
    with pytest.raises(ValueError):
        m.growth([17])
    with pytest.raises(ValueError):
        b.build("growth", seed, max_nodes=1).growth()


def test_bounded_and_unknown_verdict():
    d = Domain([0.5, 0.9, 1, 1.5], 1, 0)
    answers = [
        {"text": str(i), "ids": [i], "stop": "limit", "verdict": v}
        for i, v in enumerate(["pass", "fail", "error"])
    ]
    regions = [(i, i + 1, 0, 1, 0, 1, j) for i, j in enumerate([2, 0, 1, 3])]
    m = SamplingMap(d, answers, regions, {"mode": "strict"})
    r = m.stability(1, 1, 0)
    assert r["token"]["status"] == r["verdict"]["status"] == "bounded"
    assert 0 < r["token"]["lower"] < r["token"]["upper"]
    assert m.stability(1.5, 1, 0)["verdict"] is None
    assert m.stability(0.9, 1, 0)["status"] == "unknown_anchor"


def test_fast_separate():
    fast = MapBuilder(Synthetic(), D, "fast").build("Test")
    strict = MapBuilder(Synthetic(), D).build("Test")
    with pytest.raises(ValueError):
        fast.compare(strict)
    assert fast.compare(strict, allow_different_profiles=True)["different"] == "0"


def test_comparison_survives_json_tuple_roundtrip(tmp_path):
    m = MapBuilder(Synthetic(), D).build("Test")
    m.metadata["profile"]["libc"] = ("glibc", "2.39")
    m.save(tmp_path / "roundtrip.lsmap")
    restored = SamplingMap.open(tmp_path / "roundtrip.lsmap")
    assert m.compare(restored)["different"] == "0"
    restored.metadata["profile"]["libc"][1] = "other"
    with pytest.raises(ValueError):
        m.compare(restored)


def test_cli(tmp_path):
    config = tmp_path / "demo.toml"
    config.write_text("""[model]
backend="synthetic"
[domain]
temperature.grid=[0.5,1.0,1.5]
top_p=0.95
min_p=0.05
[generation]
prompt="Test"
[output]
map="result.lsmap"
checkpoint="resume.lsmwork"
""")

    def cli(*args):
        return json.loads(subprocess.check_output([sys.executable, "-m", "sampling_maps", *args]))

    assert cli("build", config, "--max-nodes", "1")["complete"] is False
    assert cli("resume", tmp_path / "resume.lsmwork")["complete"] is True
    assert cli("verify", tmp_path / "result.lsmap")["valid"]
    assert cli("query", tmp_path / "result.lsmap")["status"] == "known"
    assert cli("inspect", tmp_path / "result.lsmap")["summary"]["points"] == "3"


def test_interrupted_transaction(tmp_path):
    work = tmp_path / "crash.lsmwork"
    script = """from sampling_maps import Domain,MapBuilder,Synthetic
import os,sys
def kill(prefix,head):
 if len(prefix)==3: os._exit(47)
MapBuilder(Synthetic(),Domain(1,.95,.05)).build('Test',checkpoint=sys.argv[1],record_head=kill)
"""
    assert subprocess.run([sys.executable, "-c", script, str(work)], check=False).returncode == 47
    b = MapBuilder(Synthetic(), Domain(1, 0.95, 0.05))
    m = b.resume(work)
    assert m.complete and m.lookup() == b.build("Test").lookup()
