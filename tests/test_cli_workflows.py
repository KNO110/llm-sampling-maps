"""Exercise the same offline workflows in text and machine-readable modes."""

import json
from pathlib import Path

import pytest
from sampling_maps import SamplingMap
from sampling_maps.cli import config_file, dispatch, main, parser, viewer_file
from sampling_maps.domain import bits
from sampling_maps.reports import describe, examples, map_path
from sampling_maps.terminal import coordinate, safe


def invoke(*args):
    return dispatch(parser().parse_args([str(x) for x in args]))


def test_catalog_and_small_reports(capsys):
    assert len(examples()) == 12
    for name in examples():
        data = describe(SamplingMap.open(map_path("demo:" + name)), top=2)
        assert data["answers"] == examples()[name]["answers"]
        assert sum(data["numeric_shares"].values()) == pytest.approx(1)
        assert sum(data["verdict_counts"].values()) == data["answers"]
        assert len(data["largest"]) <= 2
        assert "text" not in data["anchor"] and "ids" not in data["anchor"]
    r = invoke("summary", "demo:power")
    assert r["verdict_counts"] == {"pass": 10, "fail": 2, "unrated": 0}
    assert r["numeric_shares"]["fail"] == pytest.approx(0.080398922)
    r = invoke("query", "demo:rotation", "--stability", "--brief")
    assert r["changes"]["verdict"]["first_difference"] == 4344
    assert r["tokens"] == 6543 and r["label"] == 5
    assert '"ids"' not in json.dumps(r)
    assert main(["--json", "query", "demo:power", "--brief"]) == 0
    assert json.loads(capsys.readouterr().out)["tokens"] == 8064
    assert main(["summary", "demo:joint-change", "--text"]) == 0
    assert "Partial map" in capsys.readouterr().out
    assert main(["query", "demo:power", "--brief", "--stability", "--text"]) == 0
    assert "First differing token at index 1,421" in capsys.readouterr().out
    assert main(["--text", "summary", "demo:power"]) == 0
    assert "Numeric share" in capsys.readouterr().out


def test_new_config_and_recovery(tmp_path, capsys):
    path = tmp_path / "test study.toml"
    invoke("init", path)
    cfg = config_file(path)
    assert cfg["model"]["backend"] == "synthetic"
    assert cfg["domain"]["temperature"]["grid"][-1] == 1.0
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        invoke("init", path)
    assert path.read_bytes() == original
    assert main(["build", str(path), "--max-nodes", "1", "--json", "--progress"]) == 0
    stream = capsys.readouterr()
    r = json.loads(stream.out)
    assert not r["complete"] and "pending" in stream.err
    work = Path(r["checkpoint"])
    assert invoke("status", work)["nodes"] == 1
    with pytest.raises(FileExistsError, match="resume-if-exists"):
        invoke("build", path)
    assert invoke("resume", work)["complete"]
    assert invoke("summary", r["map"])["answers"] > 0
    assert invoke("audit", work)["status"] == "planned"
    generated = tmp_path / "model.toml"
    invoke("init", generated, "--model", tmp_path / "local model.gguf", "--gpu-layers", 12)
    model = config_file(generated)
    assert model["model"]["gpu_layers"] == 12 and model["generation"]["max_tokens"] == 16384
    assert model["model"]["model"] == str(tmp_path / "local model.gguf")


def test_protect_inputs_and_checkpoints(tmp_path):
    cfg = tmp_path / "trial.toml"
    invoke("init", cfg)
    result = invoke("build", cfg)
    work = Path(result["checkpoint"])
    for op in ["snapshot", "replay"]:
        for name in [
            "tree.sqlite3",
            "manifest.json",
            "tree.sqlite3-wal",
            "tree.sqlite3-shm",
            "tree.sqlite3-journal",
        ]:
            path = work / name
            old = path.read_bytes() if path.exists() else None
            with pytest.raises(ValueError, match="checkpoint"):
                invoke(op, work, "--output", path)
            assert (path.read_bytes() if path.exists() else None) == old
    with pytest.raises(ValueError, match="separate"):
        invoke("window", result["map"], "-o", result["map"])
    with pytest.raises(ValueError, match="unrelated"):
        invoke("snapshot", work, "-o", cfg)
    assert invoke("audit", work, "--config", cfg)["status"] == "verified"
    assert invoke("resume", work)["complete"]
    assert invoke("verify", result["map"])["valid"]


def test_custom_exports_do_not_include_other_examples(tmp_path):
    try:
        viewer_file()
    except FileNotFoundError:
        pytest.skip("Optional viewer was not built.")
    page = tmp_path / "index.html"
    invoke("export", "-o", page)
    assert 'id="lsm-examples"' in page.read_text(encoding="utf-8")
    invoke("export", "demo:power", "-o", page)
    html = page.read_text(encoding="utf-8")
    assert 'id="embedded-map"' in html
    assert 'id="lsm-examples"' not in html
    with pytest.raises(ValueError, match="separate"):
        invoke("export", "demo:power", "-o", map_path("demo:power"))


def test_help_and_errors(capsys):
    assert main([]) == 0
    help_text = capsys.readouterr().out
    assert "lsm summary demo:power" in help_text
    assert main(["query", "--json"]) == 2
    result = capsys.readouterr()
    assert not result.out and json.loads(result.err)["error"] == "UsageError"
    assert main(["query", "demo:power", "--temperature", "nan", "--json"]) == 1
    assert json.loads(capsys.readouterr().err)["error"] == "ValueError"
    assert main(["summary", "demo:power", "--top", "-1", "--json"]) == 1
    assert "top" in json.loads(capsys.readouterr().err)["message"]
    assert main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["core"] == "Verified"
    assert safe("\x1b[2J") == "\\x1b[2J"
    for v in (0.6, 0.5995346903800964, 1.401298464324817e-45, 3.4028234663852886e38):
        assert bits(float(coordinate(v))) == bits(v)


def test_comparison_direction_and_unknown_mass():
    options = ["--field", "verdict", "--transitions", "--cross-profile"]
    a, b = "demo:schedule", "demo:schedule-plain"
    forward = invoke("compare", a, b, *options)
    reverse = invoke("compare", b, a, *options, "--numeric")
    assert forward["pass_to_fail"] == "17" and forward["fail_to_pass"] == "0"
    assert reverse["fail_to_pass"] == "17/27" and reverse["pass_to_fail"] == "0"
    assert reverse["unknown"] == "2/27" and reverse["fail_to_fail"] == "8/27"
    with pytest.raises(ValueError, match="verdict"):
        invoke("compare", a, b, "--transitions")


def test_point_and_command_overrides(tmp_path):
    p = invoke("query", "demo:power", "--point", "0.5995347,0.95,0.014426229", "--brief")
    assert p["verdict"] == "fail" and p["label"] == 11
    with pytest.raises(ValueError, match="individual"):
        invoke("query", "demo:power", "--point", "0.6,0.95,0", "--min-p", "0")
    cfg = tmp_path / "opts.toml"
    invoke("init", cfg)
    trial = tmp_path / "another run.lsmap"
    result = invoke(
        "build",
        cfg,
        "--seed",
        "71",
        "--max-tokens",
        "3",
        "--checkpoint",
        tmp_path / "work",
        "-o",
        trial,
    )
    assert result["map"] == str(trial)
    assert invoke("summary", trial)["seed"] == 71
    assert invoke("summary", trial)["max_tokens"] == 3
    assert invoke("benchmark", cfg)["results"]
    compact = invoke("stability", cfg, "--compact")
    assert compact["map"].endswith("opts.stability.lsmap")
    assert not (cfg.parent / "out" / "opts.lsmwork").exists()
