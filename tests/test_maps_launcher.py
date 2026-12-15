"""The setup launcher must protect existing studies and isolate the native path."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "maps.py"


def test_invalid_setup_stops_before_install(tmp_path):
    model = tmp_path / "example.gguf"
    study = tmp_path / "study.toml"
    model.touch()
    study.write_text("original", encoding="utf-8")
    for args, message in [
        (["--model", str(model)], "study.toml exists"),
        (["--model", "missing.gguf"], "existing GGUF"),
        (["--cuda", "12"], "CUDA architecture"),
        (["--jobs", "0"], "positive"),
    ]:
        result = subprocess.run(
            [sys.executable, SCRIPT, "setup", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2 and message in result.stderr
        assert study.read_text(encoding="utf-8") == "original"


def test_runtime_scoped_to_child_process(tmp_path, monkeypatch):
    runtime = runpy.run_path(str(SCRIPT))["runtime"]
    monkeypatch.setitem(runtime.__globals__, "ROOT", tmp_path)
    monkeypatch.setenv("LSM_LLAMA_LIB", "prior")
    with pytest.raises(ValueError, match="Invalid runtime"):
        runtime("../outside")
    with pytest.raises(ValueError, match="No llama"):
        runtime("cpu")
    lib = tmp_path / "build" / "reference" / "sm89" / "bin" / "Release"
    lib.mkdir(parents=True)
    (lib / "llama.dll").touch()
    env = runtime("sm89")
    assert env["LSM_LLAMA_LIB"] == str(lib)
    assert os.environ["LSM_LLAMA_LIB"] == "prior"
    assert any(
        env.get(key, "").split(os.pathsep)[0] == str(lib)
        for key in ["PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"]
    )
