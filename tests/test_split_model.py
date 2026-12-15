from __future__ import annotations

import hashlib
import threading

import pytest
from sampling_maps.llama import model_identity
from sampling_maps.thinking import render_template, thinking_opened


def test_digest_publication_refuses_changes_during_parallel_reads(tmp_path, monkeypatch):
    a = tmp_path / "model-00001-of-00002.gguf"
    b = tmp_path / "model-00002-of-00002.gguf"
    a.write_bytes(b"first")
    b.write_bytes(b"second")
    ready = threading.Barrier(2)

    def source(path):
        data = path.read_bytes()
        ready.wait(timeout=10)
        if path == b:
            path.write_bytes(data + b"x")
        return hashlib.sha256(data).hexdigest()

    monkeypatch.setattr("sampling_maps.llama.digest", source)
    with pytest.raises(ValueError, match="changed during"):
        model_identity(a)


def test_split_identity_requires_every_part(tmp_path):
    a = tmp_path / "model-00001-of-00002.gguf"
    b = tmp_path / "model-00002-of-00002.gguf"
    a.write_bytes(b"first")
    with pytest.raises(FileNotFoundError, match="shard"):
        model_identity(a)
    b.write_bytes(b"second")
    with pytest.raises(ValueError, match="first"):
        model_identity(b)
    path, profile = model_identity(tmp_path)
    assert path == a and profile == model_identity(a)[1]
    raw = [hashlib.sha256(data).digest() for data in (b"first", b"second")]
    assert profile["shard_sha256"] == [x.hex() for x in raw]
    assert (
        profile["model_sha256"]
        == hashlib.sha256(b"lsm-gguf-set-v1\x00" + b"".join(raw)).hexdigest()
    )
    b.write_bytes(b"another second file")
    assert model_identity(a)[1] != profile
    other = tmp_path / "single.gguf"
    other.write_bytes(b"first")
    assert model_identity(other)[1] == {"model_sha256": raw[0].hex()}


def test_generation_blocks_and_explicit_effort():
    t = """{%- set effort = reasoning_effort|default('high') if enable_thinking else 'off' -%}
    {{- effort -}}{%- generation -%}{{ messages[-1]['content'] }}{%- endgeneration -%}
    {{- '<think>' -}}{%- if not enable_thinking -%}{{- '</think>' -}}{%- endif -%}"""
    assert render_template(t, "x") == "highx<think>"
    assert render_template(t, "x", thinking=False, reasoning_effort="off") == "offx<think></think>"
    assert render_template(t, "x", reasoning_effort="xhigh") == "xhighx<think>"
    assert render_template(t, "x", reasoning_effort="low") == "lowx<think>"
    for mode, effort in ((True, "off"), (False, "high"), (True, "unsupported")):
        with pytest.raises(ValueError):
            render_template(t, "x", thinking=mode, reasoning_effort=effort)
    assert all(thinking_opened(v) for v in ("question<think>", "<think>\n", "a\n<think>\n \n"))
    assert not thinking_opened("question<think></think>")
