from __future__ import annotations

import pytest
from sampling_maps import CudaTree, LlamaCpp
from sampling_maps.cli import create_model
from sampling_maps.cuda_tree import _Kernel


def test_cuda_config_requires_trusted_runtime(monkeypatch):
    monkeypatch.delenv("LSM_LLAMA_LIB", raising=False)
    with pytest.raises(ValueError, match="trusted CUDA tree"):
        CudaTree("unused", parallel=3)
    with pytest.raises(ValueError, match="trusted native libraries"):
        create_model({"backend": "cuda-tree", "library_dir": "untrusted", "parallel": 2})
    with pytest.raises(ValueError, match="physical_kv_rows"):
        CudaTree("unused", parallel=8, context=1024, physical_kv_rows=4096)
    with pytest.raises(ValueError, match="parallel"):
        CudaTree("unused", parallel=1)
    with pytest.raises(ValueError, match="unsupported CUDA"):
        CudaTree("unused", parallel=4, kernel="invalid")


def test_runtime_scopes_restore_previous_mode(monkeypatch):
    modes = []
    value = 7

    def toggle(mode):
        nonlocal value
        old = value
        value = mode
        modes.append(mode)
        return old

    control = _Kernel.__new__(_Kernel)
    control.flags = 35
    control.set_flag = toggle
    model = CudaTree.__new__(CudaTree)
    model._kernels = control

    def fake_prepare(self, *args):
        return value

    def stop(self, *args):
        assert value == 35
        raise RuntimeError("no device")

    monkeypatch.setattr(LlamaCpp, "prepare", fake_prepare)
    monkeypatch.setattr(LlamaCpp, "batch", stop)
    assert model.prepare("prompt", 20, 64) == 0
    with pytest.raises(RuntimeError, match="no device"):
        model.batch([(2,)])
    assert value == 7 and modes == [0, 7, 35, 7]


def test_cache_reservation_resets_on_error():
    calls = []

    def request(rows):
        calls.append(rows)
        return 0

    control = _Kernel.__new__(_Kernel)
    control.rows = 512
    control.reserve = request
    with pytest.raises(ValueError, match="allocation"), control.allocation():
        pass
    assert calls == [512, -1, 0]
    with pytest.raises(MemoryError), control.allocation():
        raise MemoryError
    assert calls[-2:] == [512, 0]
