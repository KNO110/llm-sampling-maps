from __future__ import annotations

import pytest
from sampling_maps import CudaTree, LlamaCpp
from sampling_maps.cli import create_model
from sampling_maps.cuda_tree import _Growth, _Kernel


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


@pytest.mark.parametrize(
    "options",
    [
        {"parallel": 9},
        {"parallel": 2, "kv": "f16"},
        {"parallel": 4, "physical_kv_rows": 512},
        {"parallel": 3, "reuse_prompt_slot": True},
    ],
)
def test_hybrid_requires_whole_lanes(options):
    with pytest.raises(ValueError, match="whole-state"):
        CudaTree("unused", kernel="qwen4", **options)


def test_shortlist_needs_a_supported_sampler():
    with pytest.raises(ValueError, match="shortlist"):
        CudaTree("unused", kernel="adaptive", parallel=2, shortlist=1)
    model = CudaTree.__new__(CudaTree)
    model.id = {"shortlist": True}
    with pytest.raises(ValueError, match="top_k=20"):
        model.prepare("prompt", 10, 1024)
    with pytest.raises(ValueError, match="qwen4-wide"):
        CudaTree("unused", kernel="qwen4", parallel=15, stream_width=15, pool_rows=16384)


@pytest.mark.parametrize(
    "options",
    [
        {"fork_mib": -1},
        {"fork_mib": True},
        {"fork_mib": 32769},
        {"fork_mib": 256, "parallel": 2},
        {"fork_mib": 512, "branch_slots": 2},
        {"fork_mib": 512, "snapshot_mib": 1024},
    ],
)
def test_whole_host_states_do_not_mix_with_other_caches(options):
    with pytest.raises(ValueError, match="fork"):
        LlamaCpp("unused", **options)


@pytest.mark.parametrize("rows", [-1, True, 6144, 6401, 256000])
def test_pooled_layout_checks_capacity_before_loading_weights(rows):
    with pytest.raises(ValueError, match="pool_rows"):
        LlamaCpp("unused", parallel=15, stream_kv=True, context=3072, pool_rows=rows)
    with pytest.raises(ValueError, match="pool_rows"):
        CudaTree("unused", parallel=15, kernel="adaptive", pool_rows=rows)


def test_cache_growth_obeys_live_budget_and_full_target():
    g = _Growth(48, 4096, 18432, 8192)
    g.start(360, 16384)
    assert g.next_layout(3736) is None
    expected = [(24, 8192), (12, 16384), (11, 16896)]
    for step, layout in zip((3737, 7833, 16025), expected, strict=True):
        assert g.next_layout(step) == layout
        g.update(*layout)
        assert g.limit(step) * g.rows <= g.budget
    assert g.next_layout(16384) is None
    # A resumed run can skip two layout changes at once.
    h = _Growth(48, 4096, 18432, 8192)
    h.start(360, 16384)
    assert h.next_layout(16384) == expected[-1]
    with pytest.raises(ValueError):
        h.next_layout(32768)


def test_too_small_kv_plan_is_rejected_before_model_load():
    with pytest.raises(ValueError, match="two full contexts"):
        CudaTree(
            "unused",
            parallel=3,
            context=8192,
            physical_kv_rows=2048,
            grow_cache=True,
            reuse_prompt_slot=True,
        )
    with pytest.raises(ValueError, match="growth_mib"):
        CudaTree("unused", parallel=4, growth_mib=1024)
    with pytest.raises(ValueError, match="deferred_mib"):
        CudaTree("unused", parallel=4, deferred_mib=64)
    with pytest.raises(ValueError, match="deferred_mib"):
        CudaTree("unused", parallel=4, reuse_prompt_slot=True, deferred_mib=40000)
