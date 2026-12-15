"""Experimental CUDA execution for a locally built, pinned llama.cpp backend."""

from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from pathlib import Path

import psutil

from .llama import LlamaCpp, digest, library_digests
from .storage import require

# The public presets deliberately exclude arithmetic variants which were
# tested only on isolated matrix products. Low-level flags stay in experiments.
_PRESETS = {
    "paired": (35, 1),
    "grouped": (51, 3),
    "folded": (16435, 7),
    "adaptive": (49203, 15),
    "shared": (33603643, 35),
    "qwen4": (9371683, 17),
    "qwen4-wide": (1770979363, 209),
}


def _entry(lib, name, params):
    try:
        f = getattr(lib, name)
    except AttributeError as exc:
        raise RuntimeError(f"Missing {name}. Build the pinned CUDA tree extension.") from exc
    f.restype = ctypes.c_int
    f.argtypes = params
    return f


class _Kernel:
    def __init__(self, root, setting, physical_rows, shortlist=False):
        self.flags, required = _PRESETS[setting]
        if shortlist:
            required |= 32
        if os.name == "nt":
            self.cookie = os.add_dll_directory(str(root))
        self.plugin = (
            root / ("ggml-cuda.dll" if os.name == "nt" else "libggml-cuda.so.1")
        ).resolve(strict=True)
        self.llama = (root / ("llama.dll" if os.name == "nt" else "libllama.so.1")).resolve(
            strict=True
        )
        self.runtime = ctypes.CDLL(str(self.plugin))
        self.engine = ctypes.CDLL(str(self.llama))
        version = _entry(self.runtime, "lsm_tree_features", [])()
        self.features = version
        if setting == "qwen4-wide":
            require(
                _entry(self.runtime, "lsm_qwen4_vector_profile", [])() == self.flags,
                "the wide profile requires the singleton indexer",
            )
        if setting == "shared":
            require(
                _entry(self.runtime, "lsm_shared_attention_profile", [])() == self.flags,
                "different shared attention arithmetic",
            )
        require(
            version >> 8 == 1 and (version & required) == required,
            "The installed tree extension does not support this kernel preset",
        )
        require(
            _entry(self.runtime, "ggml_backend_cuda_get_device_count", [])() > 0,
            "The CUDA tree backend has no visible CUDA device",
        )
        self.set_flag = _entry(self.runtime, "lsm_lab_mode", [ctypes.c_int])
        self.rows = physical_rows
        self.reserve = None
        if physical_rows:
            self.reserve = _entry(self.engine, "lsm_kv_capacity", [ctypes.c_int])

    @contextmanager
    def allocation(self, rows=None):
        if not self.reserve:
            yield
            return
        amount = self.rows if rows is None else rows
        self.reserve(amount)
        try:
            yield
            require(self.reserve(-1) == amount, "physical cache allocation was not applied")
        finally:
            self.reserve(0)

    def verify_linkage(self):
        shared = library_digests()
        for path in (self.plugin, self.llama):
            require(shared.get(path.name) == digest(path), "unexpected CUDA tree library digest")
            names = [
                k for k in shared if k.lower().startswith(path.name.lower().split(".")[0] + ".")
            ]
            require(len(names) == 1, "multiple runtime builds loaded. Start a fresh process")

    def call(self, decode, callback, *args):
        previous = self.set_flag(self.flags if decode else 0)
        try:
            return callback(*args)
        finally:
            self.set_flag(previous)


class CudaTree(LlamaCpp):
    """Run independent prefix lanes on a patched library in fast mode.

    Use a dedicated process, an explicit trusted library directory, and a
    separate unmodified singleton control. No global equality is promised.
    """

    def __init__(
        self,
        model,
        *,
        parallel,
        kernel="paired",
        context=3072,
        threads=4,
        gpu_layers=99,
        kv="q4_0",
        add_special=False,
        library_dir=None,
        vram_fraction=0.90,
        stream_width=None,
        reuse_prompt_slot=False,
        physical_kv_rows=None,
        shortlist=False,
        pool_rows=0,
        grow_cache=False,
        growth_mib=0,
        deferred_mib=0,
    ):
        require(
            type(parallel) is int and 2 <= parallel <= (128 if reuse_prompt_slot else 64),
            "parallel must be 2 through 64, or up to 128 when reclaiming prompt storage",
        )
        require(isinstance(kernel, str) and kernel in _PRESETS, "unsupported CUDA tree kernel")
        require(type(gpu_layers) is int and gpu_layers > 0, "CUDA offload is required")
        require(type(shortlist) is bool, "shortlist must be a boolean")
        require(kernel != "shared" or kv == "q4_0", "shared attention requires q4_0 KV")
        require(
            type(grow_cache) is bool
            and type(growth_mib) is int
            and 0 <= growth_mib <= 32768
            and (grow_cache or not growth_mib),
            "growth_mib requires grow_cache and a bounded host budget",
        )
        hybrid = kernel in ("qwen4", "qwen4-wide")
        require(
            type(deferred_mib) is int
            and 0 <= deferred_mib <= 32768
            and (not deferred_mib or (not hybrid and reuse_prompt_slot)),
            "deferred_mib requires reclaimed dense lanes and a bounded host budget",
        )
        require(not pool_rows or hybrid, "pool_rows requires qwen4")
        if hybrid:
            require(
                parallel <= (24 if pool_rows else 8)
                and not reuse_prompt_slot
                and physical_kv_rows is None
                and kv == "q4_0",
                "qwen4 needs whole-state lanes, a separate prompt and q4_0 KV",
            )
            if type(stream_width) is int and stream_width > 8:
                require(
                    kernel == "qwen4-wide" and pool_rows,
                    "more than eight rows per forward requires qwen4-wide and pool_rows",
                )
        if physical_kv_rows is not None:
            require(
                type(physical_kv_rows) is int
                and 256 <= physical_kv_rows <= context
                and physical_kv_rows % 256 == 0
                and kv == "q4_0",
                "physical_kv_rows needs a positive multiple of 256 within the q4_0 context",
            )
        if grow_cache:
            require(
                not hybrid
                and reuse_prompt_slot
                and physical_kv_rows
                and context % 256 == 0
                and parallel * physical_kv_rows >= 2 * context,
                "grow_cache needs dense reclaimed lanes for at least two full contexts",
            )
        root = library_dir or os.environ.get("LSM_LLAMA_LIB")
        if not root:
            raise ValueError("Set LSM_LLAMA_LIB to the trusted CUDA tree library directory")
        folder = Path(root).resolve(strict=True)
        self._kernels = _Kernel(folder, kernel, physical_kv_rows, shortlist)
        with self._kernels.allocation():
            super().__init__(
                model,
                profile="llama-b13171",
                gpu_layers=gpu_layers,
                context=context,
                threads=threads,
                parallel=parallel,
                kv=kv,
                add_special=add_special,
                library_dir=folder,
                vram_fraction=vram_fraction,
                stream_width=stream_width,
                stream_kv=True,
                guarded_top_k=True,
                reuse_prompt_slot=reuse_prompt_slot,
                pool_rows=pool_rows,
            )
        self._kernels.verify_linkage()
        if hybrid:
            require(
                hasattr(self.engine, "architecture") and self.engine.architecture() == "qwen4exp",
                "qwen4 requires the Qwen4 hybrid GGUF and an updated native adapter",
            )
            self.id["hybrid_streams"] = True
        elif hasattr(self.engine, "architecture"):
            require(self.engine.architecture() != "qwen4exp", "use the qwen4 CUDA tree preset")
        if shortlist:
            require(hasattr(self.engine, "enable_shortlist"), "build with LSM_CUDA_SHORTLIST=ON")
            self.engine.enable_shortlist()
            self.id["shortlist"] = True
        self.id.update(cuda_tree=kernel, cuda_lab_flags=self._kernels.flags)
        if physical_kv_rows:
            self.engine.constrain_cache(physical_kv_rows)
            self.id["physical_kv_rows"] = physical_kv_rows
        if deferred_mib:
            self.engine.configure_deferred(deferred_mib)
            self.save_deferred = self.engine.save_deferred
            self.id["deferred_mib"] = deferred_mib
        if grow_cache:
            self.engine.start_growth(context)
            self._growth = _Growth(parallel, physical_kv_rows, context, growth_mib)
            self.id.update(grow_cache=True, growth_mib=growth_mib, growth_policy=1)
            self.lane_limit = self._growth.limit
            self.ensure_depth = self._grow

    def prepare(self, prompt, top_k, max_tokens):
        if getattr(self, "id", {}).get("shortlist") and top_k != 20:
            raise ValueError("shortlist currently requires top_k=20")
        growth = getattr(self, "_growth", None)
        if growth:
            require(not growth.changed, "use a fresh backend after a change of cache layout")
        profile = self._kernels.call(False, super().prepare, prompt, top_k, max_tokens)
        if growth:
            growth.start(profile["prompt_token_count"], max_tokens)
        return profile

    def _grow(self, depth):
        state = self._growth
        target = state.next_layout(depth)
        if target is None:
            return True
        lanes, rows = target
        available = max(0, self._growth.ram_limit - psutil.Process().memory_info().rss)
        host_mib = min(state.host_mib, available // (1 << 20))
        with self._kernels.allocation(rows):
            preserved = self._kernels.call(False, self.engine.resize_cache, lanes, rows, host_mib)
        state.update(lanes, rows)
        return preserved

    def growth_ram_limit(self, bytes_available):
        self._growth.ram_limit = bytes_available

    def head(self, prefix):
        return self._kernels.call(True, super().head, prefix)

    def batch(self, prefixes):
        return self._kernels.call(True, super().batch, prefixes)

    def _advance_rows(self, parents, last_tokens, depth):
        return self._kernels.call(True, super()._advance_rows, parents, last_tokens, depth)

    def direct(self, seed, max_tokens, point):
        return self._kernels.call(True, super().direct, seed, max_tokens, point)


class _Growth:
    """Keep the original row budget as prefixes exceed the initial reservation."""

    def __init__(self, lanes, rows, context, host_mib):
        self.budget = lanes * rows
        self.lanes, self.rows = lanes, rows
        self.context, self.host_mib = context, host_mib
        self.ram_limit = 48 << 30
        self.changed = False

    def start(self, prompt, limit):
        require(0 < prompt < self.rows and prompt + limit <= self.context, "invalid initial cache")
        self.prompt = prompt
        self.maximum = (prompt + limit + 255) // 256 * 256

    def limit(self, depth):
        return self.lanes

    def next_layout(self, depth):
        end = self.prompt + depth
        if end <= self.rows:
            return None
        require(end <= self.maximum, "input exceeds the planned KV context")
        rows = self.rows
        while end > rows:
            rows = min(rows * 2, self.maximum)
        lanes = self.budget // rows
        require(2 <= lanes <= self.lanes, "invalid growth geometry")
        return lanes, rows

    def update(self, lanes, rows):
        self.lanes, self.rows = lanes, rows
        self.changed = True
