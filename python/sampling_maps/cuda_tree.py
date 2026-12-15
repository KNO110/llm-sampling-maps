"""Experimental CUDA execution for a locally built, pinned llama.cpp backend."""

from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from pathlib import Path

from .llama import LlamaCpp, digest, library_digests
from .storage import require

# The public presets deliberately exclude arithmetic variants which were
# tested only on isolated matrix products. Low-level flags stay in experiments.
_PRESETS = {
    "paired": (35, 1),
    "grouped": (51, 3),
    "folded": (16435, 7),
    "adaptive": (49203, 15),
    "qwen4": (9371683, 17),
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
    def allocation(self):
        if not self.reserve:
            yield
            return
        self.reserve(self.rows)
        try:
            yield
            require(self.reserve(-1) == self.rows, "physical cache allocation was not applied")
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
    ):
        require(type(parallel) is int and 2 <= parallel <= 64, "parallel must be 2 through 64")
        require(isinstance(kernel, str) and kernel in _PRESETS, "unsupported CUDA tree kernel")
        require(type(gpu_layers) is int and gpu_layers > 0, "CUDA offload is required")
        require(type(shortlist) is bool, "shortlist must be a boolean")
        require(not pool_rows or kernel == "qwen4", "pool_rows requires qwen4")
        if kernel == "qwen4":
            require(
                parallel <= (24 if pool_rows else 8)
                and not reuse_prompt_slot
                and physical_kv_rows is None
                and kv == "q4_0",
                "qwen4 needs whole-state lanes, a separate prompt and q4_0 KV",
            )
        if physical_kv_rows is not None:
            require(
                type(physical_kv_rows) is int
                and 256 <= physical_kv_rows <= context
                and physical_kv_rows % 256 == 0
                and kv == "q4_0",
                "physical_kv_rows needs a positive multiple of 256 within the q4_0 context",
            )
        root = library_dir or os.environ.get("LSM_LLAMA_LIB")
        if not root:
            raise ValueError("Set LSM_LLAMA_LIB to the trusted CUDA tree library directory")
        folder = Path(root).resolve(strict=True)
        self._kernels = _Kernel(folder, kernel, physical_kv_rows, shortlist)
        if kernel == "qwen4" and type(stream_width) is int and stream_width > 8:
            require(self._kernels.features & 64, "wide forwards require the whole-batch build")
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
        if kernel == "qwen4":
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

    def prepare(self, prompt, top_k, max_tokens):
        if getattr(self, "id", {}).get("shortlist") and top_k != 20:
            raise ValueError("shortlist currently requires top_k=20")
        return self._kernels.call(False, super().prepare, prompt, top_k, max_tokens)

    def head(self, prefix):
        return self._kernels.call(True, super().head, prefix)

    def batch(self, prefixes):
        return self._kernels.call(True, super().batch, prefixes)

    def _advance_rows(self, parents, last_tokens, depth):
        return self._kernels.call(True, super()._advance_rows, parents, last_tokens, depth)

    def direct(self, seed, max_tokens, point):
        return self._kernels.call(True, super().direct, seed, max_tokens, point)
