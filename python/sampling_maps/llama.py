"""Optional, pinned llama.cpp executor."""

from __future__ import annotations

import hashlib
import os
import pathlib
import platform
import shutil
import struct
import subprocess
import time
from functools import lru_cache

from .backends import Head, ModelBackend, file_hash

REVISIONS = {
    "llama-b13171": "88405c1afe4557e6e90e078650d94d61a3a568aa",
    "llama-2b4e7f6": "2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a",
}
_dll_dirs = []


@lru_cache(maxsize=32)
def _digest(file, size, mtime):
    return file_hash(file)


def digest(path):
    p = pathlib.Path(path).resolve()
    st = p.stat()
    return _digest(str(p), st.st_size, st.st_mtime_ns)


@lru_cache
def system_identity():
    info = {
        "os": platform.system(),
        "machine": platform.machine(),
        "libc": platform.libc_ver(),
        "cpu": platform.processor(),
    }
    if not info["cpu"] and pathlib.Path("/proc/cpuinfo").exists():
        info["cpu"] = next(
            (
                s.split(":", 1)[1].strip()
                for s in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "unknown",
        )
    if shutil.which("nvidia-smi"):
        try:
            info["cuda"] = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,compute_cap",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=10,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            info["cuda"] = "unavailable"
    return info


def library_digests():
    import psutil

    paths = {p.path for p in psutil.Process().memory_maps() if p.path}
    return {
        pathlib.Path(p).name: digest(p)
        for p in paths
        if pathlib.Path(p)
        .name.lower()
        .startswith(
            ("libllama.", "libggml", "llama.dll", "ggml-", "ggml.dll", "libm.so.", "ucrtbase.dll")
        )
        and pathlib.Path(p).is_file()
    }


def _head(h):
    return Head(tuple(h[0]), tuple(h[1]))


class LlamaCpp(ModelBackend):
    """Use raw formatted text. Special token parsing is enabled, BOS insertion is opt-in."""

    def __init__(
        self,
        model,
        profile="llama-b13171",
        *,
        gpu_layers=99,
        context=3072,
        threads=4,
        parallel=1,
        kv="q4_0",
        add_special=False,
        library_dir=None,
    ):
        path = pathlib.Path(model).resolve(strict=True)
        library_dir = library_dir or os.environ.get("LSM_LLAMA_LIB")
        if os.name == "nt" and library_dir:
            _dll_dirs.append(os.add_dll_directory(str(pathlib.Path(library_dir).resolve())))
        try:
            from . import _llama
        except ImportError as e:
            raise RuntimeError(
                "Build the llama.cpp adapter and set its library path. See docs/quickstart.md."
            ) from e
        if REVISIONS.get(profile) != _llama.revision:
            raise ValueError(f"Adapter built for {_llama.revision}, incompatible profile {profile}")
        self.model_path = str(path)
        self.batch_capacity = parallel
        self.add_special = add_special
        begin = time.perf_counter()
        self.id = {
            "backend": "llama.cpp",
            "revision": _llama.revision,
            "model_sha256": digest(path),
            "adapter": digest(_llama.__file__),
            "system": system_identity(),
            "context": context,
            "threads": threads,
            "parallel": parallel,
            "kv": kv,
            "gpu_layers": gpu_layers,
            "add_special": add_special,
            "batch": 64,
            "flash_attention": True,
        }
        libdir = str(pathlib.Path(library_dir).resolve()) if library_dir else ""
        self.engine = _llama.Model(str(path), gpu_layers, context, threads, parallel, kv, libdir)
        self.id["libraries"] = library_digests()
        self.load_seconds = time.perf_counter() - begin

    def prepare(self, prompt, top_k, max_tokens):
        ids = self.engine.prepare(prompt, top_k, max_tokens, self.add_special)
        return dict(
            self.id,
            prompt_token_count=len(ids),
            prompt_token_sha256=hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
        )

    def head(self, prefix):
        return _head(self.engine.heads([prefix])[0])

    def batch(self, prefixes):
        return [_head(h) for h in self.engine.heads(prefixes)]

    def eog(self, token):
        return self.engine.eog(token)

    def decode(self, ids):
        return self.engine.decode(ids).decode("utf8", errors="replace")

    def stats(self):
        return {"load_s": self.load_seconds, **self.engine.stats()}

    def reference(self, prompt, seed, top_k, max_tokens, point):
        self.prepare(prompt, top_k, max_tokens)
        return self.direct(seed, max_tokens, point)

    def direct(self, seed, max_tokens, point):
        ids, trace = self.engine.direct(seed, max_tokens, *point)
        return tuple(ids), [_head(h) for h in trace]
