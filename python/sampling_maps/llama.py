"""Optional, pinned llama.cpp executor."""

from __future__ import annotations

import codecs
import hashlib
import os
import pathlib
import platform
import re
import shutil
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from .backends import Head, ModelBackend, file_hash
from .resources import memory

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


def model_files(path):
    """Resolve the first GGUF and every numbered sibling, including embedding tables."""
    p = pathlib.Path(path).resolve(strict=True)
    if p.is_dir():
        candidates = list(p.glob("*-00001-of-?????.gguf"))
        if len(candidates) != 1:
            raise ValueError("specify one split GGUF or its first shard")
        p = candidates[0]
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", p.name)
    if not match:
        return (p,)
    base, first, count = match.groups()
    if first != "00001" or int(count) < 1:
        raise ValueError("start from the first split GGUF file")
    files = tuple(p.with_name(f"{base}-{j:05d}-of-{count}.gguf") for j in range(1, int(count) + 1))
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f"missing GGUF shard {f.name}")
    return files


def model_identity(path):
    files = model_files(path)
    if len(files) == 1:
        return files[0], {"model_sha256": digest(files[0])}
    # Each shard has its own SHA-256 chain. Map preserves the file order
    # used in the combined identity, even when the last part finishes first.
    before = [(s.st_size, s.st_mtime_ns, s.st_ino) for s in map(os.stat, files)]
    with ThreadPoolExecutor(max_workers=min(4, len(files))) as pool:
        hashes = list(pool.map(digest, files))
    after = [(s.st_size, s.st_mtime_ns, s.st_ino) for s in map(os.stat, files)]
    if before != after:
        raise ValueError("model shards changed during digest computation")
    key = hashlib.sha256(b"lsm-gguf-set-v1\x00" + b"".join(bytes.fromhex(h) for h in hashes))
    return files[0], {"model_sha256": key.hexdigest(), "shard_sha256": hashes}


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

    length_invariant = True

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
        vram_fraction=0.90,
        auto_batch=False,
        device_top_k=False,
        snapshot_mib=0,
        snapshot_verify=True,
        snapshot_min_tokens=32,
        branch_slots=0,
        fork_mib=0,
        pool_rows=0,
        stream_kv=False,
        stream_width=None,
        reuse_prompt_slot=False,
        guarded_top_k=False,
    ):
        if type(stream_kv) is not bool or type(guarded_top_k) is not bool:
            raise ValueError("stream_kv and guarded_top_k must be booleans")
        if type(reuse_prompt_slot) is not bool or (reuse_prompt_slot and not stream_kv):
            raise ValueError("reuse_prompt_slot requires independent KV streams")
        if stream_kv and (parallel < 2 or auto_batch):
            raise ValueError(
                "separate KV streams require a fixed parallel capacity of at least two"
            )
        if stream_kv and parallel > 64:
            if not reuse_prompt_slot or parallel > 128:
                raise ValueError("more than 64 histories require at most 128 reclaimed lanes")
            if stream_width is None:
                stream_width = 64
        if stream_width is not None and (
            not stream_kv
            or type(stream_width) is not int
            or not 1 <= stream_width <= min(64, parallel)
        ):
            raise ValueError("stream_width must be within the parallel stream capacity")
        if type(pool_rows) is not int or (
            pool_rows
            and (
                not stream_kv
                or reuse_prompt_slot
                or parallel > 24
                or pool_rows % 256
                or pool_rows < 2 * context + 256
                or pool_rows > context * (parallel + 1)
            )
        ):
            raise ValueError("pool_rows needs a compatible whole-state cache")
        if pool_rows and stream_width is None:
            stream_width = min(parallel, 8)
        if (guarded_top_k or stream_kv) and device_top_k:
            raise ValueError("the stream and guarded selection profiles require host logits")
        if type(branch_slots) is not int or not 0 <= branch_slots <= 8:
            raise ValueError("branch_slots must be an integer from zero through eight")
        if branch_slots and (parallel != 1 or snapshot_mib or device_top_k):
            raise ValueError("branch slots need one sequence and host sampling without snapshots")
        if type(fork_mib) is not int or not 0 <= fork_mib <= 32768:
            raise ValueError("fork_mib must be an integer from 0 to 32768")
        if fork_mib and (parallel != 1 or snapshot_mib or device_top_k or branch_slots):
            raise ValueError("host forks need one sequence, no device sampler and no other cache")
        if type(snapshot_mib) is not int or not 0 <= snapshot_mib <= 32768:
            raise ValueError("snapshot_mib must be an integer from 0 to 32768")
        if snapshot_mib and (parallel != 1 or device_top_k):
            raise ValueError("snapshot mode needs a single sequence and host sampling")
        if (
            type(snapshot_verify) is not bool
            or type(snapshot_min_tokens) is not int
            or not 1 <= snapshot_min_tokens <= 1048576
        ):
            raise ValueError("invalid KV snapshot options")
        path = model_files(model)[0]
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
        self.experimental = bool(
            device_top_k or snapshot_mib or fork_mib or branch_slots or stream_kv or guarded_top_k
        )
        self.add_special = add_special
        begin = time.perf_counter()
        self.id = {
            "backend": "llama.cpp",
            "device_top_k": bool(device_top_k),
            "revision": _llama.revision,
            **model_identity(path)[1],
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
        if not 0 < vram_fraction <= 1:
            raise ValueError("vram_fraction must be in (0,1]")
        before = memory(allow_cli=True) if gpu_layers else None
        self.peak_vram = None
        self.vram_limit = None if not before else before[1] + int(before[0] * vram_fraction)
        extra = (branch_slots,) if branch_slots else ()
        if stream_kv or guarded_top_k:
            extra = (branch_slots, stream_kv, guarded_top_k)
            if reuse_prompt_slot:
                extra += (True,)
            elif pool_rows:
                extra += (False, pool_rows)
        while True:
            try:
                self.engine = _llama.Model(
                    str(path),
                    gpu_layers,
                    context,
                    threads,
                    parallel,
                    kv,
                    libdir,
                    device_top_k,
                    *extra,
                )
                after = memory(allow_cli=True) if before else None
                if after:
                    self.peak_vram = after[1]
                    if after[1] > self.vram_limit:
                        del self.engine
                        raise MemoryError("model and KV exceed the available VRAM budget")
                break
            except (MemoryError, ValueError) as e:
                if (
                    not auto_batch
                    or parallel == 1
                    or (not isinstance(e, MemoryError) and "context creation" not in str(e))
                ):
                    raise
                parallel = max(1, parallel // 2)
        self.batch_capacity = parallel
        if stream_kv:
            width = stream_width or parallel
            self.engine.configure_streams(width)
            self.id.update(stream_kv=True, stream_width=width)
            if reuse_prompt_slot:
                self.id.update(reuse_prompt_slot=True)
            if pool_rows:
                self.id.update(pool_rows=pool_rows)
                self.lane_limit = self.engine.lane_limit
            self.advance_rows = self._advance_rows
        if guarded_top_k:
            self.id["guarded_top_k"] = True
        if branch_slots:
            self.retain_branch = self.engine.retain_branch
            self.id["branch_slots"] = branch_slots
        if fork_mib:
            self.engine.configure_forks(fork_mib)
            self.retain_branch = self.engine.retain_branch
            self.id["fork_mib"] = fork_mib
        if snapshot_mib:
            self.engine.configure_snapshots(snapshot_mib, snapshot_verify, snapshot_min_tokens)
            self.id.update(
                snapshot_mib=snapshot_mib,
                snapshot_verify=snapshot_verify,
                snapshot_min_tokens=snapshot_min_tokens,
            )
        self.id["parallel"] = parallel
        self.id["batch"] = 128 if parallel + int(not reuse_prompt_slot) > 64 else 64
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

    def advance(self, token, depth):
        return _head(self.engine.advance(token, depth))

    def _advance_rows(self, parents, last_tokens, depth):
        return [_head(h) for h in self.engine.advance_rows(parents, last_tokens, depth)]

    def render_chat(self, user, system=None, thinking=True, reasoning_effort=None):
        from .thinking import render_template

        return render_template(
            self.engine.chat_template(), user, system, thinking, reasoning_effort
        )

    def eog(self, token):
        return self.engine.eog(token)

    def decode(self, ids):
        return self.engine.decode(ids).decode("utf8", errors="replace")

    def stable_text(self, prefix):
        # A token boundary may be inside a UTF-8 code point.
        return codecs.utf_8_decode(self.engine.decode(prefix), "replace", False)[0]

    def stats(self):
        if self.vram_limit is not None and (current := memory()):
            self.peak_vram = max(self.peak_vram or 0, current[1])
        return {
            "load_s": self.load_seconds,
            "peak_device_bytes": self.peak_vram,
            "device_budget_bytes": self.vram_limit,
            **self.engine.stats(),
        }

    def reference(self, prompt, seed, top_k, max_tokens, point):
        self.prepare(prompt, top_k, max_tokens)
        return self.direct(seed, max_tokens, point)

    def direct(self, seed, max_tokens, point):
        ids, trace = self.engine.direct(seed, max_tokens, *point)
        return tuple(ids), [_head(h) for h in trace]
