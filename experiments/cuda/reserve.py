"""Allow a separate experiment to allocate just the reachable KV positions.

This runs on a private b13171 lab checkout after applying the CUDA experiment.
It preserves the engine's logical context and all caller-supplied token limits.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

from apply import REV, replace

FILE = "src/llama-kv-cache.cpp"
CONFIG = """
static thread_local uint32_t lsm_requested_cells = 0;
static thread_local uint32_t lsm_reserved_cells = 0;

extern "C" __attribute__((visibility("default"))) int lsm_kv_capacity(int n) {
    if (n >= 0) {
        lsm_requested_cells = uint32_t(n);
        lsm_reserved_cells = 0;
    }
    return int(lsm_reserved_cells);
}

"""
SELECT = """
    if (lsm_requested_cells) {
        if (unified || v_trans || n_seq_max < 2 || n_swa || other || is_indexer ||
            type_k != GGML_TYPE_Q4_0 || type_v != GGML_TYPE_Q4_0 ||
            hparams.n_layer_all != 44 ||
            lsm_requested_cells % 256 || lsm_requested_cells > kv_size) {
            throw std::invalid_argument("unsupported dense prefix KV reservation");
        }
        kv_size = lsm_requested_cells;
        lsm_reserved_cells = kv_size;
    }
"""


def patch(tree, windows=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode("utf-8")

    if git("rev-parse", "HEAD").strip() != REV or not (tree / ".lsm-lab.json").is_file():
        raise ValueError("the b13171 lab clone is required")
    base = git("show", REV + ":" + FILE)
    s = replace(
        base, "llama_kv_cache::llama_kv_cache(\n", CONFIG + "llama_kv_cache::llama_kv_cache(\n"
    )
    s = replace(s, "    v_cells(*v_cells_impl) {\n", "    v_cells(*v_cells_impl) {\n" + SELECT)
    if windows:
        s = s.replace('__attribute__((visibility("default")))', "__declspec(dllexport)")
    path = tree / FILE
    if (
        path.is_symlink()
        or path.resolve().parent != (tree / "src").resolve()
        or path.read_text() not in (base, s)
    ):
        raise ValueError("unexpected changes to cache source")
    if path.read_text() != s:
        path.write_text(s)
    print(FILE, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    p.add_argument("--windows", action="store_true")
    args = p.parse_args()
    patch(args.tree.resolve(), args.windows)
