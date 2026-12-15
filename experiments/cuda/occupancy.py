"""Fit four folded attention blocks per SM when register allocation permits."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import HERE, PARENT, replace


def patch(tree: Path) -> None:
    directory = tree / PARENT
    vec = directory / "fattn-vec.cuh"
    code = vec.read_text()
    if "float first_scale[ncols]" not in code or "tail_steps" not in code:
        raise ValueError("use the peeled rescaling version")
    (directory / "lsm_key_reduce.cuh").write_bytes((HERE / "lsm_key_shared.cuh").read_bytes())
    code = replace(
        code,
        "__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), 1)",
        "__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), (lsm_fold ? 4 : 1))",
    )
    vec.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
