"""Specialize the measured 3,072-wide Q4_K forward without changing the reduction."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace

CALL = """
    if constexpr (T == GGML_TYPE_Q4_K) {
        if ((flags & 67108864) && inner == 3072 && rows % 4 == 0 &&
            ws == 12 && xs == 96 && cols >= 17 && cols <= 24) {
            const int tiles = flags & 268435456 ? 2 : 3;
            const int width = (cols + tiles - 1) / tiles;
            const bool four = flags & 134217728;
            const dim3 shape(rows / (four ? 4 : 2), tiles);
            const ggml_cuda_kernel_launch_params args(shape, dim3(128), 0, stream);
#define LSM_RUN_EXACT(P) \\
            case P: \\
                if (four) { \\
                    ggml_cuda_kernel_launch(lsm_fixed_rows<T,P,4>, args, w, x, out, rows, cols, os); \\
                } else { \\
                    ggml_cuda_kernel_launch(lsm_fixed_rows<T,P,2>, args, w, x, out, rows, cols, os); \\
                } \\
                return
            switch (width) {
                LSM_RUN_EXACT(6);
                LSM_RUN_EXACT(7);
                LSM_RUN_EXACT(8);
                LSM_RUN_EXACT(9);
                LSM_RUN_EXACT(10);
                LSM_RUN_EXACT(11);
                LSM_RUN_EXACT(12);
            }
#undef LSM_RUN_EXACT
        }
    }
"""


def patch(tree: Path):
    root = tree / PARENT
    pair = root / "lsm_pairs.cuh"
    text = pair.read_text()
    fixed = text[text.index("template <ggml_type T") :]
    fixed = replace(fixed, "lsm_pair_rows(", "lsm_fixed_rows(")
    fixed = replace(
        fixed, "int inner, int rows, int cols, int ws, int xs, int os", "int rows, int cols, int os"
    )
    fixed = replace(
        fixed,
        "    constexpr int qk =",
        """
    constexpr int inner = 3072;
    constexpr int ws = 12;
    constexpr int xs = 96;
    constexpr int qk =""",
    )
    fixed = replace(
        fixed, "    for (int b = tid/group;", "#pragma unroll\n    for (int b = tid/group;"
    )
    pair.write_text(text + "\n" + fixed)
    rows = root / "lsm_rows.cuh"
    marker = "    int pack = (flags >> 8) & 31;"
    rows.write_text(replace(rows.read_text(), marker, CALL + marker))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
