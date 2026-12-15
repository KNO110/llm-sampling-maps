"""Split the last reduction over four warps without changing its addition tree."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace

TAIL = """
    // Store all partials by producer warp. Neighboring lanes always address
    // consecutive banks. Four consumer warps divide the output elements.
    __shared__ float buffer[4][Pack * R][32];
#pragma unroll
    for (int j = 0; j < Pack; ++j) {
#pragma unroll
        for (int i = 0; i < R; ++i)
            buffer[warp][j * R + i][lane] = sums[j][i];
    }
    __syncthreads();
#pragma unroll
    for (int base = 0; base < Pack * R; base += 4) {
        const int e = base + warp;
        if (e < Pack * R) {
            float s = buffer[0][e][lane];
#pragma unroll
            for (int k = 1; k < 4; ++k)
                s = __fadd_rn(s, buffer[k][e][lane]);
            const float total = warp_reduce_sum<32, true>(s);
            if (lane == 0 && begin + e/R < cols)
                out[(begin+e/R)*os + row + e%R] = total;
        }
    }
    (void) rows;
}
"""


def patch(tree: Path) -> None:
    directory = tree / PARENT
    pair = directory / "lsm_pairs.cuh"
    rows = directory / "lsm_rows.cuh"
    if not (tree / ".lsm-lab.json").exists():
        raise ValueError("the lab engine must be installed first")
    code = pair.read_text()
    if "lsm_stripe_rows" in code:
        raise ValueError("apply to a fresh lab checkout")
    split = code.index("    __shared__ float buffer[3]")
    variant = code[code.index("template <ggml_type T") : split]
    copy = replace(variant, "lsm_pair_rows(", "lsm_stripe_rows(") + TAIL
    dispatcher = rows.read_text()
    for shape in ("T, Pack,4", "T, Pack"):
        start = dispatcher.index(f"ggml_cuda_kernel_launch(lsm_pair_rows<{shape}>")
        end = dispatcher.index(";", start) + 1
        original = dispatcher[start:end]
        alternate = original.replace("lsm_pair_rows", "lsm_stripe_rows")
        dispatcher = replace(
            dispatcher,
            original,
            "if (flags & 1048576) {\n            "
            + alternate
            + "\n        } else {\n            "
            + original
            + "\n        }",
        )
    pair.write_text(code + "\n" + copy)
    rows.write_text(dispatcher)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
