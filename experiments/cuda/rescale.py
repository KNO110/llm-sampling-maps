"""Preserve the first V update of the pinned, fully unrolled SM89 kernel."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace


def patch(tree: Path) -> None:
    path = tree / PARENT / "fattn-vec.cuh"
    code = path.read_text()
    if "lsm_unpack4<2>" not in code or "lsm_v == 5" in code:
        raise ValueError("use the value-unpacking checkout before the unroll ablations")
    marker = "        float KQ_max_new[ncols];"
    code = replace(code, marker, marker + "\n        float first_scale[ncols];")
    scaling = """#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }"""
    count = code.count(scaling)
    if count != 2:
        raise ValueError("unexpected attention scale sites")
    # Sinks have their own final rescaling. Only change the per-tile update.
    code = code.replace(
        scaling,
        "            if constexpr (lsm_fold) first_scale[j]=KQ_max_scale; else {\n"
        + scaling
        + "\n            }",
        1,
    )
    start = code.index("// LSM_LEAN_FOLDED")
    for member in ("x", "y"):
        a = f"VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].{member}"
        v = f"tmp[i_VKQ_1].{member}"
        line = f"{a} += {v}*KQ_k[j];"
        pos = code.index(line, start)
        code = (
            code[:pos]
            + f"""{a} = k0 == 0 ?
                            __fmaf_rn(first_scale[j], {a}, __fmul_rn({v}, KQ_k[j])) :
                            __fmaf_rn({v}, KQ_k[j], {a});"""
            + code[pos + len(line) :]
        )
    path.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
