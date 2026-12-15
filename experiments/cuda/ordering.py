"""Separate unroll factors and rounding choices in the folded attention tests."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace


def patch(tree: Path) -> None:
    directory = tree / PARENT
    vec = directory / "fattn-vec.cuh"
    key = directory / "lsm_key_reduce.cuh"
    code = vec.read_text()
    folded = key.read_text()
    if "lsm_unpack4<2>" not in code or not (tree / ".lsm-lab.json").exists():
        raise ValueError("use the lab checkout with both value conversions")
    folded = replace(folded, "template <int C>", "template <int C, int rounds>")
    folded = replace(folded, "#pragma unroll 1", "#pragma unroll rounds")
    code = replace(
        code,
        "lsm_query_fragments<ncols> query_parts;",
        "lsm_query_fragments<ncols, (lsm_v == 3 ? 4 : 1)> query_parts;",
    )
    code = replace(
        code,
        "if constexpr (lsm_fold) { // LSM_LEAN_FOLDED\n#pragma unroll 4",
        """if constexpr (lsm_fold && lsm_v != 4) { // LSM_LEAN_FOLDED
        constexpr int rounds_value = lsm_v == 6 ? 8 : lsm_v == 7 ? 16 : 4;
#pragma unroll rounds_value""",
    )
    first = code.index("// LSM_LEAN_FOLDED")
    for member in ("x", "y"):
        a = f"VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].{member}"
        b = f"tmp[i_VKQ_1].{member}"
        line = f"{a} += {b}*KQ_k[j];"
        pos = code.index(line, first)
        code = (
            code[:pos]
            + f"if constexpr (lsm_v == 5) {a} = __fmaf_rn({b}, KQ_k[j], {a});\n"
            + "                        else "
            + code[pos:]
        )
    # Restrict the extra templates to the three-head variant.
    tmpl = "flash_attn_ext_vec<D,3,type_K,type_V,false,false,false,true,true"
    line = f"if (lsm_flags() & 2097152) alternate={tmpl},1>;"
    code = replace(
        code,
        line,
        "".join(
            f"if (lsm_flags() & {1 << (21 + i)}) alternate={tmpl},{i}>;\n                        else "
            for i in range(3, 8)
        )
        + line,
    )
    key.write_text(folded)
    vec.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
