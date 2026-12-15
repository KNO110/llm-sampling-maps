"""Explore shorter register lifetimes in folded Q4_0 attention on a disposable tree."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace


def patch(tree: Path, keys: int, values: int):
    root = tree / PARENT
    vec = root / "fattn-vec.cuh"
    key = root / "lsm_key_reduce.cuh"
    if not (tree / ".lsm-lab.json").exists() or not key.exists():
        raise ValueError("install the GQA lab engine first")
    if keys not in {1, 2, 4} or values not in {1, 2, 4, 8, 16}:
        raise ValueError("unsupported unroll factor")
    # Do not change the body, register allocation or occupancy of the original
    # kernel used by launch_fattn to determine the number of split-K blocks.
    code = vec.read_text()
    folded = key.read_text()
    if "LSM_LEAN_FOLDED" in code:
        raise ValueError("apply to a fresh lab checkout")
    marker = "                    default:\n                        group=1;"
    code = replace(
        code,
        marker,
        """                    case 3:
                        group=6;
                        alternate=flash_attn_ext_vec<D,6,type_K,type_V,false,false,false,true,true>;
                        break;
"""
        + marker,
    )
    marker = "#pragma unroll\n        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter) {"
    begin = code.index(marker)
    end = code.index("\n        }", begin) + len("\n        }")
    body = code[begin:end]
    light = body.replace("#pragma unroll", f"#pragma unroll {values}", 1)
    code = replace(
        code,
        body,
        "        if constexpr (lsm_fold) { // LSM_LEAN_FOLDED\n"
        + light
        + "\n        } else {\n"
        + body
        + "\n        }",
    )
    loop = "\n        for (int round = 0; round < 4; ++round) {"
    folded = replace(folded, "#pragma unroll" + loop, f"#pragma unroll {keys}" + loop)
    key.write_text(folded)
    vec.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    p.add_argument("--keys", type=int, default=1)
    p.add_argument("--values", type=int, default=4)
    a = p.parse_args()
    patch(a.tree.resolve(), a.keys, a.values)
