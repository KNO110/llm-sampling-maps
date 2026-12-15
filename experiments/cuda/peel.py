"""Move the distinct rounded first update outside the regular V loop."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace


def patch(tree: Path) -> None:
    path = tree / PARENT / "fattn-vec.cuh"
    code = path.read_text()
    if "float first_scale[ncols]" not in code:
        raise ValueError("use the explicit rescaling profile")
    start = code.index("#pragma unroll 4", code.index("// LSM_LEAN_FOLDED"))
    end = code.index("\n        } else {\n#pragma unroll\n        for (int k0", start)
    body = code[start:end]
    head = replace(body, "k0 < WARP_SIZE;", "k0 < 4;")
    tail = replace(body, "int k0 = 0;", "int k0 = 4;").replace("k0 == 0 ?", "false ?")
    tail = replace(
        tail,
        "#pragma unroll 4",
        "        constexpr int tail_steps = lsm_v == 3 ? 2 : lsm_v == 4 ? 7 : 4;\n"
        "#pragma unroll tail_steps",
    )
    code = (
        code[:start]
        + "        static_assert(V_cols_per_iter == 1);\n"
        + head
        + "\n"
        + tail
        + code[end:]
    )
    marker = "lsm_v == 1 ? lsm_unpack4<1>"
    code = replace(code, marker, "(lsm_v == 1 || lsm_v >= 3) ? lsm_unpack4<1>")
    for group in (3, 6):
        tmpl = f"flash_attn_ext_vec<D,{group},type_K,type_V,false,false,false,true,true"
        marker = f"if (lsm_flags() & 2097152) alternate={tmpl},1>;"
        code = replace(
            code,
            marker,
            f"if (lsm_flags() & 16777216) alternate={tmpl},3>;\n"
            f"                        else if (lsm_flags() & 33554432) alternate={tmpl},4>;\n"
            "                        else " + marker,
        )
    path.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
