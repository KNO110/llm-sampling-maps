"""Specialize the four-element V unpack in the folded CUDA attention variant."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace

VALUE = r"""
template<int Method>
static __device__ __forceinline__ void lsm_unpack4(const void* ptr, void* dest, int64_t index) {
    const auto& b = static_cast<const block_q4_0*>(ptr)[index / QK4_0];
    unsigned q;
    ggml_cuda_memcpy_1<4, 2>(&q, b.qs + index % 16);
    q = (q >> (4 * ((index >> 4) & 1))) & 0x0f0f0f0fu;
    const float d = __half2float(b.d);
    if constexpr (Method == 1) {
        // The ULP at 2^23 is one. The subtraction is exact, with a
        // positive zero for q=8 before multiplying by the signed scale.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned v = __byte_perm(q, 0x4b000000u, 0x7650u + i);
            static_cast<float*>(dest)[i] = d * __fsub_rn(__uint_as_float(v), 8388616.0f);
        }
    } else {
        // No carry between bytes is possible for 0 <= q <= 15.
        q = (q + 0x78787878u) ^ 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            static_cast<float*>(dest)[i] = d * reinterpret_cast<const int8_t*>(&q)[i];
    }
}
"""


def patch(tree: Path) -> None:
    path = tree / PARENT / "fattn-vec.cuh"
    code = path.read_text()
    if "LSM_LEAN_FOLDED" not in code or not (tree / ".lsm-lab.json").exists():
        raise ValueError("use the lean folded variant")
    marker = '#include "lsm_key_reduce.cuh"'
    code = replace(code, marker, marker + "\n" + VALUE)
    code = replace(code, "bool lsm_fold = false>", "bool lsm_fold = false, int lsm_v = 0>")
    marker = "get_dequantize_V<type_V, float, V_rows_per_thread>();"
    code = replace(
        code,
        marker,
        "lsm_v == 1 ? lsm_unpack4<1> : lsm_v == 2 ? lsm_unpack4<2> : " + marker,
    )
    for group in (2, 3, 6):
        tmpl = f"flash_attn_ext_vec<D,{group},type_K,type_V,false,false,false,true,true"
        line = f"alternate={tmpl}>;"
        code = replace(
            code,
            line,
            f"if (lsm_flags() & 2097152) alternate={tmpl},1>;\n"
            f"                        else if (lsm_flags() & 4194304) alternate={tmpl},2>;\n"
            f"                        else {line}",
        )
    path.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
