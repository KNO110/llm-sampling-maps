"""Specialize the pinned vector attention for sharing reads across GQA heads."""

from __future__ import annotations


def one(text, needle, replacement):
    if text.count(needle) != 1:
        raise ValueError(f"source differs for {needle!r}")
    return text.replace(needle, replacement)


def patch(files):
    common = files["fattn-common.cuh"]
    marker = "const int warp_size = WARP_SIZE, const bool async_kv_preload = false\n)"
    common = one(
        common,
        marker,
        marker[:-2] + ",\n    fattn_kernel_t lsm_alternate = nullptr, const int lsm_group = 1\n)",
    )
    marker = "    ggml_cuda_kernel_launch(fattn_kernel, launch_params,"
    index = common.index(marker)
    insert = common.rindex("    ggml_cuda_kernel_launch_params launch_params =", 0, index)
    common = (
        common[:insert]
        + """
    // Choose all split and staging parameters using the original kernel.
    // Replace only the number of simultaneous heads per CTA.
    if (lsm_alternate && max_bias == 0.0f && logit_softcap == 0.0f) {
        GGML_ASSERT(!stream_k && !use_sparse && blocks_num.x == 1 && blocks_num.z % lsm_group == 0);
        blocks_num.z /= lsm_group;
        fattn_kernel = lsm_alternate;
    }
"""
        + common[insert:]
    )
    files["fattn-common.cuh"] = common

    vec = files["fattn-vec.cuh"]
    vec = one(
        vec,
        "bool use_kv_rows> // D == head size",
        "bool use_kv_rows, bool lsm_heads = false> // D == head size",
    )
    vec = one(
        vec,
        "    const int sequence = blockIdx.z / ne02;",
        """
    constexpr int lsm_count = lsm_heads ? ncols : 1;
    const int lsm_index = blockIdx.z * lsm_count;
    const int sequence = lsm_index / ne02;
    const int lsm_cols = lsm_heads ? ncols : int(ne01.z);""",
    )
    vec = one(
        vec,
        "const int head = blockIdx.z - sequence*ne02;",
        "const int head = lsm_index - sequence*ne02;",
    )
    for j in ("j_VKQ", "tid"):
        off = f"((sequence*int(ne01.z) + ic0 + {j})*ne02 + head)"
        vec = one(vec, off, f"(lsm_heads ? lsm_index + {j} : {off})")
    vec = vec.replace("Q + j*s01", "Q + j*(lsm_heads ? s02 : s01)")
    vec = vec.replace("maskh[j*ne11 + i_KQ]", "maskh[(lsm_heads ? 0 : j*ne11) + i_KQ]")
    for j in ("j", "j_VKQ", "tid"):
        for rel in (">=", "<"):
            vec = vec.replace(f"ic0 + {j} {rel} int(ne01.z)", f"ic0 + {j} {rel} lsm_cols")
    marker = "    launch_fattn<D, cols_per_block, 1, char, char>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false, false);"
    replacement = (
        """
    fattn_kernel_t alternate = nullptr;
    int group = 1;
    if constexpr (D == 128 && cols_per_block == 1 && type_K == GGML_TYPE_Q4_0 &&
                  type_V == GGML_TYPE_Q4_0 && !use_logit_softcap) {
        if (dst->src[0]->ne[1] == 1 && dst->src[0]->ne[2] == 48 &&
            dst->src[1]->ne[2] == 8 && dst->src[2]->ne[2] == 8 &&
            (!dst->src[3] || dst->src[3]->ne[2] == 1) &&
            !dst->src[4] && !dst->src[5] && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
            switch ((lsm_flags() >> 3) & 3) {
                case 1:
                    group = 2;
                    alternate = flash_attn_ext_vec<D, 2, type_K, type_V, false, false, false, true>;
                    break;
                case 2:
                    group = 3;
                    alternate = flash_attn_ext_vec<D, 3, type_K, type_V, false, false, false, true>;
                    break;
                case 3:
                    group = 6;
                    alternate = flash_attn_ext_vec<D, 6, type_K, type_V, false, false, false, true>;
                    break;
            }
        }
    }
"""
        + marker[:-2]
        + ", WARP_SIZE, false, alternate, group);"
    )
    vec = one(vec, marker, replacement)
    vec = one(
        vec,
        '#include "fattn-common.cuh"',
        '#include "fattn-common.cuh"\n#include "lsm_key_reduce.cuh"',
    )
    vec = one(vec, "bool lsm_heads = false>", "bool lsm_heads = false, bool lsm_fold = false>")
    marker = "    const int k_VKQ_max = KV_max ?"
    vec = one(
        vec,
        marker,
        """
    lsm_query_fragments<ncols> query_parts;
    if constexpr(lsm_fold)
        query_parts.expand(Q_i32,Q_ds);
"""
        + marker,
    )
    start = vec.index(
        "#pragma unroll\n        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0)"
    )
    end = vec.index(
        "#pragma unroll\n        for (int j = 0; j < ncols; ++j) {\n            if constexpr (bias_indexed)",
        start,
    )
    vec = (
        vec[:start]
        + """
        if constexpr(lsm_fold) {
            query_parts.run(K,s11,mask ? maskh : nullptr,slope,KQ_reg,KQ_max_new);
        } else {
"""
        + vec[start:end]
        + "        }\n"
        + vec[end:]
    )
    marker = "            switch ((lsm_flags() >> 3) & 3) {"
    vec = one(
        vec,
        marker,
        """            if (lsm_flags() & 16384) {
                switch ((lsm_flags() >> 3) & 3) {
                    case 1:
                        group=2;
                        alternate=flash_attn_ext_vec<D,2,type_K,type_V,false,false,false,true,true>;
                        break;
                    case 2:
                        group=3;
                        alternate=flash_attn_ext_vec<D,3,type_K,type_V,false,false,false,true,true>;
                        break;
                    default:
                        group=1;
                        alternate=flash_attn_ext_vec<D,1,type_K,type_V,false,false,false,true,true>;
                        break;
                }
            } else switch ((lsm_flags() >> 3) & 3) {""",
    )
    files["fattn-vec.cuh"] = vec
