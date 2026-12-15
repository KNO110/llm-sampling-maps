"""Patch a separate CUDA tree for the Qwen4-35B-A3B ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from apply import HERE, PARENT, REV, replace

ROUTER = """
    if ((lsm_flags() & 131072) && ne11>1 && ne11<=8 && src0->type==GGML_TYPE_F32 &&
        src1->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32 &&
        ne02==1 && ne03==1 && ne12==1 && ne13==1 && (ne01==256 || ne01==1) &&
        ggml_cuda_should_use_mmvf(src0,src1->type,cc,warp_size,1,false)) {
        for (int j=0;j<ne11;++j) {
            ggml_tensor x=*src1, y=*dst;
            x.ne[1]=1;
            y.ne[1]=1;
            x.data=static_cast<char *>(src1->data)+j*src1->nb[1];
            y.data=static_cast<char *>(dst->data)+j*dst->nb[1];
            ggml_cuda_mul_mat_vec_f(ctx,src0,&x,nullptr,&y);
        }
        return false;
    }
"""

ROUTED = """
    if ((lsm_flags() & 65536) && ne2>1 && ne2<=8 && !scale_fold &&
        (src0->type==GGML_TYPE_Q4_K || src0->type==GGML_TYPE_IQ4_XS) &&
        src1->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32) {
        ggml_cuda_mul_mat_vec_q(ctx,src0,src1,ids,dst,nullptr);
        return false;
    }
"""

EXPERT = """
    // Treat independent routes as samples, keeping column count one so
    // every expert uses the original lane order and small-K policy.
    if (ids && ncols_dst>1 && ncols_dst<=8 && ne03==1 && ne3==1 &&
        (lsm_flags() & 65536) && (src0->type==GGML_TYPE_Q4_K || src0->type==GGML_TYPE_IQ4_XS)) {
        GGML_ASSERT(ids_stride < (1<<24));
        mul_mat_vec_q_switch_type(src0->data,src0->type,src1_q8_1.get(),ids_d,fusion_local,
            dst_d,ne00,ne01,1,s01,stride_col_y,stride_col_dst,ne02,nchannels_y,nchannels_dst,
            s02,stride_channel_y,stride_channel_dst,1,ncols_dst,0,stride_col_y,stride_col_dst,
            ids_stride|(1<<24),stream);
        return;
    }
"""

QSA = """
    if ((lsm_flags() & 262144) && score && blocks && extra &&
        blocks->ne[0]==4 && extra->ne[0]==3 && top_k->ne[0]<=512 &&
        n_res>=4*top_k->ne[0]+3 && dst->ne[2]==1 && dst->ne[3]==1 &&
        dst->ne[1]==top_k->ne[1] && top_k->ne[1]<=8 &&
        top_k->nb[0]==si && score->nb[0]==sf && blocks->nb[0]==si && extra->nb[0]==si) {
        const int picks=top_k->ne[0];
        const dim3 grid((picks+3)/4+1,top_k->ne[1]);
        const ggml_cuda_kernel_launch_params args(grid,dim3(128),0,ctx.stream());
        ggml_cuda_kernel_launch(lsm_rank_pools<T>,args,
            static_cast<const int32_t *>(top_k->data),static_cast<const float *>(score->data),
            static_cast<const int32_t *>(blocks->data),static_cast<const int32_t *>(extra->data),
            static_cast<T *>(dst->data),picks,int(n_pick),int(n_kv),int(n_res),
            int(top_k->nb[1]/si),int(score->nb[1]/sf),int(blocks->nb[1]/si),
            int(extra->nb[1]/si),int(dst->nb[1]/sizeof(T)));
        return;
    }
"""


def patch(tree):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode("utf-8")

    if git("rev-parse", "HEAD").strip() != REV:
        raise ValueError("use the pinned b13171 lab profile")
    base = tree / PARENT
    meta = json.loads((tree / ".lsm-lab.json").read_text())
    out = {}
    for name in ("ggml-cuda.cu", "mmvq.cu"):
        content = (base / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != meta[name]:
            raise ValueError("unrecognized lab source")
        out[name] = content.decode("utf-8")
    marker = "    if (cc == GGML_CUDA_CC_ADA_LOVELACE && !scale_fold && lsm_dense(src0, src1, dst))"
    master = replace(out["ggml-cuda.cu"], marker, ROUTER + marker)
    marker = "    lsm_observe_routes(ctx, src0, ids);"
    out["ggml-cuda.cu"] = replace(master, marker, marker + ROUTED)
    code = out["mmvq.cu"]
    code = replace(
        code,
        "const int32_t id = shared_expert ? 0 : ids[channel_dst];",
        "const uint32_t row_offset = (ids_stride & (1u<<24)) ? sample_dst*(ids_stride & 0xffffffu) : 0;\n        const int32_t id = shared_expert ? 0 : ids[row_offset+channel_dst];",
    )
    code = replace(
        code,
        "dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;",
        "dst += sample_dst*(shared_expert ? fusion.shared_stride_col_dst : stride_sample_dst) + channel_dst*stride_channel_dst + row0;",
    )
    marker = "    if (!ids && !fusion && lsm_dense(src0, src1, dst))"
    out["mmvq.cu"] = replace(code, marker, EXPERT + marker)
    name = "top-k-mask.cu"
    original = git("show", REV + ":" + PARENT + name)
    if (base / name).read_text() != original:
        raise ValueError("modified row mask")
    marker = "template <typename T>\nstatic void top_k_rows_cuda("
    h = replace(original, marker, '#include "lsm_mode.cuh"\n#include "lsm_qsa.cuh"\n\n' + marker)
    marker = "    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);"
    out[name] = replace(h, marker, QSA + marker)
    out["lsm_qsa.cuh"] = (HERE / "lsm_qsa.cuh").read_text()
    for name, content in out.items():
        (base / name).write_text(content)
    print("hybrid extension applied")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
