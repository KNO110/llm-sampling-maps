"""Keep singleton BF16-by-float projections in the Qwen4 decode graph."""

from __future__ import annotations

import argparse
from pathlib import Path

from apply import PARENT, replace

DISPATCH = """
    if ((lsm_flags() & 524288) && src0->type==GGML_TYPE_BF16 &&
        (src1->type==GGML_TYPE_F32 || src1->type==GGML_TYPE_BF16) &&
        dst->type==GGML_TYPE_F32 && ne11>1 && ne11<=8 && ne02==1 && ne03==1 &&
        ne12==1 && ne13==1 && ggml_cuda_should_use_mmvf(src0,src1->type,cc,warp_size,1,false)) {
        // Preserve the F32 activations consumed by the single-vector path.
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


def patch(tree):
    path = tree / PARENT / "ggml-cuda.cu"
    text = path.read_text()
    if "lsm_observe_routes(ctx, src0, ids)" not in text or not (tree / ".lsm-lab.json").exists():
        raise ValueError("the Qwen4 lab engine must be installed first")
    marker = "    if ((lsm_flags() & 131072) && ne11>1"
    if DISPATCH not in text:
        path.write_text(replace(text, marker, DISPATCH + marker))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
