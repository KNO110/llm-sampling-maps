"""Reproduce the indexer score and per-sequence selection geometry beyond 2,048 cells."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from apply import PARENT, REV, replace

PACK = """
// The equal-length text profile has one contiguous visible range in each
// concatenated pool list. Keep the ordinary full selection on other layouts.
static __global__ void lsm_local_pools(const float * src, float * local, int * offsets,
                                       int pitch, int width) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int begin, end, count;
    if (tid == 0) { begin = pitch; end = -1; count = 0; }
    __syncthreads();
    int lo = pitch, hi = -1, n = 0;
    for (int i = tid; i < pitch; i += blockDim.x) {
        if (isfinite(src[row*pitch+i])) {
            lo = min(lo, i);
            hi = max(hi, i);
            ++n;
        }
    }
    if (n) {
        atomicMin(&begin, lo);
        atomicMax(&end, hi);
        atomicAdd(&count, n);
    }
    __syncthreads();
    const bool valid = count >= 512 && count < width && end-begin+1 == count;
    if (tid == 0)
        offsets[row] = valid ? begin : -1;
    for (int i = tid; i < width; i += blockDim.x)
        local[row*width+i] = valid && i < count ? src[row*pitch+begin+i] : -INFINITY;
}

static __global__ void lsm_global_picks(const int * picks, const int * offsets, int * out) {
    const int row = blockIdx.x;
    const int i = row*512 + threadIdx.x;
    if (offsets[row] >= 0)
        out[i] = picks[i] + offsets[row];
}
"""

SELECT = """
    if ((lsm_flags() & 33554432) && k == 512 && nrows > 1 && nrows <= 24 &&
        src0->op == GGML_OP_LIGHTNING_INDEXER && ncols % 64 == 0 &&
        ncols > 512*nrows && ncols < 1048576 && ggml_is_contiguous(dst)) {
        const int pitch = int(ncols);
        const int width = ((pitch + 64*nrows - 1) / (64*nrows))*64;
        ggml_cuda_pool_alloc<float> compact(pool, nrows*width);
        ggml_cuda_pool_alloc<int> offsets(pool, nrows);
        ggml_cuda_pool_alloc<int> picks(pool, nrows*k);
        ggml_tensor x=*src0, y=*dst;
        // The general selection stays available to rows outside the lemma.
        // Clear only the local descriptor's op to avoid re-entering this branch.
        x.op = GGML_OP_NONE;
        y.src[0]=&x;
        ggml_cuda_op_top_k(ctx, &y);
        lsm_local_pools<<<nrows,256,0,stream>>>(src0_d,compact.get(),offsets.get(),pitch,width);
        CUDA_CHECK(cudaGetLastError());
        x.ne[0]=width;
        x.ne[1]=x.ne[2]=x.ne[3]=y.ne[1]=y.ne[2]=y.ne[3]=1;
        x.nb[1]=x.nb[2]=x.nb[3]=sizeof(float)*width;
        y.nb[1]=y.nb[2]=y.nb[3]=sizeof(int)*k;
        for (int j=0; j<nrows; ++j) {
            x.data=compact.get()+j*width;
            y.data=picks.get()+j*k;
            ggml_cuda_op_top_k(ctx,&y);
        }
        lsm_global_picks<<<nrows,512,0,stream>>>(picks.get(),offsets.get(),dst_d);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
"""


def patch(tree: Path, *, vector_only=False):
    profile = json.loads((tree / ".lsm-tree.json").read_text())
    if profile["revision"] != REV or profile["features"] != 0x1FF:
        raise ValueError("use the named wide build")
    for name in ("lightning-indexer.cu", "top-k.cu"):
        if vector_only and name == "top-k.cu":
            continue
        key = PARENT + name
        path = tree / key
        expected = subprocess.check_output(["git", "-C", str(tree), "show", REV + ":" + key])
        if path.read_bytes() != expected:
            raise ValueError("unexpected indexer source")
        text = expected.decode()
        if name == "lightning-indexer.cu":
            marker = "n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS)"
            text = replace(text, marker, marker[:-1] + " && !(lsm_flags() & 16777216))")
        else:
            marker = "void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {"
            text = replace(text, marker, PACK + "\n" + marker)
            marker = "    ggml_cuda_pool & pool  = ctx.pool();"
            text = replace(text, marker, marker + "\n" + SELECT)
        text = '#include "ggml.h"\n#include "lsm_mode.cuh"\n' + text
        path.write_text(text)
        profile["files"][key] = hashlib.sha256(text.encode()).hexdigest()
    profile["local_indexer"] = not vector_only
    profile["vector_indexer"] = True
    (tree / ".lsm-tree.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
