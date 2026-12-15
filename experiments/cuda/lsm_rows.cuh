#pragma once
#include "lsm_warp.cuh"
#include "lsm_pairs.cuh"
#include "lsm_q6.cuh"

// Compiled in the pinned mmvq.cu translation unit. Reuse its quantized block
// primitives so each lane consumes exactly the singleton block sequence.
// The grid tiles rows by a small number of independent prefix columns.
template <ggml_type T, int Pack>
static __global__ __launch_bounds__(128, 1)
void lsm_prefix_rows(const void * __restrict__ w, const block_q8_1 * __restrict__ x,
                     float * __restrict__ out, int inner, int cols, int ws, int xs, int os) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int qi = ggml_cuda_type_traits<T>::qi;
    constexpr int step = get_vdr_mmvq(T);
    constexpr int group = qi / step;
    constexpr int skip = 128 / group;
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(T);
    static_assert(qi % step == 0 && 128 % group == 0, "unsupported block shape");

    const int tx = threadIdx.x;
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int row = blockIdx.x;
    const int begin = blockIdx.y * Pack;
    const int quant = (tx % group) * step;
    const int blocks = inner / qk;

    ggml_cuda_pdl_sync();
    float partial[Pack] = {};
    for (int b = tx / group; b < blocks; b += skip) {
        const int offset = b * (qk / QK8_1);
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
            if (begin + j < cols)
                partial[j] += dot(w, x + (begin + j) * xs + offset, row * ws + b, quant);
        }
    }

    // Follow the reference: thread t takes its result, then adds thread
    // t+32, t+64, t+96 in that order. The final tree uses lane zero only.
    __shared__ float buffer[3][Pack][32];
    if (warp != 0) {
#pragma unroll
        for (int j = 0; j < Pack; ++j)
            buffer[warp-1][j][lane] = partial[j];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
#pragma unroll
            for (int k = 0; k < 3; ++k)
                partial[j] += buffer[k][j][lane];
            const float value = warp_reduce_sum<32, true>(partial[j]);
            if (lane == 0 && begin + j < cols)
                out[(begin + j) * os + row] = value;
        }
    }
}

template <ggml_type T, int Pack>
static void lsm_launch_rows(const void * w, const block_q8_1 * x, float * out, int inner,
                            int rows, int cols, int ws, int xs, int os, cudaStream_t stream) {
    const int flags = lsm_flags();
    if constexpr (T == GGML_TYPE_Q6_K) {
        if (flags & 64) {
            const dim3 shape(rows,(cols+Pack-1)/Pack);
            const ggml_cuda_kernel_launch_params args(shape, dim3(128), 0, stream);
            ggml_cuda_kernel_launch(lsm_centered_q6<Pack>, args, static_cast<const block_q6_K *>(w),
                                    x, out, inner, cols, ws, xs, os);
            return;
        }
    }
    if constexpr(Pack <= 8) {
        const bool wider=(flags & 32768) && Pack>=6 &&
            (T==GGML_TYPE_Q6_K || (T==GGML_TYPE_Q4_K && inner>=6144));
        if (((flags & 8192) || wider) && rows % 4 == 0) {
            const dim3 shape(rows/4,(cols+Pack-1)/Pack);
            const ggml_cuda_kernel_launch_params args(shape, dim3(128), 0, stream);
            ggml_cuda_kernel_launch(lsm_pair_rows<T, Pack,4>, args, w, x, out, inner, rows, cols, ws, xs, os);
            return;
        }
    }
    if ((flags & 32) && rows % 2 == 0) {
        const dim3 shape(rows/2,(cols+Pack-1)/Pack);
        const ggml_cuda_kernel_launch_params args(shape, dim3(128), 0, stream);
        ggml_cuda_kernel_launch(lsm_pair_rows<T, Pack>, args, w, x, out, inner, rows, cols, ws, xs, os);
        return;
    }
    if (flags & 4) {
        const dim3 shape((rows+3)/4,(cols+Pack-1)/Pack);
        const ggml_cuda_kernel_launch_params args(shape, dim3(128), 0, stream);
        ggml_cuda_kernel_launch(lsm_warp_rows<T, Pack>, args, w, x, out, inner, rows, cols, ws, xs, os);
        return;
    }
    const dim3 grid(rows, (cols + Pack - 1) / Pack);
    const ggml_cuda_kernel_launch_params args(grid, dim3(128), 0, stream);
    ggml_cuda_kernel_launch(lsm_prefix_rows<T, Pack>, args, w, x, out, inner, cols, ws, xs, os);
}

template <ggml_type T>
static void lsm_dense_rows(const void * w, const block_q8_1 * x, float * out, int inner,
                           int rows, int cols, int ws, int xs, int os, cudaStream_t stream) {
    const int flags = lsm_flags();
    int pack = (flags >> 8) & 31;
    // At 9--12 columns a single 12-column tile avoids a second read of
    // the weights. At 17--24 two such tiles often outperform three eights.
    // Small K and long Q6_K reductions have different register pressure.
    if (!pack && (flags & 32768)) {
        if (cols >= 9 && cols <= 12)
            pack=12;
        if (cols >= 13 && cols <= 16 && (T==GGML_TYPE_Q8_0 || (T==GGML_TYPE_Q6_K && inner>=6144)))
            pack=16;
        if (cols>=17 && cols<=24)
            pack=(T==GGML_TYPE_Q4_K && inner<=3072) ? (cols<=18 ? 6 : 8) : 12;
    }
    if (!pack)
        pack = cols <= 4 ? cols : cols <= 6 ? 6 : 8;
    switch (pack) {
        case 1: return lsm_launch_rows<T,1>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        case 2: return lsm_launch_rows<T,2>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        case 3: return lsm_launch_rows<T,3>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        case 4: return lsm_launch_rows<T,4>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        case 6: return lsm_launch_rows<T,6>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        case 8: return lsm_launch_rows<T,8>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        case 12: return lsm_launch_rows<T,12>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        case 16: return lsm_launch_rows<T,16>(w,x,out,inner,rows,cols,ws,xs,os,stream);
        default: GGML_ABORT("unsupported LSM pack");
    }
}
