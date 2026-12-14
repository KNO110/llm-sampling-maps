#pragma once

// Adjacent output rows share each activation read. Each row reduces on
// lane zero. There is no reduction across histories or neighboring outputs.
template <ggml_type T, int Pack, int R = 2>
static __global__ __launch_bounds__(128,1)
void lsm_pair_rows(const void * __restrict__ w, const block_q8_1 * __restrict__ x,
                   float * __restrict__ out, int inner, int rows, int cols, int ws, int xs, int os) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int step = get_vdr_mmvq(T);
    constexpr int group = ggml_cuda_type_traits<T>::qi / step;
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(T);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x * R;
    const int begin = blockIdx.y * Pack;
    const int quant = (tid % group) * step;

    ggml_cuda_pdl_sync();
    float sums[Pack][R] = {};
    for (int b = tid/group; b < inner/qk; b += 128/group) {
        const int offset = b*(qk/QK8_1);
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
            if (begin + j >= cols)
                break;
            const auto * a = x + (begin+j)*xs + offset;
#pragma unroll
            for(int i=0;i<R;++i)
                sums[j][i] += dot(w,a,(row+i)*ws+b,quant);
        }
    }

    __shared__ float buffer[3][Pack][R][32];
    if (warp != 0) {
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
#pragma unroll
            for(int i=0;i<R;++i)
                buffer[warp-1][j][i][lane] = sums[j][i];
        }
    }
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int j = 0; j < Pack; ++j) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int k = 0; k < 3; ++k)
                sums[j][i] += buffer[k][j][i][lane];
            const float total=warp_reduce_sum<32, true>(sums[j][i]);
            if (lane==0 && begin+j<cols)
                out[(begin+j)*os+row+i]=total;
        }
    }
    (void) rows;
}
