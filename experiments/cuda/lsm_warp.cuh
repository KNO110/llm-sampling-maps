#pragma once

// Keep the four independent dot-product chains in a single warp. Their
// order is still fixed by the singleton's assignment of K blocks to lanes.
// This trades instruction-level parallelism for fewer CTA barriers.
template <ggml_type T, int Pack>
static __global__ __launch_bounds__(128,1)
void lsm_warp_rows(const void * __restrict__ w, const block_q8_1 * __restrict__ x,
                   float * __restrict__ out, int inner, int rows, int cols, int ws, int xs, int os) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int step = get_vdr_mmvq(T);
    constexpr int group = ggml_cuda_type_traits<T>::qi / step;
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(T);
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int begin = blockIdx.y * Pack;
    const int quant = (lane % group) * step;
    const int blocks = inner / qk;

    ggml_cuda_pdl_sync();
    if (row >= rows)
        return;
    float total[Pack] = {};
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        float part[Pack] = {};
        for (int b = (lane + 32*i)/group; b < blocks; b += 128/group) {
            const int offset = b * (qk / QK8_1);
#pragma unroll
            for (int j = 0; j < Pack; ++j) {
                if (begin + j < cols)
                    part[j] += dot(w, x + (begin+j)*xs + offset, row*ws + b, quant);
            }
        }
#pragma unroll
        for (int j = 0; j < Pack; ++j)
            total[j] = i == 0 ? part[j] : __fadd_rn(total[j], part[j]);
    }
#pragma unroll
    for (int j = 0; j < Pack; ++j) {
        const float value = warp_reduce_sum<32, true>(total[j]);
        if (lane == 0 && begin+j < cols)
            out[(begin+j)*os + row] = value;
    }
}
