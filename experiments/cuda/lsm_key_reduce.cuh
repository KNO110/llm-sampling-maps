#pragma once

// A four-lane subgroup owns one key at a time. Each lane holds the original
// contributions with indices a, a+4, ..., a+28. Compute reduction distances
// 16, 8, 4 locally and use the warp only for distances 2, 1. This preserves
// the 32-lane singleton tree instead of summing consecutive components.
template <int C> struct lsm_query_fragments {
    int code[C][8];
    float2 factors[C][4];

    template <class Q, class S> __device__ __forceinline__ void expand(const Q& q, const S& ds) {
        const int part = threadIdx.x & 3;
#pragma unroll
        for (int j = 0; j < C; ++j) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                code[j][2 * b] = ggml_cuda_shfl(q[j][0], 8 * b + part);
                code[j][2 * b + 1] = ggml_cuda_shfl(q[j][0], 8 * b + 4 + part);
                factors[j][b].x = ggml_cuda_shfl(ds[j][0].x, 8 * b);
                factors[j][b].y = ggml_cuda_shfl(ds[j][0].y, 8 * b);
            }
        }
    }

    __device__ __forceinline__ void run(const char* keys, int stride, const half* mask, float slope,
                                        float* local, float* highest) const {
        const int lane = threadIdx.x;
        const int subgroup = lane / 4;
        const int a = lane % 4;
#pragma unroll
        for (int round = 0; round < 4; ++round) {
            const int key = threadIdx.y * 32 + round * 8 + subgroup;
            const auto* row = reinterpret_cast<const block_q4_0*>(keys + key * stride);
            float terms[C][8];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned v;
                ggml_cuda_memcpy_1<sizeof(v), 2>(&v, row[b].qs + a * 4);
                const int lo = v & 0x0f0f0f0fu;
                const int hi = (v >> 4) & 0x0f0f0f0fu;
                const float d = __half2float(row[b].d);
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    const int p = ggml_cuda_dp4a(lo, code[j][2 * b], 0);
                    const int h = ggml_cuda_dp4a(hi, code[j][2 * b + 1], 0);
                    const auto ds = factors[j][b];
                    terms[j][2 * b] = d * (p * ds.x - ds.y);
                    terms[j][2 * b + 1] = d * (h * ds.x - ds.y);
                }
            }
#pragma unroll
            for (int j = 0; j < C; ++j) {
#pragma unroll
                for (int gap = 4; gap > 0; gap /= 2) {
#pragma unroll
                    for (int i = 0; i < gap; ++i)
                        terms[j][i] = __fadd_rn(terms[j][i], terms[j][i + gap]);
                }
                float dot = warp_reduce_sum<4>(terms[j][0]);
                if (mask)
                    dot += slope * __half2float(mask[key]);
                highest[j] = fmaxf(highest[j], dot + FATTN_KQ_MAX_OFFSET);
                if (a == round)
                    local[j] = dot;
            }
        }
#pragma unroll
        for (int j = 0; j < C; ++j) {
            // Restore the original key index per lane before exp and V.
            local[j] = ggml_cuda_shfl(local[j], (lane % 8) * 4 + lane / 8);
#pragma unroll
            for (int mask = 4; mask <= 16; mask *= 2)
                highest[j] = fmaxf(highest[j], ggml_cuda_shfl_xor(highest[j], mask));
        }
    }
};
