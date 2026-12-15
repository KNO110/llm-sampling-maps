#pragma once

// Each CTA owns the complete query-shard table for its heads. The 8
// subgroups in a warp request the same four entries, one per local lane.
template <int C> struct lsm_query_fragments {
    int4* data;

    template <class Q, class S>
    __device__ __forceinline__ void expand(const Q& q, const S& ds) {
        __shared__ int4 table[C * 16];
        data = table;
        const int lane = threadIdx.x;
        const int part = lane % 4;
        const int b = lane / 8;
#pragma unroll
        for (int j = 0; j < C; ++j) {
            const int high = ggml_cuda_shfl(q[j][0], 8 * b + 4 + part);
            if (threadIdx.y == j % blockDim.y && lane % 8 < 4)
                data[16 * j + 4 * b + part] = make_int4(
                    q[j][0], high, __float_as_int(ds[j][0].x), __float_as_int(ds[j][0].y));
        }
        __syncthreads();
    }

    __device__ __forceinline__ int4 load(int i) const {
        int4 v;
        // Keep the entire query table out of registers across KV tiles.
        const unsigned p = __cvta_generic_to_shared(data + i);
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(p));
        return v;
    }

    __device__ __forceinline__ void run(const char* keys, int stride, const half* mask, float slope,
                                        float* local, float* highest) const {
        const int lane = threadIdx.x;
        const int subgroup = lane / 4;
        const int a = lane % 4;
#pragma unroll 1
        for (int round = 0; round < 4; ++round) {
            const int key = threadIdx.y * 32 + round * 8 + subgroup;
            const auto* row = reinterpret_cast<const block_q4_0*>(keys + key * stride);
            int lo[4], hi[4];
            float scale[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                unsigned v;
                ggml_cuda_memcpy_1<sizeof(v), 2>(&v, row[b].qs + a * 4);
                lo[b] = v & 0x0f0f0f0fu;
                hi[b] = (v >> 4) & 0x0f0f0f0fu;
                scale[b] = __half2float(row[b].d);
            }
#pragma unroll
            for (int j = 0; j < C; ++j) {
                float terms[8];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int4 v = load(16 * j + 4 * b + a);
                    const float x = __int_as_float(v.z), y = __int_as_float(v.w);
                    const int p = ggml_cuda_dp4a(lo[b], v.x, 0);
                    const int h = ggml_cuda_dp4a(hi[b], v.y, 0);
                    terms[2 * b] = __fmul_rn(scale[b], __fmaf_rn(float(p), x, -y));
                    terms[2 * b + 1] = __fmul_rn(scale[b], __fmaf_rn(float(h), x, -y));
                }
#pragma unroll
                for (int gap = 4; gap > 0; gap /= 2) {
#pragma unroll
                    for (int i = 0; i < gap; ++i)
                        terms[i] = __fadd_rn(terms[i], terms[i + gap]);
                }
                float dot = warp_reduce_sum<4>(terms[0]);
                if (mask)
                    dot += slope * __half2float(mask[key]);
                highest[j] = fmaxf(highest[j], dot + FATTN_KQ_MAX_OFFSET);
                if (a == round)
                    local[j] = dot;
            }
        }
#pragma unroll
        for (int j = 0; j < C; ++j) {
            local[j] = ggml_cuda_shfl(local[j], (lane % 8) * 4 + lane / 8);
#pragma unroll
            for (int bit = 4; bit <= 16; bit *= 2)
                highest[j] = fmaxf(highest[j], ggml_cuda_shfl_xor(highest[j], bit));
        }
    }
};
