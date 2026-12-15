#pragma once

// A block_q8_1 is read in pairs for Q4_K. Reorder activation fragments
// once per input to avoid repeating the same eight-element integer sums
// for every output channel. Every tile is transient, independent of weights.
struct alignas(8) lsm_aux8 {
    half2 d;
    short2 sum;
};

struct lsm_tile {
    int4* q;
    lsm_aux8* aux;
};

static __global__ void lsm_prepare_tile(const block_q8_1* x, lsm_tile packed, int blocks, int cols,
                                        int stride) {
    const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= blocks * cols * 16)
        return;
    const int column = (t / 16) / blocks;
    const int b = (t / 16) % blocks;
    const int pair = (t % 16) / 4;
    const int part = t % 4;
    const block_q8_1* a = x + column * stride + b * 8 + 2 * pair;
    const int p = get_int_b4(a[0].qs, part);
    const int q = get_int_b4(a[0].qs, part + 4);
    const int r = get_int_b4(a[1].qs, part);
    const int s = get_int_b4(a[1].qs, part + 4);
    constexpr int ones = 0x01010101;
    const int u = ggml_cuda_dp4a(ones, p, ggml_cuda_dp4a(ones, q, 0));
    const int v = ggml_cuda_dp4a(ones, r, ggml_cuda_dp4a(ones, s, 0));
    packed.q[t] = make_int4(p, q, r, s);
    packed.aux[t] = {__halves2half2(__low2half(a[0].ds), __low2half(a[1].ds)), make_short2(u, v)};
}

struct lsm_q4_frag {
    int lo_a, lo_b, hi_a, hi_b;
    int sc0, sc1, m0, m1;
    float2 dm;

    __device__ __forceinline__ void unpack(const block_q4_K* w, int lane) {
        const int pair = lane / 4;
        const int part = lane % 4;
        const unsigned p = get_int_b4(w->qs, 8 * pair + part);
        const unsigned q = get_int_b4(w->qs, 8 * pair + part + 4);
        lo_a = p & 0x0f0f0f0fu;
        lo_b = q & 0x0f0f0f0fu;
        hi_a = (p >> 4) & 0x0f0f0f0fu;
        hi_b = (q >> 4) & 0x0f0f0f0fu;
        const auto* a = w->scales + 2 * (pair % 2);
        sc0 = pair < 2 ? (a[0] & 63) : ((a[8] & 15) | ((a[0] >> 6) << 4));
        sc1 = pair < 2 ? (a[1] & 63) : ((a[9] & 15) | ((a[1] >> 6) << 4));
        m0 = pair < 2 ? (a[4] & 63) : ((a[8] >> 4) | ((a[4] >> 6) << 4));
        m1 = pair < 2 ? (a[5] & 63) : ((a[9] >> 4) | ((a[5] >> 6) << 4));
        dm = __half22float2(w->dm);
    }

    __device__ __forceinline__ float dot(int4 q, lsm_aux8 aux) const {
        const int p = ggml_cuda_dp4a(lo_a, q.x, ggml_cuda_dp4a(lo_b, q.y, 0));
        const int r = ggml_cuda_dp4a(hi_a, q.z, ggml_cuda_dp4a(hi_b, q.w, 0));
        const float2 d = __half22float2(aux.d);
        // The singleton loop accumulates the low component first. Express
        // both FMAs explicitly, since contraction may otherwise round the
        // high product first and change the final binary32 payload.
        float val = __fmaf_rn(d.x, float(p * sc0), 0.0f);
        float correction = __fmaf_rn(d.x, float(aux.sum.x * m0), 0.0f);
        val = __fmaf_rn(d.y, float(r * sc1), val);
        correction = __fmaf_rn(d.y, float(aux.sum.y * m1), correction);
        return dm.x * val - dm.y * correction;
    }
};

template <int Pack, int R>
static __global__ __launch_bounds__(128, 1) void lsm_tile_rows(const block_q4_K* __restrict__ w,
                                                               lsm_tile packed,
                                                               float* __restrict__ out, int blocks,
                                                               int cols, int ws, int os) {
    const int tx = threadIdx.x;
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int row = blockIdx.x * R;
    const int first = blockIdx.y * Pack;
    float partial[Pack][R] = {};
    for (int b = tx / 16; b < blocks; b += 8) {
        lsm_q4_frag frag[R];
#pragma unroll
        for (int i = 0; i < R; ++i)
            frag[i].unpack(w + (row + i) * ws + b, tx % 16);
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
            if (first + j >= cols)
                break;
            const int pos = ((first + j) * blocks + b) * 16 + tx % 16;
            int4 q = packed.q[pos];
            lsm_aux8 aux = packed.aux[pos];
#pragma unroll
            for (int i = 0; i < R; ++i)
                partial[j][i] += frag[i].dot(q, aux);
        }
    }
    __shared__ float buffer[3][Pack][R][32];
    if (warp != 0) {
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
#pragma unroll
            for (int i = 0; i < R; ++i)
                buffer[warp - 1][j][i][lane] = partial[j][i];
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
            for (int s = 0; s < 3; ++s)
                partial[j][i] += buffer[s][j][i][lane];
            const float dot = warp_reduce_sum<32, true>(partial[j][i]);
            if (lane == 0 && first + j < cols)
                out[(first + j) * os + row + i] = dot;
        }
    }
}

template <int P>
static void lsm_launch_tile(const block_q4_K* w, lsm_tile t, float* out, int blocks, int rows,
                            int cols, int ws, int os, cudaStream_t stream) {
    const int n = (cols + P - 1) / P;
    if ((lsm_flags() & 32) && rows % 2 == 0) {
        const ggml_cuda_kernel_launch_params args(dim3(rows / 2, n), dim3(128), 0, stream);
        ggml_cuda_kernel_launch(lsm_tile_rows<P, 2>, args, w, t, out, blocks, cols, ws, os);
    } else {
        const ggml_cuda_kernel_launch_params args(dim3(rows, n), dim3(128), 0, stream);
        ggml_cuda_kernel_launch(lsm_tile_rows<P, 1>, args, w, t, out, blocks, cols, ws, os);
    }
}

static void lsm_tile_product(const void* w, const block_q8_1* x, float* out, int inner, int rows,
                             int cols, int ws, int xs, int os, void* temp, cudaStream_t stream) {
    const int blocks = inner / 256;
    const int count = blocks * cols * 16;
    int4* q = static_cast<int4*>(temp);
    const lsm_tile t = {q, reinterpret_cast<lsm_aux8*>(q + count)};
    const ggml_cuda_kernel_launch_params prepare(dim3((count + 127) / 128), dim3(128), 0, stream);
    ggml_cuda_kernel_launch(lsm_prepare_tile, prepare, x, t, blocks, cols, xs);
    int pack = (lsm_flags() >> 8) & 31;
    if (!pack)
        pack = cols <= 4 ? cols : cols <= 6 ? 6 : 8;
    const auto* weights = static_cast<const block_q4_K*>(w);
#define LSM_CHOOSE_TILE(n)                                                                         \
    case n:                                                                                        \
        return lsm_launch_tile<n>(weights, t, out, blocks, rows, cols, ws, os, stream)
    switch (pack) {
        LSM_CHOOSE_TILE(1);
        LSM_CHOOSE_TILE(2);
        LSM_CHOOSE_TILE(3);
        LSM_CHOOSE_TILE(4);
        LSM_CHOOSE_TILE(6);
        LSM_CHOOSE_TILE(8);
        LSM_CHOOSE_TILE(12);
        LSM_CHOOSE_TILE(16);
    default:
        GGML_ABORT("unknown tile size");
    }
#undef LSM_CHOOSE_TILE
}
