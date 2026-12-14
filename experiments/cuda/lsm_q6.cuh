#pragma once

// A Q6_K lane covers two groups of eight unsigned six-bit codes. Subtract
// 32 in each byte before the column loop, replacing two dot products per
// four codes by one. Adding 96 to [0,63] cannot carry into another byte.
// Flipping bit 7 then yields the int8 representation of the desired value.
struct lsm_signed_q6 {
    int code[4];
    int scale[2];
    float d;
    int x0;
    int part;

    __device__ __forceinline__ void unpack(const block_q6_K * w, int lane) {
        const int half_block = lane >> 3;
        const int quarter = (lane >> 2) & 1;
        const int sx = 8*half_block + (lane & 7)/2;
        d = __half2float(w->d);
        scale[0] = w->scales[sx];
        scale[1] = w->scales[sx+4];
        x0 = 4*half_block + quarter;
        part = (lane & 3)*2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned lo = get_int_b2(w->ql,2*lane+j);
            const unsigned hi = get_int_b2(w->qh,8*half_block+part+j) >> (2*quarter);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const unsigned raw = ((lo >> (4*q)) & 0x0f0f0f0fu) |
                                    (((hi >> (4*q)) << 4) & 0x30303030u);
                code[2*q+j] = int((raw+0x60606060u)^0x80808080u);
            }
        }
    }

    __device__ __forceinline__ float dot(const block_q8_1 * x) const {
        float sum = 0;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const auto & a=x[x0+2*q];
            int value=ggml_cuda_dp4a(code[2*q],get_int_b4(a.qs,part),0);
            value=ggml_cuda_dp4a(code[2*q+1],get_int_b4(a.qs,part+1),value);
            sum += __low2float(a.ds)*(scale[q]*value);
        }
        return sum*d;
    }
};

template <int Pack>
static __global__ __launch_bounds__(128,1)
void lsm_centered_q6(const block_q6_K * __restrict__ w, const block_q8_1 * __restrict__ x,
                     float * __restrict__ out, int inner, int cols, int ws, int xs, int os) {
    static_assert(ggml_cuda_type_traits<GGML_TYPE_Q6_K>::qi/get_vdr_mmvq(GGML_TYPE_Q6_K)==16,
                  "requires sixteen lanes per block");
    const int lane=threadIdx.x&31;
    const int warp=threadIdx.x>>5;
    const int row=blockIdx.x;
    const int begin=blockIdx.y*Pack;
    ggml_cuda_pdl_sync();
    float sums[Pack]={};
    for(int b=threadIdx.x>>4;b<inner/256;b+=8) {
        lsm_signed_q6 weights;
        weights.unpack(w+row*ws+b,lane&15);
#pragma unroll
        for(int j=0;j<Pack;++j) {
            if (begin+j<cols)
                sums[j] += weights.dot(x+(begin+j)*xs+8*b);
        }
    }
    __shared__ float scratch[3][Pack][32];
    if (warp) {
#pragma unroll
        for(int j=0;j<Pack;++j)
            scratch[warp-1][j][lane]=sums[j];
    }
    __syncthreads();
    if(warp==0) {
#pragma unroll
        for(int j=0;j<Pack;++j) {
#pragma unroll
            for (int p=0;p<3;++p)
                sums[j]+=scratch[p][j][lane];
            float result=warp_reduce_sum<32,true>(sums[j]);
            if (!lane && begin+j<cols)
                out[(begin+j)*os+row]=result;
        }
    }
}
