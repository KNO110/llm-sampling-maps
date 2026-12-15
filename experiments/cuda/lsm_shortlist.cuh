#pragma once

// A consumer for the raw decoder output. Only an explicit single-batch
// request made by the adapter suppresses the ordinary full-vocabulary copy.
namespace lsm_heads {

constexpr int groups = 32;
constexpr int count = 20;
constexpr int capacity = 256;
struct item {
    int id;
    float score;
};
struct packet {
    unsigned used, invalid;
    item values[capacity];
};

static __device__ __forceinline__ unsigned ordered(float v) {
    unsigned bits = __float_as_uint(v);
    if ((bits << 1) == 0)
        bits = 0; // the original comparator equates +0 and -0
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

// Disjoint striped subsets each contribute one real maximum. The 21st
// largest of these maxima is at most the 21st largest score of the row.
static __global__ void delegates(const float* logits, int vocab, unsigned* maxima) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    unsigned current = 0;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += groups * 256)
        current = max(current, ordered(logits[row * vocab + i]));
#pragma unroll
    for (int k = 16; k; k >>= 1)
        current = max(current, __shfl_xor_sync(0xffffffffu, current, k));
    __shared__ unsigned warp[8];
    if ((tid & 31) == 0)
        warp[tid >> 5] = current;
    __syncthreads();
    if (tid < 32) {
        current = tid < 8 ? warp[tid] : 0;
#pragma unroll
        for (int k = 4; k; k >>= 1)
            current = max(current, __shfl_xor_sync(0xffffffffu, current, k));
        if (tid == 0)
            maxima[row * groups + blockIdx.x] = current;
    }
}

static __global__ void compact(const float* logits, int vocab, const unsigned* maxima,
                               packet* result) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ unsigned threshold;
    if (tid < 32) {
        unsigned v = maxima[groups * row + tid];
#pragma unroll
        for (int k = 2; k <= 32; k *= 2) {
#pragma unroll
            for (int j = k / 2; j > 0; j >>= 1) {
                unsigned other = __shfl_xor_sync(0xffffffffu, v, j);
                v = ((tid & j) != 0) ^ ((tid & k) != 0) ? max(v, other) : min(v, other);
            }
        }
        if (tid == groups - count - 1)
            threshold = v;
    }
    __syncthreads();
    auto* p = result + row;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += gridDim.x * 256) {
        const float z = logits[row * vocab + i];
        if ((__float_as_uint(z) & 0x7f800000u) == 0x7f800000u)
            atomicExch(&p->invalid, 1u);
        if (ordered(z) >= threshold) {
            unsigned next = atomicAdd(&p->used, 1u);
            if (next < capacity)
                p->values[next] = {i, z};
        }
    }
}

static int read(const float* logits, int vocab, int n, int32_t* tokens, float* values,
                unsigned* maxima, packet* device, cudaStream_t stream) {
    std::vector<packet> host(n);
    CUDA_CHECK(cudaMemsetAsync(device, 0, n * sizeof(packet), stream));
    delegates<<<dim3(groups, n), 256, 0, stream>>>(logits, vocab, maxima);
    compact<<<dim3(128, n), 256, 0, stream>>>(logits, vocab, maxima, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), device, n * sizeof(packet), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < n; ++i) {
        auto& p = host[i];
        if (p.invalid || p.used <= count)
            return -1;
        if (p.used > capacity)
            return -2;
        std::partial_sort(p.values, p.values + count + 1, p.values + p.used,
                          [](const item& a, const item& b) { return a.score > b.score; });
        for (int j = 0; j < count; ++j) {
            if (p.values[j].score == p.values[j + 1].score)
                return -3;
            tokens[i * count + j] = p.values[j].id;
            values[i * count + j] = p.values[j].score;
        }
    }
    return 1;
}
} // namespace lsm_heads

extern "C" __attribute__((visibility("default"))) int
lsm_cuda_scores(ggml_backend_t backend, const ggml_tensor* t, int vocab, int n, int32_t* tokens,
                float* values) {
    if (!ggml_backend_is_cuda(backend) || !ggml_is_contiguous(t) || t->type != GGML_TYPE_F32 ||
        t->ne[0] != vocab || ggml_nrows(t) != n || n < 1 || n > 64 || vocab < 8192 ||
        vocab > 1048576)
        return 0;
    auto* ctx = static_cast<ggml_backend_cuda_context*>(backend->context);
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_pool_alloc<unsigned> maxima(ctx->pool(), n * lsm_heads::groups);
    ggml_cuda_pool_alloc<lsm_heads::packet> data(ctx->pool(), n);
    return lsm_heads::read(static_cast<const float*>(t->data), vocab, n, tokens, values,
                           maxima.get(), data.get(), ctx->stream());
}

// Standalone synthetic adversarial checks. Input and output are host arrays.
extern "C" __attribute__((visibility("default"))) int
lsm_test_scores(const float* data, int vocab, int n, int32_t* tokens, float* values) {
    if (!data || !tokens || !values || vocab < 8192 || vocab > 1048576 || n < 1 || n > 64)
        return -9;
    unsigned* maxima;
    lsm_heads::packet* scratch;
    float* x;
    CUDA_CHECK(cudaMalloc(&maxima, n * lsm_heads::groups * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&scratch, n * sizeof(lsm_heads::packet)));
    CUDA_CHECK(cudaMalloc(&x, size_t(n) * vocab * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(x, data, size_t(n) * vocab * sizeof(float), cudaMemcpyHostToDevice));
    int status = lsm_heads::read(x, vocab, n, tokens, values, maxima, scratch, nullptr);
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(scratch));
    CUDA_CHECK(cudaFree(maxima));
    return status;
}
