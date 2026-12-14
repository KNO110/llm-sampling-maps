#pragma once

// Observer for the 40-layer, top-8 Qwen4 profile. No host read in the
// graph. A single device snapshot survives until the caller consumes it.
// Allocation and release are explicit and occur outside graph capture.
#include <cstdio>
#include <cstring>

static thread_local int* lsm_routes = nullptr;
static constexpr int lsm_route_bytes = 40 * 8 * sizeof(int);

extern "C" __attribute__((visibility("default"))) int lsm_route_buffer(int action, int* output) {
    if (action == 1) {
        if (lsm_routes)
            return -1;
        auto err = cudaMalloc(&lsm_routes, lsm_route_bytes);
        if (err != cudaSuccess)
            return int(err);
        return int(cudaMemset(lsm_routes, 0xff, lsm_route_bytes));
    }
    if (!lsm_routes)
        return -2;
    if (action == 2 && output) {
        auto err = cudaMemcpy(output, lsm_routes, lsm_route_bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess)
            return int(err);
        return int(cudaMemset(lsm_routes, 0xff, lsm_route_bytes));
    }
    if (action == 0) {
        auto err = cudaFree(lsm_routes);
        lsm_routes = nullptr;
        return int(err);
    }
    return -3;
}

static void lsm_observe_routes(ggml_backend_cuda_context& ctx, const ggml_tensor* w,
                               const ggml_tensor* ids) {
    if (!lsm_routes || !ids || ids->ne[1] != 1 || ids->ne[0] != 8 || ids->type != GGML_TYPE_I32)
        return;
    int layer = -1;
    char suffix[64] = {};
    if (std::sscanf(w->name, "blk.%d.%63s", &layer, suffix) != 2 || layer < 0 || layer >= 40 ||
        std::strncmp(suffix, "ffn_down_exps", sizeof("ffn_down_exps") - 1) != 0)
        return;
    GGML_ASSERT(ids->nb[0] == sizeof(int));
    CUDA_CHECK(cudaMemcpyAsync(lsm_routes + 8 * layer, ids->data, 8 * sizeof(int),
                               cudaMemcpyDeviceToDevice, ctx.stream()));
}
