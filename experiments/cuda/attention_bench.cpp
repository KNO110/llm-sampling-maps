// Fixed synthetic Q, K, V and causal mask for one b13171 attention operation.
// Each variant gets its own backend to avoid a previous CUDA graph capture.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
using Clock = std::chrono::steady_clock;
constexpr int heads = 48, kv_heads = 8, dimension = 128;
struct Run {
    int rows, width;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{
        nullptr, ggml_backend_buffer_free};
    ggml_tensor *q, *k, *v, *mask, *result;
    ggml_cgraph* graph;
    Run(int n, int w, int flags)
        : rows(n), width(w), ctx(ggml_init({1u << 20, nullptr, true}), ggml_free),
          backend(ggml_backend_cuda_init(0), ggml_backend_free) {
        require(ctx && backend, "initialization failed");
        auto mode = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "lsm_lab_mode"));
        require(mode || flags == 0, "missing CUDA switch");
        if (mode)
            mode(flags);
        auto* c = ctx.get();
        q = ggml_new_tensor_4d(c, GGML_TYPE_F32, dimension, 1, heads, w);
        k = ggml_new_tensor_4d(c, GGML_TYPE_Q4_0, dimension, kv_heads, n, w);
        v = ggml_new_tensor_4d(c, GGML_TYPE_Q4_0, dimension, kv_heads, n, w);
        mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, n, 1, 1, w);
        result = ggml_flash_attn_ext(c, q, ggml_permute(c, k, 0, 2, 1, 3),
                                     ggml_permute(c, v, 0, 2, 1, 3), mask,
                                     1.0f / std::sqrt(float(dimension)), 0, 0);
        graph = ggml_new_graph_custom(c, 32, false);
        ggml_build_forward_expand(graph, result);
        buffer.reset(ggml_backend_alloc_ctx_tensors(c, backend.get()));
        require(bool(buffer), "device allocation failed");
    }

    void load(int slot, unsigned seed, int length) {
        // Generate the same bytes from the same lane seed for a scalar call
        // and for its column in every batch. Scales are always finite.
        std::mt19937 rng(seed);
        std::vector<float> query(dimension * heads);
        for (auto& f : query)
            f = float(int(rng() % 32768) - 16384) / 8192;
        ggml_backend_tensor_set(q, query.data(), q->nb[3] * slot, q->nb[3]);
        std::vector<uint16_t> m(rows, 0xfc00);
        std::fill_n(m.begin(), length, uint16_t(0));
        ggml_backend_tensor_set(mask, m.data(), mask->nb[3] * slot, mask->nb[3]);
        for (auto* tensor : {k, v}) {
            std::vector<uint16_t> packed(tensor->nb[3] / 2);
            require(packed.size() == size_t(rows) * kv_heads * 4 * 9, "unexpected block size");
            for (size_t j = 0; j < packed.size(); j += 9) {
                packed[j] = uint16_t((rng() & 0x83ffu) | 0x3000u);
                for (int p = 1; p < 9; p += 2) {
                    const uint32_t val = rng();
                    std::memcpy(&packed[j + p], &val, 4);
                }
            }
            ggml_backend_tensor_set(tensor, packed.data(), tensor->nb[3] * slot, tensor->nb[3]);
        }
    }

    double loop(int reps) {
        auto stamp = Clock::now();
        for (int j = 0; j < reps; ++j)
            require(ggml_backend_graph_compute_async(backend.get(), graph) == GGML_STATUS_SUCCESS,
                    "graph failed");
        ggml_backend_synchronize(backend.get());
        return std::chrono::duration<double, std::micro>(Clock::now() - stamp).count() / reps;
    }
    std::vector<uint32_t> read() {
        std::vector<uint32_t> values(size_t(width) * heads * dimension);
        require(ggml_nbytes(result) == values.size() * sizeof(uint32_t), "bad result size");
        ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
        for (auto v : values)
            require((v & 0x7f800000u) != 0x7f800000u, "nonfinite result");
        return values;
    }
};
} // namespace

int main(int argc, char** argv) {
    require(argc >= 5, "usage: attention_bench length width repeats flag [flag ...]");
    const int length = std::stoi(argv[1]), lanes = std::stoi(argv[2]), reps = std::stoi(argv[3]);
    require(length >= 1 && length <= 18432 && lanes >= 1 && lanes <= 64 && reps >= 1 &&
                reps <= 1000,
            "invalid dimensions");
    const int rows = (length + 255) / 256 * 256;
    std::vector<uint32_t> oracle;
    {
        Run single(rows, 1, 0);
        for (int i = 0; i < lanes; ++i) {
            single.load(0, 80179 + i, length);
            single.loop(1);
            auto result = single.read();
            oracle.insert(oracle.end(), result.begin(), result.end());
        }
    }
    uint64_t hash = 14695981039346656037ull;
    for (auto v : oracle)
        hash = (hash ^ v) * 1099511628211ull;
    for (int t = 4; t < argc; ++t) {
        int flags = std::stoi(argv[t]);
        Run trial(rows, lanes, flags);
        for (int i = 0; i < lanes; ++i)
            trial.load(i, 80179 + i, length);
        trial.loop(4);
        auto times = std::vector<double>{trial.loop(reps), trial.loop(reps), trial.loop(reps)};
        std::sort(times.begin(), times.end());
        auto values = trial.read();
        size_t changed = 0;
        for (size_t i = 0; i < oracle.size(); ++i)
            changed += oracle[i] != values[i];
        std::cout << "{\"length\":" << length << ",\"width\":" << lanes << ",\"rows\":" << rows
                  << ",\"repeats\":" << reps << ",\"flags\":" << flags
                  << ",\"elements\":" << oracle.size() << ",\"changed\":" << changed
                  << ",\"median_us\":" << times[1] << ",\"oracle_check\":\"" << hash << "\"}"
                  << std::endl;
    }
}
