// Independent saved-head control. Intentionally link only to llama.cpp.
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <llama.h>
#include <memory>
#include <stdexcept>
using U = uint32_t;
using Handle = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
static U read(std::istream& s) {
    U n;
    if (!s.read(reinterpret_cast<char*>(&n), sizeof(n)))
        throw std::runtime_error("short record");
    return n;
}
int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::runtime_error("native_control challenges.bin");
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(argv[1], std::ios::binary);
    if (!in)
        throw std::runtime_error("missing challenges");
    size_t rows = 0, points = 0, errors = 0;
    while (in.peek() != EOF) {
        U seed = read(in), depth = read(in), count = read(in);
        if (depth > 2048 || count > 120)
            throw std::runtime_error("invalid challenge");
        std::array<llama_token_data, 20> data;
        for (auto& d : data) {
            d.id = static_cast<int>(read(in));
            d.logit = std::bit_cast<float>(read(in));
            d.p = 0;
        }
        ++rows;
        for (U j = 0; j < count; ++j) {
            float t = std::bit_cast<float>(read(in)), p = std::bit_cast<float>(read(in)),
                  m = std::bit_cast<float>(read(in));
            U expected = read(in);
            Handle top(llama_sampler_init_top_p(p, 1), llama_sampler_free);
            Handle minimum(llama_sampler_init_min_p(m, 1), llama_sampler_free);
            Handle temp(llama_sampler_init_temp(t), llama_sampler_free);
            Handle dist(llama_sampler_init_dist(seed), llama_sampler_free);
            llama_token_data one{0, 1, 1};
            llama_token_data_array skip{&one, 1, -1, true};
            for (U k = 0; k < depth; ++k)
                llama_sampler_apply(dist.get(), &skip);
            auto copy = data;
            llama_token_data_array a{copy.data(), copy.size(), -1, true};
            for (auto* s : {top.get(), minimum.get(), temp.get(), dist.get()})
                llama_sampler_apply(s, &a);
            if (a.selected < 0 || size_t(a.selected) >= a.size ||
                U(a.data[a.selected].id) != expected)
                ++errors;
            ++points;
        }
    }
    std::cout << "{\"rows\":" << rows << ",\"points\":" << points << ",\"errors\":" << errors
              << "}\n";
    return (errors || !rows) ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
