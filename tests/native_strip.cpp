// Run b13171's samplers on two independently recorded full continuations.
// No sampling_maps headers or libraries. The traces remain private.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <llama.h>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using U = uint32_t;
using Handle = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
struct Row {
    U token;
    std::array<U, 40> entries;
};
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::vector<Row> read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot open native trace");
    static_assert(sizeof(Row) == 164 && std::endian::native == std::endian::little);
    std::vector<Row> v;
    while (in.peek() != EOF) {
        Row row;
        require(v.size() < 16384 && bool(in.read(reinterpret_cast<char*>(&row), sizeof(row))),
                "bad record");
        v.push_back(row);
    }
    require(!v.empty(), "empty trace");
    return v;
}

struct Counts {
    int selected = -1, transitions = 0;
    void add(int next) {
        if (selected >= 0 && selected != next)
            ++transitions;
        selected = next;
    }
};

// Inspect how often the rank changes in two diagnostics with different arithmetic.
// They are not interchangeable with the native sampler.
template <class Weight> int rank_of(size_t n, double draw, Weight w) {
    std::array<double, 20> cumulative;
    double sum = 0;
    for (size_t j = 0; j < n; ++j)
        cumulative[j] = sum += w(j);
    return int(std::lower_bound(cumulative.begin(), cumulative.begin() + n, sum * draw) -
               cumulative.begin());
}

int main(int argc, char** argv) try {
    require(argc == 5, "native_strip failure.bin temperature_inward.bin t_bits p_bits");
    const auto fail = read(argv[1]), pass = read(argv[2]);
    U t0 = U(std::stoul(argv[3])), p0 = U(std::stoul(argv[4]));
    size_t fork = 0;
    while (fork < std::min(fail.size(), pass.size()) && fail[fork].token == pass[fork].token)
        ++fork;
    require(fork < std::min(fail.size(), pass.size()), "missing fork");
    for (size_t i = 0; i <= fork; ++i)
        require(fail[i].entries == pass[i].entries, "shared score bits differ");
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uniform(0, 1);
    double draw = 0;
    for (size_t i = 0; i <= fork; ++i)
        draw = uniform(rng);
    size_t tokens = 0;
    std::string grades;
    Counts actual, shifted, binary64;
    int fail_rank = -1, pass_rank = -1;
    size_t retained = 0;
    for (int off = -128; off < 128; ++off) {
        const float t = std::bit_cast<float>(U(int(t0) + off));
        const float p = std::bit_cast<float>(p0);
        Handle top(llama_sampler_init_top_p(p, 1), llama_sampler_free);
        Handle minimum(llama_sampler_init_min_p(0, 1), llama_sampler_free);
        Handle temp(llama_sampler_init_temp(t), llama_sampler_free);
        Handle dist(llama_sampler_init_dist(42), llama_sampler_free);
        const auto* path = &fail;
        for (size_t i = 0; i < path->size(); ++i) {
            const auto& row = (*path)[i];
            std::array<llama_token_data, 20> data;
            for (size_t j = 0; j < data.size(); ++j)
                data[j] = {int(row.entries[2 * j]), std::bit_cast<float>(row.entries[2 * j + 1]),
                           0};
            llama_token_data_array a{data.data(), data.size(), -1, true};
            for (auto* op : {top.get(), minimum.get(), temp.get(), dist.get()})
                llama_sampler_apply(op, &a);
            require(a.selected >= 0 && size_t(a.selected) < a.size, "sampler error");
            const U token = U(a.data[a.selected].id);
            if (i == fork) {
                if (token == pass[i].token) {
                    path = &pass;
                    grades.push_back('P');
                    pass_rank = int(a.selected);
                } else {
                    require(token == fail[i].token, "unrecorded continuation");
                    grades.push_back('F');
                    fail_rank = int(a.selected);
                }
                require(!retained || retained == a.size, "temperature affected a preceding filter");
                retained = a.size;
                auto z = [&](size_t j) { return std::bit_cast<float>(row.entries[2 * j + 1]); };
                int original =
                    rank_of(a.size, draw, [&](size_t j) { return std::exp(z(j) / t - z(0) / t); });
                require(original == a.selected, "rank reconstruction differs");
                actual.add(original);
                shifted.add(
                    rank_of(a.size, draw, [&](size_t j) { return std::exp((z(j) - z(0)) / t); }));
                binary64.add(rank_of(
                    a.size, draw, [&](size_t j) { return std::exp((double(z(j)) - z(0)) / t); }));
            }
            require((*path)[i].token == token, "token differs from the native path");
            ++tokens;
        }
    }
    std::cout << "{\"first\":" << fork << ",\"shared_heads\":" << fork + 1
              << ",\"tokens\":" << tokens << ",\"temperature_bits\":" << t0
              << ",\"top_p_bits\":" << p0
              << ",\"offset_min\":-128,\"offset_max\":127,\"retained\":" << retained
              << ",\"pass_rank\":" << pass_rank << ",\"fail_rank\":" << fail_rank
              << ",\"changes\":" << actual.transitions
              << ",\"subtract_first_changes\":" << shifted.transitions
              << ",\"binary64_changes\":" << binary64.transitions << ",\"sequence\":\"" << grades
              << "\"}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
