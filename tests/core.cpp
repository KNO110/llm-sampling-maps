#include "sampling_maps/core.hpp"
#include "../src/backends/guarded_top.hpp"
#include "../src/backends/lanes.hpp"
#include "../src/backends/stream_state.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
using namespace lsm;
TEST_CASE("the two first-value contractions can disagree") {
    const float prior = 1.0f + 0x1p-23f;
    const float scale = 1.0f - 0x1p-23f;
    const float value = -1.0f, weight = 1.0f;
    REQUIRE(std::fma(prior, scale, value * weight) == -0x1p-46f);
    REQUIRE(std::fma(value, weight, prior * scale) == 0.0f);
}
TEST_CASE("single-stream snapshots can shed only empty trailing descriptors") {
    auto raw = [](std::vector<uint32_t> words) {
        std::vector<uint8_t> v(words.size() * sizeof(uint32_t));
        std::memcpy(v.data(), words.data(), v.size());
        return v;
    };
    for (uint32_t stream = 0; stream < 6; ++stream) {
        std::vector<uint32_t> image(12, 0);
        image[0] = 0xaf143cd8u;
        image[1] = stream;
        image[2] = 9;
        image[3 + stream] = 4321;
        image.insert(image.begin() + 4 + stream, {0x12345678, 0xdeadcafe, 64});
        auto data = raw(image);
        REQUIRE(llama_backend::narrow_state(data, 9, 6, stream, 4321));
        image.resize(image.size() - 3);
        image[2] = 6;
        REQUIRE(data == raw(image));
    }
    constexpr uint32_t magic = 0xaf143cd8u;
    for (auto v : {raw({magic, 1, 5, 0, 3, 29, 0, 0, 2}), raw({magic, 1, 5, 1, 3, 29, 0, 0, 0}),
                   raw({magic, 1, 5, 0, 8, 29, 0, 0, 0}), raw({magic, 1, 4, 0, 3, 29, 0, 0, 0}),
                   raw({magic, 0, 5, 0, 3, 29, 0, 0, 0}), raw({0, 1, 5, 0, 3, 29, 0, 0, 0}),
                   raw({magic, 1, 5, 0, 3}), raw({})}) {
        const auto copy = v;
        REQUIRE_FALSE(llama_backend::narrow_state(v, 5, 2, 1, 3));
        REQUIRE(v == copy);
    }
}
TEST_CASE("stream slots keep every source alive until all copies complete") {
    std::mt19937 gen(428);
    for (int cap : {2, 4, 17, 64}) {
        std::vector<int> active{0};
        for (int step = 0; step < 300; ++step) {
            std::vector<int> p(1 + gen() % cap);
            for (auto& i : p)
                i = int(gen() % active.size());
            llama_backend::LanePlan plan(active, p, cap);
            auto unique = plan.slot;
            std::sort(unique.begin(), unique.end());
            for (size_t i = 0; i < p.size(); ++i) {
                REQUIRE(unique[i] == int(i) + 1);
                REQUIRE(plan.source[i] == active[p[i]]);
                REQUIRE(plan.row[plan.slot[i]] == int(i));
                if (plan.source[i] != plan.slot[i])
                    REQUIRE(std::find(plan.source.begin(), plan.source.end(), plan.slot[i]) ==
                            plan.source.end());
            }
            active = plan.slot;
        }
    }
    REQUIRE_THROWS(llama_backend::LanePlan({1}, {1}, 2));
    REQUIRE_THROWS(llama_backend::LanePlan({1}, {0, 0, 0}, 2));
}

TEST_CASE("guarded candidate selection yields exact unique heads or defers") {
    std::mt19937 gen(421);
    llama_backend::GuardedTop<128> top;
    for (int k : {1, 2, 20, 128}) {
        for (int n : {129, 159, 257, 1337, 166144}) {
            std::vector<float> z(n);
            for (int i = 0; i < n; ++i)
                z[i] = float(i - n / 2);
            std::shuffle(z.begin(), z.end(), gen);
            REQUIRE(top.select(z.data(), n, k));
            const int cutoff = top.data[k - 1].id;
            const int guard = top.data[k].id;
            for (int i = 0; i < k; ++i) {
                REQUIRE(top.data[i].score == float(n - 1 - n / 2 - i));
                REQUIRE(z[top.data[i].id] == top.data[i].score);
            }
            z[guard] = z[cutoff];
            REQUIRE_FALSE(top.select(z.data(), n, k));
            z[guard] = std::numeric_limits<float>::quiet_NaN();
            REQUIRE_FALSE(top.select(z.data(), n, k));
        }
    }
    std::vector<float> z{1, 0.f, -0.f, -1};
    REQUIRE_FALSE(top.select(z.data(), 4, 2));
    REQUIRE_FALSE(top.select(z.data(), 4, 3));
    REQUIRE_FALSE(top.select(z.data(), 4, 4));
}

TEST_CASE("greedy, distinct positive cells and quotient overflow") {
    Row tied{{3, 3, 1}, .75};
    ParameterDomain d{Axis(std::vector<float>{0, 0.00001f, .25f, 4.f}), {1.f, 1.f}, {0.f, 0.f}};
    auto result = IntervalSolver(d).split(tied, {d.full()});
    for (U j = 0; j < 4; ++j) {
        Point q{j, 0, 0};
        U count = 0;
        auto expected = SamplerPolicy::select(tied, d.values(q)[0], 1, 0);
        for (const auto& part : result.buckets)
            for (const auto& b : part.regions)
                if (b.contains(q)) {
                    ++count;
                    REQUIRE(part.rank == expected);
                }
        REQUIRE(count == 1);
    }
    REQUIRE(SamplerPolicy::select(tied, 0, 1, 0) == 0);
    REQUIRE(SamplerPolicy::select(tied, 1.e-5f, 1, 0) == 1);
    REQUIRE_THROWS_AS(SamplerPolicy::select(tied, value(1), 1, 0), std::invalid_argument);
    ParameterDomain greedy{{0.f, 0.f}, {value(1), 1.f}, {0.f, 1.f}};
    auto constant = IntervalSolver(greedy).split(tied, {greedy.full()});
    REQUIRE(constant.buckets.size() == 1);
    REQUIRE(constant.buckets.front().rank == 0);
    REQUIRE(constant.buckets.front().regions.front() == greedy.full());
}
TEST_CASE("75-bit volume and checked arithmetic") {
    ParameterDomain d{{.5f, 1.5f}, {.9f, 1.f}, {0.f, .1f}};
    REQUIRE(d.full().volume().decimal() == "21888188677861623013050");
    Count q(1);
    for (int i = 0; i < 127; i++)
        q.multiply(2);
    REQUIRE_THROWS_AS(q.multiply(2), std::overflow_error);
    REQUIRE_THROWS(d.index({.4f, 1.f, 0}));
    REQUIRE_THROWS(Axis(std::vector<float>{.5f, .5f}));
}
TEST_CASE("direct scalar controls and contiguous merges") {
    REQUIRE(SamplerPolicy::select({{2, 2}, .5}, 1.f, 1.f, 1.f) == 0);
    REQUIRE(SamplerPolicy::select({{2, 2}, std::nextafter(.5, 1.)}, 1.f, 1.f, 1.f) == 1);
    REQUIRE(SamplerPolicy::select({{2, 2}, .9}, 1.f, .5f, 0) == 0);
    RegionSet a = {{{0, 0, 0}, {1, 1, 1}}, {{1, 0, 0}, {2, 1, 1}}, {{0, 1, 0}, {2, 2, 1}}};
    coalesce(a);
    REQUIRE(a.size() == 1);
    REQUIRE(volume(a).decimal() == "4");
}
TEST_CASE("tiny domains: complete, unique and exact at every point") {
    ParameterDomain d{{value(bits(1) - 8), value(bits(1) + 8)},
                      Axis(std::vector<float>{.2f, .5f, .9f, .95f, 1.f}),
                      Axis(std::vector<float>{0, value(1), .01f, .1f, .9f, 1.f})};
    IntervalSolver solver(d);
    std::mt19937 g(89);
    for (int r = 0; r < 40; r++) {
        Row row{{}, std::uniform_real_distribution<double>()(g)};
        float z = r % 2 ? 0.f : -5.f;
        for (int i = 0; i < 1 + r % 24; i++) {
            row.scores.push_back(z);
            z -= float(g() % 5) / 16.f;
        }
        auto result = solver.split(row, {d.full()});
        for (U t = 0; t < 17; t++)
            for (U p = 0; p < 5; p++)
                for (U m = 0; m < 6; m++) {
                    Point q{t, p, m};
                    auto v = d.values(q);
                    int found = 0;
                    for (auto& b : result.buckets)
                        for (auto& x : b.regions)
                            if (x.contains(q)) {
                                ++found;
                                REQUIRE(b.rank == SamplerPolicy::select(row, v[0], v[1], v[2]));
                            }
                    REQUIRE(found == 1);
                }
    }
}
