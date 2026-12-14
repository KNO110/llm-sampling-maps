#include "sampling_maps/core.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
using namespace lsm;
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
