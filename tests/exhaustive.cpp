#include "sampling_maps/core.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string_view>

using namespace lsm;

struct Test {
    float base, step, p, m;
    U k;
    double u;
};

int main(int argc, char** argv) try {
    NumericEnvironment::validate();
    const bool extended = argc == 2 && std::string_view(argv[1]) == "--extended";
    check(argc == 1 || extended, "usage: exhaustive [--extended]");
    if (extended) {
        const auto& tail = NumericEnvironment::exponential_tail();
        std::cerr << "negative tail " << tail.checked << " max bits " << tail.max_bits << '\n';
    }
    const auto& calibration = NumericEnvironment::exponential();
    std::cerr << "expf " << calibration.fingerprint << " drop " << calibration.exp_drop << '\n';
    std::cout << "case,k,points,transitions,reversals,intervals,visits,solver_s,reference_s\n";
    std::vector<Test> cases = {
        {25.f, .03125f, 1.f, 0.f, 20, .938702184237122},
        {-8.f, .125f, .95f, .05f, 20, .7123648179},
        {0.f, .001f, 1.f, 0.f, 4, .5005},
        {1.f, .25f, 1.f, 0.f, 8, .999999999999},
        {64.f, .08f, .99999f, .0005f, 32, .313697},
        {-42.f, .1875f, 1.f, .03f, 128, .6668391},
        {0.f, 0.f, 1.f, 0.f, 3, 0.},
        {0.f, 0.f, 1.f, 0.f, 1, .999999999999},
    };
    if (extended) {
        cases = {
            {25.f, .03125f, 1.f, 0.f, 20, .938702184237122},
            {-8.f, .75f, .995f, 0.f, 20, .7123648179},
            {32.f, 2.f, 1.f, 0.f, 4, .98761},
            {0.f, 0.f, 1.f, 0.f, 3, .75},
        };
    }
    int id = 0;
    for (auto test : cases) {
        ParameterDomain d{
            {extended ? .03125f : .5f, extended ? 4.f : 1.5f}, {test.p, test.p}, {test.m, test.m}};
        Row r{{}, test.u};
        for (U j = 0; j < test.k; ++j)
            r.scores.push_back(test.base - j * test.step);
        auto begin = std::chrono::steady_clock::now();
        auto partition = IntervalSolver(d).split(r, {d.full()});
        std::vector<std::pair<U, U>> endpoints;
        for (auto& child : partition.buckets)
            for (auto& b : child.regions)
                endpoints.emplace_back(b.hi[0], child.rank);
        std::sort(endpoints.begin(), endpoints.end());
        auto direct = std::chrono::steady_clock::now();
        size_t segment = 0;
        U prev = 0, transitions = 0, reversals = 0;
        for (U i = 0; i < d.axes[0].size; ++i) {
            if (i == endpoints.at(segment).first)
                ++segment;
            auto got = SamplerPolicy::select(r, value(d.axes[0].at(i)), test.p, test.m);
            check(got == endpoints.at(segment).second, "direct rank mismatch");
            if (i && got != prev)
                ++transitions;
            if (i && got < prev)
                ++reversals;
            prev = got;
        }
        check(segment + 1 == endpoints.size() && endpoints.back().first == d.axes[0].size,
              "incomplete partition");
        auto end = std::chrono::steady_clock::now();
        std::cout << id++ << ',' << test.k << ',' << d.axes[0].size << ',' << transitions << ','
                  << reversals << ',' << endpoints.size() << ',' << partition.stats.visits << ','
                  << std::chrono::duration<double>(direct - begin).count() << ','
                  << std::chrono::duration<double>(end - direct).count() << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
