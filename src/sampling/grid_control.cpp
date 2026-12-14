#include "sampling_maps/core.hpp"
#include <algorithm>
#include <limits>
#include <numeric>

namespace lsm {
// Strong materialized-grid baseline. Cache all cutoff lengths and all CDF outcomes
// independently of the interval proofs, then spend constant work per active setting.
GridControl::GridControl(ParameterDomain d) : dom(std::move(d)) {
    Wide size = 1;
    for (const auto& a : dom.axes) {
        check(a.size <= 65536, "grid control supports up to 65536 values on each axis");
        size *= a.size;
    }
    check(size <= 32000000, "materialized control exceeds 32M points");
    count = U(size);
}
std::vector<std::vector<U>> GridControl::group(const Row& r, const std::vector<U>& population,
                                               int* uniform) const {
    NumericEnvironment::validate();
    const auto& T = dom.axes[0];
    r.validate(T.least_positive());
    const auto& P = dom.axes[1];
    const auto& M = dom.axes[2];
    const auto& z = r.scores;
    const U k = U(z.size());
    std::array<float, max_k> weights, cumulative;
    float total = 0, sum = 0;
    for (U j = 0; j < k; j++) {
        weights[j] = NumericEnvironment::exp(z[j] - z[0]);
        total += weights[j];
    }
    for (U j = 0; j < k; j++) {
        sum += weights[j] / total;
        cumulative[j] = sum;
    }
    std::vector<U> kp(P.size), km(M.size);
    for (U i = 0; i < P.size; i++) {
        float p = value(P.at(i));
        U n = 1;
        if (p == 1)
            n = k;
        else
            while (n < k && cumulative[n - 1] < p)
                ++n;
        kp[i] = n;
    }
    for (U i = 0; i < M.size; i++) {
        float m = value(M.at(i));
        U n = 1;
        if (m == 0)
            n = k;
        else {
            float floor = z[0] + NumericEnvironment::log(m);
            while (n < k && z[n] >= floor)
                ++n;
        }
        km[i] = n;
    }
    std::vector<U> ranks(T.size * k);
    for (U i = 0; i < T.size; i++) {
        float t = value(T.at(i));
        if (t == 0.f)
            continue; // first ranked item, regardless of filter length
        std::array<double, max_k> sums;
        double den = 0;
        U j = 0;
        for (U m = 0; m < k; m++) {
            den += NumericEnvironment::exp(z[m] / t - z[0] / t);
            sums[m] = den;
            while (j < m && sums[j] < r.u * den)
                ++j;
            ranks[i * k + m] = j;
        }
    }
    if (uniform) {
        const auto ps = std::minmax_element(kp.begin(), kp.end());
        const auto ms = std::minmax_element(km.begin(), km.end());
        const auto lower = std::min(*ps.first, *ms.first) - 1;
        const auto upper = std::min(*ps.second, *ms.second) - 1;
        // Selection is nondecreasing in retained length even with rounding.
        // Check every temperature, never assume monotonicity on that axis.
        bool constant = true;
        for (U i = 0; i < T.size && constant; i++)
            constant = ranks[i * k + lower] == ranks[lower] && ranks[i * k + upper] == ranks[lower];
        if (constant) {
            *uniform = int(ranks[lower]);
            return {};
        }
        *uniform = -1;
    }
    std::vector<std::vector<U>> grouped(k);
    auto pick = [&](U i) {
        U t = i / (P.size * M.size);
        U n = std::min(kp[(i / M.size) % P.size], km[i % M.size]);
        grouped[ranks[t * k + n - 1]].push_back(i);
    };
    if (population.empty()) {
        for (U i = 0; i < count; i++)
            pick(i);
    } else {
        for (U i : population) {
            check(i < count, "bad coordinate");
            pick(i);
        }
    }
    return grouped;
}
} // namespace lsm
