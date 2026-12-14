#include "sampling_maps/core.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
namespace lsm {
namespace {
template <class Predicate> U first_true(U a, U b, Predicate test) {
    while (a < b) {
        U mid = a + (b - a) / 2;
        if (test(mid))
            b = mid;
        else
            a = mid + 1;
    }
    return a;
}
struct Range {
    U a, b;
};
struct Span {
    U a, b, rank;
};
struct Layer {
    RegionSet pieces;
    std::vector<Range> support;
    std::vector<Span> spans;
    bool intersects(U a, U b) const {
        auto it = std::lower_bound(support.begin(), support.end(), a,
                                   [](const Range& r, U x) { return r.b <= x; });
        return it != support.end() && it->a < b;
    }
    void emit(U a, U b, U rank) {
        if (!spans.empty() && spans.back().b == a && spans.back().rank == rank)
            spans.back().b = b;
        else
            spans.push_back({a, b, rank});
    }
};
using Sums = std::array<double, max_k + 1>;
using Lengths = std::vector<U>;
using Env = NumericEnvironment;
struct Work {
    const Row& row;
    const ParameterDomain& dom;
    Wide visit_budget, fragment_budget;
    bool tight;
    U enumeration_limit;
    std::vector<Layer> layers;
    SolverStats stats;
    U k;
    Wide clipped = 0, spans = 0;

    // For each monotone run of raw min-p, survival of m tokens is a rectangle.
    // Difference from the next nested rectangle produces at most two pieces.
    void thresholds(const RegionSet& pop, const std::vector<U>& runs) {
        const auto& z = row.scores;
        const auto& p = dom.axes[1];
        const auto& m = dom.axes[2];
        std::array<float, max_k> weights;
        float denom = 0;
        for (U j = 0; j < k; j++) {
            weights[j] = Env::exp(z[j] - z[0]);
            denom += weights[j];
        }
        std::array<U, max_k + 2> px{};
        float sum = 0;
        for (U j = 1; j < k; j++) {
            sum += weights[j - 1] / denom;
            px[j + 1] = first_true(0, p.size, [&](U i) {
                float x = value(p.at(i));
                return x == 1.f || x > sum;
            });
        }
        px[k + 1] = p.size;
        for (size_t run = 1; run < runs.size(); ++run) {
            U start = runs[run - 1], end = runs[run], y = end;
            for (U n = 1; n <= k; n++) {
                if (y <= start || px[n] == p.size)
                    break;
                U next = n == k ? start : first_true(start, y, [&](U i) {
                    float x = value(m.at(i));
                    return x > 0 && z[0] + Env::log(x) > z[n];
                });
                if (px[n] == px[n + 1] && next == y)
                    continue;
                auto add = [&](Box b, U p0, U p1, U m0, U m1) {
                    b.lo[1] = std::max(b.lo[1], p0);
                    b.hi[1] = std::min(b.hi[1], p1);
                    b.lo[2] = std::max(b.lo[2], m0);
                    b.hi[2] = std::min(b.hi[2], m1);
                    if (b.lo[1] >= b.hi[1] || b.lo[2] >= b.hi[2])
                        return;
                    if (++clipped > fragment_budget)
                        throw BudgetExceeded("threshold fragment budget");
                    layers[n].pieces.push_back(b);
                };
                for (const auto& b : pop) {
                    add(b, px[n], px[n + 1], start, y);
                    if (n < k && next < y)
                        add(b, px[n + 1], p.size, next, y);
                }
                y = next;
            }
        }
    }
    // A conservative absolute division error from the largest rounded magnitude.
    static double error(float x) {
        U exponent = bits(std::abs(x)) >> 23;
        return std::ldexp(1., int(std::max(U(1), exponent)) - 127 - 24);
    }
    static double down(double x) {
        return std::nextafter(x, -std::numeric_limits<double>::infinity());
    }
    static double up(double x) {
        return std::nextafter(x, std::numeric_limits<double>::infinity());
    }
    void bounds(U a, U b, U n, Sums& lo, Sums& hi) {
        if (++stats.visits > visit_budget)
            throw BudgetExceeded("temperature interval budget");
        const auto& z = row.scores;
        float l = value(dom.axes[0].at(a)), h = value(dom.axes[0].at(b - 1));
        lo[0] = hi[0] = 0;
        lo[1] = hi[1] = 1;
        if (b == a + 1) {
            ++stats.singleton;
            for (U j = 1; j < n; j++) {
                ++stats.weights;
                lo[j + 1] = hi[j + 1] = lo[j] + Env::exp(z[j] / l - z[0] / l);
            }
            return;
        }
        float bl = z[0] / l, bh = z[0] / h;
        for (U j = 1; j < n; j++) {
            float wl = 1.f, wh = 1.f;
            if (z[j] != z[0]) {
                float x = z[j] / l, y = z[j] / h;
                float low = std::min(x, y) - std::max(bl, bh);
                float high = std::min(0.f, std::max(x, y) - std::min(bl, bh));
                if (tight) {
                    // (z_j-z_0)/T is monotone. Expand it by both division
                    // errors before the final monotone binary32 subtraction rounding.
                    double err = up(error(x) + error(bl));
                    double d = double(z[j]) - double(z[0]);
                    double left = down(down(down(d) / l) - err);
                    double right = up(up(up(d) / h) + err);
                    const double bottom = -double(std::numeric_limits<float>::max());
                    if (left >= bottom)
                        low = std::max(low, float(left));
                    high = std::min(high, float(std::max(right, bottom)));
                }
                check(low <= high, "inconsistent exponent enclosure");
                if (low == high) {
                    wl = wh = Env::exp(low);
                    ++stats.weights;
                } else if (low < -128.f && dom.axes[0].least_positive() >= .5f) {
                    wl = 0;
                    wh = 1;
                } else {
                    U g = Env::exponential().exp_drop;
                    if (low < -128.f) {
                        wl = 0;
                        wh = value(Env::exponential_tail().max_bits);
                    } else {
                        U el = bits(Env::exp(low));
                        wl = value(el > g ? el - g : 0);
                        wh = 0;
                        stats.weights++;
                    }
                    if (high >= -128.f) {
                        U eh = bits(Env::exp(high));
                        wh = std::max(wh, value(std::min(bits(1.f), eh + g)));
                        stats.weights++;
                    }
                }
            }
            lo[j + 1] = lo[j] + wl;
            hi[j + 1] = hi[j] + wh;
        }
    }
    int reached(const Sums& lo, const Sums& hi, U n, U j) const {
        double u = row.u;
        if (j == n || lo[j] >= hi[n] * u)
            return 1;
        if (hi[j] < lo[n] * u)
            return 0;
        // Bound shared prefix cancellation. See research/proofs.md.
        constexpr double guard = 0x1p-33;
        if ((1. - u) * lo[j] - u * (hi[n] - hi[j]) > guard)
            return 1;
        if ((1. - u) * hi[j] - u * (lo[n] - lo[j]) < -guard)
            return 0;
        return -1;
    }
    void classify(U a, U b, const Lengths& candidates) {
        if (a == 0 && dom.axes[0].start == 0) {
            for (U n : candidates)
                if (layers[n].intersects(0, 1)) {
                    ++stats.decisions;
                    layers[n].emit(0, 1, 0);
                }
            if (++a == b)
                return;
        }
        if (dom.axes[0].size <= enumeration_limit && b > a + 1) {
            // Explicit temperature control with symbolic threshold rectangles.
            Sums exact, scratch;
            for (U i = a; i < b; ++i) {
                bounds(i, i + 1, candidates.back(), exact, scratch);
                U j = 1;
                for (U n : candidates) {
                    if (!layers[n].intersects(i, i + 1))
                        continue;
                    ++stats.decisions;
                    while (j < n && exact[j] < row.u * exact[n])
                        ++j;
                    if (++spans > visit_budget * max_k || spans > fragment_budget * 8)
                        throw BudgetExceeded("temperature span budget");
                    layers[n].emit(i, i + 1, j - 1);
                }
            }
            return;
        }
        Lengths active;
        for (auto n : candidates)
            if (layers[n].intersects(a, b))
                active.push_back(n);
        if (active.empty())
            return;
        Sums lo, hi;
        bounds(a, b, active.back(), lo, hi);
        Lengths uncertain;
        for (U n : active) {
            ++stats.decisions;
            U j = 1;
            while (j < n && reached(lo, hi, n, j) == 0)
                ++j;
            if (reached(lo, hi, n, j) == 1) {
                if (++spans > visit_budget * max_k || spans > fragment_budget * 8)
                    throw BudgetExceeded("temperature span budget");
                layers[n].emit(a, b, j - 1);
            } else
                uncertain.push_back(n);
        }
        if (!uncertain.empty()) {
            check(a + 1 < b, "inconclusive single temperature");
            U mid = a + (b - a) / 2;
            classify(a, mid, uncertain);
            classify(mid, b, uncertain);
        }
    }
    Partition finish(bool joint) {
        Lengths active;
        std::vector<RegionSet> out(k);
        U first = dom.axes[0].size, last = 0;
        for (U n = 1; n <= k; ++n) {
            auto& layer = layers[n];
            if (layer.pieces.empty())
                continue;
            active.push_back(n);
            std::sort(layer.pieces.begin(), layer.pieces.end(),
                      [](const Box& x, const Box& y) { return x.lo[0] < y.lo[0]; });
            auto& s = layer.support;
            for (auto& z : layer.pieces) {
                if (!s.empty() && s.back().b >= z.lo[0])
                    s.back().b = std::max(s.back().b, z.hi[0]);
                else
                    s.push_back({z.lo[0], z.hi[0]});
            }
            first = std::min(first, s.front().a);
            last = std::max(last, s.back().b);
            if (!joint)
                for (auto r : s)
                    classify(r.a, r.b, {n});
        }
        if (joint)
            classify(first, last, active);
        for (U n : active) {
            auto& layer = layers[n];
            auto& s = layer.spans;
            for (auto& z : layer.pieces) {
                auto it = std::lower_bound(s.begin(), s.end(), z.lo[0],
                                           [](const Span& r, U x) { return r.b <= x; });
                for (; it != s.end() && it->a < z.hi[0]; ++it) {
                    if (++stats.fragments > fragment_budget)
                        throw BudgetExceeded("output fragment budget");
                    Box b = z;
                    b.lo[0] = std::max(z.lo[0], it->a);
                    b.hi[0] = std::min(z.hi[0], it->b);
                    out[it->rank].push_back(b);
                }
            }
        }
        Partition result;
        for (U j = 0; j < k; ++j)
            if (!out[j].empty()) {
                coalesce(out[j]);
                result.buckets.push_back({j, std::move(out[j])});
            }
        result.stats = stats;
        return result;
    }
};
} // namespace
IntervalSolver::IntervalSolver(ParameterDomain d, Wide v, Wide f, bool joint, bool tight, U limit)
    : domain_(std::move(d)), visit_budget_(v), fragment_budget_(f), joint_(joint), tight_(tight),
      enumeration_limit_(limit) {
    Env::validate();
    check(v > 0 && v <= 1000000000 && f > 0 && f <= 1000000000, "invalid solver budget");
    if (domain_.axes[0].start == 0)
        check(Env::exp(-std::numeric_limits<float>::infinity()) == 0.f,
              "temperature zero requires expf(-inf) == 0");
    const auto& m = domain_.axes[2];
    if (domain_.axes[0].least_positive() == 0.f)
        return;
    log_runs_.push_back(0);
    if (m.size <= 65536 || !m.grid.empty()) {
        float prev = -std::numeric_limits<float>::infinity();
        for (U i = 0; i < m.size; ++i) {
            if (!m.at(i))
                continue;
            float y = Env::log(value(m.at(i)));
            check(std::isfinite(y) && y <= 0, "unsupported logf");
            if (y < prev)
                log_runs_.push_back(i);
            prev = y;
        }
    } else {
        for (U b : Env::logarithm().log_breaks)
            if (b > m.start && b - m.start < m.size)
                log_runs_.push_back(b - m.start);
    }
    log_runs_.push_back(m.size);
}
Partition IntervalSolver::split(const Row& row, const RegionSet& pop) const {
    Env::validate();
    row.validate(domain_.axes[0].least_positive());
    check(!pop.empty(), "empty population");
    for (auto& z : pop)
        for (int i = 0; i < 3; i++)
            check(z.hi[i] <= domain_.axes[i].size, "region outside domain");
    auto total = volume(pop);
    if (domain_.axes[0].least_positive() == 0.f) {
        Partition result;
        result.buckets.push_back({0, pop});
        result.stats.fragments = pop.size();
        return result;
    }
    U k = U(row.scores.size());
    Work w{row,
           domain_,
           visit_budget_,
           fragment_budget_,
           tight_,
           enumeration_limit_,
           std::vector<Layer>(k + 1),
           {},
           k};
    w.thresholds(pop, log_runs_);
    auto result = w.finish(joint_);
    Count n;
    for (const auto& b : result.buckets)
        n += volume(b.regions);
    check(n == total, "partition changed the number of coordinates");
    return result;
}
} // namespace lsm
