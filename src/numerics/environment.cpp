#include "sampling_maps/core.hpp"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <future>
#include <limits>
#include <memory>
#include <thread>

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "The interval solver requires IEEE floating point operations"
#endif

namespace lsm {
using Clock = std::chrono::steady_clock;
using Unary = float (*)(float);
// Keep scalar calls on the same path during certification and inference.
static Unary volatile exp_op = ::expf;
static Unary volatile log_op = ::logf;
float NumericEnvironment::exp(float x) {
    return exp_op(x);
}
float NumericEnvironment::log(float x) {
    return log_op(x);
}
void NumericEnvironment::validate() {
    static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && sizeof(double) == 8);
    static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);
    volatile float probe = value(1);
    check(std::fegetround() == FE_TONEAREST && probe > 0.f && bits(probe + probe) == 2,
          "round-to-nearest and gradual underflow required");
}
static Calibration serial_scan(bool logarithm) {
    NumericEnvironment::validate();
    auto begin = Clock::now();
    Calibration c;
    U peak = 0;
    float prev = -std::numeric_limits<float>::infinity();
    const U last = logarithm ? bits(1.0f) : bits(128.f);
    Wide h = 14695981039346656037ull;
    for (U i = 1; i <= last; ++i) {
        float out;
        if (logarithm) {
            out = NumericEnvironment::log(value(i));
            check(std::isfinite(out) && out <= 0, "unsupported logf");
            if (out < prev) {
                if (c.log_breaks.size() >= 1000000)
                    throw BudgetExceeded("too many nonmonotone logf runs");
                c.log_breaks.push_back(i);
            }
            prev = out;
        } else {
            out = NumericEnvironment::exp(-value(last - i + 1));
            const U b = bits(out);
            check(b <= bits(1.f), "unsupported expf");
            if (b < peak)
                c.exp_drop = std::max(c.exp_drop, peak - b);
            peak = std::max(peak, b);
        }
        h = (h ^ bits(out)) * 1099511628211ull;
    }
    check(NumericEnvironment::exp(0.f) == 1.f && NumericEnvironment::exp(-0.f) == 1.f,
          "unsupported expf(0)");
    c.fingerprint = h;
    c.checked = last;
    c.seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    return c;
}
namespace {
struct Piece {
    std::unique_ptr<U[]> data;
    U size;
};
Piece sample(bool logarithm, U first, U end, U last) {
    NumericEnvironment::validate();
    Piece p{std::make_unique_for_overwrite<U[]>(end - first), end - first};
    for (U i = first; i < end; ++i) {
        float y = logarithm ? NumericEnvironment::log(value(i))
                            : NumericEnvironment::exp(-value(last - i + 1));
        p.data[i - first] = bits(y);
    }
    return p;
}
U worker_count() {
    U workers = std::min(4u, std::thread::hardware_concurrency());
    if (auto* s = std::getenv("LSM_SCAN_THREADS")) {
        check(s[0] >= '1' && s[0] <= '8' && s[1] == '\0',
              "LSM_SCAN_THREADS must be between 1 and 8");
        workers = U(s[0] - '0');
    }
    return std::max(workers, 1u);
}
Calibration scan(bool logarithm) {
    NumericEnvironment::validate();
    const U workers = worker_count();
    if (workers <= 1)
        return serial_scan(logarithm);
    const auto begin = Clock::now();
    const U last = logarithm ? bits(1.f) : bits(128.f);
    constexpr U chunk = 1u << 20;
    std::deque<std::future<Piece>> pending;
    U first = 1, peak = 0, next = 1;
    float prev = -std::numeric_limits<float>::infinity();
    Wide h = 14695981039346656037ull;
    Calibration c;
    // Evaluate disjoint chunks in parallel. The single ordered reduction includes
    // every cross-chunk pair and produces the same digest as the serial scan.
    while (!pending.empty() || first <= last) {
        while (first <= last && pending.size() < workers) {
            U end = std::min(first + chunk, last + 1);
            pending.emplace_back(
                std::async(std::launch::async, sample, logarithm, first, end, last));
            first = end;
        }
        Piece part = pending.front().get();
        pending.pop_front();
        for (U j = 0; j < part.size; ++j) {
            U b = part.data[j];
            if (logarithm) {
                const float y = value(b);
                check(std::isfinite(y) && y <= 0.f, "unsupported logf");
                if (y < prev) {
                    if (c.log_breaks.size() >= 1000000)
                        throw BudgetExceeded("too many nonmonotone logf runs");
                    c.log_breaks.push_back(next + j);
                }
                prev = y;
            } else {
                check(b <= bits(1.f), "unsupported expf");
                if (b < peak)
                    c.exp_drop = std::max(c.exp_drop, peak - b);
                peak = std::max(peak, b);
            }
            h = (h ^ b) * 1099511628211ull;
        }
        next += part.size;
    }
    check(next == last + 1 && NumericEnvironment::exp(0.f) == 1.f &&
              NumericEnvironment::exp(-0.f) == 1.f,
          "incomplete scan or unsupported expf(0)");
    c.checked = last;
    c.fingerprint = h;
    c.seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    return c;
}
TailCalibration scan_tail() {
    NumericEnvironment::validate();
    const auto t = Clock::now();
    const U begin = bits(128.f) + 1, end = bits(std::numeric_limits<float>::infinity()) + 1;
    const U workers = worker_count();
    std::vector<std::future<U>> tasks;
    for (U j = 0; j < workers; ++j) {
        const U a = begin + U(Wide(end - begin) * j / workers);
        const U b = begin + U(Wide(end - begin) * (j + 1) / workers);
        tasks.emplace_back(
            std::async(workers == 1 ? std::launch::deferred : std::launch::async, [a, b] {
                NumericEnvironment::validate();
                U maximum = 0;
                for (U i = a; i < b; ++i)
                    maximum = std::max(maximum, bits(NumericEnvironment::exp(-value(i))));
                return maximum;
            }));
    }
    TailCalibration c;
    c.checked = end - begin;
    for (auto& task : tasks)
        c.max_bits = std::max(c.max_bits, task.get());
    check(c.max_bits <= bits(1.f), "unsupported expf in negative tail");
    c.seconds = std::chrono::duration<double>(Clock::now() - t).count();
    return c;
}
} // namespace
const Calibration& NumericEnvironment::exponential() {
    static const Calibration c = scan(false);
    return c;
}
const Calibration& NumericEnvironment::logarithm() {
    static const Calibration c = scan(true);
    return c;
}
const TailCalibration& NumericEnvironment::exponential_tail() {
    static const TailCalibration c = scan_tail();
    return c;
}
} // namespace lsm
