#include "sampling_maps/core.hpp"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <limits>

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
static Calibration scan(bool logarithm) {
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
const Calibration& NumericEnvironment::exponential() {
    static const Calibration c = scan(false);
    return c;
}
const Calibration& NumericEnvironment::logarithm() {
    static const Calibration c = scan(true);
    return c;
}
} // namespace lsm
