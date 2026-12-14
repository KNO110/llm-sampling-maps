#include "sampling_maps/core.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace lsm {
void Row::validate(float min_temperature) const {
    check(scores.size() > 0 && scores.size() <= max_k, "head size outside [1,128]");
    check(std::isfinite(min_temperature) && min_temperature >= 0.f, "invalid temperature");
    if (min_temperature == 0.f)
        check(NumericEnvironment::exp(-std::numeric_limits<float>::infinity()) == 0.f,
              "temperature zero requires expf(-inf) == 0");
    check(u >= 0 && u < 1, "invalid RNG draw");
    float last = std::numeric_limits<float>::infinity();
    const double limit = min_temperature > 0.f
                             ? double(std::numeric_limits<float>::max()) * min_temperature
                             : std::numeric_limits<double>::infinity();
    for (float z : scores) {
        check(std::isfinite(z) && z <= last, "non-finite or unordered head");
        check(std::abs(double(z)) <= limit, "temperature division may overflow binary32");
        last = z;
    }
}
// Intentionally separate from the range classifier. Reproduce b13171's scalar loop order.
U SamplerPolicy::select(const Row& r, float t, float p, float m) {
    NumericEnvironment::validate();
    check(std::isfinite(t) && t >= 0 && p > 0 && p <= 1 && m >= 0 && m <= 1, "unsupported point");
    r.validate(t);
    if (t == 0.f)
        return 0;
    auto& z = r.scores;
    U n = U(z.size());
    std::array<float, max_k> w;
    if (p < 1.f) {
        float total = 0;
        for (U j = 0; j < n; ++j) {
            w[j] = NumericEnvironment::exp(z[j] - z[0]);
            total += w[j];
        }
        float cumulative = 0;
        for (U j = 0; j < n; ++j) {
            cumulative += w[j] / total;
            if (cumulative >= p) {
                n = j + 1;
                break;
            }
        }
    }
    if (m > 0) {
        float threshold = z[0] + NumericEnvironment::log(m);
        for (U j = 1; j < n; ++j)
            if (z[j] < threshold) {
                n = j;
                break;
            }
    }
    if (n == 1)
        return 0;
    double total = 0;
    for (U j = 0; j < n; ++j) {
        w[j] = NumericEnvironment::exp(z[j] / t - z[0] / t);
        total += w[j];
    }
    double threshold = total * r.u, sum = 0;
    for (U j = 0; j < n; ++j) {
        sum += w[j];
        if (sum >= threshold)
            return j;
    }
    throw std::runtime_error("invalid direct CDF");
}
std::string SamplerPolicy::native_profile() {
#if defined(__GLIBCXX__)
    return "libstdc++";
#elif defined(_MSVC_STL_VERSION)
    return "msvc";
#else
    return "native";
#endif
}
std::vector<double> SamplerPolicy::draws(U seed, U count, const std::string& profile) {
    check(seed != 0xffffffffu && count <= 10000000, "invalid seed or length");
    std::mt19937 g(seed);
    std::vector<double> a(count);
    check(profile == "native" || profile == "libstdc++", "unknown RNG profile");
    for (double& u : a) {
        if (profile == "libstdc++") {
            Wide low = g();
            Wide high = g();
            u = std::min((double(high) * 0x1p32 + double(low)) * 0x1p-64, std::nextafter(1., 0.));
        } else
            u = std::uniform_real_distribution<double>(0., 1.)(g);
    }
    return a;
}
} // namespace lsm
