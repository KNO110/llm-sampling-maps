#include "sampling_maps/coordinates.hpp"
#include "sampling_maps/core.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
namespace lsm {
Count& Count::multiply(U factor) {
    Wide carry = 0;
    for (auto& d : digits) {
        carry += Wide(d) * factor;
        d = U(carry);
        carry >>= 32;
    }
    if (carry)
        throw std::overflow_error("count exceeds 128 bits");
    return *this;
}
Count& Count::operator+=(const Count& rhs) {
    Wide carry = 0;
    for (U i = 0; i < 4; i++) {
        carry += Wide(digits[i]) + rhs.digits[i];
        digits[i] = U(carry);
        carry >>= 32;
    }
    if (carry)
        throw std::overflow_error("count exceeds 128 bits");
    return *this;
}
std::string Count::decimal() const {
    auto n = digits;
    std::string s;
    bool more;
    do {
        Wide rem = 0;
        more = false;
        for (int i = 3; i >= 0; --i) {
            Wide d = (rem << 32) | n[i];
            n[i] = U(d / 10);
            rem = d % 10;
            more |= n[i] != 0;
        }
        s += char('0' + rem);
    } while (more);
    std::reverse(s.begin(), s.end());
    return s;
}
static U canonical(float x) {
    check(std::isfinite(x) && x >= 0, "expected finite nonnegative coordinate");
    return x == 0 ? 0 : bits(x);
}
Axis::Axis(float first, float last) : start(canonical(first)) {
    U end = canonical(last);
    check(start <= end, "reversed axis");
    size = end - start + 1;
}
Axis::Axis(const std::vector<float>& points) {
    check(!points.empty() && points.size() <= std::numeric_limits<U>::max(), "invalid axis size");
    for (float x : points) {
        U b = canonical(x);
        check(grid.empty() || b > grid.back(),
              "grid must be strictly increasing after binary32 rounding");
        grid.push_back(b);
    }
    size = U(grid.size());
    start = grid.front();
}
U Axis::index(float x) const {
    U b = canonical(x);
    if (grid.empty()) {
        check(b >= start && b - start < size, "coordinate outside recorded range");
        return b - start;
    }
    auto it = std::lower_bound(grid.begin(), grid.end(), b);
    check(it != grid.end() && *it == b, "coordinate absent from recorded grid");
    return U(it - grid.begin());
}
ParameterDomain::ParameterDomain(Axis t, Axis p, Axis m)
    : axes{std::move(t), std::move(p), std::move(m)} {
    // Axis already excludes negative and nonfinite values. Positive
    // temperatures are checked against the actual score head at each split.
    check(axes[1].start > 0 && axes[1].at(axes[1].size - 1) <= bits(1.f), "top-p outside (0,1]");
    check(axes[2].at(axes[2].size - 1) <= bits(1.f), "min-p outside [0,1]");
}
Box ParameterDomain::full() const {
    return {{0, 0, 0}, {axes[0].size, axes[1].size, axes[2].size}};
}
Point ParameterDomain::index(const std::array<float, 3>& v) const {
    return {axes[0].index(v[0]), axes[1].index(v[1]), axes[2].index(v[2])};
}
std::array<float, 3> ParameterDomain::values(const Point& q) const {
    return {value(axes[0].at(q[0])), value(axes[1].at(q[1])), value(axes[2].at(q[2]))};
}
Count Box::volume() const {
    Count n(1);
    for (int d = 0; d < 3; d++) {
        check(lo[d] < hi[d], "empty or inverted region");
        n.multiply(hi[d] - lo[d]);
    }
    return n;
}
bool Box::contains(const Point& pt) const {
    for (int d = 0; d < 3; d++)
        if (!contains_axis(lo[d], hi[d], pt[d]))
            return false;
    return true;
}
Count volume(const RegionSet& a) {
    Count n;
    for (const auto& b : a)
        n += b.volume();
    return n;
}
void coalesce(RegionSet& a) {
    if (a.size() < 2)
        return;
    for (int d = 0; d < 3; d++) {
        auto key = [=](const Box& b) {
            int x = (d + 1) % 3, y = (d + 2) % 3;
            return std::array<U, 4>{b.lo[x], b.hi[x], b.lo[y], b.hi[y]};
        };
        std::sort(a.begin(), a.end(), [&](const Box& l, const Box& r) {
            if (key(l) != key(r))
                return key(l) < key(r);
            return l.lo[d] < r.lo[d];
        });
        size_t n = 0;
        for (auto b : a) {
            if (n && key(a[n - 1]) == key(b) && a[n - 1].hi[d] == b.lo[d])
                a[n - 1].hi[d] = b.hi[d];
            else
                a[n++] = b;
        }
        a.resize(n);
    }
}
} // namespace lsm
