#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace lsm {
using U = std::uint32_t;
using Wide = std::uint64_t;
inline U bits(float x) {
    return std::bit_cast<U>(x);
}
inline float value(U u) {
    return std::bit_cast<float>(u);
}
constexpr U max_k = 128;
inline void check(bool ok, const char* message) {
    if (!ok)
        throw std::invalid_argument(message);
}
struct BudgetExceeded : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Portable checked integer for counting lattice points on MSVC and GCC.
struct Count {
    std::array<U, 4> digits{};
    explicit Count(U x = 0) { digits[0] = x; }
    Count& multiply(U factor);
    Count& operator+=(const Count& rhs);
    bool operator==(const Count&) const = default;
    std::string decimal() const;
};

struct Axis {
    U start = 0, size = 0;
    std::vector<U> grid;
    Axis(float first, float last);
    explicit Axis(const std::vector<float>& points);
    U at(U i) const {
        check(i < size, "axis index out of bounds");
        return grid.empty() ? start + i : grid[i];
    }
    U index(float x) const;
    float least_positive() const { return start ? value(start) : size > 1 ? value(at(1)) : 0.f; }
};
using Point = std::array<U, 3>;
struct Box {
    // All coordinates are half-open ordinal intervals, including irregular grids.
    Point lo, hi;
    Count volume() const;
    bool contains(const Point& point) const;
    bool operator==(const Box&) const = default;
};
using RegionSet = std::vector<Box>;
struct ParameterDomain {
    std::array<Axis, 3> axes;
    ParameterDomain(Axis t, Axis p, Axis m);
    Box full() const;
    Point index(const std::array<float, 3>& v) const;
    std::array<float, 3> values(const Point& q) const;
};
Count volume(const RegionSet& regions);
void coalesce(RegionSet& regions);

struct Calibration {
    U exp_drop = 0;
    std::vector<U> log_breaks;
    Wide checked = 0;
    Wide fingerprint = 0;
    double seconds = 0;
};
struct TailCalibration {
    U max_bits = 0;
    Wide checked = 0;
    double seconds = 0;
};
class NumericEnvironment {
  public:
    static void validate();
    static const Calibration& exponential();
    static const Calibration& logarithm();
    static const TailCalibration& exponential_tail();
    static float exp(float x);
    static float log(float x);
};
struct Row {
    std::vector<float> scores;
    double u;
    void validate(float min_temperature) const;
};
struct SolverStats {
    Wide visits = 0, singleton = 0, decisions = 0, weights = 0, fragments = 0;
};
struct Bucket {
    U rank;
    RegionSet regions;
};
struct Partition {
    std::vector<Bucket> buckets;
    SolverStats stats;
};
struct SamplerPolicy {
    // The rank refers to the native, already sorted top-k list, starting at zero.
    static U select(const Row&, float t, float p, float m);
    static std::vector<double> draws(U seed, U count, const std::string& profile);
    static std::string native_profile();
};
class GridControl {
    ParameterDomain dom;
    U count;

  public:
    explicit GridControl(ParameterDomain domain);
    std::vector<std::vector<U>> group(const Row&, const std::vector<U>& population,
                                      int* uniform = nullptr) const;
};
class IntervalSolver {
    ParameterDomain domain_;
    Wide visit_budget_, fragment_budget_;
    bool joint_, tight_;
    U enumeration_limit_;
    std::vector<U> log_runs_;

  public:
    IntervalSolver(ParameterDomain domain, Wide visit_budget = 8000000,
                   Wide fragment_budget = 1000000, bool joint = true, bool tight = true,
                   U enumeration_limit = 64);
    Partition split(const Row& row, const RegionSet& population) const;
};
} // namespace lsm
