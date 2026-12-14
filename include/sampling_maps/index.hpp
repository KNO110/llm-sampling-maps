#pragma once
#include "core.hpp"
namespace lsm {
// Immutable median-split bounding volume hierarchy. The input order is preserved.
class RegionIndex {
    struct Node {
        Box bounds;
        U start, end, left, right;
    };
    RegionSet boxes;
    std::vector<U> order;
    std::vector<Node> nodes;
    U build(U begin, U end);
    U find(U node, const Point& q) const;
    bool overlaps(U node, U index) const;
    void intersect(U node, const Box& q, std::vector<U>& out) const;

  public:
    RegionIndex(const Box& domain, RegionSet regions);
    U lookup(const Point& point) const;
    std::vector<U> intersect(const Box& query) const;
};
} // namespace lsm
