#include "sampling_maps/index.hpp"
#include "sampling_maps/coordinates.hpp"
#include <algorithm>
#include <numeric>
namespace lsm {
static bool touches(const Box& a, const Box& b) {
    for (int d = 0; d < 3; d++)
        if (!intersects_axis(a.lo[d], a.hi[d], b.lo[d], b.hi[d]))
            return false;
    return true;
}
U RegionIndex::build(U begin, U end) {
    Box bounds = boxes[order[begin]];
    Wide low[3] = {UINT64_MAX, UINT64_MAX, UINT64_MAX}, high[3] = {};
    for (U i = begin; i < end; ++i) {
        auto& b = boxes[order[i]];
        for (int d = 0; d < 3; d++) {
            bounds.lo[d] = std::min(bounds.lo[d], b.lo[d]);
            bounds.hi[d] = std::max(bounds.hi[d], b.hi[d]);
            Wide sum = Wide(b.lo[d]) + b.hi[d];
            low[d] = std::min(low[d], sum);
            high[d] = std::max(high[d], sum);
        }
    }
    U n = U(nodes.size());
    nodes.push_back({bounds, begin, end, 0, 0});
    if (end - begin > 8) {
        int axis = 0;
        auto spread = [&](int d) {
            return double(high[d] - low[d]) / (bounds.hi[d] - bounds.lo[d]);
        };
        for (int d = 1; d < 3; ++d)
            if (spread(d) > spread(axis))
                axis = d;
        U mid = begin + (end - begin) / 2;
        auto center = [&](U i) { return Wide(boxes[i].lo[axis]) + boxes[i].hi[axis]; };
        std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                         [&](U a, U b) { return center(a) < center(b); });
        U left = build(begin, mid);
        U right = build(mid, end);
        nodes[n].left = left;
        nodes[n].right = right;
    }
    return n;
}
bool RegionIndex::overlaps(U node, U index) const {
    auto& n = nodes[node];
    if (!touches(n.bounds, boxes[index]))
        return false;
    if (n.left)
        return overlaps(n.left, index) || overlaps(n.right, index);
    for (U i = n.start; i < n.end; ++i)
        if (order[i] < index && touches(boxes[order[i]], boxes[index]))
            return true;
    return false;
}
RegionIndex::RegionIndex(const Box& domain, RegionSet regions)
    : boxes(std::move(regions)), order(boxes.size()) {
    check(!boxes.empty() && boxes.size() < UINT32_MAX / 2, "invalid region count");
    for (auto& b : boxes)
        for (int d = 0; d < 3; d++)
            check(b.lo[d] >= domain.lo[d] && b.hi[d] <= domain.hi[d], "region outside domain");
    check(volume(boxes) == domain.volume(), "total cardinality differs from domain");
    std::iota(order.begin(), order.end(), U(0));
    build(0, U(order.size()));
    for (U i = 1; i < boxes.size(); ++i)
        check(!overlaps(0, i), "overlapping regions");
}
U RegionIndex::find(U node, const Point& p) const {
    auto& n = nodes[node];
    if (!n.bounds.contains(p))
        return UINT32_MAX;
    if (n.left) {
        U i = find(n.left, p);
        return i == UINT32_MAX ? find(n.right, p) : i;
    }
    for (U i = n.start; i < n.end; ++i)
        if (boxes[order[i]].contains(p))
            return order[i];
    return UINT32_MAX;
}
U RegionIndex::lookup(const Point& p) const {
    auto i = find(0, p);
    check(i != UINT32_MAX, "point outside partition");
    return i;
}
void RegionIndex::intersect(U node, const Box& q, std::vector<U>& out) const {
    auto& n = nodes[node];
    if (!touches(n.bounds, q))
        return;
    if (n.left) {
        intersect(n.left, q, out);
        intersect(n.right, q, out);
    } else
        for (U i = n.start; i < n.end; ++i)
            if (touches(boxes[order[i]], q))
                out.push_back(order[i]);
}
std::vector<U> RegionIndex::intersect(const Box& q) const {
    q.volume();
    std::vector<U> out;
    intersect(0, q, out);
    return out;
}
} // namespace lsm
