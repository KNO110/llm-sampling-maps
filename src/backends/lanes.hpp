#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace lsm::llama_backend {

// Slot zero holds the prefill. The live batch must occupy exactly slots 1..n
// in physical order so the engine can place it in one equal-length microbatch.
// Select a layout before modifying a single cache. Every retained source in
// range is assigned to its first child. Other writes target unused slots.
class LanePlan {
  public:
    std::vector<int> source;
    std::vector<int> slot;
    std::vector<int> row;

    LanePlan(const std::vector<int>& previous, const std::vector<int>& parents, int capacity)
        : source(parents.size()), slot(parents.size()), row(parents.size() + 1, -1) {
        const int n = int(parents.size());
        if (n <= 0 || n > capacity)
            throw std::invalid_argument("invalid lane count");
        for (int i = 0; i < n; ++i) {
            if (parents[i] < 0 || size_t(parents[i]) >= previous.size())
                throw std::invalid_argument("parent is absent from previous batch");
            const int s = previous[parents[i]];
            if (s < 0 || s > capacity)
                throw std::invalid_argument("invalid source lane");
            source[i] = s;
            if (s > 0 && s <= n && row[s] == -1) {
                row[s] = i;
                slot[i] = s;
            }
        }
        int next = 1;
        for (int i = 0; i < n; ++i) {
            if (!slot[i]) {
                while (row[next] != -1)
                    ++next;
                row[next] = i;
                slot[i] = next;
            }
        }
    }
};

} // namespace lsm::llama_backend
