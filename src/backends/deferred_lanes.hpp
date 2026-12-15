#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <list>
#include <llama.h>
#include <map>
#include <stdexcept>
#include <vector>

namespace lsm::llama_backend {
// Capture only the parents of children that did not fit in the next batch.
// Entries are private to a prompt and a physical layout. They are never
// serialized with the work tree. A miss simply retains the replay path.
class DeferredLanes {
    using History = std::vector<llama_token>;
    using Stats = std::map<std::string, double>;
    using Clock = std::chrono::steady_clock;
    struct Entry {
        int lane;
        History ids;
        std::vector<uint8_t> data;
        size_t bytes() const { return ids.size() * sizeof(llama_token) + data.size(); }
    };
    std::list<Entry> saved;
    size_t used = 0, budget = 0;
    void evict(size_t reserve, Stats& counters) {
        while (used > budget - reserve) {
            used -= saved.front().bytes();
            saved.pop_front();
            counters["deferred_evictions"]++;
        }
    }

  public:
    void reset() {
        saved.clear();
        used = 0;
    }
    void configure(size_t mib) {
        if (mib > 32768)
            throw std::invalid_argument("excessive deferred history budget");
        reset();
        budget = mib * size_t(1048576);
    }
    void save(llama_context* ctx, int lane, const History& ids, Stats& counters) {
        if (ids.empty() || !budget)
            return;
        for (const auto& a : saved)
            if (a.ids == ids)
                return;
        auto t = Clock::now();
        const auto n = llama_state_seq_get_size(ctx, lane);
        const size_t cost = n + ids.size() * sizeof(llama_token);
        if (!n || cost < n || cost > budget || n > budget - cost) {
            counters["deferred_skips"]++;
            return;
        }
        evict(cost, counters);
        Entry entry{lane, ids, std::vector<uint8_t>(n)};
        if (llama_state_seq_get_data(ctx, entry.data.data(), n, lane) != n) {
            counters["deferred_skips"]++;
            return;
        }
        saved.push_back(std::move(entry));
        used += cost;
        counters["deferred_saved"]++;
        counters["deferred_peak_bytes"] = std::max(counters["deferred_peak_bytes"], double(used));
        counters["deferred_save_s"] += std::chrono::duration<double>(Clock::now() - t).count();
    }
    bool recover(llama_context* ctx, size_t prompt, std::vector<History>& slots,
                 const std::vector<History>& next, Stats& counters) {
        if (saved.empty())
            return true;
        std::vector<bool> used_lanes(slots.size(), false);
        for (const auto& ids : next) {
            auto source = std::find_if(saved.begin(), saved.end(), [&](const Entry& e) {
                return !used_lanes[e.lane + 1] && ids.size() == e.ids.size() + 1 &&
                       std::equal(e.ids.begin(), e.ids.end(), ids.begin());
            });
            if (source == saved.end())
                continue;
            const auto t = Clock::now();
            const auto n = source->data.size();
            const int lane = source->lane;
            saved.splice(saved.end(), saved, source);
            evict(n, counters);
            std::vector<uint8_t> verify(n);
            counters["deferred_peak_bytes"] =
                std::max(counters["deferred_peak_bytes"], double(used + n));
            const bool ok = llama_memory_seq_rm(llama_get_memory(ctx), lane, -1, -1) &&
                            llama_state_seq_set_data(ctx, source->data.data(), n, lane) == n &&
                            llama_memory_seq_pos_max(llama_get_memory(ctx), lane) ==
                                llama_pos(prompt + source->ids.size() - 1) &&
                            llama_state_seq_get_data(ctx, verify.data(), n, lane) == n &&
                            verify == source->data;
            if (!ok) {
                counters["deferred_restore_failures"]++;
                reset();
                return false;
            }
            used_lanes[lane + 1] = true;
            slots[lane + 1] = source->ids;
            counters["deferred_restored"]++;
            counters["deferred_restored_tokens"] += double(source->ids.size());
            counters["deferred_restore_s"] +=
                std::chrono::duration<double>(Clock::now() - t).count();
            used -= source->bytes();
            saved.erase(source);
        }
        return true;
    }
};
} // namespace lsm::llama_backend
