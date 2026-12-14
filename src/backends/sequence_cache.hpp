#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <list>
#include <llama.h>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace lsm::llama_backend {

// This cache owns bytes produced by one in-process context. It never imports
// model state from a file, and it is discarded on every new prompt.
class SequenceCache {
    using History = std::vector<llama_token>;
    using Stats = std::map<std::string, double>;
    using Clock = std::chrono::steady_clock;
    struct State {
        History history;
        std::vector<uint8_t> bytes;
        size_t cost() const { return bytes.size() + history.size() * sizeof(llama_token); }
    };
    size_t limit = 0, used = 0, threshold = 32;
    bool verify = true;
    std::list<State> states;
    void trim(size_t reserve) {
        while (used > limit - reserve) {
            used -= states.front().cost();
            states.pop_front();
        }
    }
    static void ensure(bool ok, const char* message) {
        if (!ok)
            throw std::runtime_error(message);
    }
    static double seconds(Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    }

  public:
    void reset() {
        states.clear();
        used = 0;
    }
    void configure(size_t mib, bool check_roundtrip, size_t min_tokens) {
        ensure(mib <= 32768 && min_tokens >= 1 && min_tokens <= 1048576, "invalid snapshot policy");
        reset();
        limit = mib * size_t(1024 * 1024);
        verify = check_roundtrip;
        threshold = min_tokens;
    }
    // At a path switch or long extension compare complete histories. Restore
    // only when the saved path covers a useful suffix beyond the current KV.
    size_t switch_path(llama_context* ctx, size_t prompt, History& live, const History& target,
                       size_t retained, Stats& counters) {
        if (!limit || target.empty() ||
            (retained >= live.size() && target.size() - 1 - retained < threshold))
            return retained;
        auto best = states.end();
        size_t keep = retained;
        for (auto it = states.begin(); it != states.end(); ++it) {
            const auto& ids = it->history;
            size_t n = std::min(ids.size(), target.size() - 1);
            if (n <= keep)
                continue;
            auto common = std::mismatch(ids.begin(), ids.begin() + n, target.begin());
            size_t length = size_t(common.first - ids.begin());
            if (length > keep && length - retained >= threshold) {
                best = it;
                keep = length;
            }
        }
        // Protect the selected entry while making room for the old path.
        size_t protected_bytes = 0, scratch = 0;
        if (best != states.end()) {
            states.splice(states.end(), states, best);
            protected_bytes = best->cost();
            scratch = verify ? best->bytes.size() : 0;
            ensure(protected_bytes + scratch <= limit, "snapshot verification cannot fit");
            trim(scratch);
        }
        auto t = Clock::now();
        if (live.size() - retained >= threshold) {
            size_t size = llama_state_seq_get_size(ctx, 0);
            size_t cost = size + live.size() * sizeof(llama_token);
            if (size && cost <= limit - scratch - protected_bytes &&
                (!verify || size <= limit - cost)) {
                trim(cost + scratch);
                State s{live, std::vector<uint8_t>(size)};
                ensure(llama_state_seq_get_data(ctx, s.bytes.data(), size, 0) == size,
                       "failed to save KV snapshot");
                states.push_back(std::move(s));
                used += cost;
                counters["snapshots"]++;
                counters["snapshot_written_bytes"] += double(size);
            } else
                counters["snapshot_skips"]++;
        }
        counters["snapshot_save_s"] += seconds(t);
        counters["snapshot_peak_bytes"] =
            std::max(counters["snapshot_peak_bytes"], double(used + scratch));
        if (best == states.end())
            return retained;
        t = Clock::now();
        llama_memory_clear(llama_get_memory(ctx), false);
        auto& data = best->bytes;
        ensure(llama_state_seq_set_data(ctx, data.data(), data.size(), 0) == data.size(),
               "failed to restore KV snapshot");
        ensure(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) ==
                   llama_pos(prompt + best->history.size() - 1),
               "wrong KV snapshot length");
        if (verify) {
            std::vector<uint8_t> copy(data.size());
            ensure(llama_state_seq_get_data(ctx, copy.data(), copy.size(), 0) == copy.size() &&
                       copy == data,
                   "KV state changed on round trip");
            counters["snapshot_checks"]++;
        }
        live = best->history;
        counters["snapshot_restore_s"] += seconds(t);
        counters["snapshot_hits"]++;
        counters["snapshot_read_bytes"] += double(data.size());
        counters["snapshot_avoided_tokens"] += double(keep - retained);
        return keep;
    }
};
} // namespace lsm::llama_backend
