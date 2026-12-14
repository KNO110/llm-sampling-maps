#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace lsm::llama_backend {

// An ordered top-k with distinct scores is unique. Keep a guard element so
// ties at the cutoff also take the original backend's selection path.
// A rejected group is strictly below a lower bound for the final cutoff.
template <int MaxK> struct GuardedTop {
    struct Entry {
        float score;
        int id;
    };
    std::array<Entry, MaxK + 1> data;

    bool select(const float* z, int count, int k) {
        if (k < 1 || k > MaxK || k >= count)
            return false;
        auto before = [](Entry a, Entry b) { return a.score > b.score; };
        auto first = data.begin(), last = first + k + 1;
        int i = 0;
        for (; i <= k; ++i) {
            if (!std::isfinite(z[i]))
                return false;
            data[i] = {z[i], i};
        }
        std::make_heap(first, last, before);
        auto consider = [&](int j) {
            if (z[j] > data[0].score) {
                std::pop_heap(first, last, before);
                data[k] = {z[j], j};
                std::push_heap(first, last, before);
            }
        };
#if defined(__SSE2__) || defined(_M_X64)
        // The unordered predicate also sends NaNs through the checked path.
        for (; i <= count - 16; i += 16) {
            const __m128 bound = _mm_set1_ps(data[0].score);
            __m128 a = _mm_cmpnlt_ps(_mm_loadu_ps(z + i), bound);
            __m128 b = _mm_cmpnlt_ps(_mm_loadu_ps(z + i + 4), bound);
            __m128 c = _mm_cmpnlt_ps(_mm_loadu_ps(z + i + 8), bound);
            __m128 d = _mm_cmpnlt_ps(_mm_loadu_ps(z + i + 12), bound);
            if (!_mm_movemask_ps(_mm_or_ps(_mm_or_ps(a, b), _mm_or_ps(c, d))))
                continue;
            for (int j = i; j < i + 16; ++j) {
                if (!std::isfinite(z[j]))
                    return false;
                consider(j);
            }
        }
#endif
        for (; i < count; ++i) {
            if (!std::isfinite(z[i]))
                return false;
            consider(i);
        }
        std::sort_heap(first, last, before);
        for (int j = 0; j < k; ++j)
            if (data[j].score == data[j + 1].score)
                return false;
        return true;
    }
};

} // namespace lsm::llama_backend
