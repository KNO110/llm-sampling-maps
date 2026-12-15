#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lsm::llama_backend {

// Private, freshly serialized b13171 state for one attention-only sequence.
// The outer record starts with io_magic and the source sequence ID.
// state_write then emits a stream count followed by one cell count per stream.
// Only the sequence's own stream has a body. When it stays at the same
// physical index, removing empty trailing streams leaves that body intact.
inline bool narrow_state(std::vector<uint8_t>& bytes, uint32_t previous, uint32_t next,
                         uint32_t slot, uint32_t cells) {
    constexpr size_t word = sizeof(uint32_t);
    if (previous > 128 || next < 2 || next > previous || slot >= next || cells == 0 ||
        bytes.size() <= (previous + 3) * word)
        return false;
    auto read = [&](size_t i) {
        uint32_t value{};
        std::memcpy(&value, bytes.data() + i * word, word);
        return value;
    };
    if (read(0) != 0xaf143cd8u || read(1) != slot || read(2) != previous || read(slot + 3) != cells)
        return false;
    for (uint32_t i = 0; i < slot; ++i)
        if (read(3 + i))
            return false;
    auto suffix = bytes.end() - (previous - slot - 1) * word;
    if (!std::all_of(suffix, bytes.end(), [](uint8_t b) { return b == 0; }))
        return false;
    bytes.resize(bytes.size() - (previous - next) * word);
    std::memcpy(bytes.data() + 2 * word, &next, word);
    return true;
}

} // namespace lsm::llama_backend
