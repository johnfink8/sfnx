#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace fnx {
// Three-card full chunks, partitioned on the 16-row position table.
constexpr int index_begin(int card) { return (128 * card / 3) * 16; }
constexpr bool index_narrow(int end) { return end <= 65536; }
constexpr bool index_peer(int rows, int end) { return rows == 2048 && end >= 10240; }

struct ScoreBatch {
    int width, rows;
};

// Fit whole windows into the existing score buffer. Each group's position
// is read from pf_ctl, whose entries are MAXT positions apart.
inline ScoreBatch score_batch(int end, int capacity, int allocated, int limit, int window) {
    if (end <= 0 || end > capacity || window <= 0 || allocated < window || allocated > limit || limit % window)
        throw std::invalid_argument("invalid index score bounds");
    const int width = (int) std::min<size_t>(capacity, ((size_t) end + 127) / 128 * 128);
    const size_t rows = (size_t) capacity * allocated / width;
    return {width, (int) std::min<size_t>(limit, rows / window * window)};
}
}  // namespace fnx
