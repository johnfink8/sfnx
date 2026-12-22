// Runtime MXFP4 storage. Each 32-row band occupies exactly the same bytes as its
// GGUF source. Both the tensor and integer readers see aligned 16-byte values.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fnx::mx {
constexpr int rows = 32;
constexpr int group = FNX_MX_BAND;
static_assert(group > 0 && rows % group == 0);

// Pair neighboring blocks along K. The last pair of a 1376-column row
// contains just one block, with no padding between bands.
__host__ __device__ inline int scale(int r, int b, int nb) {
    if constexpr (group == 1) return r * nb + b;
    const int pair = b & ~1;
    return r / group * group * nb + pair * group + r % group * (pair + 1 < nb ? 2 : 1) + (b & 1);
}

__device__ __forceinline__ uint4 fetch(const void* base, int row, int b, int nb, unsigned& e) {
    const int n = rows * nb, r = row % rows;
    const auto* band = static_cast<const uint8_t*>(base) + (size_t) (row / rows) * n * 17;
    e = band[16 * n + scale(r, b, nb)];
    return reinterpret_cast<const uint4*>(band)[r * nb + b];
}

inline int bands(const void* data, int width, int height, size_t stride, size_t bytes) {
    if (!data || (uintptr_t) data % 16 || width <= 0 || width % 32 || height <= 0 || height % rows ||
        stride != (size_t) height * (width / 32) * 17 || !bytes || bytes % stride ||
        width / 32 > 48 * 1024 / (17 * rows) || bytes / (17 * width) > 0x7fffffff)
        throw std::runtime_error("MXFP4 layout: invalid dimensions, stride or alignment");
    return (int) (bytes / (17 * width));
}

// Host-resident experts must have the same representation before a cache
// slot can be filled by a single copy.
inline void pack_host(uint8_t* data, int nb, int count) {
    const int n = rows * nb;
    std::vector<uint8_t> tmp(17 * n);
    for (int k = 0; k < count; ++k, data += 17 * n) {
        for (int j = 0; j < n; ++j) {
            tmp[16 * n + scale(j / nb, j % nb, nb)] = data[j * 17];
            std::memcpy(tmp.data() + 16 * j, data + j * 17 + 1, 16);
        }
        std::memcpy(data, tmp.data(), tmp.size());
    }
}

void pack_device(void* data, int nb, int count);
}  // namespace fnx::mx
