#pragma once

namespace fnx {

// At 137 tokens the split cost 1%, at 256 it broke even and at 512 it saved 2%.
// Small GEMV chunks already own the second stream.
constexpr bool overlap_moe(int a, int b, int window) {
    return a > window && (!b || b > window) && a + b >= 512;
}

}  // namespace fnx
