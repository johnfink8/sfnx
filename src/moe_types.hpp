// The routed experts' types every path has a kernel for: decode's moe_mm (kernels.cu), the prompt path's moe_mma
// (moe_mma.cu) and moe_mm_big (kernels.cu). The loader refuses any other as it loads, rather than the first window
// failing after the load; a kernel added for a type adds it here.
#pragma once

#include <cstdint>

#include "gguf.hpp"

namespace fnx {

// gate|up: whole rows of N columns, as stored
constexpr bool moe_gu_type_ok(uint32_t t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1 || t == T_Q8_0 || t == T_Q6_K; }
// down: a card's 32-column blocks, the K-quants repacked (T_Q5_KS, T_Q6_KS)
constexpr bool moe_down_type_ok(uint32_t t) { return t == T_Q5_1 || t == T_Q8_0 || t == T_Q5_KS || t == T_Q6_KS; }

}  // namespace fnx
