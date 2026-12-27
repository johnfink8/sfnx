#pragma once
#include "expert_region.hpp"
namespace fnx {
constexpr int region_rows = NCARD == 2 ? 2560 : 2048;
extern ExpertLaunch compiled_experts;
}  // namespace fnx

#define FNX_PACKED_DOWN 1
