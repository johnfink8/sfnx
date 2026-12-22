#pragma once
#include "model.hpp"

namespace fnx {
enum Staging { HC_HALF = 1, FF_HALF = 2, OMIT_UNUSED = 4, RING_HALF = 8 };
#ifndef FNX_STAGING
#define FNX_STAGING 0
#endif
static_assert(FNX_STAGING >= 0 && FNX_STAGING < 16);
constexpr bool needs_half(Staging flag) { return (FNX_STAGING & flag) != 0; }
constexpr bool stage_enabled(Staging flag, int rows) { return rows > MAXT && needs_half(flag); }
}  // namespace fnx
