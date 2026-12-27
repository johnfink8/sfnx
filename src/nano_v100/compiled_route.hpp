#pragma once
namespace compiled {
constexpr int experts = 512, picks = 10, rows = fnx::NANO_PFR;   // the chunk cap (src/nano_route.cu's MAX_ROWS)
static_assert(fnx::PF_JOB == 64 && sizeof(fnx::BigJob) == 520);
extern "C" cudaError_t route_512_10_2048_512_1(const int*, int, int*, int*, fnx::BigJob*, fnx::BigJob*, int*, cudaStream_t);
inline constexpr auto route = route_512_10_2048_512_1;
}  // namespace compiled
