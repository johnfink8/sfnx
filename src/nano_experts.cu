#include "expert_region.cuh"
#include "nano_kernels.hpp"
namespace fnx {
void compiled_experts(const ExpertRegion& a) {
    static_assert((NCARD == 2 || NCARD == 3) && NEXP == 512 && TOPK == 10 && LAT == 768);
    constexpr int rows = NANO_PFR;
    switch (a.up.n_out) {
        case 1344: return execute_region<512, 10, rows, 768, 1344, 1, 1, 128, 1, 1>(a);
        case 1376: return execute_region<512, 10, rows, 768, 1376, 1, 1, 128, 1, 1>(a);
        case 2048:
            if constexpr (NCARD == 2) return execute_region<512, 10, rows, 768, 2048, 1, 1, 128, 1, 1, 128, 256>(a);
            else return execute_region<512, 10, rows, 768, 2048, 1, 1, 128, 1, 1>(a);
        default: throw std::runtime_error("uncompiled expert width");
    }
}
}  // namespace fnx
