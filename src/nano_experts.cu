#include "expert_region.cuh"
namespace fnx {
void compiled_experts(const ExpertRegion& a) {
    static_assert(NCARD == 3 && NEXP == 512 && TOPK == 10 && LAT == 768);
    switch (a.up.n_out) {
        case 1344: return execute_region<512, 10, 2048, 768, 1344, 1, 1, 128, 1, 1>(a);
        case 1376: return execute_region<512, 10, 2048, 768, 1376, 1, 1, 128, 1, 1>(a);
        default: throw std::runtime_error("uncompiled expert width");
    }
}
}  // namespace fnx
