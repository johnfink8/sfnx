#pragma once

#include "kernels.hpp"

namespace fnx {

// All buffers belong to the caller's stream. The route stage has already populated the two job arrays.
struct ExpertRegion {
    const DW &up, &down;
    size_t up_stride, down_stride;
    const BigJob *up_jobs, *down_jobs;
    const int* counts;
    const float *input, *weights;
    uint16_t *input16, *hidden16;
    float *hidden, *partial, *output;
    int rows, stride;
    cudaStream_t stream;
    // optional stage readiness: waited on the stream before the up projection and before the down projection
    cudaEvent_t wait_up = nullptr, wait_dn = nullptr;
};

using ExpertLaunch = void(const ExpertRegion&);

}  // namespace fnx
