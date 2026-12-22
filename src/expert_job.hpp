#pragma once

namespace fnx {

// the prompt path's expert jobs: up to PF_JOB rows of one expert
constexpr int PF_JOB = 64;
struct BigJob {
    int w;
    int n;
    int y[PF_JOB];
    int out[PF_JOB];
};

}  // namespace fnx
