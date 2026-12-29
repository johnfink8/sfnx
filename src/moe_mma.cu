// The prompt path's routed experts on the tensor cores (moe_mma.cuh), in an object of their own so a change to them
// recompiles in seconds.
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "ggml.h"

#ifdef FNX_MX_BAND
#include "mx_layout.cuh"
#endif

namespace fnx {

namespace {

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }

#include "moe_w.cuh"
#include "moe_mma.cuh"

template <int TYPE>
void mma_launch(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, cudaStream_t s) {
    constexpr int BM = 128, TH = 256;
    constexpr size_t sm = mm_smem<BM>();
    static_assert(sm <= 48 * 1024, "moe_mma: shared memory past the default limit");
    const int ldx = w.x_stride ? w.x_stride : w.ncols;
    k_moe_mma<TYPE, BM, MmTile<TYPE>, float*, 0, 0, false, JobSize::All, TH>
        <<<dim3((w.nrows + BM - 1) / BM, njobs_cap), TH, sm, s>>>(w, jobs, njobs, x, ldx, out);
}

void moe_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, void* st,
             const int* e_blocks = nullptr, int ragged_kind = 0, int out_stride = 0, int x_stride = 0) {
    MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    w.e_blocks = e_blocks;
    w.ragged_kind = ragged_kind;
    w.out_stride = out_stride;
    w.x_stride = x_stride;
    if (w.ncols % 32) throw std::runtime_error("moe_mma: columns not in units of 32");
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K: mma_launch<GGML_TYPE_Q4_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_K: mma_launch<GGML_TYPE_Q5_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_1: mma_launch<GGML_TYPE_Q5_1>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q8_0: mma_launch<GGML_TYPE_Q8_0>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q6_K: mma_launch<GGML_TYPE_Q6_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_KS: mma_launch<T_Q5_KS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q6_KS: mma_launch<T_Q6_KS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_MXFP4: mma_launch<T_MXFP4>(w, jobs, njobs, njobs_cap, x, out, s); break;
        default: throw std::runtime_error("moe_mma: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch("moe_mma");
}
}  // namespace
void moe_gate_up_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* xh, float* gu, void* st,
                     const int* e_blocks, int out_stride) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(xh), gu, st,
            e_blocks, e_blocks ? 1 : 0, out_stride, 0);
}
void swiglu_h16(const float* gu, int ffs, int P, uint16_t* h16, void* st) {
    k_swiglu_h16<<<(unsigned) std::min<size_t>(4096, ((size_t) P * ffs + 255) / 256), 256, 0, (cudaStream_t) st>>>(gu, ffs, P, reinterpret_cast<__half*>(h16));
    ck_launch("swiglu_h16");
}
void moe_down_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* h16, float* part, void* st,
                  const int* e_blocks, int x_stride) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(h16), part, st,
            e_blocks, e_blocks ? 2 : 0, 0, x_stride);
}

struct NanoActH16 {
    __half* dest;
    __device__ __forceinline__ void operator()(size_t i, float v) const {
        const float r = fmaxf(tanhf(v * (1.f / 16.f)) * 16.f, 0.f);
        dest[i] = __float2half(r * r);
    }
};

void moe_up_act_h16_mxfp4(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* xh, uint16_t* h16,
                          void* st, const int* e_blocks, int out_stride) {
    MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    w.e_blocks = e_blocks;
    w.ragged_kind = e_blocks ? 1 : 0;
    w.out_stride = out_stride;
    if (w.ncols % 32) throw std::runtime_error("moe_up_act_h16_mxfp4: columns not in units of 32");
    constexpr int BM = 128, TH = 256;
    constexpr size_t sm = mm_smem<BM>();
    static_assert(sm <= 48 * 1024, "moe_up_act_h16_mxfp4: shared memory past the default limit");
    NanoActH16 store{reinterpret_cast<__half*>(h16)};
    k_moe_mma<T_MXFP4, BM, MmTile<T_MXFP4>, NanoActH16, 0, 0, false, JobSize::All, TH>
        <<<dim3((w.nrows + BM - 1) / BM, njobs_cap), TH, sm, (cudaStream_t) st>>>(
            w, jobs, njobs, reinterpret_cast<const __half*>(xh), w.x_stride ? w.x_stride : w.ncols, store);
    ck_launch("moe_up_act_h16_mxfp4");
}

}  // namespace fnx
