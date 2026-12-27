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
    constexpr size_t sm = mm_smem<MM_BM>();
    static_assert(sm <= 48 * 1024, "moe_mma: shared memory past the default limit");
    k_moe_mma<TYPE, MM_BM><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs_cap), MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, out);
}

void moe_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, void* st) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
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

#if FNX_35B
// Each Q8 block starts on a half boundary. Read the aligned 32 bytes and the remaining half.
struct WideQ8 : MmTile<GGML_TYPE_Q8_0> {
    __device__ __forceinline__ void fetch(const char* we, size_t stride, int rows, int first, int k, int kc) {
        const int row = first + threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        item = u * 32 < kc;
        live = item && row < rows;
        if (!live) return;
        const auto* b = reinterpret_cast<const uint16_t*>(we + row * stride + (k / 32 + u) * 34);
        const int offset = (reinterpret_cast<uintptr_t>(b) >> 1) & 1;
        const auto* words = reinterpret_cast<const uint32_t*>(b + offset);
        const unsigned sel = offset ? 0x3210 : 0x5432;
        v[0] = b[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned next = i == 7 ? b[16] : words[i + 1];
            const unsigned pair = __byte_perm(words[i], next, sel);
            v[1 + i * 2] = pair;
            v[2 + i * 2] = pair >> 16;
        }
    }
};

// Stack matching gate and up rows in shared memory without changing the GGUF layout.
struct GateUpQ8 : WideQ8 {
    __device__ __forceinline__ void fetch(const char* we, size_t stride, int rows, int first, int k, int kc) {
        const int base = first / 2 + (threadIdx.x >= 32 * MM_TPR ? rows / 2 - 32 : 0);
        WideQ8::fetch(we, stride, rows, base, k, kc);
    }
};

template<int F>
void q8_launch(MoeW gu, MoeW down, const BigJob* gj, const BigJob* dj, const int* njobs, int cap,
               const __half* x, __half* h, float* part, cudaStream_t s) {
    static_assert(F % 32 == 0 && N % 64 == 0);
    k_moe_mma<GGML_TYPE_Q8_0, 64, GateUpQ8, __half*, 2 * F, N>
        <<<dim3(F / 32, cap), MM_THREADS, mm_smem<64>(), s>>>(gu, gj, njobs, x, N, h);
    ck_launch("Q8 gate/up");
    k_moe_mma<GGML_TYPE_Q8_0, 64, WideQ8, float*, N, F, true>
        <<<dim3(N / 64, cap), MM_THREADS, mm_smem<64>(), s>>>(down, dj, njobs, h, F, part);
    ck_launch("Q8 down");
}
#endif
}  // namespace

#if FNX_35B
void moe_q8_mma(const DW& gu, size_t sg, const DW& down, size_t sd, const BigJob* gj, const BigJob* dj, const int* njobs,
                int cap, const uint16_t* xh, uint16_t* h16, float* part, void* st) {
    const int f = down.n_in;
    if (gu.type != T_Q8_0 || down.type != T_Q8_0 || gu.n_in != N || down.n_out != N ||
        gu.n_out != 2 * f || (f != 160 && f != 192))
        throw std::runtime_error("prefill: fused Q8_0 experts need 160 or 192 rows per card");
    const MoeW a{(const char*) gu.p, sg, gu.row_bytes, 2 * f, N, gu.ep};
    const MoeW b{(const char*) down.p, sd, down.row_bytes, N, f, down.ep};
    auto launch = f == 160 ? q8_launch<160> : q8_launch<192>;
    launch(a, b, gj, dj, njobs, cap, reinterpret_cast<const __half*>(xh), reinterpret_cast<__half*>(h16), part, (cudaStream_t) st);
}
#endif

void moe_gate_up_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* xh, float* gu, void* st) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(xh), gu, st);
}
void swiglu_h16(const float* gu, int ffs, int P, uint16_t* h16, void* st) {
    k_swiglu_h16<<<(unsigned) std::min<size_t>(4096, ((size_t) P * ffs + 255) / 256), 256, 0, (cudaStream_t) st>>>(gu, ffs, P, reinterpret_cast<__half*>(h16));
    ck_launch("swiglu_h16");
}
void moe_down_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* h16, float* part, void* st) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(h16), part, st);
}

}  // namespace fnx
