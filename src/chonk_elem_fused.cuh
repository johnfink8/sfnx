// Fused per-layer preamble and attention q/k/v for NemoChonk, sm_70. Both kernels here are bit-identical to
// the launches they replace, so the token stream does not move:
//
//   elem_hc_read_norm  == elem_hc_read + elem_rms_norm     (2 launches -> 1, twice a layer: attn, ffn)
//   qkv_matvec<T>      == q8_0_matvec_dp4a on T tensors    (q/k/v: 3 launches -> 1, once a layer)
//
// Bit-identity is by construction, not by tolerance:
//   - the read keeps the reference's double accumulation, rounds to float exactly where elem_hc_read stores m,
//     and feeds that rounded float to the same double square sum with the same 256-thread tree;
//   - a qkv row runs the dp4a kernel's lane-strided block loop and warp shuffle tree unchanged.
//
// GPU0, 3072-wide, tools/chonk_elem_fused_test.cu (min of interleaved rounds; the model does two preamble
// pairs a layer -- attn and ffn, plus a third on MoE layers -- and 2048/256/256 q/k/v rows a card on its
// eight attention layers):
//   preamble pair   2 launches 9.6 us  ->  fused 8.2 us
//   q/k/v          3 launches 24.2 us  ->  fused 18.5 us   (4 warps a row block: +4% at 1, +1% at 8)
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_q8.cuh"
#include "chonk_q8_stream.cuh"

namespace fnx {

// ---- (a) weighted 3-stream read + RMSNorm ---------------------------------------------------------
//
// The read's m never leaves the kernel: b.m is dead after the norm at every call site. The square sum is a
// double warp/block tree over one block of 256, exactly as elem_rms_norm_kernel builds it, and m is cached in
// dynamic shared memory so the second pass reads the same rounded floats the first pass squared.
__global__ void elem_hc_read_norm_kernel(const float * __restrict__ x, const float * __restrict__ r,
                                         const float * __restrict__ w, float * __restrict__ y, int n,
                                         float eps) {
    extern __shared__ float sm[];  // [n] the rounded weighted stream sums

    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // same expression, same double accumulate, same float rounding as elem_hc_read_kernel
        const double acc = (double) r[0] * x[i] + (double) r[1] * x[n + i] +
                           (double) r[2] * x[2 * (int64_t) n + i];
        const float m = (float) acc;
        sm[i] = m;
        const double v = (double) m;
        s += v * v;
    }

    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
        red[wid] = s;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nwarp = (blockDim.x + 31) >> 5;
        double v = threadIdx.x < (unsigned) nwarp ? red[threadIdx.x] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) {
            red[0] = v;
        }
    }
    __syncthreads();

    const float mean  = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        y[i] = (sm[i] * scale) * w[i];
    }
}

inline void elem_hc_read_norm(const float * x, const float * r, const float * w, float * y,
                              int n = ELEM_N, float eps = ELEM_EPS, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    elem_hc_read_norm_kernel<<<1, 256, (size_t) n * sizeof(float), stream>>>(x, r, w, y, n, eps);
}

// ---- (b) q, k, v matvecs in one launch ------------------------------------------------------------
//
// The three attention projection tensors are separate allocations of rows of the same width, so one launch
// carries a descriptor per tensor: rows are numbered across the concatenation q ++ k ++ v and warp g takes
// global row g -- the arithmetic per row is the dp4a kernel's, unchanged.
constexpr int QKV_TENSORS = 3;  // q, k, v of one attention layer
constexpr int QKV_WARPS   = 4;  // rows a block: 4 measured fastest (128 threads), 1 and 8 are 4% and 1% slower

struct qkv_desc {
    const q8_0_block * w;  // the tensor's [n_out][n_in] Q8_0 rows
    float * y;             // n_out outputs
    int n_out;
};

template <int T>
struct qkv_args {
    qkv_desc t[T];
};

template <int T>
__global__ __launch_bounds__(32 * QKV_WARPS) void qkv_matvec_kernel(qkv_args<T> a,
                                                                   const q8_1_block * __restrict__ xq,
                                                                   int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    int g = blockIdx.x * QKV_WARPS + (threadIdx.x >> 5);
    if (g >= n_out) {
        return;
    }
    // The tensor is the last one whose first row is <= g. Every step reads the parameter at a constant
    // offset: indexing it at a runtime index would spill the whole struct to a 72-byte-a-lane local depot.
    const q8_0_block * __restrict__ w = a.t[0].w;
    float * __restrict__ y = a.t[0].y;
    int row = g, base = 0;
#pragma unroll
    for (int k = 1; k < T; ++k) {
        base += a.t[k - 1].n_out;
        if (g >= base) {
            row = g - base;
            w = a.t[k].w;
            y = a.t[k].y;
        }
    }

    const int nb = n_in / Q8_0_QK;
    const uint8_t *row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        // 34-byte blocks make a 32-bit load misaligned; the typed 2-byte pair is the fast path (16
        // LDG.E.U16 a block, where a memcpy pair lowers to 64 byte loads)
        const uint8_t * wp = row_w + (size_t) kb * sizeof(q8_0_block) + 2;
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = q8_ld_w32<Q8_CACHED_2B>(wp + 4 * k);
        }
        uint32_t xq4[8];
        memcpy(xq4, xq[kb].qs, sizeof xq4);
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) xq4[k], isum);
        }
        const float d = q8_0_scale_kb(row_w, kb) * xq[kb].d;
        acc = fmaf((float) isum, d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// The T tensors. xq in one launch, n_in shared. q/k/v is T = 3; the GDP path's q, three k segments and
// three v segments would be T = 7 (plus the gate and the two scalars, T = 10).
template <int T>
inline void qkv_matvec(const q8_1_block * xq, const qkv_desc (&t)[T], int n_in,
                       cudaStream_t stream = nullptr) {
    if (n_in <= 0 || (n_in % Q8_0_QK) != 0) {
        return;
    }
    qkv_args<T> a{};
    int n_out = 0;
    for (int i = 0; i < T; ++i) {
        a.t[i] = t[i];
        if (t[i].n_out < 0) {
            return;
        }
        n_out += t[i].n_out;
    }
    if (n_out <= 0) {
        return;
    }
    const int blocks = (n_out + QKV_WARPS - 1) / QKV_WARPS;
    qkv_matvec_kernel<T><<<blocks, 32 * QKV_WARPS, 0, stream>>>(a, xq, n_in, n_out);
}

}  // namespace fnx
