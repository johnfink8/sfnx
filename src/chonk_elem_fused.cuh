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
// V100-PCIE-32GB, 3072-wide, tools/chonk_elem_fused_test.cu (min of interleaved rounds; the model does two preamble
// pairs a layer -- attn and ffn, plus a third on MoE layers -- and 2048/256/256 q/k/v rows a card on its
// eight attention layers):
//   preamble pair   2 launches 9.5 us  ->  fused 7.9 us  ->  the float4 form 5.7 us
//   q/k/v          3 launches 24.3 us  ->  fused 18.5 us   (4 warps a row block: +4% at 1, +1% at 8)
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
// dynamic shared memory so the second pass reads the same rounded floats the first pass squared.  Caching m in
// shared memory is also what makes y == x safe: the read's only stores are the final normalized ones.
// x and y are not __restrict__-qualified: y may be x (the read is in place at some call sites), and with restrict
// on pointers that alias ptxas may sink an x load below the y store.  Every x load here is in the first loop, which
// is entirely before the only store loop, so nothing is lost.
__global__ void elem_hc_read_norm_kernel(const float * x, const float * __restrict__ r, const float * __restrict__ w,
                                         float * y, int n, float eps) {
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

// ---- (a') the same fused preamble with the read as float4 -----------------------------------------
//
// The norm's double sum order is part of the bit-identity: thread t adds sm[t], sm[t + 256], ... in that
// order and then an 8-warp block tree reduces it.  A float4 read hands a thread four neighbouring elements,
// i.e. four other threads' partial sums, so vectorizing that loop in place would reorder the sum.  Instead
// the read is vectorized into the sm[] the norm already stages m in (one float4 a lane, one warp to a
// 128-element tile) and the sum then walks sm[] in the original order: same rounded m, same tree, one
// LDG.128 a 16 bytes where the scalar loop issues four LDG.32.  The elementwise output pass is float4 as
// well -- (sm * scale) * w, four at a time -- which is where most of the 8.0 -> 5.7 us comes from.
__global__ void elem_hc_read_norm_f4_kernel(const float * x, const float * __restrict__ r,
                                            const float * __restrict__ w, float * y, int n, float eps) {
    extern __shared__ float sm[];  // [n] the rounded weighted stream sums

    const int nv = n >> 2;
    const double r0 = r[0], r1 = r[1], r2 = r[2];
    const float4 * x4 = (const float4 *) x;
    float4 * sm4 = (float4 *) sm;
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const int tiles = (nv + 31) >> 5;
    for (int t = warp; t < tiles; t += nwarp) {
        const int p = (t << 5) + lane;
        if (p >= nv) {
            continue;
        }
        const float4 x0 = x4[p], x1 = x4[nv + p], x2 = x4[2 * nv + p];
        float4 o;
        o.x = (float) (r0 * x0.x + r1 * x1.x + r2 * x2.x);
        o.y = (float) (r0 * x0.y + r1 * x1.y + r2 * x2.y);
        o.z = (float) (r0 * x0.z + r1 * x1.z + r2 * x2.z);
        o.w = (float) (r0 * x0.w + r1 * x1.w + r2 * x2.w);
        sm4[p] = o;
    }
    __syncthreads();

    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // same rounded float, same order as elem_hc_read_norm_kernel
        const double v = (double) sm[i];
        s += v * v;
    }

    __shared__ double red[32];
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
        red[wid] = s;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nwarp2 = (blockDim.x + 31) >> 5;
        double v = threadIdx.x < (unsigned) nwarp2 ? red[threadIdx.x] : 0.0;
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
    // elementwise, so the float4 form is the scalar one: (x * scale) * w, four at a time
    const float4 * w4 = (const float4 *) w;
    float4 * y4 = (float4 *) y;
    for (int p = threadIdx.x; p < nv; p += blockDim.x) {
        const float4 a = sm4[p], b4 = w4[p];
        float4 o;
        o.x = (a.x * scale) * b4.x;
        o.y = (a.y * scale) * b4.y;
        o.z = (a.z * scale) * b4.z;
        o.w = (a.w * scale) * b4.w;
        y4[p] = o;
    }
}

inline void elem_hc_read_norm_f4(const float * x, const float * r, const float * w, float * y,
                                 int n = ELEM_N, float eps = ELEM_EPS, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    if ((n & 3) != 0 || (((uintptr_t) x | (uintptr_t) y | (uintptr_t) w) & 15u) != 0) {
        elem_hc_read_norm(x, r, w, y, n, eps, stream);
        return;
    }
    elem_hc_read_norm_f4_kernel<<<1, 256, (size_t) n * sizeof(float), stream>>>(x, r, w, y, n, eps);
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
