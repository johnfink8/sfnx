// The batched prompt pass's row kernels: one weight read for a chunk of T activation rows.
//
// These are the strided, multi-row twins of the one-row kernels the decode path uses (chonk_q8.cuh's
// q8_1_quantize_kernel and q8_0_matvec_dp4a_kernel, chonk_elem.cuh's hc read/write and rms norm). Each row's
// arithmetic is copied verbatim -- a lane's blocks, the dp4a order inside a block, the fma of the block scale into
// the lane's sum, the warp reduction tree, the double square sums and their reduction order -- so a row of a T-row
// call is bit-identical to the one-row call on the same quantized activation. That is what lets the batched prefill
// reproduce the one-token path's greedy choices token for token instead of merely closely.
//
// What is new is only the strides: a batch's input rows are `xstride` floats apart and its output rows `ystride`
// apart, because a stage's rows are not always contiguous. The GDN step's compact conv row interleaves q, three k
// segments and three v segments at fixed offsets (one matmul per segment, all writing into the same row at different
// offsets), and the attention buffers hold all 16 heads per token while a card owns half of them (a matmul writes
// its heads at head0 * HD inside the row).

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"
#include "chonk_rows_mm.cuh"   // the tiled matmul families (its own fnx::chonk block)

namespace fnx {
namespace chonk {


// Kernel launches issued by this file's launchers (a profiling run reports them; nothing else reads it).
extern long rows_launches;


// T rows of q8_1 blocks: the arithmetic and the layout of q8_1_quantize_kernel (block b of row t at
// xq[t * (n / 32) + b]), with the rows `xstride` floats apart in x.
//
// The first form (32 threads, one 128-byte load, five shuffle steps, a 36-byte store; grid (n / 32, T)) capped
// occupancy at 32 one-warp CTAs per SM and left every warp with a single load in flight: 103 GB/s, 13% of the
// stream floor. Eight lanes now own a block -- each loads one float4 (4 loads per warp cover 4 consecutive blocks,
// 512 B, in one coalesced sweep), reduces over three shuffles instead of five, and stores its four int8 as one
// word -- and each warp runs two such slots (8 blocks, 1 KiB) per grid-stride step. The activation is read once
// and streaming (__ldcs), the block bytes written streaming (__stcs): 694 GB/s at 2418 rows (vs 104), and the
// smaller CTA keeps full occupancy at 370 / 1024 rows. The max is order-independent, so the scale, reciprocal,
// rint and clamp are the one-token kernel's bit for bit.
constexpr int kQ8LanesPerBlock = 8;      // Q8_0_QK / 4: one float4 per lane
constexpr int kQ8BlocksPerWarp = 4;      // 32 lanes / 8
constexpr int kQ8Slots = 2;              // blocks-in-flight per warp step (1 KiB per warp)
constexpr int kQ8Warps = 8;              // 256 threads per CTA
constexpr int kQ8BlocksPerCta = kQ8Warps * kQ8BlocksPerWarp * kQ8Slots;

// One q8_1 block's four values, emitted by the lane that owns the block's g-th quarter: the block max, scale,
// reciprocal, rint and clamp of q8_1_quantize_kernel / rows_q8_quant_kernel, shared with the fused prep kernels
// below so their quantized blocks are the same expression bit for bit.
__device__ __forceinline__ void rows_q8_store_f4(const float4 & vv, q8_1_block & o, int g) {
    float m = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
#pragma unroll
    for (int off = 1; off < kQ8LanesPerBlock; off <<= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    const float d = m / 127.0f;
    if (g == 0) {
        o.d = d == 0.0f ? 1.0f : d;
    }
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    int q0 = (int) rintf(vv.x * inv);
    int q1 = (int) rintf(vv.y * inv);
    int q2 = (int) rintf(vv.z * inv);
    int q3 = (int) rintf(vv.w * inv);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    const uint32_t packed = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                            ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    __stcs(reinterpret_cast<uint32_t *>(o.qs + g * 4), packed);
}

// The scalar form (one lane an element of a 32-wide block): rows_q8_quant_kernel's one-warp form, for the
// alignment/shape fallback of the fused prep kernels.
__device__ __forceinline__ void rows_q8_store_scalar(float v, q8_1_block & o, int lane) {
    float m = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    const float d = m / 127.0f;
    if (lane == 0) {
        o.d = d == 0.0f ? 1.0f : d;
    }
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    int q = (int) rintf(v * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    o.qs[lane] = (int8_t) q;
}

__global__ __launch_bounds__(kQ8Warps * 32) void rows_q8_quant_kernel(const float * __restrict__ x,
                                                                    q8_1_block * __restrict__ xq, int n, int xstride,
                                                                    int64_t total) {
    const int nb = n / Q8_0_QK;
    const int lane = threadIdx.x & 31;
    const int g = lane & (kQ8LanesPerBlock - 1);       // which four of the block's 32 values
    const int s = lane / kQ8LanesPerBlock;            // which of the warp's four blocks
    const int warp = (int) (threadIdx.x >> 5);
    const int nwarps = (int) (blockDim.x >> 5) * gridDim.x;
    int64_t base = ((int64_t) blockIdx.x * (blockDim.x >> 5) + warp) * (kQ8BlocksPerWarp * kQ8Slots);
    for (; base < total; base += (int64_t) nwarps * (kQ8BlocksPerWarp * kQ8Slots)) {
        int64_t p[kQ8Slots];
        float4 v[kQ8Slots];
        bool ok[kQ8Slots];
#pragma unroll
        for (int h = 0; h < kQ8Slots; ++h) {
            p[h] = base + h * kQ8BlocksPerWarp + s;
            ok[h] = p[h] < total;
            if (ok[h]) {
                const int64_t t = p[h] / nb;
                const int b = (int) (p[h] - t * nb);
                v[h] = __ldcs(reinterpret_cast<const float4 *>(x + t * xstride + b * Q8_0_QK + g * 4));
            }
        }
#pragma unroll
        for (int h = 0; h < kQ8Slots; ++h) {
            if (!ok[h]) continue;
            rows_q8_store_f4(v[h], xq[p[h]], g);
        }
    }
}

inline void rows_q8_quant(const float * x, int xstride, q8_1_block * xq, int n, int n_rows,
                          cudaStream_t stream = nullptr) {
    const int nb = n / Q8_0_QK;
    if (nb <= 0 || n_rows <= 0) return;
    ++rows_launches;
    const int64_t total = (int64_t) nb * n_rows;
    const int64_t ctas = (total + kQ8BlocksPerCta - 1) / kQ8BlocksPerCta;
    rows_q8_quant_kernel<<<(unsigned) ctas, kQ8Warps * 32, 0, stream>>>(x, xq, n, xstride, total);
}

// The three matmul families (Q8_0 34-byte blocks, the packed 32+4 planes, and the wider f32 activation fallback) are
// tiled kernels that stage a weight tile's activation slice once in shared memory: see chonk_rows_mm.cuh.

// m[t][i] = sum_s r[s] * x[s][t][i]: elem_hc_read_kernel's double-weighted sum, rows `xstride` (= 3 * n) apart.
__global__ void rows_hc_read_kernel(const float * __restrict__ x, int xstride, const float * __restrict__ r,
                                    float * __restrict__ m, int n) {
    const float * xr = x + (size_t) blockIdx.y * xstride;
    float * mr = m + (size_t) blockIdx.y * n;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double acc = (double) r[0] * xr[i] + (double) r[1] * xr[n + i] + (double) r[2] * xr[2 * (int64_t) n + i];
        mr[i] = (float) acc;
    }
}

inline void rows_hc_read(const float * x, const float * r, float * m, int n_rows, int n,
                         cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    ++rows_launches;
    rows_hc_read_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, 3 * n, r, m, n);
}

// elem_hc_write_kernel's per-element double mix, rows `xstride` (= 3 * n) apart in x and y, u rows n apart.
__global__ void rows_hc_write_kernel(const float * __restrict__ x, int xstride, const float * __restrict__ mix,
                                     const float * __restrict__ wr, const float * __restrict__ u,
                                     float * __restrict__ y, int n) {
    const int t = blockIdx.y;
    const float * xr = x + (size_t) t * xstride;
    float * yr = y + (size_t) t * xstride;
    const float * ur = u + (size_t) t * n;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float x0 = xr[i], x1 = xr[n + i], x2 = xr[2 * (int64_t) n + i];
        const float ui = ur[i];
#pragma unroll
        for (int s = 0; s < ELEM_HC; ++s) {
            const double acc = (double) mix[s * ELEM_HC + 0] * x0 + (double) mix[s * ELEM_HC + 1] * x1 +
                               (double) mix[s * ELEM_HC + 2] * x2 + (double) wr[s] * ui;
            yr[(int64_t) s * n + i] = (float) acc;
        }
    }
}

inline void rows_hc_write(const float * x, const float * mix, const float * wr, const float * u, float * y,
                          int n_rows, int n, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    ++rows_launches;
    rows_hc_write_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, 3 * n, mix, wr, u, y, n);
}

// elem_rms_norm_kernel with the input rows `xstride` and the output rows `ystride` apart (one block per row, the
// same double square sum and reduction order).
__global__ void rows_rms_norm_kernel(const float * __restrict__ x, int xstride, const float * __restrict__ w,
                                     float * __restrict__ y, int ystride, int n, float eps) {
    const float * xr = x + (size_t) blockIdx.y * xstride;
    float * yr = y + (size_t) blockIdx.y * ystride;

    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double) xr[i];
        s += v * v;
    }

    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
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

    const float mean = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = (xr[i] * scale) * w[i];
    }
}

inline void rows_rms_norm(const float * x, int xstride, const float * w, float * y, int ystride, int n_rows, int n,
                          float eps, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    ++rows_launches;
    rows_rms_norm_kernel<<<dim3(1, n_rows), 256, 0, stream>>>(x, xstride, w, y, ystride, n, eps);
}

// ---- the prep stage's read + RMSNorm (+ Q8_1 quantization) in one launch ----------------------------
//
// The prep stage called three kernels a site (rows_hc_read -> m, rows_rms_norm m -> y, rows_q8_quant y -> xq):
// m was written and re-read, and the normed row was written and re-read by the quantizer. These kernels stage
// the rounded m in shared memory, run the norm's double sum in the reference's thread order and 8-warp tree,
// then compute the normed floats once: store them only when a consumer still reads the float buffer, and
// quantize them in registers with the same rows_q8_store_f4 helper as rows_q8_quant_kernel. Bit-identical to
// the three-launch sequence: the read's double expression, the float rounding, the sum order/tree, the norm
// scale and the quant block arithmetic are all the references' own.
//
// The second form serves a MoE layer's two reads of the same residual streams (the router shortcut and the
// mixer's input): it reads the three streams once and builds both rounded m rows in shared memory, so the
// streams are not fetched twice from DRAM.
//
// Measured (tools/chonk_prep_test.cu, V100-PCIE-32GB, 2418 rows): the pass's prep mix goes 32.0 -> 11.5 ms
// at chunk 4096 (20.6 -> 8.3 GB moved, 722 GB/s) and 33.3 -> 12.9 ms at chunk 1024 (2.60x), byte-identical
// on every output buffer and edge row.
constexpr int kPrepThreads = 256;

template <bool VEC>
__global__ __launch_bounds__(kPrepThreads) void rows_hc_norm_q8_kernel(
        const float * __restrict__ x, int xstride, const float * __restrict__ r, const float * __restrict__ w,
        float * __restrict__ y, int ystride, q8_1_block * __restrict__ xq, int n, float eps) {
    extern __shared__ float sm[];  // [n] the rounded weighted stream sums
    const size_t row = blockIdx.y;
    const float * xr = x + row * (size_t) xstride;

    if constexpr (VEC) {
        const int nv = n >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        float4 * sm4 = reinterpret_cast<float4 *>(sm);
        for (int p = threadIdx.x; p < nv; p += kPrepThreads) {
            const float4 x0 = x4[p], x1 = x4[nv + p], x2 = x4[(size_t) 2 * nv + p];
            float4 o;
            o.x = (float) ((double) r[0] * x0.x + (double) r[1] * x1.x + (double) r[2] * x2.x);
            o.y = (float) ((double) r[0] * x0.y + (double) r[1] * x1.y + (double) r[2] * x2.y);
            o.z = (float) ((double) r[0] * x0.z + (double) r[1] * x1.z + (double) r[2] * x2.z);
            o.w = (float) ((double) r[0] * x0.w + (double) r[1] * x1.w + (double) r[2] * x2.w);
            sm4[p] = o;
        }
    } else {
        for (int i = threadIdx.x; i < n; i += kPrepThreads) {
            const double acc = (double) r[0] * xr[i] + (double) r[1] * xr[n + i] +
                               (double) r[2] * xr[2 * (int64_t) n + i];
            sm[i] = (float) acc;
        }
    }
    __syncthreads();

    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += kPrepThreads) {
        const double v = (double) sm[i];
        s += v * v;
    }
    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) red[wid] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nwarp = (kPrepThreads + 31) >> 5;
        double v = threadIdx.x < (unsigned) nwarp ? red[threadIdx.x] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();

    const float mean = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    if constexpr (VEC) {
        const int nv = n >> 2;
        const float4 * sm4 = reinterpret_cast<const float4 *>(sm);
        const float4 * w4 = reinterpret_cast<const float4 *>(w);
        float4 * y4 = y != nullptr ? reinterpret_cast<float4 *>(y + row * (size_t) ystride) : nullptr;
        const int g = lane & (kQ8LanesPerBlock - 1);
        const int sblk = lane / kQ8LanesPerBlock;
        const int nb = n / Q8_0_QK;
        const int tiles = nv / 32;  // a tile is a warp's 32 float4 = four q8_1 blocks
        q8_1_block * xqr = xq + row * (size_t) nb;
        for (int t = wid; t < tiles; t += kPrepThreads >> 5) {
            const int p = (t << 5) + lane;
            const float4 a = sm4[p], b = w4[p];
            float4 o;
            o.x = (a.x * scale) * b.x;
            o.y = (a.y * scale) * b.y;
            o.z = (a.z * scale) * b.z;
            o.w = (a.w * scale) * b.w;
            if (y4 != nullptr) y4[p] = o;
            rows_q8_store_f4(o, xqr[(t << 2) + sblk], g);
        }
    } else {
        float * yr = y != nullptr ? y + row * (size_t) ystride : nullptr;
        for (int i = threadIdx.x; i < n; i += kPrepThreads) {
            const float v = (sm[i] * scale) * w[i];
            sm[i] = v;
            if (yr != nullptr) yr[i] = v;
        }
        __syncthreads();
        const int nb = n / Q8_0_QK;
        q8_1_block * xqr = xq + row * (size_t) nb;
        for (int b = wid; b < nb; b += kPrepThreads >> 5) {
            rows_q8_store_scalar(sm[b * Q8_0_QK + lane], xqr[b], lane);
        }
    }
}

inline void rows_hc_norm_q8(const float * x, int xstride, const float * r, const float * w, float * y, int ystride,
                            q8_1_block * xq, int n_rows, int n, float eps, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const bool yok = y == nullptr || (((uintptr_t) y & 15u) == 0 && (ystride & 3) == 0);
    const bool vec = (n & 127) == 0 && (xstride & 3) == 0 && yok &&
                     (((uintptr_t) x | (uintptr_t) w) & 15u) == 0;
    ++rows_launches;
    const dim3 g(1, (unsigned) n_rows);
    const size_t sh = (size_t) n * sizeof(float);
    if (vec) {
        rows_hc_norm_q8_kernel<true><<<g, kPrepThreads, sh, stream>>>(x, xstride, r, w, y, ystride, xq, n, eps);
    } else {
        rows_hc_norm_q8_kernel<false><<<g, kPrepThreads, sh, stream>>>(x, xstride, r, w, y, ystride, xq, n, eps);
    }
}

template <bool VEC>
__global__ __launch_bounds__(kPrepThreads) void rows_hc_norm2_q8_kernel(
        const float * __restrict__ x, int xstride, const float * __restrict__ r0, const float * __restrict__ w0,
        float * __restrict__ y0, int ystride0, q8_1_block * __restrict__ xq0, const float * __restrict__ r1,
        const float * __restrict__ w1, float * __restrict__ y1, int ystride1, q8_1_block * __restrict__ xq1,
        int n, float eps) {
    extern __shared__ float sm[];  // [2][n]: site 0's and site 1's rounded weighted stream sums
    float * sm0 = sm;
    float * sm1 = sm + n;
    const size_t row = blockIdx.y;
    const float * xr = x + row * (size_t) xstride;

    if constexpr (VEC) {
        const int nv = n >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        float4 * sm04 = reinterpret_cast<float4 *>(sm0);
        float4 * sm14 = reinterpret_cast<float4 *>(sm1);
        for (int p = threadIdx.x; p < nv; p += kPrepThreads) {
            const float4 x0 = x4[p], x1 = x4[nv + p], x2 = x4[(size_t) 2 * nv + p];
            float4 o0, o1;
            o0.x = (float) ((double) r0[0] * x0.x + (double) r0[1] * x1.x + (double) r0[2] * x2.x);
            o0.y = (float) ((double) r0[0] * x0.y + (double) r0[1] * x1.y + (double) r0[2] * x2.y);
            o0.z = (float) ((double) r0[0] * x0.z + (double) r0[1] * x1.z + (double) r0[2] * x2.z);
            o0.w = (float) ((double) r0[0] * x0.w + (double) r0[1] * x1.w + (double) r0[2] * x2.w);
            o1.x = (float) ((double) r1[0] * x0.x + (double) r1[1] * x1.x + (double) r1[2] * x2.x);
            o1.y = (float) ((double) r1[0] * x0.y + (double) r1[1] * x1.y + (double) r1[2] * x2.y);
            o1.z = (float) ((double) r1[0] * x0.z + (double) r1[1] * x1.z + (double) r1[2] * x2.z);
            o1.w = (float) ((double) r1[0] * x0.w + (double) r1[1] * x1.w + (double) r1[2] * x2.w);
            sm04[p] = o0;
            sm14[p] = o1;
        }
    } else {
        for (int i = threadIdx.x; i < n; i += kPrepThreads) {
            const double a = (double) r0[0] * xr[i] + (double) r0[1] * xr[n + i] +
                             (double) r0[2] * xr[2 * (int64_t) n + i];
            const double b = (double) r1[0] * xr[i] + (double) r1[1] * xr[n + i] +
                             (double) r1[2] * xr[2 * (int64_t) n + i];
            sm0[i] = (float) a;
            sm1[i] = (float) b;
        }
    }
    __syncthreads();

    double s0 = 0.0, s1 = 0.0;
    for (int i = threadIdx.x; i < n; i += kPrepThreads) {
        const double v0 = (double) sm0[i], v1 = (double) sm1[i];
        s0 += v0 * v0;
        s1 += v1 * v1;
    }
    __shared__ double red0[32], red1[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
    }
    if (lane == 0) {
        red0[wid] = s0;
        red1[wid] = s1;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nwarp = (kPrepThreads + 31) >> 5;
        double v0 = threadIdx.x < (unsigned) nwarp ? red0[threadIdx.x] : 0.0;
        double v1 = threadIdx.x < (unsigned) nwarp ? red1[threadIdx.x] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
        }
        if (threadIdx.x == 0) {
            red0[0] = v0;
            red1[0] = v1;
        }
    }
    __syncthreads();

    const float mean0 = (float) (red0[0] / (double) n);
    const float scale0 = 1.0f / sqrtf(mean0 + eps);
    const float mean1 = (float) (red1[0] / (double) n);
    const float scale1 = 1.0f / sqrtf(mean1 + eps);
    if constexpr (VEC) {
        const int nv = n >> 2;
        const float4 * sm04 = reinterpret_cast<const float4 *>(sm0);
        const float4 * sm14 = reinterpret_cast<const float4 *>(sm1);
        const float4 * w04 = reinterpret_cast<const float4 *>(w0);
        const float4 * w14 = reinterpret_cast<const float4 *>(w1);
        float4 * y04 = y0 != nullptr ? reinterpret_cast<float4 *>(y0 + row * (size_t) ystride0) : nullptr;
        float4 * y14 = y1 != nullptr ? reinterpret_cast<float4 *>(y1 + row * (size_t) ystride1) : nullptr;
        const int g = lane & (kQ8LanesPerBlock - 1);
        const int sblk = lane / kQ8LanesPerBlock;
        const int nb = n / Q8_0_QK;
        const int tiles = nv / 32;
        q8_1_block * xq0r = xq0 + row * (size_t) nb;
        q8_1_block * xq1r = xq1 + row * (size_t) nb;
        for (int t = wid; t < tiles; t += kPrepThreads >> 5) {
            const int p = (t << 5) + lane;
            const float4 a0 = sm04[p], b0 = w04[p];
            float4 o0;
            o0.x = (a0.x * scale0) * b0.x;
            o0.y = (a0.y * scale0) * b0.y;
            o0.z = (a0.z * scale0) * b0.z;
            o0.w = (a0.w * scale0) * b0.w;
            if (y04 != nullptr) y04[p] = o0;
            rows_q8_store_f4(o0, xq0r[(t << 2) + sblk], g);
            const float4 a1 = sm14[p], b1 = w14[p];
            float4 o1;
            o1.x = (a1.x * scale1) * b1.x;
            o1.y = (a1.y * scale1) * b1.y;
            o1.z = (a1.z * scale1) * b1.z;
            o1.w = (a1.w * scale1) * b1.w;
            if (y14 != nullptr) y14[p] = o1;
            rows_q8_store_f4(o1, xq1r[(t << 2) + sblk], g);
        }
    } else {
        float * yr0 = y0 != nullptr ? y0 + row * (size_t) ystride0 : nullptr;
        float * yr1 = y1 != nullptr ? y1 + row * (size_t) ystride1 : nullptr;
        for (int i = threadIdx.x; i < n; i += kPrepThreads) {
            const float v0 = (sm0[i] * scale0) * w0[i];
            const float v1 = (sm1[i] * scale1) * w1[i];
            sm0[i] = v0;
            sm1[i] = v1;
            if (yr0 != nullptr) yr0[i] = v0;
            if (yr1 != nullptr) yr1[i] = v1;
        }
        __syncthreads();
        const int nb = n / Q8_0_QK;
        q8_1_block * xq0r = xq0 + row * (size_t) nb;
        q8_1_block * xq1r = xq1 + row * (size_t) nb;
        for (int b = wid; b < nb; b += kPrepThreads >> 5) {
            const int i = b * Q8_0_QK + lane;
            rows_q8_store_scalar(sm0[i], xq0r[b], lane);
            rows_q8_store_scalar(sm1[i], xq1r[b], lane);
        }
    }
}

inline void rows_hc_norm2_q8(const float * x, int xstride, const float * r0, const float * w0, float * y0,
                             int ystride0, q8_1_block * xq0, const float * r1, const float * w1, float * y1,
                             int ystride1, q8_1_block * xq1, int n_rows, int n, float eps,
                             cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const bool y0ok = y0 == nullptr || (((uintptr_t) y0 & 15u) == 0 && (ystride0 & 3) == 0);
    const bool y1ok = y1 == nullptr || (((uintptr_t) y1 & 15u) == 0 && (ystride1 & 3) == 0);
    const bool vec = (n & 127) == 0 && (xstride & 3) == 0 && y0ok && y1ok &&
                     (((uintptr_t) x | (uintptr_t) w0 | (uintptr_t) w1) & 15u) == 0;
    ++rows_launches;
    const dim3 g(1, (unsigned) n_rows);
    const size_t sh = (size_t) 2 * n * sizeof(float);
    if (vec) {
        rows_hc_norm2_q8_kernel<true><<<g, kPrepThreads, sh, stream>>>(
                x, xstride, r0, w0, y0, ystride0, xq0, r1, w1, y1, ystride1, xq1, n, eps);
    } else {
        rows_hc_norm2_q8_kernel<false><<<g, kPrepThreads, sh, stream>>>(
                x, xstride, r0, w0, y0, ystride0, xq0, r1, w1, y1, ystride1, xq1, n, eps);
    }
}

// sqrelu(clamp(x)) in place at each row's first n values (a row may be wider: the FF up rows live in a 6144-wide
// buffer).
__global__ void rows_sqrelu_kernel(float * __restrict__ x, int n, int stride) {
    const int64_t base = (int64_t) blockIdx.y * stride;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        x[base + i] = elem_sqrelu_clamp(x[base + i]);
    }
}

inline void rows_sqrelu(float * x, int stride, int n, int n_rows, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    ++rows_launches;
    rows_sqrelu_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, n, stride);
}

// The three residual streams of each row start from the token's embedding: the row's first n values were filled by the
// host's dequantized copy, and this is the two copies the one-token path's three memcpys make (an exact copy, so a
// row's streams are token()'s bit for bit).
__global__ void rows_emb_streams_kernel(float * __restrict__ x, int n, int stride) {
    const int64_t base = (int64_t) blockIdx.y * stride;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const float v = x[base + i];
        x[base + n + i] = v;
        x[base + 2 * (int64_t) n + i] = v;
    }
}

inline void rows_emb_streams(float * x, int stride, int n, int n_rows, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    ++rows_launches;
    rows_emb_streams_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, n, stride);
}

// a[i] += b[i] over n_rows * n contiguous floats (rows already laid out the same way in both).
__global__ void rows_add_kernel(float * __restrict__ a, const float * __restrict__ b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

inline void rows_add(float * a, const float * b, int64_t n, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    ++rows_launches;
    rows_add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(a, b, n);
}

// The cross-card sum for a chunk lives in chonk_rows.cu next to its launcher: it needs chonk_ring.cuh's release/acquire
// handshake, which only that translation unit includes.

}  // namespace chonk
}  // namespace fnx
