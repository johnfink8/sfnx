// Row/warp mapping and load-width variants of the two decode workhorses:
//   * Q8_0 x Q8_1 integer (dp4a) matvec  -- src/chonk_q8.cuh q8_0_matvec_dp4a_kernel
//   * MXFP4 half2 matvec                 -- src/chonk_mxfp4.cuh mxfp4_matvec_half2_kernel
//
// Every variant computes the same thing as its baseline; the axes are
//   ROWS   rows per warp (32/ROWS lanes per row, a lane takes every LANES-th block),
//   WARPS  warps per CTA (4 vs 8),
//   UNROLL the #pragma unroll factor of the per-lane block loop,
//   and, for Q8, the weight load width.
//
// Q8 load-width note. A q8_0 block is 34 bytes, so a block start is only 2-byte aligned and the
// 16-bit load in the baseline is the widest legal load for one block. Two consecutive blocks are
// 68 bytes and 68 is a multiple of 4, so a *pair* of blocks is 4-byte aligned (given a 4-aligned row,
// i.e. an even block count) and can be read with 17 legal 32-bit loads: q8_pair32. Only one of the
// two blocks then needs its 32 qs bytes realigned (8 funnel shifts); the odd block's qs words land
// word-aligned. Eight consecutive blocks are 272 bytes = 17 uint4, so a 16-byte-aligned run of 8
// blocks can be read with 17 x LDG.128: q8_vec128 (nb/8 lanes per row, no over-fetch, no padding).
//
// MXFP4 note. A block is 17 bytes and the half2 path is arithmetic-bound, not load-bound, so the
// shape axis (ROWS, WARPS) matters more than the load width. The second variant replaces the
// per-nibble E2M1 code (8 ALU ops per value) with a 256-entry shared half2 table indexed by the
// block's byte: table[b] = half2(value(lo nibble of b), value(hi nibble of b)) = exactly the pair
// (j, j+16) that a halved block needs, so the activations are staged transposed as
// xs[j][kb] = half2(x[kb*32 + j], x[kb*32 + j + 16]) and a block costs 16 table loads, 16 staged
// loads and 16 __hfma2 instead of ~150 ALU ops. Both decode the same values (nibble 8 -> +0).

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_mxfp4.cuh"
#include "chonk_q8.cuh"

namespace fnx {
namespace tune {

// ---------------------------------------------------------------- Q8 dp4a

// Baseline mapping (one warp per row) generalised to ROWS rows per warp and a sweeping unroll.
// Loads stay 16-bit: the widest legal load for a single 34-byte block.
template <int ROWS, int WARPS, int UNROLL>
__global__ __launch_bounds__(32 * WARPS) void q8_rows_kernel(
        const uint8_t * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int LANES = 32 / ROWS;
    const int lane = threadIdx.x & 31;
    const int sub = lane & (LANES - 1);
    const int row = blockIdx.x * (WARPS * ROWS) + (threadIdx.x >> 5) * ROWS + (lane / LANES);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const uint8_t * row_w = w + (size_t) row * nb * sizeof(q8_0_block);

    float acc = 0.0f;
#pragma unroll(UNROLL)
    for (int kb = sub; kb < nb; kb += LANES) {
        const uint8_t * wp = row_w + (size_t) kb * sizeof(q8_0_block) + 2;
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint16_t a, b;
            memcpy(&a, wp + 4 * k, 2);
            memcpy(&b, wp + 4 * k + 2, 2);
            wq[k] = (uint32_t) a | ((uint32_t) b << 16);
        }
        uint32_t xw[8];
        memcpy(xw, xq[kb].qs, sizeof xw);
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) xw[k], isum);
        }
        acc = fmaf((float) isum, q8_0_scale_kb(row_w, kb) * xq[kb].d, acc);
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (sub == 0) {
        y[row] = acc;
    }
}

// Two blocks (68 bytes = 17 words) per lane-iteration read with 32-bit loads.
// Requires an even block count and a 4-byte-aligned weight base (both true for every n_in that is a
// multiple of 64; edited for the odd case by the launcher falling back to q8_rows_kernel).
template <int ROWS, int WARPS, int UNROLL>
__global__ __launch_bounds__(32 * WARPS) void q8_pair32_kernel(
        const uint8_t * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int LANES = 32 / ROWS;
    const int lane = threadIdx.x & 31;
    const int sub = lane & (LANES - 1);
    const int row = blockIdx.x * (WARPS * ROWS) + (threadIdx.x >> 5) * ROWS + (lane / LANES);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const int npair = nb >> 1;
    const uint32_t * row_w = (const uint32_t *) (w + (size_t) row * nb * sizeof(q8_0_block));

    float acc = 0.0f;
#pragma unroll(UNROLL)
    for (int p = sub; p < npair; p += LANES) {
        uint32_t wd[17];
        memcpy(wd, row_w + 17 * p, sizeof wd);
        const q8_1_block & x0 = xq[2 * p];
        const q8_1_block & x1 = xq[2 * p + 1];
        uint32_t x0w[8], x1w[8];
        memcpy(x0w, x0.qs, sizeof x0w);
        memcpy(x1w, x1.qs, sizeof x1w);

        // Block 2p: d in the low half of wd[0], qs bytes 2..33 -> eight 16-bit-shifted words.
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) __funnelshift_r(wd[k], wd[k + 1], 16), (int) x0w[k], isum);
        }
        acc = fmaf((float) isum, q8_0_f16_to_f32((uint16_t) (wd[0] & 0xFFFFu)) * x0.d, acc);

        // Block 2p+1: d in the high half of wd[8], qs bytes 36..67 -> wd[9..16], word-aligned.
        isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wd[9 + k], (int) x1w[k], isum);
        }
        acc = fmaf((float) isum, q8_0_f16_to_f32((uint16_t) (wd[8] >> 16)) * x1.d, acc);
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (sub == 0) {
        y[row] = acc;
    }
}

// Eight blocks (272 bytes = 17 uint4, so 16-byte aligned) per lane, read with 128-bit loads.
// nb/8 lanes per row, two rows per warp (nb/8 <= 16 required).
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void q8_vec128_kernel(
        const uint8_t * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int RUN = 8;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 15;
    const int row = blockIdx.x * (WARPS * 2) + (threadIdx.x >> 5) * 2 + (lane >> 4);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const int nlane = nb / RUN;
    const uint8_t * row_w = w + (size_t) row * nb * sizeof(q8_0_block);

    float acc = 0.0f;
    if (sub < nlane) {
        const uint4 * c4 = (const uint4 *) (row_w + (size_t) sub * RUN * sizeof(q8_0_block));
        uint32_t wd[RUN * 34 / 4];
#pragma unroll
        for (int c = 0; c < RUN * 34 / 16; ++c) {
            const uint4 v = c4[c];
            wd[4 * c + 0] = v.x;
            wd[4 * c + 1] = v.y;
            wd[4 * c + 2] = v.z;
            wd[4 * c + 3] = v.w;
        }
#pragma unroll
        for (int b = 0; b < RUN; ++b) {
            const int base = (17 * b) >> 1;  // word of the run holding block b's first byte
            const int kb = sub * RUN + b;
            uint32_t qw[8];
            uint16_t dd;
            if ((b & 1) == 0) {  // even block: d in the low half, qs needs the 16-bit funnel
                dd = (uint16_t) (wd[base] & 0xFFFFu);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    qw[k] = __funnelshift_r(wd[base + k], wd[base + k + 1], 16);
                }
            } else {  // odd block: d in the high half, qs words are word-aligned from base+1
                dd = (uint16_t) (wd[base] >> 16);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    qw[k] = wd[base + 1 + k];
                }
            }
            uint32_t xw[8];
            memcpy(xw, xq[kb].qs, sizeof xw);
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                isum = __dp4a((int) qw[k], (int) xw[k], isum);
            }
            acc = fmaf((float) isum, q8_0_f16_to_f32(dd) * xq[kb].d, acc);
        }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (sub == 0) {
        y[row] = acc;
    }
}

inline bool q8_pair32_ok(const void * w, int n_in) {
    return ((uintptr_t) w % 4 == 0) && ((n_in >> 5) % 2 == 0);
}

inline bool q8_vec128_ok(const void * w, int n_in) {
    return ((uintptr_t) w % 16 == 0) && ((n_in >> 5) % 8 == 0);
}

template <int ROWS, int WARPS, int UNROLL>
inline void q8_rows(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                    cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) return;
    const int per = WARPS * ROWS;
    q8_rows_kernel<ROWS, WARPS, UNROLL><<<(n_out + per - 1) / per, 32 * WARPS, 0, stream>>>(
            (const uint8_t *) w, xq, y, n_out, n_in);
}

template <int ROWS, int WARPS, int UNROLL>
inline void q8_pair32(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                      cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) return;
    if (!q8_pair32_ok(w, n_in)) {
        q8_rows<ROWS, WARPS, UNROLL>(w, xq, y, n_out, n_in, stream);
        return;
    }
    const int per = WARPS * ROWS;
    q8_pair32_kernel<ROWS, WARPS, UNROLL><<<(n_out + per - 1) / per, 32 * WARPS, 0, stream>>>(
            (const uint8_t *) w, xq, y, n_out, n_in);
}

template <int WARPS>
inline void q8_vec128(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                      cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) return;
    if (!q8_vec128_ok(w, n_in) || (n_in >> 5) / 8 > 16) {
        q8_rows<2, WARPS, 1>(w, xq, y, n_out, n_in, stream);
        return;
    }
    const int per = WARPS * 2;
    q8_vec128_kernel<WARPS><<<(n_out + per - 1) / per, 32 * WARPS, 0, stream>>>(
            (const uint8_t *) w, xq, y, n_out, n_in);
}

// ---------------------------------------------------------------- MXFP4 half2

// Baseline half2 decode, generalised to ROWS rows per warp / WARPS warps per CTA / unroll sweep.
// ACTIVATIONS: staged transposed as xs[p * (nb + 1) + kb] for half2 p of block kb (see chonk_mxfp4.cuh).
template <int ROWS, int WARPS, int UNROLL>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_half2_rows_kernel(
        const mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int LANES = 32 / ROWS;
    const int nb = n_in >> 5;
    const int stride = nb + 1;
    extern __shared__ __half2 xs[];
    const int tid = threadIdx.x;
    {
        const int n4 = n_in / 4;
        const float4 * x4 = (const float4 *) x;
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const int kb = i >> 3;
            const int p = 2 * (i & 7);
            xs[p * stride + kb] = __floats2half2_rn(v.x, v.y);
            xs[(p + 1) * stride + kb] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
    }

    const int lane = tid & 31;
    const int sub = lane & (LANES - 1);
    const int row = blockIdx.x * (WARPS * ROWS) + (tid >> 5) * ROWS + (lane / LANES);
    if (row >= n_out) {
        return;
    }
    const mxfp4_block * row_w = w + (size_t) row * nb;

    float acc = 0.0f;
#pragma unroll(UNROLL)
    for (int kb = sub; kb < nb; kb += LANES) {
        const mxfp4_block b = row_w[kb];
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
        for (int i = 0; i < MXFP4_QK / 4; ++i) {
            const int q = i & 3;
            const int sh = (i & 4) ? 4 : 0;
            const unsigned n0 = b.qs[4 * q + 0] >> sh, n1 = b.qs[4 * q + 1] >> sh;
            const unsigned n2 = b.qs[4 * q + 2] >> sh, n3 = b.qs[4 * q + 3] >> sh;
            const __half2 w0 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n0)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n1)));
            const __half2 w1 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n2)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n3)));
            const __half2 xa = xs[(2 * i) * stride + kb];
            const __half2 xv = xs[(2 * i + 1) * stride + kb];
            if ((i & 1) == 0) {
                h0 = __hfma2(w0, xa, h0);
                h1 = __hfma2(w1, xv, h1);
            } else {
                h2 = __hfma2(w0, xa, h2);
                h3 = __hfma2(w1, xv, h3);
            }
        }
        const float s = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                        ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
        acc = fmaf(s, mxfp4_scale(b.e), acc);
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (sub == 0) {
        y[row] = acc;
    }
}

// Same math, table decode: a 256-entry shared half2 table maps a weight byte to
// half2(value(low nibble), value(high nibble)) = the pair (j, j+16) of the block, and the
// activations are staged transposed to match. Bytes of shared memory: mxfp4_half2_smem(n_in).
template <int ROWS, int WARPS, int UNROLL>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_half2_tbl_kernel(
        const mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int LANES = 32 / ROWS;
    const int nb = n_in >> 5;
    const int stride = nb + 1;
    __shared__ __half2 tbl[256];
    extern __shared__ __half2 xs[];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) {
        tbl[i] = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits((unsigned) i & 0xF)),
                                __ushort_as_half(mxfp4_e2m1_half_bits((unsigned) i >> 4)));
    }
    {
        // pair group g = (kb, q): elements kb*32 + 4q .. 4q+3 with their +16 partners.
        const int ngroup = nb * 4;
        const float4 * x4 = (const float4 *) x;
        for (int g = tid; g < ngroup; g += blockDim.x) {
            const int kb = g >> 2, q = g & 3;
            const float4 v0 = x4[kb * 8 + q];
            const float4 v1 = x4[kb * 8 + q + 4];
            xs[(4 * q + 0) * stride + kb] = __floats2half2_rn(v0.x, v1.x);
            xs[(4 * q + 1) * stride + kb] = __floats2half2_rn(v0.y, v1.y);
            xs[(4 * q + 2) * stride + kb] = __floats2half2_rn(v0.z, v1.z);
            xs[(4 * q + 3) * stride + kb] = __floats2half2_rn(v0.w, v1.w);
        }
        __syncthreads();
    }

    const int lane = tid & 31;
    const int sub = lane & (LANES - 1);
    const int row = blockIdx.x * (WARPS * ROWS) + (tid >> 5) * ROWS + (lane / LANES);
    if (row >= n_out) {
        return;
    }
    const mxfp4_block * row_w = w + (size_t) row * nb;

    float acc = 0.0f;
#pragma unroll(UNROLL)
    for (int kb = sub; kb < nb; kb += LANES) {
        const mxfp4_block b = row_w[kb];
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
        for (int j = 0; j < MXFP4_QK / 2; ++j) {
            const __half2 wv = tbl[b.qs[j]];
            const __half2 xv = xs[j * stride + kb];
            const int sel = j & 3;  // four accumulators keep the f16 chains independent
            if (sel == 0) {
                h0 = __hfma2(wv, xv, h0);
            } else if (sel == 1) {
                h1 = __hfma2(wv, xv, h1);
            } else if (sel == 2) {
                h2 = __hfma2(wv, xv, h2);
            } else {
                h3 = __hfma2(wv, xv, h3);
            }
        }
        const float s = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                        ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
        acc = fmaf(s, mxfp4_scale(b.e), acc);
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (sub == 0) {
        y[row] = acc;
    }
}

template <int ROWS, int WARPS, int UNROLL>
inline void mxfp4_half2_rows(const mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                             cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) return;
    const int per = WARPS * ROWS;
    mxfp4_half2_rows_kernel<ROWS, WARPS, UNROLL>
            <<<(n_out + per - 1) / per, 32 * WARPS, mxfp4_half2_smem(n_in), stream>>>(w, x, y, n_out,
                                                                                      n_in);
}

template <int ROWS, int WARPS, int UNROLL>
inline void mxfp4_half2_tbl(const mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                            cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) return;
    const int per = WARPS * ROWS;
    mxfp4_half2_tbl_kernel<ROWS, WARPS, UNROLL>
            <<<(n_out + per - 1) / per, 32 * WARPS, mxfp4_half2_smem(n_in), stream>>>(w, x, y, n_out,
                                                                                      n_in);
}

}  // namespace tune
}  // namespace fnx
