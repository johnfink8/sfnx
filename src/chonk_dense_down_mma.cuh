// The dense FFN's f32-activation down projection (rows_mm_f32 -> rows_q8p_f32_mm) on a super-tiled grid.
//
// The per-CTA tile in chonk_rows_mm.cuh stages T token rows of the f32 activation in shared memory for 16 output
// rows, but the grid launches the token tiles of one output-row tile first: every output-row tile re-reads the whole
// activation from HBM (192 times the activation footprint on the dense down's 3072 x 6144 card slice, 45.6 GB a card
// for the four dense layers of the 2418-token pass). Its arithmetic is the q8_pack_matvec_f32 chain per row, so the
// fix is not a different arithmetic class but the schedule: order the grid in kDdSR x kDdST super-tiles of output-row
// tiles by token tiles (gdp_proj_mma's layout), so a super-tile's CTAs read kDdSR output-row tiles and kDdST token
// tiles through L2 once instead of from DRAM per CTA. kDdSR = 16, kDdST = 8 for T = 8 holds 16 * 8 token rows of
// 6144 floats (1.57 MB) + 16 * 16 x 6912-byte weight tiles (1.57 MB) inside the 6 MB L2.
//
// The kernel is chonk_rows_mm.cuh's rows_q8p_f32_mm_kernel with the same staged tile, register accumulator and
// per-block fmaf order; only blockIdx -> (output tile, token tile) moved. Every CTA computes the same output as
// before, so the result is bit-identical to rows_q8p_f32_mm (and to q8_pack_matvec_f32, the decode path).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include <cuda_runtime.h>

#include "chonk_q8_pack.cuh"
#include "chonk_gdp_proj_mma.cuh"
#include "chonk_rows_mm.cuh"

namespace fnx {
namespace densedown {

constexpr int kDdRows = 2;                           // output rows a warp holds in registers
constexpr int kDdOut = chonk::kTileWarps * kDdRows;  // output rows a CTA computes (16)
constexpr int kDdSR = 16;   // output-row tiles a super-tile covers
constexpr int kDdST = 8;    // token tiles a super-tile covers

// A lane's staged block holds T tokens' 32 floats, padded to a multiple of four floats plus four: 16-byte aligned
// for float4 staging and activation reads, and stride % 32 == 4 (like the scalar path's 257, coprime bank map), so
// the eight threads of each 128-byte shared transaction hit distinct banks.
__host__ __device__ constexpr int kDdSlot(int t) {
    return t * fnx::Q8P_QK + 4;
}

// T token rows of f32 blocks from x[t0+t][(kb0+b)*32..+32) into the padded layout. The source is contiguous across
// b and 16-byte aligned in the production stride (kGuMax); float4 loads/stores cut staging's instructions fourfold.
// A row stride or base that is not 16-byte aligned falls back to scalar moves.
template <int T>
__device__ __forceinline__ void dd_stage_f32(float * __restrict__ sm, const float * __restrict__ x, int xstride,
                                             int t0, int kb0, int nblk) {
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int nval = nblk * fnx::Q8P_QK;
    const int all = chonk::kTileBlocks * fnx::Q8P_QK;
    for (int t = warp; t < T; t += chonk::kTileWarps) {
        const float * s = x + (size_t) (t0 + t) * xstride + (size_t) kb0 * fnx::Q8P_QK;
        if ((((uintptr_t) s) & 15u) == 0) {
            for (int i = lane * 4; i < all; i += 32 * 4) {
                const float4 v = i < nval ? *reinterpret_cast<const float4 *>(s + i)
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4 *>(sm + (size_t) (i >> 5) * kDdSlot(T) + (size_t) t * fnx::Q8P_QK +
                                            (i & 31)) = v;
            }
        } else {
            for (int i = lane; i < all; i += 32) {
                sm[(size_t) (i >> 5) * kDdSlot(T) + (size_t) t * fnx::Q8P_QK + (i & 31)] =
                        i < nval ? s[i] : 0.0f;
            }
        }
    }
}

template <int T>
__global__ __launch_bounds__(32 * chonk::kTileWarps) void rows_q8p_f32_sw_mm_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd, const float * __restrict__ x, int xstride,
        float * __restrict__ y, int n_out, int n_in, int ystride, int sr, int st, int n_rt, int n_tt) {
    __shared__ float sm[chonk::kTileBlocks * kDdSlot(T)];
    const int lane = (int) threadIdx.x & 31;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int nsx = (n_rt + sr - 1) / sr;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;
    const int nb = n_in / fnx::Q8P_QK;
    const int row0 = rt * kDdOut + (int) (threadIdx.x >> 5) * kDdRows;
    const int t0 = tt * T;

    const int8_t * rq[kDdRows];
    const float * rd[kDdRows];
#pragma unroll
    for (int r = 0; r < kDdRows; ++r) {
        const int g = row0 + r;
        const int row = g < n_out ? g : n_out - 1;
        rq[r] = wq + (size_t) row * nb * fnx::Q8P_QK;
        rd[r] = wd + (size_t) row * nb;
    }

    float acc[kDdRows][T];
#pragma unroll
    for (int r = 0; r < kDdRows; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kb0 = 0; kb0 < nb; kb0 += chonk::kTileBlocks) {
        __syncthreads();
        dd_stage_f32<T>(sm, x, xstride, t0, kb0, min(chonk::kTileBlocks, nb - kb0));
        __syncthreads();
        const int kw = min(kb0 + lane, nb - 1);
        float wf[kDdRows][fnx::Q8P_QK];
        float dw[kDdRows];
#pragma unroll
        for (int r = 0; r < kDdRows; ++r) {
            const uint4 wa = *reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * fnx::Q8P_QK);
            const uint4 wb = *reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * fnx::Q8P_QK + 16);
            const int8_t * qa = reinterpret_cast<const int8_t *>(&wa);
            const int8_t * qb = reinterpret_cast<const int8_t *>(&wb);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf[r][j] = (float) qa[j];
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf[r][16 + j] = (float) qb[j];
            }
            dw[r] = rd[r][kw];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xs = sm + (size_t) lane * kDdSlot(T) + (size_t) t * fnx::Q8P_QK;
            float xv[fnx::Q8P_QK];
#pragma unroll
            for (int j = 0; j < fnx::Q8P_QK; j += 4) {
                const float4 v = *reinterpret_cast<const float4 *>(xs + j);
                xv[j] = v.x;
                xv[j + 1] = v.y;
                xv[j + 2] = v.z;
                xv[j + 3] = v.w;
            }
#pragma unroll
            for (int r = 0; r < kDdRows; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < fnx::Q8P_QK; ++j) {
                    s = fmaf(wf[r][j], xv[j], s);
                }
                acc[r][t] = fmaf(s, dw[r], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kDdRows; ++r) {
        const bool live = row0 + r < n_out;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, off);
            }
            if (live && lane == 0) {
                y[(size_t) (t0 + t) * ystride + row0 + r] = a;
            }
        }
    }
}

// The super-tiled launch over n_rows activation rows. Covers every shape the f32 tile covers (the host fallback
// stays rows_q8p_f32_mm for shapes this launcher refuses and for CHONK_DENSE_DOWN_BLOCKED=0).
inline void rows_q8p_f32_mm_sw(const q8_pack_view & w, const float * x, int xstride, float * y, int n_out, int n_in,
                               int n_rows, int ystride, int sr, int st, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % fnx::Q8P_QK) != 0) return;
    if (sr <= 0) sr = kDdSR;
    if (st <= 0) st = kDdST;
    const int n_rt = (n_out + kDdOut - 1) / kDdOut;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = left >= chonk::kF32T ? chonk::kF32T : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        const int ng = left / rows;
        const int srx = n_rt < sr ? n_rt : sr;
        const int stx = ng < st ? ng : st;
        const int nsx = (n_rt + srx - 1) / srx;
        const int nsy = (ng + stx - 1) / stx;
        const float * xr = x + (size_t) t0 * xstride;
        float * yr = y + (size_t) t0 * ystride;
        const dim3 grid((unsigned) (srx * stx), (unsigned) (nsx * nsy));
        ++chonk::rows_launches;
        switch (rows) {
            case 8:
                rows_q8p_f32_sw_mm_kernel<8><<<grid, 32 * chonk::kTileWarps, 0, stream>>>(
                        w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride, srx, stx, n_rt, ng);
                break;
            case 4:
                rows_q8p_f32_sw_mm_kernel<4><<<grid, 32 * chonk::kTileWarps, 0, stream>>>(
                        w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride, srx, stx, n_rt, ng);
                break;
            case 2:
                rows_q8p_f32_sw_mm_kernel<2><<<grid, 32 * chonk::kTileWarps, 0, stream>>>(
                        w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride, srx, stx, n_rt, ng);
                break;
            default:
                rows_q8p_f32_sw_mm_kernel<1><<<grid, 32 * chonk::kTileWarps, 0, stream>>>(
                        w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride, srx, stx, n_rt, ng);
                break;
        }
        t0 += rows * ng;
    }
}

// The production schedule: kDdSR x kDdST super-tiles.
inline void rows_q8p_f32_mm_blocked(const q8_pack_view & w, const float * x, int xstride, float * y, int n_out,
                                    int n_in, int n_rows, int ystride, cudaStream_t stream = nullptr) {
    rows_q8p_f32_mm_sw(w, x, xstride, y, n_out, n_in, n_rows, ystride, kDdSR, kDdST, stream);
}


// ---- f16 tensor-core tile, hi+lo f32 activation ------------------------------------------------
//
// The f32 tile above is limited by shared-memory traffic (each staged activation float feeds 2 output rows) and by
// the instruction mix around a 32-term f32 chain; the measure here is ~6.8 TFLOPS of the card's ~12.4 TFLOPS at
// 1380 MHz, and super-tiling only takes it from 16.2 -> 13.5 ms a layer. The dense down is a 3072 x 6144 GEMM per
// card, so the tensor cores are the lever (gdp_proj_mma's HMMA.884 tile reaches ~33 TFLOPS one pass).
//
// The arithmetic class is the f32 path's, not a quantisation: the dense down's token() path takes
// q8_pack_matvec_f32 whenever n_in > N (n_in = 6144 > 3072, so it is not the Q8-proj double-scale q8_1 path that
// rows_mm_q8_mma uses for n_in <= N). A single f16 activation would lose ~2^-11 a value (~6e-6 of the row's L1,
// three orders past the f32 chain's ~8e-9), so the activation is split into f16 hi + f16 lo:
//     hi = f16(x),  lo = f16(x - float(hi)),  x = hi + lo  to ~2^-22 relative
// (four f32 ulps). Both halves are exact f16 inputs; the Q8 weight int8 is exact in f16; HMMA.884 takes the
// f16*f16 -> f32 products and accumulates a 32-value block in f32; after each block the block's fp32 weight scale
// is applied with the same fmaf in ascending block order:
//     acc = fmaf(tmp_hi + tmp_lo, wd, acc)
// Against a host fp64 dot the error is the f32 rounding class (~1e-8 of the row's L1): the hi+lo split adds
// ~3e-9 of L1 rms and the tensor-core sum ~1e-8, versus ~8e-9 for the f32 chain (tools/chonk_dense_down_test.cu).
//
// One CTA computes a 128-row x 64-token tile with 8 warps (kPjRG x kPjTG corners), k staged 2 Q8 blocks (64 values)
// a step: weights unpacked int8->f16 and the activation split hi/lo into shared memory. The grid orders CTAs into
// kDdMmaSR x kDdMmaST super-tiles. Shapes below kDdMmaMinT or not 64-value/16-byte aligned take the exact f32
// fallback (rows_q8p_f32_mm).

constexpr int kDdMmaMinT = 256;   // 4 token tiles: below it the 24 row tiles leave the SMs underfilled
constexpr int kDdMmaSR = 8;
constexpr int kDdMmaST = 8;

struct DdMmaSmem {
    __half w[gdpproj::kPjRows * gdpproj::kPjLD];
    __half xh[gdpproj::kPjTok * gdpproj::kPjLD];
    __half xl[gdpproj::kPjTok * gdpproj::kPjLD];
    float wd[gdpproj::kPjRows * gdpproj::kPjNB];
};
static_assert(gdpproj::kPjRG * gdpproj::kPjTG == gdpproj::kPjWarps, "one warp a corner");
static_assert(sizeof(DdMmaSmem) <= 48u * 1024u, "the tile fits the static shared limit");

// 128 weight rows' two Q8 blocks: 4 uint4 of int8 (64 bytes) a row -> 64 halves in sm.w, scales in sm.wd.
__device__ __forceinline__ void dd_mma_stage_w(DdMmaSmem & sm, const int8_t * __restrict__ wq,
                                               const float * __restrict__ wd, int nb, int row0, int n_out, int kb0,
                                               int tid) {
    const int chunks = gdpproj::kPjRows * 4;   // 16-int8 chunks (64 values a row)
    for (int idx = tid; idx < chunks; idx += gdpproj::kPjThreads) {
        const int r = idx >> 2, piece = idx & 3;
        const int gr = row0 + r < n_out ? row0 + r : n_out - 1;
        const uint4 v = *reinterpret_cast<const uint4 *>(wq + (size_t) gr * nb * Q8P_QK +
                                                           (size_t) kb0 * Q8P_QK + (size_t) piece * 16);
        const uint32_t * vw = reinterpret_cast<const uint32_t *>(&v);
        uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[2 * i] = gdpproj::pj_u32(gdpproj::pj_h2(vw[i] & 0xffffu));
            h[2 * i + 1] = gdpproj::pj_u32(gdpproj::pj_h2(vw[i] >> 16));
        }
        __half * dst = sm.w + (size_t) r * gdpproj::kPjLD + (size_t) piece * 16;
        *reinterpret_cast<uint4 *>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
        *reinterpret_cast<uint4 *>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
    }
    for (int idx = tid; idx < gdpproj::kPjRows * gdpproj::kPjNB; idx += gdpproj::kPjThreads) {
        const int r = idx >> 1, blk = idx & 1;
        const int gr = row0 + r < n_out ? row0 + r : n_out - 1;
        sm.wd[r * gdpproj::kPjNB + blk] = wd[(size_t) gr * nb + kb0 + blk];
    }
}

// 64 tokens' 64 f32 values: hi = f16(x), lo = f16(x - float(hi)), 16 bytes a token piece.
__device__ __forceinline__ void dd_mma_stage_x(DdMmaSmem & sm, const float * __restrict__ x, int xstride, int t0,
                                               int nt, int kb0, int tid) {
    const int chunks = gdpproj::kPjTok * 16;   // float4 pieces (64 values a token)
    for (int idx = tid; idx < chunks; idx += gdpproj::kPjThreads) {
        const int t = idx >> 4, piece = idx & 15;
        const float4 v = t < nt ? *reinterpret_cast<const float4 *>(x + (size_t) (t0 + t) * xstride +
                                                                   (size_t) kb0 * Q8P_QK + (size_t) piece * 4)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        const float2 b0 = __half22float2(h0);
        const float2 b1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(v.x - b0.x, v.y - b0.y);
        const __half2 l1 = __floats2half2_rn(v.z - b1.x, v.w - b1.y);
        __half * dh = sm.xh + (size_t) t * gdpproj::kPjLD + (size_t) piece * 4;
        __half * dl = sm.xl + (size_t) t * gdpproj::kPjLD + (size_t) piece * 4;
        *reinterpret_cast<uint2 *>(dh) = make_uint2(gdpproj::pj_u32(h0), gdpproj::pj_u32(h1));
        *reinterpret_cast<uint2 *>(dl) = make_uint2(gdpproj::pj_u32(l0), gdpproj::pj_u32(l1));
    }
}

// One Q8 block (32 k) of a warp's 32-row x 32-token corner: hi and lo HMMA.884 products accumulate into the
// block's tmp, then its fp32 weight scale enters the running sum in ascending k.
__device__ __forceinline__ void dd_mma_block(DdMmaSmem & sm, int blk, int warp_row0, int warp_tok0,
                                             const __half * arow, const __half * bcolh, const __half * bcoll,
                                             float (&acc)[2][2][8], float (&tmp)[2][2][8], int q, int r0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kk = blk * 32 + i * 8;
        uint4 a[2], bh[2], bl[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) a[r] = *reinterpret_cast<const uint4 *>(arow + r * 8 * gdpproj::kPjLD + kk);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            bh[t] = *reinterpret_cast<const uint4 *>(bcolh + t * 8 * gdpproj::kPjLD + kk);
            bl[t] = *reinterpret_cast<const uint4 *>(bcoll + t * 8 * gdpproj::kPjLD + kk);
        }
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const bool first = i == 0 && kh == 0;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 & A = a[r], & BH = bh[t], & BL = bl[t];
                    const uint32_t a0 = kh ? A.z : A.x, a1 = kh ? A.w : A.y;
                    if (first) {
                        gdpproj::pj_hmma0(tmp[r][t], a0, a1, kh ? BH.z : BH.x, kh ? BH.w : BH.y);
                    } else {
                        gdpproj::pj_hmma(tmp[r][t], a0, a1, kh ? BH.z : BH.x, kh ? BH.w : BH.y);
                    }
                    gdpproj::pj_hmma(tmp[r][t], a0, a1, kh ? BL.z : BL.x, kh ? BL.w : BL.y);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int rbase = (q >> 1) * 16 + r * 8 + r0;
        const float w0 = sm.wd[(warp_row0 + rbase) * gdpproj::kPjNB + blk];
        const float w2 = sm.wd[(warp_row0 + rbase + 2) * gdpproj::kPjNB + blk];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[r][t][j] = fmaf(tmp[r][t][j], ((j >> 1) & 1) ? w2 : w0, acc[r][t][j]);
            }
        }
    }
}

__global__ __launch_bounds__(gdpproj::kPjThreads, 2) void rows_q8p_f32_mma_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd, const float * __restrict__ x, int xstride,
        float * __restrict__ y, int n_out, int n_in, int ystride, int n_rows, int sr, int st, int n_rt, int n_tt) {
    __shared__ DdMmaSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % gdpproj::kPjRG, tg = warp / gdpproj::kPjRG;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int nsx = (n_rt + sr - 1) / sr;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;
    const int nb = n_in / Q8P_QK;
    const int t0 = tt * gdpproj::kPjTok;
    const int row0 = rt * gdpproj::kPjRows;
    const int nt = min(gdpproj::kPjTok, n_rows - t0);

    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const __half * const arow = sm.w + (warp_row0 + (q >> 1) * 16 + rl) * gdpproj::kPjLD;
    const int bcol_row = warp_tok0 + (q & 1) * 16 + (rl ^ sw4);
    const __half * const bcolh = sm.xh + bcol_row * gdpproj::kPjLD;
    const __half * const bcoll = sm.xl + bcol_row * gdpproj::kPjLD;

    float acc[2][2][8], tmp[2][2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[r][t][j] = 0.0f;
                tmp[r][t][j] = 0.0f;
            }

    for (int kb0 = 0; kb0 < nb; kb0 += gdpproj::kPjNB) {
        __syncthreads();
        dd_mma_stage_w(sm, wq, wd, nb, row0, n_out, kb0, tid);
        dd_mma_stage_x(sm, x, xstride, t0, nt, kb0, tid);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < gdpproj::kPjNB; ++b)
            dd_mma_block(sm, b, warp_row0, warp_tok0, arow, bcolh, bcoll, acc, tmp, q, r0);
    }

    const int yrow = row0 + warp_row0 + (q >> 1) * 16 + r0;
    const int ycol = t0 + warp_tok0 + (q & 1) * 16 + cb;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = yrow + r * 8 + ((j >> 1) & 1) * 2;
                const int col = ycol + t * 8 + (((j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                if (row < n_out && col < n_rows) y[(size_t) col * ystride + row] = acc[r][t][j];
            }
        }
    }
}

inline bool mma_shape(int n_out, int n_in, int n_rows, int xstride, const float * x) {
    return n_out > 0 && n_in > 0 && n_rows >= kDdMmaMinT && (n_in % (gdpproj::kPjNB * Q8P_QK)) == 0 &&
           (xstride % 4) == 0 && (((uintptr_t) x) & 15u) == 0;
}

// The launcher assumes the caller checked mma_shape (the dispatch in rows_mm_f32 does); it also runs narrower tiles
// for the real-weight accuracy test at T = 64.
inline void rows_q8p_f32_mm_mma(const q8_pack_view & w, const float * x, int xstride, float * y, int n_out, int n_in,
                               int n_rows, int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % (gdpproj::kPjNB * Q8P_QK)) != 0) return;
    const int n_rt = (n_out + gdpproj::kPjRows - 1) / gdpproj::kPjRows;
    const int n_tt = (n_rows + gdpproj::kPjTok - 1) / gdpproj::kPjTok;
    const int sr = n_rt < kDdMmaSR ? n_rt : kDdMmaSR, st = n_tt < kDdMmaST ? n_tt : kDdMmaST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    ++chonk::rows_launches;
    rows_q8p_f32_mma_kernel<<<grid, gdpproj::kPjThreads, 0, stream>>>(w.qs, w.d, x, xstride, y, n_out, n_in, ystride,
                                                                     n_rows, sr, st, n_rt, n_tt);
}

// CHONK_DENSE_DOWN_MMA=0 keeps the f32 tile schedule.
inline bool mma_on() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_DENSE_DOWN_MMA");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

// CHONK_DENSE_DOWN_BLOCKED=0 keeps the previous tile order at every shape (for the A/B check).
inline bool blocked_on() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_DENSE_DOWN_BLOCKED");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

}  // namespace densedown
}  // namespace fnx
