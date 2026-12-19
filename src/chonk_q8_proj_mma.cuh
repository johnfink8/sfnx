// General Q8 dense projections at chunk width on the tensor cores: y[row][t] = sum_k W[row][k] * x[t][k], W a Q8_0
// slice in either the arena's packed 32+4 layout (T_Q8_PACK) or ggml's 34-byte blocks (T_Q8_0), x the q8_1 activation,
// written into a caller's f32 row buffer with a row stride and column offset.
//
// It is chonk_gdp_proj_mma.cuh's tile and its arithmetic, generalized past the GDN layer's ten-projection descriptor
// set: 128 rows x 64 tokens a CTA, 8 warps as a 4 x 2 grid of 32-row x 32-token corners, k staged as two blocks (64
// values) a step in shared memory, HMMA.884 block sums in f32 accumulators, then the block's two scales through the
// same per-block fmaf the dp4a row loop closes each block with. A Q8_0 weight's qs and a q8_1 activation's qs are int8,
// exact in f16, so a block's 32 products are exact integers and their f32 sum is exact (|sum| <= 32*128*128 = 524288
// < 2^24); the tile reproduces the dp4a chain's isum bit for bit. Both layouts carry the same int8 values and the same
// exact f32 block scale (the packed plane stores q8_0_f16_to_f32(d)), so the arithmetic is the chain's in both.
//
// The 34-byte layout has no tile of its own here: one projection is gdp_proj_mma's own descriptor launch with a
// one-entry descriptor set (chonk_gdp_proj_mma.cuh already takes arbitrary n_out and ystride, and handles the arena's
// 2-byte row alignment). The packed layout gets the single-projection kernel below, which only replaces the weight
// staging -- two uint4-aligned planes, qs at row * nb * 32 and d at row * nb, instead of the 34-byte word map -- and
// reuses the GDN file's shared-memory layout, activation staging, fragment map and pj_block. Every output element sums
// its blocks in ascending k, whatever tile computes it, so the result depends on tiling only through that order
// (against the dp4a chain the difference is the f32 rounding order of the per-block fmas; the chain stripes a lane's
// blocks 32 apart and closes them with a shuffle tree).
//
// The packed kernel has a second form, k_q8p_proj_mma_d, whose per-block scale accumulate is double (the exact integer
// HMMA block sum times the two f32 scales, summed in double and rounded once to f32): the host fp64 dot's arithmetic.
// rows_mm_q8_mma dispatches the dense FFN's two packed projections there, because their router-sensitive chunk path
// measured a top-1 flip in a 32-token generation under the f32 tile's 1e-8-of-L1 rounding (shared 34-byte and
// attention packed stay on the f32 tile and match). One CTA an SM (195 registers), its one-block-at-a-time pipeline
// stages a 32-k block into two alternating shared buffers and loads the next block's raw weight/activation data into
// registers before the current block's HMMA, so the global-load latency overlaps the compute; the conversion and
// store follow. At T = 2418 on ffn_up it goes 3753 -> 3655 us a layer (24.3 -> 25.0 TFLOPS; T = 1024 1638 -> 1593),
// 0 differing floats against the 32+4 tile, and is 1.24x the dp4a chain at T = 1024; the f32 packed tile is 2.0x,
// and the double form's error against the host fp64 dot is 1.1e-9 of L1 (vs dp4a 5.1e-9).
//
// What runs it: src/chonk_rows.cu's rows_mm_q8_mma calls this for a chunk width (T >= kProjMinT = 512) on the shared
// expert's projections, the dense FFN's up/down, and the attention Q/K/V/output projections; the f32 fallback branches
// for n_in > N (kGuMax's wide gu buffer) are untouched because they never call rows_mm. The shape gate requires n_in a
// whole number of 64-value steps (even Q8 block count), otherwise rows_mm's dp4a tile keeps the shape. Decode (T = 1)
// never reaches here: rows_mm_q8_mma requires the chunk width. CHONK_Q8_PROJ_MMA=0 forces the dp4a tile at every
// width; the packed double form is inside the same switch.

#pragma once

#include <cstdint>
#include <cstdlib>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_gdp_proj_mma.cuh"
#include "chonk_q8_pack.cuh"
#include "chonk_rows_mm.cuh"

namespace fnx {
namespace q8proj {

using gdpproj::kPjLD;
using gdpproj::kPjNB;
using gdpproj::kPjRows;
using gdpproj::kPjSR;
using gdpproj::kPjST;
using gdpproj::kPjThreads;
using gdpproj::kPjTok;
using gdpproj::PjSmem;
using gdpproj::PjWords;
using gdpproj::pj_h2;
using gdpproj::pj_hmma;
using gdpproj::pj_hmma0;
using gdpproj::pj_u32;

// ---------------------------------------------------------------- packed 32+4 weight staging

// A k-step's weight qs words as this thread loads them: 16 lanes cover a row's 64 int8 values (two blocks) as 16
// consecutive 4-byte words, two rows a warp, 8 warps -> 16 rows a step, 8 steps -> the 128-row tile. The qs plane is
// 32 bytes a block and the arena aligns a slice to 32, so these are aligned __ldg words, coalesced 64 bytes a row.
__device__ __forceinline__ void qp_load_w(uint32_t (&v)[8], const q8_pack_view & w, int nb, int row0, int n_out,
                                          int kb0, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    const int sel = lane >> 4, p = lane & 15;
    const int rbase = warp * 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gr = row0 + rbase + i * 2 + sel;
        const int grow = gr < n_out ? gr : n_out - 1;
        const uint32_t * src =
                reinterpret_cast<const uint32_t *>(w.qs + (size_t) grow * (size_t) nb * Q8P_QK + (size_t) kb0 * Q8P_QK);
        v[i] = __ldg(src + p);
    }
}

__device__ __forceinline__ void qp_put_w(PjSmem & sm, const uint32_t (&v)[8], const q8_pack_view & w, int nb,
                                         int row0, int n_out, int kb0, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    const int sel = lane >> 4, p = lane & 15;
    const int rbase = warp * 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gr = rbase + i * 2 + sel;
        __half * dst = sm.w + gr * kPjLD + 4 * p;
        *reinterpret_cast<uint32_t *>(dst) = gdpproj::pj_u32(gdpproj::pj_h2(v[i] & 0xffffu));
        *reinterpret_cast<uint32_t *>(dst + 2) = gdpproj::pj_u32(gdpproj::pj_h2(v[i] >> 16));
    }
    // the two scales: thread tid owns row (tid & 127)'s block (tid >> 7) of the step
    const int hf = tid >> 7, rs = tid & 127;
    const int gr = row0 + rs;
    const int grow = gr < n_out ? gr : n_out - 1;
    sm.wd[rs * kPjNB + hf] = __ldg(w.d + (size_t) grow * (size_t) nb + kb0 + hf);
}

// ---------------------------------------------------------------- pipelined dense double-scale tile
//
// The dense FFN's packed projections accumulate each Q8 block's exact HMMA sum times the two block scales in
// double. Its one-block-at-a-time pipeline stages a Q8 block (32 k) into two alternating 40-half-row buffers and
// loads the next block's raw weight/activation data into registers before the current block's HMMA, so the
// global-load latency overlaps the compute; the conversion and shared store follow it, with one barrier a block.
// The arithmetic is unchanged: every output sums its blocks in ascending k with the same double expression.
// Measured (T = 2418, ffn_up on a card): 3753 -> 3655 us (24.3 -> 25.0 TFLOPS); T = 1024 1638 -> 1593 us; 0
// differing floats against the 32+4 tile's per-block order (tools/chonk_q8_proj_test.cu dbl shapes).
constexpr int kQKC = 32;                     // one Q8 block a step
constexpr int kQLD = kQKC + 8;               // 40 halves = 80 B, 16-byte aligned, 20 banks a row
constexpr int kQNBuf = 2;

struct QPipeSmem {
    __half w[kQNBuf][kPjRows * kQLD];
    __half x[kQNBuf][kPjTok * kQLD];
    float wd[kQNBuf][kPjRows];
    float xd[kQNBuf][kPjTok];
};
static_assert(sizeof(QPipeSmem) <= 48u * 1024u, "the pipelined tile fits the static shared limit");

template <bool F16W>
struct QStageRegs {
    uint4 w0, w1;
    uint32_t xa, xc;
    float wds, xds;
};

template <bool F16W>
__device__ __forceinline__ QStageRegs<F16W> qpipe_load(const q8_pack_view & w, const __half * __restrict__ w16,
                                                      const float * __restrict__ d, const q8_1_block * __restrict__ xq,
                                                      int n_in, int nb, int row0, int n_out, int t0, int nt,
                                                      int kb, int tid) {
    QStageRegs<F16W> r{};
    if constexpr (F16W) {
        const int k0 = kb * Q8_0_QK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * kPjThreads;
            const int rr = idx >> 2, kg = idx & 3;
            const int gr = row0 + rr;
            const int grow = gr < n_out ? gr : n_out - 1;
            const uint4 v = __ldg(reinterpret_cast<const uint4 *>(w16 + (size_t) grow * (size_t) n_in + k0 + kg * 8));
            if (i == 0) r.w0 = v;
            else r.w1 = v;
        }
        if (tid < kPjRows) {
            const int gr = row0 + tid;
            const int grow = gr < n_out ? gr : n_out - 1;
            r.wds = __ldg(d + (size_t) grow * (size_t) nb + kb);
        }
    } else {
        const int rr = tid >> 1, piece = tid & 1;
        const int gr = row0 + rr;
        const int grow = gr < n_out ? gr : n_out - 1;
        r.w0 = __ldg(reinterpret_cast<const uint4 *>(w.qs + (size_t) grow * (size_t) nb * Q8P_QK +
                                                      (size_t) kb * Q8P_QK + (size_t) piece * 16));
        if (tid < kPjRows) {
            const int grs = row0 + tid;
            const int grows = grs < n_out ? grs : n_out - 1;
            r.wds = __ldg(w.d + (size_t) grows * (size_t) nb + kb);
        }
    }
    const int warp = tid >> 5, lane = tid & 31;
    const int t = warp * 8 + (lane >> 2);
    const int wsub = lane & 3;
    if (t < nt) {
        const q8_1_block * const b = xq + (size_t) (t0 + t) * (size_t) nb + kb;
        const uint32_t * const q32 = reinterpret_cast<const uint32_t *>(b->qs);
        r.xa = __ldg(q32 + wsub * 2);
        r.xc = __ldg(q32 + wsub * 2 + 1);
    } else {
        r.xa = 0u;
        r.xc = 0u;
    }
    if (tid < kPjTok) r.xds = tid < nt ? __ldg(&(xq + (size_t) (t0 + tid) * (size_t) nb + kb)->d) : 0.0f;
    return r;
}

template <int B, bool F16W>
__device__ __forceinline__ void qpipe_store(QPipeSmem & sm, const QStageRegs<F16W> & r, int tid) {
    if constexpr (F16W) {
        const int idx0 = tid;
        const int rr0 = idx0 >> 2, kg0 = idx0 & 3;
        *reinterpret_cast<uint4 *>(sm.w[B] + rr0 * kQLD + kg0 * 8) = r.w0;
        const int idx1 = tid + kPjThreads;
        const int rr1 = idx1 >> 2, kg1 = idx1 & 3;
        *reinterpret_cast<uint4 *>(sm.w[B] + rr1 * kQLD + kg1 * 8) = r.w1;
    } else {
        const int rr = tid >> 1, piece = tid & 1;
        const uint32_t * const vw = reinterpret_cast<const uint32_t *>(&r.w0);
        uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[2 * i] = gdpproj::pj_u32(gdpproj::pj_h2(vw[i] & 0xffffu));
            h[2 * i + 1] = gdpproj::pj_u32(gdpproj::pj_h2(vw[i] >> 16));
        }
        __half * const dst = sm.w[B] + rr * kQLD + piece * 16;
        *reinterpret_cast<uint4 *>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
        *reinterpret_cast<uint4 *>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
    }
    if (tid < kPjRows) sm.wd[B][tid] = r.wds;
    const int warp = tid >> 5, lane = tid & 31;
    const int t = warp * 8 + (lane >> 2);
    const int wsub = lane & 3;
    uint4 o;
    o.x = gdpproj::pj_u32(gdpproj::pj_h2(r.xa & 0xffffu));
    o.y = gdpproj::pj_u32(gdpproj::pj_h2(r.xa >> 16));
    o.z = gdpproj::pj_u32(gdpproj::pj_h2(r.xc & 0xffffu));
    o.w = gdpproj::pj_u32(gdpproj::pj_h2(r.xc >> 16));
    *reinterpret_cast<uint4 *>(sm.x[B] + t * kQLD + wsub * 8) = o;
    if (tid < kPjTok) sm.xd[B][tid] = r.xds;
}

template <int B>
__device__ __forceinline__ void qpipe_block_d(QPipeSmem & sm, int warp_row0, int warp_tok0, int arow_row,
                                              int bcol_row, double (&acc)[2][2][8], int q, int r0, int cb,
                                              int sw4) {
    const __half * const arow = sm.w[B] + arow_row * kQLD;
    const __half * const bcol = sm.x[B] + bcol_row * kQLD;
    float tmp[2][2][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kk = i * 8;
        uint4 A[2], Bb[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) A[r] = *reinterpret_cast<const uint4 *>(arow + r * 8 * kQLD + kk);
#pragma unroll
        for (int t = 0; t < 2; ++t) Bb[t] = *reinterpret_cast<const uint4 *>(bcol + t * 8 * kQLD + kk);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const bool first = i == 0 && kh == 0;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t a0 = kh ? A[r].z : A[r].x, a1 = kh ? A[r].w : A[r].y;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint32_t b0 = kh ? Bb[t].z : Bb[t].x, b1 = kh ? Bb[t].w : Bb[t].y;
                    if (first)
                        gdpproj::pj_hmma0(tmp[r][t], a0, a1, b0, b1);
                    else
                        gdpproj::pj_hmma(tmp[r][t], a0, a1, b0, b1);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int rbase = (q >> 1) * 16 + r * 8 + r0;
        const double w0 = (double) sm.wd[B][warp_row0 + rbase];
        const double w2 = (double) sm.wd[B][warp_row0 + rbase + 2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int cbase = (q & 1) * 16 + t * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int x = cb + (j & 1) + ((j >> 2) & 1) * 4;
                const double wd = ((j >> 1) & 1) ? w2 : w0;
                const double dx = (double) sm.xd[B][warp_tok0 + cbase + (x ^ sw4)];
                acc[r][t][j] += (double) tmp[r][t][j] * (wd * dx);
            }
        }
    }
}

// ---------------------------------------------------------------- the kernel

// One projection: each CTA computes one 128-row x 64-token tile, with the GDN kernel's super-tile order (row tile
// fastest, then token tile) so a wave's CTAs read their weight and activation tiles through L2.
template <bool F16W>
__global__ __launch_bounds__(kPjThreads, 2) void k_q8p_proj_mma(q8_pack_view w, const __half * __restrict__ w16,
                                                             const q8_1_block * __restrict__ xq,
                                                             float * __restrict__ y, int n_out, int n_in, int n_rows,
                                                             int ystride) {
    __shared__ PjSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % gdpproj::kPjRG, tg = warp / gdpproj::kPjRG;
    const int nb = n_in / Q8_0_QK;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;   // a partial super-tile's spare slots

    const int t0 = tt * kPjTok;
    const int row0 = rt * kPjRows;
    const int nt = min(kPjTok, n_rows - t0);

    // the measured fragment roles (chonk_moe_tiled.cuh, src/moe_mma.cuh), as in chonk_gdp_proj_mma.cuh
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const __half * const arow = sm.w + (warp_row0 + (q >> 1) * 16 + rl) * kPjLD;
    const __half * const bcol = sm.x + (warp_tok0 + (q & 1) * 16 + (rl ^ sw4)) * kPjLD;

    // a short tile's last token group is zeroed: its columns are never written to y, and a zero activation keeps
    // whatever they accumulate finite and out of the real columns' way
    for (int e = tid; e < (kPjTok - nt) * (kPjLD / 8); e += kPjThreads) {
        const int t = nt + e / (kPjLD / 8), o = (e % (kPjLD / 8)) * 8;
        *reinterpret_cast<uint4 *>(sm.x + t * kPjLD + o) = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int t = nt + tid; t < kPjTok; t += kPjThreads) {
        sm.xd[t * kPjNB + 0] = 0.0f;
        sm.xd[t * kPjNB + 1] = 0.0f;
    }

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

    for (int kb0 = 0; kb0 < nb; kb0 += kPjNB) {
        __syncthreads();
        PjWords tx;
        if constexpr (F16W) {
            gdpproj::pj_stage_w16(sm, w16, w.d, n_in, nb, row0, n_out, kb0, tid);
            gdpproj::pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
            gdpproj::pj_put_x(sm, tx, tid);
        } else {
            uint32_t wv[8];
            qp_load_w(wv, w, nb, row0, n_out, kb0, tid);
            gdpproj::pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
            qp_put_w(sm, wv, w, nb, row0, n_out, kb0, tid);
            gdpproj::pj_put_x(sm, tx, tid);
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < kPjNB; ++b)
            gdpproj::pj_block(sm, b, warp_row0, warp_tok0, arow, bcol, acc, tmp, q, r0, cb, sw4);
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

// The chunk width from which the projections dispatch here: the tile is 8 token tiles wide at T = 512 (and a row
// band at the larger widths has enough CTAs to fill the card's SMs); below it the dp4a tile is both the faster of
// the two (measured at T = 64) and keeps a prompt's short tail chunk on the decode path's own row arithmetic.
constexpr int kProjMinT = 512;

// ---------------------------------------------------------------- pipelined kernels

// Packed 32+4 double-scale projection with the pipelined one-block tile (f16 arena or source qs plane).
template <bool F16W>
__global__ __launch_bounds__(kPjThreads, 1) void k_q8p_proj_mma_d(q8_pack_view w, const __half * __restrict__ w16,
                                                                  const q8_1_block * __restrict__ xq,
                                                                  float * __restrict__ y, int n_out, int n_in,
                                                                  int n_rows, int ystride) {
    __shared__ QPipeSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % gdpproj::kPjRG, tg = warp / gdpproj::kPjRG;
    const int nb = n_in / Q8_0_QK;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;
    const int t0 = tt * kPjTok, row0 = rt * kPjRows;
    const int nt = min(kPjTok, n_rows - t0);
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const int arow_row = warp_row0 + (q >> 1) * 16 + rl;
    const int bcol_row = warp_tok0 + (q & 1) * 16 + (rl ^ sw4);

    double acc[2][2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][t][j] = 0.0;

    QStageRegs<F16W> stg = qpipe_load<F16W>(w, w16, w.d, xq, n_in, nb, row0, n_out, t0, nt, 0, tid);
    qpipe_store<0, F16W>(sm, stg, tid);
    __syncthreads();
    for (int kb = 0; kb < nb; kb += 2) {
        stg = qpipe_load<F16W>(w, w16, w.d, xq, n_in, nb, row0, n_out, t0, nt, kb + 1, tid);
        qpipe_block_d<0>(sm, warp_row0, warp_tok0, arow_row, bcol_row, acc, q, r0, cb, sw4);
        qpipe_store<1, F16W>(sm, stg, tid);
        __syncthreads();
        if (kb + 2 < nb) {
            stg = qpipe_load<F16W>(w, w16, w.d, xq, n_in, nb, row0, n_out, t0, nt, kb + 2, tid);
            qpipe_block_d<1>(sm, warp_row0, warp_tok0, arow_row, bcol_row, acc, q, r0, cb, sw4);
            qpipe_store<0, F16W>(sm, stg, tid);
            __syncthreads();
        } else {
            qpipe_block_d<1>(sm, warp_row0, warp_tok0, arow_row, bcol_row, acc, q, r0, cb, sw4);
        }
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
                if (row < n_out && col < n_rows) y[(size_t) col * ystride + row] = (float) acc[r][t][j];
            }
        }
    }
}

// ---------------------------------------------------------------- fused epilogues

// The packed tile with the owner-add epilogue folded into the store: each output is added into y for the rows in
// [own_lo, own_hi) and overwrites it elsewhere (a packed shared-expert down projection on top of its latent up:
// the card's latent slice is the sum, the other card's is zero -- the ownership rules of the cross-card sum,
// without the memset and the separate add).
template <bool F16W>
__global__ __launch_bounds__(kPjThreads, 2) void k_q8p_proj_mma_add(q8_pack_view w,
                                                                   const __half * __restrict__ w16,
                                                                   const q8_1_block * __restrict__ xq,
                                                                   float * __restrict__ y, int n_out, int n_in,
                                                                   int n_rows, int ystride, int own_lo, int own_hi) {
    __shared__ PjSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % gdpproj::kPjRG, tg = warp / gdpproj::kPjRG;
    const int nb = n_in / Q8_0_QK;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;

    const int t0 = tt * kPjTok;
    const int row0 = rt * kPjRows;
    const int nt = min(kPjTok, n_rows - t0);

    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const __half * const arow = sm.w + (warp_row0 + (q >> 1) * 16 + rl) * kPjLD;
    const __half * const bcol = sm.x + (warp_tok0 + (q & 1) * 16 + (rl ^ sw4)) * kPjLD;

    for (int e = tid; e < (kPjTok - nt) * (kPjLD / 8); e += kPjThreads) {
        const int t = nt + e / (kPjLD / 8), o = (e % (kPjLD / 8)) * 8;
        *reinterpret_cast<uint4 *>(sm.x + t * kPjLD + o) = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int t = nt + tid; t < kPjTok; t += kPjThreads) {
        sm.xd[t * kPjNB + 0] = 0.0f;
        sm.xd[t * kPjNB + 1] = 0.0f;
    }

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

    for (int kb0 = 0; kb0 < nb; kb0 += kPjNB) {
        __syncthreads();
        PjWords tx;
        if constexpr (F16W) {
            gdpproj::pj_stage_w16(sm, w16, w.d, n_in, nb, row0, n_out, kb0, tid);
            gdpproj::pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
            gdpproj::pj_put_x(sm, tx, tid);
        } else {
            uint32_t wv[8];
            qp_load_w(wv, w, nb, row0, n_out, kb0, tid);
            gdpproj::pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
            qp_put_w(sm, wv, w, nb, row0, n_out, kb0, tid);
            gdpproj::pj_put_x(sm, tx, tid);
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < kPjNB; ++b)
            gdpproj::pj_block(sm, b, warp_row0, warp_tok0, arow, bcol, acc, tmp, q, r0, cb, sw4);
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
                if (row < n_out && col < n_rows) {
                    float * const p = &y[(size_t) col * ystride + row];
                    *p = (row >= own_lo && row < own_hi) ? *p + acc[r][t][j] : acc[r][t][j];
                }
            }
        }
    }
}


// The 34-byte-row twin of EP 1: the shared expert's down projection reads the GDN tile's ggml-block weight layout, so
// its owner-add epilogue runs on the same kernel k_gdp_proj_mma is (one descriptor, pj_load_w/pj_put_w's 2-byte word
// map). It adds into y for the row slice [own_lo, own_hi) and overwrites elsewhere, bitwise the memset + down +
// rows_add sequence.
template <int EP, bool F16W>
__global__ __launch_bounds__(kPjThreads, 2) void k_q8_proj_mma_ep34(const q8_0_block * __restrict__ w,
                                                                    const __half * __restrict__ w16,
                                                                    const float * __restrict__ d16,
                                                                    const q8_1_block * __restrict__ xq,
                                                                    float * __restrict__ y, int n_out, int n_in,
                                                                    int n_rows, int ystride, int own_lo,
                                                                    int own_hi) {
    __shared__ PjSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % gdpproj::kPjRG, tg = warp / gdpproj::kPjRG;
    const int nb = n_in / Q8_0_QK;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;

    const int t0 = tt * kPjTok, row0 = rt * kPjRows;
    const int nt = min(kPjTok, n_rows - t0);
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const __half * const arow = sm.w + (warp_row0 + (q >> 1) * 16 + rl) * kPjLD;
    const __half * const bcol = sm.x + (warp_tok0 + (q & 1) * 16 + (rl ^ sw4)) * kPjLD;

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

    for (int kb0 = 0; kb0 < nb; kb0 += kPjNB) {
        __syncthreads();
        gdpproj::PjWords t;
        if constexpr (F16W) {
            gdpproj::pj_stage_w16(sm, w16, d16, n_in, nb, row0, n_out, kb0, tid);
        } else {
            gdpproj::pj_load_w(t, w, nb, row0, n_out, kb0, tid);
            gdpproj::pj_put_w(sm, t, tid);
        }
        gdpproj::pj_load_x(t, xq, nb, t0, nt, kb0, tid);
        gdpproj::pj_put_x(sm, t, tid);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < kPjNB; ++b)
            gdpproj::pj_block(sm, b, warp_row0, warp_tok0, arow, bcol, acc, tmp, q, r0, cb, sw4);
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
                if (row < n_out && col < n_rows) {
                    float * const p = &y[(size_t) col * ystride + row];
                    *p = (row >= own_lo && row < own_hi) ? *p + acc[r][t][j] : acc[r][t][j];
                }
            }
        }
    }
}

// The 34-byte word map when the slice and its row stride are 4-byte aligned: one 32-bit load a word instead of
// pj_ld32's two 16-bit loads (the arena is 2-byte aligned in general, but the shared expert's slices land on 16-byte
// boundaries and their even-block rows are 4-byte strides; the launcher checks the pointer and keeps the general
// gdp_proj_mma path otherwise). The values are pj_load_w's: same words, same pj_put_w scales.
__device__ __forceinline__ void pj_load_w_al(gdpproj::PjWords & r, const q8_0_block * __restrict__ w, int nb,
                                             int row0, int n_out, int kb0, int tid) {
    const uint32_t * const wbase = (const uint32_t *) (const void *) w;
    const int rw = (nb / kPjNB) * gdpproj::kPjWordR;
    const int bw = (kb0 / kPjNB) * gdpproj::kPjWordR;
    const int warp = tid >> 5, lane = tid & 31;
    const int sel = lane >> 4, p = lane & 15;
    const int wi = p + 1 + (p >= 7);
    const int rbase = warp * 16;
    const bool mid = p < 15;
    const int hf = tid >> 7, rs = tid & 127;
    const int grows = row0 + rs < n_out ? row0 + rs : n_out - 1;
    r.ws = __ldg(wbase + (size_t) grows * rw + bw + (hf ? 8 : 0));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gr = row0 + rbase + i * 2 + sel;
        const int grow = gr < n_out ? gr : n_out - 1;
        r.wv[i] = mid ? __ldg(wbase + (size_t) grow * rw + bw + wi) : 0u;
    }
}

template <int EP, bool F16W>
__global__ __launch_bounds__(kPjThreads, 2) void k_q8_proj_mma_34a(const q8_0_block * __restrict__ w,
                                                                    const __half * __restrict__ w16,
                                                                    const float * __restrict__ d16,
                                                                    const q8_1_block * __restrict__ xq,
                                                                    float * __restrict__ y, int n_out, int n_in,
                                                                    int n_rows, int ystride, int own_lo,
                                                                    int own_hi) {
    __shared__ PjSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % gdpproj::kPjRG, tg = warp / gdpproj::kPjRG;
    const int nb = n_in / Q8_0_QK;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;

    const int t0 = tt * kPjTok, row0 = rt * kPjRows;
    const int nt = min(kPjTok, n_rows - t0);
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const __half * const arow = sm.w + (warp_row0 + (q >> 1) * 16 + rl) * kPjLD;
    const __half * const bcol = sm.x + (warp_tok0 + (q & 1) * 16 + (rl ^ sw4)) * kPjLD;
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
    for (int kb0 = 0; kb0 < nb; kb0 += kPjNB) {
        __syncthreads();
        gdpproj::PjWords t;
        if constexpr (F16W) {
            gdpproj::pj_stage_w16(sm, w16, d16, n_in, nb, row0, n_out, kb0, tid);
        } else {
            pj_load_w_al(t, w, nb, row0, n_out, kb0, tid);
            gdpproj::pj_put_w(sm, t, tid);
        }
        gdpproj::pj_load_x(t, xq, nb, t0, nt, kb0, tid);
        gdpproj::pj_put_x(sm, t, tid);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < kPjNB; ++b)
            gdpproj::pj_block(sm, b, warp_row0, warp_tok0, arow, bcol, acc, tmp, q, r0, cb, sw4);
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
                if (row < n_out && col < n_rows) {
                    if constexpr (EP == 1) {
                        float * const p = &y[(size_t) col * ystride + row];
                        *p = (row >= own_lo && row < own_hi) ? *p + acc[r][t][j] : acc[r][t][j];
                    } else {
                        y[(size_t) col * ystride + row] = acc[r][t][j];
                    }
                }
            }
        }
    }
}

inline bool q8_proj_mma_aligned(const q8_0_block * w) {
    return (((uintptr_t) w) & 3u) == 0;
}

inline void q8_proj_mma_add_owner(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                                  int n_rows, int ystride, int own_lo, int own_hi, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    if (const projf16::Slice * v = projf16::find(w)) {
        k_q8_proj_mma_34a<1, true><<<grid, kPjThreads, 0, stream>>>(w, v->w, v->d, xq, y, n_out, n_in, n_rows, ystride,
                                                                    own_lo, own_hi);
    } else if (q8_proj_mma_aligned(w))
        k_q8_proj_mma_34a<1, false><<<grid, kPjThreads, 0, stream>>>(w, nullptr, nullptr, xq, y, n_out, n_in, n_rows,
                                                                     ystride, own_lo, own_hi);
    else
        k_q8_proj_mma_ep34<1, false><<<grid, kPjThreads, 0, stream>>>(w, nullptr, nullptr, xq, y, n_out, n_in, n_rows,
                                                                      ystride, own_lo, own_hi);
}

inline void q8p_proj_mma_add_owner(const q8_pack_view & w, const q8_1_block * xq, float * y, int n_out, int n_in,
                                   int n_rows, int ystride, int own_lo, int own_hi,
                                   cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    if (const projf16::Slice * v = projf16::find(w.qs))
        k_q8p_proj_mma_add<true><<<grid, kPjThreads, 0, stream>>>(w, v->w, xq, y, n_out, n_in, n_rows, ystride, own_lo,
                                                                  own_hi);
    else
        k_q8p_proj_mma_add<false><<<grid, kPjThreads, 0, stream>>>(w, nullptr, xq, y, n_out, n_in, n_rows, ystride,
                                                                   own_lo, own_hi);
}

// ---------------------------------------------------------------- fused shared-expert elementwise

// sqrelu(clamp) then q8_1 quantization in one pass over a strided f32 row buffer: the shared expert's up projection
// writes f32 gu, and its down projection's activation is q8_1 of sqrelu(gu). The two kernels it replaces (rows_sqrelu
// writing gu in place, then rows_q8_quant reading it) touched three times the gu rows this reads once and quantizes
// from registers; the block's eight-lane max, scale, rintf and clamp are rows_q8_quant_kernel's own (same bitwise
// q8_1 blocks).
constexpr int kShQLanesPerBlock = 8;
constexpr int kShQBlocksPerWarp = 4;
constexpr int kShQSlots = 2;
constexpr int kShQWarps = 8;
constexpr int kShQBlocksPerCta = kShQWarps * kShQBlocksPerWarp * kShQSlots;

__global__ __launch_bounds__(kShQWarps * 32) void k_q8p_sqrelu_quant(const float * __restrict__ x,
                                                                     q8_1_block * __restrict__ xq, int n,
                                                                     int xstride, int64_t total) {
    const int nb = n / Q8_0_QK;
    const int lane = threadIdx.x & 31;
    const int g = lane & (kShQLanesPerBlock - 1);
    const int s = lane / kShQLanesPerBlock;
    const int warp = (int) (threadIdx.x >> 5);
    const int nwarps = (int) (blockDim.x >> 5) * gridDim.x;
    int64_t base = ((int64_t) blockIdx.x * (blockDim.x >> 5) + warp) * (kShQBlocksPerWarp * kShQSlots);
    for (; base < total; base += (int64_t) nwarps * (kShQBlocksPerWarp * kShQSlots)) {
        int64_t p[kShQSlots];
        float4 v[kShQSlots];
        bool ok[kShQSlots];
#pragma unroll
        for (int h = 0; h < kShQSlots; ++h) {
            p[h] = base + h * kShQBlocksPerWarp + s;
            ok[h] = p[h] < total;
            if (ok[h]) {
                const int64_t t = p[h] / nb;
                const int b = (int) (p[h] - t * nb);
                const float4 r = __ldcs(reinterpret_cast<const float4 *>(x + t * xstride + b * 32 + g * 4));
                v[h] = make_float4(elem_sqrelu_clamp(r.x), elem_sqrelu_clamp(r.y), elem_sqrelu_clamp(r.z),
                                   elem_sqrelu_clamp(r.w));
            }
        }
#pragma unroll
        for (int h = 0; h < kShQSlots; ++h) {
            if (!ok[h]) continue;
            const float4 vv = v[h];
            float m = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
#pragma unroll
            for (int off = 1; off < kShQLanesPerBlock; off <<= 1)
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            const float d = m / 127.0f;
            q8_1_block & o = xq[p[h]];
            if (g == 0) o.d = d == 0.0f ? 1.0f : d;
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
    }
}

inline void rows_sqrelu_q8_quant(const float * x, int xstride, q8_1_block * xq, int n, int n_rows,
                                 cudaStream_t stream = nullptr) {
    const int nb = n / Q8_0_QK;
    if (nb <= 0 || n_rows <= 0) return;
    const int64_t total = (int64_t) nb * n_rows;
    const int64_t ctas = (total + kShQBlocksPerCta - 1) / kShQBlocksPerCta;
    k_q8p_sqrelu_quant<<<(unsigned) ctas, kShQWarps * 32, 0, stream>>>(x, xq, n, xstride, total);
}

// The shared expert's latent norm and quantization in one launch: rows_rms_norm_kernel's double square sum and
// reduction tree over the LAT values of each strided chunk row, then rows_q8_quant_kernel's eight-lane q8_1 block
// quantization of the normalized values straight from the same row (no intermediate normalized row in memory).
// Bitwise the same sum, scale, normalized values and q8_1 blocks as the two kernels it replaces.
__global__ void k_q8p_rmsnorm_quant(const float * __restrict__ x, int xstride, const float * __restrict__ w,
                                   q8_1_block * __restrict__ xq, int n, float eps) {
    const float * const xr = x + (size_t) blockIdx.y * xstride;
    const int tid = (int) threadIdx.x;
    double s = 0.0;
    for (int i = tid; i < n; i += 256) {
        const double v = (double) xr[i];
        s += v * v;
    }
    __shared__ double red[32];
    const int lane = tid & 31;
    const int wid = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) red[wid] = s;
    __syncthreads();
    if (tid < 32) {
        const int nwarp = 8;
        double v = tid < nwarp ? red[tid] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float mean = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    const int nb = n / Q8_0_QK;
    const int g = tid & 7;               // which four of a block's 32
    const int b = tid >> 3;              // this thread group's block
    const bool live = b < nb;
    float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), wv = xv;
    if (live) {
        xv = __ldcs(reinterpret_cast<const float4 *>(xr + b * 32 + g * 4));
        wv = __ldg(reinterpret_cast<const float4 *>(w + b * 32 + g * 4));
    }
    const float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y, (xv.z * scale) * wv.z,
                                 (xv.w * scale) * wv.w);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (!live) return;
    const float d = m / 127.0f;
    q8_1_block & o = xq[(size_t) blockIdx.y * (size_t) nb + b];
    if (g == 0) o.d = d == 0.0f ? 1.0f : d;
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    int q0 = (int) rintf(v.x * inv);
    int q1 = (int) rintf(v.y * inv);
    int q2 = (int) rintf(v.z * inv);
    int q3 = (int) rintf(v.w * inv);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    const uint32_t packed = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                            ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    __stcs(reinterpret_cast<uint32_t *>(o.qs + g * 4), packed);
}

inline bool rows_rmsnorm_quant_shape(int n) { return n > 0 && (n % Q8_0_QK) == 0 && (n / Q8_0_QK) <= 32; }

inline void rows_rmsnorm_quant(const float * x, int xstride, const float * w, q8_1_block * xq, int n, int n_rows,
                               float eps, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    k_q8p_rmsnorm_quant<<<dim3(1, n_rows), 256, 0, stream>>>(x, xstride, w, xq, n, eps);
}

// CHONK_Q8_PROJ_FUSE=0 keeps the separate elementwise/quant kernels and the memset+add down pass.
inline bool q8p_proj_fuse_on() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_Q8_PROJ_FUSE");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

// ---------------------------------------------------------------- launchers

// The shapes the packed tile covers: that width and a whole number of two-block k-steps (an even Q8 block count).
inline bool q8p_proj_mma_shape(int n_in, int n_rows) {
    return n_rows >= kProjMinT && n_in > 0 && (n_in % (kPjNB * Q8_0_QK)) == 0;
}

inline void q8p_proj_mma(const q8_pack_view & w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                         int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    if (const projf16::Slice * v = projf16::find(w.qs))
        k_q8p_proj_mma<true><<<grid, kPjThreads, 0, stream>>>(w, v->w, xq, y, n_out, n_in, n_rows, ystride);
    else
        k_q8p_proj_mma<false><<<grid, kPjThreads, 0, stream>>>(w, nullptr, xq, y, n_out, n_in, n_rows, ystride);
}

inline void q8p_proj_mma_d(const q8_pack_view & w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                           int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    if (const projf16::Slice * v = projf16::find(w.qs))
        k_q8p_proj_mma_d<true><<<grid, kPjThreads, 0, stream>>>(w, v->w, xq, y, n_out, n_in, n_rows, ystride);
    else
        k_q8p_proj_mma_d<false><<<grid, kPjThreads, 0, stream>>>(w, nullptr, xq, y, n_out, n_in, n_rows, ystride);
}

// One 34-byte Q8_0 projection is the GDN tile's descriptor launch with a one-entry set: arbitrary n_out and ystride,
// the same shape gate (a whole number of 128-value pairs of two-block steps).
inline bool q8_proj_mma_shape(int n_in, int n_rows) {
    return n_rows >= kProjMinT && gdpproj::gdp_proj_mma_shape(n_in, n_rows, 1);
}

inline void q8_proj_mma(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                        int ystride, cudaStream_t stream = nullptr) {
    const projf16::Slice * v = projf16::find(w);
    if (v != nullptr || q8_proj_mma_aligned(w)) {
        if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
        const int n_rt = (n_out + kPjRows - 1) / kPjRows;
        const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
        const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
        const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
        const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
        if (v != nullptr)
            k_q8_proj_mma_34a<0, true><<<grid, kPjThreads, 0, stream>>>(w, v->w, v->d, xq, y, n_out, n_in, n_rows,
                                                                        ystride, 0, 0);
        else
            k_q8_proj_mma_34a<0, false><<<grid, kPjThreads, 0, stream>>>(w, nullptr, nullptr, xq, y, n_out, n_in,
                                                                         n_rows, ystride, 0, 0);
        return;
    }
    gdpproj::GdpProjDesc d{w, y, n_out, ystride};
    gdpproj::gdp_proj_mma(&d, 1, xq, n_in, n_rows, stream);
}

// CHONK_Q8_PROJ_MMA=0 keeps the dp4a tile at every width.
inline bool q8_proj_mma_on() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_Q8_PROJ_MMA");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

}  // namespace q8proj
}  // namespace fnx
