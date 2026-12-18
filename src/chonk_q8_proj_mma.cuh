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
// attention packed stay on the f32 tile and match). One CTA an SM at 255 registers, it measures 1.24x the dp4a chain
// at T = 1024 on ffn_up; the f32 packed tile is 2.0x, and the double form's error against the host fp64 dot is
// 1.1e-9 of L1 (vs dp4a 5.1e-9).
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

// One Q8 block of a warp's 32-row x 32-token corner with a double running sum: the exact integer block sum through
// HMMA.884, then the block's scale products accumulated in double (the host fp64 dot's arithmetic). Used by the dense
// FFN projections, whose router-sensitive chunk path measured a top-1 flip under the f32 tile's rounding.
__device__ __forceinline__ void qp_block_d(PjSmem & sm, int blk, int warp_row0, int warp_tok0, const __half * arow,
                                           const __half * bcol, double (&acc)[2][2][8], int q, int r0, int cb,
                                           int sw4) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float tmp[2][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kk = blk * 32 + i * 8;
            const uint4 A = *reinterpret_cast<const uint4 *>(arow + r * 8 * kPjLD + kk);
            uint4 B[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) B[t] = *reinterpret_cast<const uint4 *>(bcol + t * 8 * kPjLD + kk);
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const bool first = i == 0 && kh == 0;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    if (first)
                        gdpproj::pj_hmma0(tmp[t], kh ? A.z : A.x, kh ? A.w : A.y, kh ? B[t].z : B[t].x,
                                           kh ? B[t].w : B[t].y);
                    else
                        gdpproj::pj_hmma(tmp[t], kh ? A.z : A.x, kh ? A.w : A.y, kh ? B[t].z : B[t].x,
                                          kh ? B[t].w : B[t].y);
                }
            }
        }
        const int rbase = (q >> 1) * 16 + r * 8 + r0;
        const double w0 = (double) sm.wd[(warp_row0 + rbase) * kPjNB + blk];
        const double w2 = (double) sm.wd[(warp_row0 + rbase + 2) * kPjNB + blk];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int cbase = (q & 1) * 16 + t * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int x = cb + (j & 1) + ((j >> 2) & 1) * 4;
                const double wd = ((j >> 1) & 1) ? w2 : w0;
                const double dx = (double) sm.xd[(warp_tok0 + cbase + (x ^ sw4)) * kPjNB + blk];
                acc[r][t][j] += (double) tmp[t][j] * (wd * dx);
            }
        }
    }
}

// ---------------------------------------------------------------- the kernel

// One projection: each CTA computes one 128-row x 64-token tile, with the GDN kernel's super-tile order (row tile
// fastest, then token tile) so a wave's CTAs read their weight and activation tiles through L2.
__global__ __launch_bounds__(kPjThreads, 2) void k_q8p_proj_mma(q8_pack_view w, const q8_1_block * __restrict__ xq,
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
        uint32_t wv[8];
        qp_load_w(wv, w, nb, row0, n_out, kb0, tid);
        PjWords tx;
        gdpproj::pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
        qp_put_w(sm, wv, w, nb, row0, n_out, kb0, tid);
        gdpproj::pj_put_x(sm, tx, tid);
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

// The same tile with the per-block scale accumulate in double (one CTA an SM at 255 registers): the host fp64 dot's
// arithmetic, for the dense FFN projections where the router-sensitive row path wants that rounding class.
__global__ __launch_bounds__(kPjThreads, 1) void k_q8p_proj_mma_d(q8_pack_view w, const q8_1_block * __restrict__ xq,
                                                               float * __restrict__ y, int n_out, int n_in,
                                                               int n_rows, int ystride) {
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

    double acc[2][2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][t][j] = 0.0;

    for (int kb0 = 0; kb0 < nb; kb0 += kPjNB) {
        __syncthreads();
        uint32_t wv[8];
        qp_load_w(wv, w, nb, row0, n_out, kb0, tid);
        PjWords tx;
        gdpproj::pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
        qp_put_w(sm, wv, w, nb, row0, n_out, kb0, tid);
        gdpproj::pj_put_x(sm, tx, tid);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < kPjNB; ++b)
            qp_block_d(sm, b, warp_row0, warp_tok0, arow, bcol, acc, q, r0, cb, sw4);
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

// ---------------------------------------------------------------- launchers

// The chunk width from which the projections dispatch here. The tile is 8 token tiles wide at T = 512 (and a row
// band at the larger widths has enough CTAs to fill the card's SMs); below it the dp4a tile is both the faster of the
// two (measured at T = 64) and keeps a prompt's short tail chunk on the decode path's own row arithmetic.
constexpr int kProjMinT = 512;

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
    k_q8p_proj_mma<<<grid, kPjThreads, 0, stream>>>(w, xq, y, n_out, n_in, n_rows, ystride);
}

inline void q8p_proj_mma_d(const q8_pack_view & w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                           int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const int n_rt = (n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    k_q8p_proj_mma_d<<<grid, kPjThreads, 0, stream>>>(w, xq, y, n_out, n_in, n_rows, ystride);
}

// One 34-byte Q8_0 projection is the GDN tile's descriptor launch with a one-entry set: arbitrary n_out and ystride,
// the same shape gate (a whole number of 128-value pairs of two-block steps).
inline bool q8_proj_mma_shape(int n_in, int n_rows) {
    return n_rows >= kProjMinT && gdpproj::gdp_proj_mma_shape(n_in, n_rows, 1);
}

inline void q8_proj_mma(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                        int ystride, cudaStream_t stream = nullptr) {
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
