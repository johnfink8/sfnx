// Wide-chunk MXFP4 MoE for the batched prompt pass: one CTA per distinct expert in a T-row chunk's routing, staging
// that expert's whole activation tile once and running its full row range as a single grouped GEMM.
//
// chonk_rows_moe.cuh is the T = 16 shape of this idea: the same histogram, the same per-row arithmetic, but a CTA per
// *row tile* per expert and a 1-4 activation tile, so an expert whose pair count exceeds the tile is read once per
// tile. That is right at T = 16 (160 pairs on ~137 experts, ~1.2 pairs an expert) and wrong by an order of magnitude
// at T = 64..256, where 640-2560 pairs land 1.25-5.0 deep on 364-508 experts: the weight blocks would be re-read
// per tile even though a CTA could hold every activation of its expert.
//
// So this header keeps the histogram (rows_moe::moe_rows_hist: one CTA, device ids in place, no memset, no D2H) and
// changes the grid:
//
//   * grid.x is a row-tile *stride*, not a row tile: CTA x walks row tiles x, x + rt, x + 2rt, ... of the expert, so
//     `rt` CTAs share one expert and the activation tile is staged once per CTA (its own rows' copy), not once per
//     row tile. rt = 16 wherever the union is 137-362 experts wide (T <= 64) and 8 above that: the rate is made of
//     occupancy here, and the measured sweep puts the knee there (T = 64, up: rt 4 254, rt 8 266, rt 16 272 GB/s,
//     rt 32 276 and 32 row tiles to the CTA; down: 453, 466, 469, 443).
//   * grid.z = n_pairs, gated on the device's n_jobs (a graph captured at one T stays valid), as before.
//   * the activation tile is MT pairs wide (MT = 4), and every weight block decoded in an iteration feeds all MT
//     activations and RPW rows before the next block is touched. MT is the weight re-read factor's only knob
//     (ceil(job_n / MT) passes an expert) but widening it costs occupancy and occupancy is what the rate is: at
//     T = 256 mt8 reads 34 % fewer bytes and runs 6975 us against mt4's 6812, because the down shape's mt8 tile is
//     33 KB of shared (one CTA an SM) against mt4's 17 KB (two).
//
// The arithmetic is moe_row_packed's, expression for expression: lane L owns blocks L, L + 32, ... of each of its
// warp's rows, the block's 32 products are the same 16 __hfma2 into the same four f16 chains in the same eight steps,
// the chains close with the same f32 parenthesization and the same fmaf(s, scale, acc), and the row's partials close
// with the same five-step __shfl_down tree. The down pass closes with moe_down_mix_kernel's last-ticket mix, walking
// the pairs in each token's k order through pair_slot. Only which CTA runs which rows and how many activations one
// weight-block read serves change, so every output float is the fused path's bit for bit (tools/chonk_moe_chunk_test.cu
// checks T = 16, 32, 64, 128, 256 against the T x moe_fused loop on blk.10's real experts: zero diffs, max abs 0).
//
// Cost model, per layer and per card, an expert's up slice being 2048 x 768 and its down slice 768 x 2048 (1.671 MB
// of MXFP4 for the pair), n_pairs = T * 10:
//   bytes = (up + down) x sum over experts ceil(job_n / MT)      -> one read an expert while job_n <= MT
//   while the T x moe_fused loop reads 1.671 MB x n_pairs and chonk_rows_moe.cuh's tiles read
//   sum ceil(job_n / RMAX).
//
// Measured (GPU1, blk.10's real MXFP4 experts in the plan's card slice, 10 distinct of 512 experts a row as the router
// picks them, per layer and card, min of five blocks; tools/chonk_moe_chunk_test.cu, mt4 rpw2 w8, rt above):
//
//   T    pairs  experts   loop us   loop MB   chunk us   chunk MB   GB/s   loop/chunk
//   16     160      137     681.5     267.4      545.5      229.0    420        1.25x
//   32     320      235    1268.2     534.8     1019.4      392.7    385        1.24x
//   64     640      362    2496.3    1069.5     1876.1      610.0    325        1.33x
//   128   1280      471    4979.4    2139.1     3657.0      875.7    239        1.36x
//   256   2560      511    9963.3    4278.2     6816.6     1397.1    205        1.46x
//
//   (the loop holds 430 GB/s at every T; the union's rate falls with T because its passes per expert and its staged
//   tile both grow, while its bytes fall faster: 66 % fewer bytes at T = 64, 67 % at T = 256.) The split at T = 64 is
//   up 1122.6 us (272 GB/s), down 670.9 us (455 GB/s), hist 5 us, mix 77 us. The up pass is the weaker of the two and
//   structurally so: its rows are 24 blocks wide, so 8 of 32 lanes idle in every block iteration and no other lane
//   assignment keeps moe_row_packed's shuffle tree. The mix used to cost 559 us at T = 64 and ~1.5 ms at T = 256 with
//   one thread per output row walking 10 T dependent volatile loads; it is now one thread per (row, token).
//
// For a 2048-token prompt (28 layers, the cards in parallel) the expert term is 2.44 s today and 1.68 s at T = 64 /
// 1.64 s at T = 128 / 1.53 s at T = 256; against the measured 12.10 s serve baseline (2418 tokens at 199 tok/s) the
// T = 64 chunk projects 213 tok/s.
//
// Env: CHONK_MOE_CHUNK=1 turns the union on at the call site (the patch on src/chonk_rows.cu in /tmp/patches); the
// tuning knobs CHONK_MOE_CHUNK_MT / _RPW / _RT / _WARPS select the template instance, all defaulted to the shape the
// test measured best.

#pragma once

#include <cstdint>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_mxfp4_pack.cuh"
#include "chonk_rows_moe.cuh"

namespace fnx {
namespace moe_chunk {

using rows_moe::kHistHead;
using rows_moe::hist_ints;
using rows_moe::hist_smem;
using rows_moe::moe_rows_hist;

constexpr size_t union_gu_floats(int n_ff, int n_pairs) { return (size_t) n_ff * (size_t) n_pairs; }

constexpr size_t union_y_floats(int lat, int n_pairs) { return (size_t) lat * (size_t) n_pairs; }

// ------------------------------------------------------------------ the row

// One block's 32 products against the staged activation in registers, added to acc. Identical to moe_block_dot
// (chonk_moe_fused.cuh) with the 16 half2 activation words lifted into `xv` by the caller: the same 16 __hfma2 into
// the same four chains in the same eight steps, the same f32 chain sum, the same fmaf(s, scale, acc).
__device__ __forceinline__ float chunk_block_dot(const moe_blk17 & b, const __half2 * __restrict__ xv, float acc) {
    const uint4 c = b.c;
    __half2 w[16];
    mxfp4p_decode8(c.x, w[0], w[1], w[2], w[3]);
    mxfp4p_decode8(c.y, w[4], w[5], w[6], w[7]);
    mxfp4p_decode8(c.z, w[8], w[9], w[10], w[11]);
    mxfp4p_decode8(c.w, w[12], w[13], w[14], w[15]);
    const __half2 zero = __floats2half2_rn(0.0f, 0.0f);
    __half2 h0 = zero, h1 = zero, h2 = zero, h3 = zero;
    h0 = __hfma2(w[0], xv[0], h0);
    h1 = __hfma2(w[1], xv[1], h1);
    h2 = __hfma2(w[4], xv[2], h2);
    h3 = __hfma2(w[5], xv[3], h3);
    h0 = __hfma2(w[8], xv[4], h0);
    h1 = __hfma2(w[9], xv[5], h1);
    h2 = __hfma2(w[12], xv[6], h2);
    h3 = __hfma2(w[13], xv[7], h3);
    h0 = __hfma2(w[2], xv[8], h0);
    h1 = __hfma2(w[3], xv[9], h1);
    h2 = __hfma2(w[6], xv[10], h2);
    h3 = __hfma2(w[7], xv[11], h3);
    h0 = __hfma2(w[10], xv[12], h0);
    h1 = __hfma2(w[11], xv[13], h1);
    h2 = __hfma2(w[14], xv[14], h2);
    h3 = __hfma2(w[15], xv[15], h3);
    const float s = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                    ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
    return fmaf(s, b.sc, acc);
}

// The staged activation's 16 half2 for block kb of one pair's row: xs[p * stride + kb], the layout moe_stage_half2
// writes, `r * stage` selecting the pair.
__device__ __forceinline__ void chunk_xv(const __half2 * __restrict__ xs, int stride, int kb,
                                        __half2 * __restrict__ xv) {
#pragma unroll
    for (int p = 0; p < 16; ++p) xv[p] = xs[p * stride + kb];
}

// Stage R rows of n_in floats (row r at x + r * x_row_stride) into xs[r * stage + ...], the moe_stage_half2 layout.
// Unlike moe_stage_half2 this does not sync per row: a tile is one barrier, and the caller syncs once.
__device__ __forceinline__ void chunk_stage_rows(__half2 * __restrict__ xs, const float * __restrict__ x, int n_in,
                                                 int64_t x_row_stride, int stride, int stage, int R) {
    const int n4 = n_in >> 2;
    for (int r = 0; r < R; ++r) {
        const float4 * x4 = (const float4 *) (x + (int64_t) r * x_row_stride);
        __half2 * const xsr = xs + r * stage;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const int kb = i >> 3;      // 8 float4 per 32-value block
            const int p = 2 * (i & 7);  // half2 p holds elements 2p, 2p + 1
            xsr[p * stride + kb] = __floats2half2_rn(v.x, v.y);
            xsr[(p + 1) * stride + kb] = __floats2half2_rn(v.z, v.w);
        }
    }
}

// gu[slot * n_ff + row] = sqrelu(clamp(W_up[ent[z]] x)), one CTA per (expert, row-tile stride x), the expert's pairs
// MT at a time (one weight-block read per MT activations) and RPW rows per warp.
template <int MT, int RPW, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_chunk_up_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ hist, int n_pairs,
        const float * __restrict__ x, int lat, int topk, float * __restrict__ gu, int n_ff,
        int * __restrict__ tickets, int n_tickets, int rt) {
    extern __shared__ __half2 xs[];
    const int * n_jobs = hist;
    const int * ent = hist + kHistHead;
    const int * job_n = ent + n_pairs;
    const int * job_b = job_n + n_pairs;
    const int * pair_t = job_b + n_pairs;

    const int z = blockIdx.z;
    if (blockIdx.x == 0 && z == 0) {
        for (int i = threadIdx.x; i < n_tickets; i += blockDim.x) tickets[i] = 0;
    }
    if (z >= *n_jobs) return;

    const int nb = lat >> 5;
    const int stride = nb + 1;
    const int stage = (MXFP4_QK / 2) * stride;
    const int e = ent[z], np = job_n[z], base = job_b[z];
    const uint8_t * ew = w + (int64_t) e * w_stride;
    const int64_t rowb = (int64_t) nb * (int64_t) sizeof(mxfp4_block);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = WARPS * RPW;                  // rows a CTA covers a pass
    const int ntile = (n_ff + per - 1) / per;     // the expert's row tiles

    for (int p0 = 0; p0 < np; p0 += MT) {
        const int R = (np - p0 < MT) ? np - p0 : MT;
        // the pairs' activation rows, staged once for this tile
        for (int r = 0; r < R; ++r) {
            const int64_t row = (int64_t) (pair_t[base + p0 + r] / topk);
            chunk_stage_rows(xs + r * stage, x + row * lat, lat, 0, stride, stage, 1);
        }
        __syncthreads();

        for (int tile = blockIdx.x; tile < ntile; tile += rt) {
            const int row0 = tile * per + warp * RPW;
            float acc[RPW][MT];
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
#pragma unroll
                for (int r = 0; r < MT; ++r) acc[a][r] = 0.0f;
            }

            for (int kb = lane; kb < nb; kb += 32) {
                moe_blk17 b[RPW];
#pragma unroll
                for (int a = 0; a < RPW; ++a) {
                    const int row = row0 + a;
                    if (row < n_ff) {
                        b[a] = moe_load_block(ew + (int64_t) row * rowb + (int64_t) kb * sizeof(mxfp4_block));
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    __half2 xv[16];
                    chunk_xv(xs + r * stage, stride, kb, xv);
#pragma unroll
                    for (int a = 0; a < RPW; ++a) {
                        if (row0 + a >= n_ff) continue;
                        acc[a][r] = chunk_block_dot(b[a], xv, acc[a][r]);
                    }
                }
            }

#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                if (row0 + a >= n_ff) continue;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float v = acc[a][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0) gu[(size_t) (base + p0 + r) * n_ff + row0 + a] = elem_sqrelu_clamp(v);
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }
}

// y[slot * lat + row] = W_down[ent[z]] gu[slot], one CTA per (expert, row-tile stride x), the pairs MT at a time, then
// the row group's last CTA mixes the chunk's pairs into accum[t * accum_stride + rr] in each token's k order --
// moe_down_mix_kernel's last-ticket mix with kk mapped through pair_slot.
template <int MT, int RPW, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_chunk_down_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ hist, int n_pairs,
        const float * __restrict__ gu, int n_ff, const float * __restrict__ wts, float * __restrict__ y,
        float * __restrict__ accum, int accum_stride, int lat, int topk, int n_tok, int * __restrict__ tickets,
        int rt) {
    extern __shared__ __half2 xs[];
    const int * n_jobs = hist;
    const int * ent = hist + kHistHead;
    const int * job_n = ent + n_pairs;
    const int * job_b = job_n + n_pairs;
    const int * pair_slot = job_b + n_pairs + n_pairs;

    const int z = blockIdx.z;
    if (z >= *n_jobs) return;

    const int nb = n_ff >> 5;
    const int stride = nb + 1;
    const int stage = (MXFP4_QK / 2) * stride;
    const int e = ent[z], np = job_n[z], base = job_b[z];
    const uint8_t * ew = w + (int64_t) e * w_stride;
    const int64_t rowb = (int64_t) nb * (int64_t) sizeof(mxfp4_block);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = WARPS * RPW;
    const int ntile = (lat + per - 1) / per;

    for (int p0 = 0; p0 < np; p0 += MT) {
        const int R = (np - p0 < MT) ? np - p0 : MT;
        chunk_stage_rows(xs, gu + (size_t) (base + p0) * n_ff, n_ff, n_ff, stride, stage, R);
        __syncthreads();

        for (int tile = blockIdx.x; tile < ntile; tile += rt) {
            const int row0 = tile * per + warp * RPW;
            float acc[RPW][MT];
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
#pragma unroll
                for (int r = 0; r < MT; ++r) acc[a][r] = 0.0f;
            }

            for (int kb = lane; kb < nb; kb += 32) {
                moe_blk17 b[RPW];
#pragma unroll
                for (int a = 0; a < RPW; ++a) {
                    const int row = row0 + a;
                    if (row < lat) b[a] = moe_load_block(ew + (int64_t) row * rowb + (int64_t) kb * sizeof(mxfp4_block));
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    __half2 xv[16];
                    chunk_xv(xs + r * stage, stride, kb, xv);
#pragma unroll
                    for (int a = 0; a < RPW; ++a) {
                        if (row0 + a >= lat) continue;
                        acc[a][r] = chunk_block_dot(b[a], xv, acc[a][r]);
                    }
                }
            }

#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                if (row0 + a >= lat) continue;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float v = acc[a][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0) y[(size_t) (base + p0 + r) * lat + row0 + a] = v;
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }

    // The pairs' rows reach L2 before the ticket moves; the last CTA of a row group reads them all back, the volatile
    // loads bypassing whatever this SM still has cached.
    __shared__ int s_done;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_done = atomicAdd(tickets + blockIdx.x, 1) + 1;
    __syncthreads();
    if (s_done != *n_jobs) return;
    const volatile float * vy = y;
    for (int tile = blockIdx.x; tile < ntile; tile += rt) {
        // one thread per (row, token): the tile's `per` rows by the chunk's n_tok tokens is per * n_tok chains, and at
        // T = 64..256 that is 4-16x more threads than a thread per row and 10x fewer serial volatile loads each.
        const int rows = (lat - tile * per < per) ? lat - tile * per : per;
        for (int e = threadIdx.x; e < rows * n_tok; e += blockDim.x) {
            const int r = e / n_tok, t = e - r * n_tok;
            const int rr = tile * per + r;
            float a = 0.0f;
            for (int k = 0; k < topk; ++k) {
                const int p = t * topk + k;
                a = fmaf(vy[(size_t) pair_slot[p] * lat + rr], wts[p], a);
            }
            accum[(size_t) t * accum_stride + rr] = a;
        }
    }
}

// ---------------------------------------------------------------- launchers

template <int MT, int RPW, int WARPS>
inline void moe_chunk_up_t(const void * up_w, int64_t up_stride, const int * hist, const float * x, int lat,
                           int topk, float * gu, int n_ff, int n_pairs, int * tickets, int rt,
                           cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_pairs <= 0 || topk <= 0 || rt <= 0) return;
    if ((lat % MXFP4_QK) != 0 || (n_ff % MXFP4_QK) != 0) return;
    if (up_w == nullptr || hist == nullptr || x == nullptr || gu == nullptr || tickets == nullptr) return;
    moe_chunk_up_kernel<MT, RPW, WARPS><<<dim3(rt, 1, n_pairs), 32 * WARPS,
                                           (size_t) MT * mxfp4_half2_smem(lat), stream>>>(
            static_cast<const uint8_t *>(up_w), up_stride, hist, n_pairs, x, lat, topk, gu, n_ff, tickets, rt, rt);
}

template <int MT, int RPW, int WARPS>
inline void moe_chunk_down_t(const void * down_w, int64_t down_stride, const int * hist, const float * gu, int n_ff,
                             const float * wts, float * y, float * accum, int accum_stride, int lat, int topk,
                             int n_tok, int n_pairs, int * tickets, int rt, cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_pairs <= 0 || topk <= 0 || n_tok <= 0 || rt <= 0) return;
    if ((n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) return;
    if (down_w == nullptr || hist == nullptr || gu == nullptr || wts == nullptr || y == nullptr || accum == nullptr ||
        tickets == nullptr) {
        return;
    }
    moe_chunk_down_kernel<MT, RPW, WARPS><<<dim3(rt, 1, n_pairs), 32 * WARPS,
                                             (size_t) MT * mxfp4_half2_smem(n_ff), stream>>>(
            static_cast<const uint8_t *>(down_w), down_stride, hist, n_pairs, gu, n_ff, wts, y, accum, accum_stride,
            lat, topk, n_tok, tickets, rt);
}

// The default shape. MT is the activation tile (the weight re-read factor is ceil(job_n / MT)); RPW rows a warp gives
// the block 5 * RPW independent 17-byte block loads in flight and amortizes the register activation tile over them;
// rt is the row-tile stride, i.e. CTAs per expert.
constexpr int MOE_CHUNK_MT = 4;
constexpr int MOE_CHUNK_RPW = 2;
constexpr int MOE_CHUNK_WARPS = 8;

// CTAs per expert for a chunk of n_tok rows: the union is n_jobs ~= 512 * (1 - (1 - 1/512)^(n_tok * topk)) experts,
// so pick rt to keep at least ~4 CTAs an SM at T = 16 and 1 (the union alone fills the machine) at T >= 64.
inline int moe_chunk_rt(int n_tok) {
    return n_tok <= 64 ? 16 : 8;
}

inline bool moe_chunk_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_MOE_CHUNK");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

struct chunk_cfg {
    int mt = MOE_CHUNK_MT;
    int rpw = MOE_CHUNK_RPW;
    int warps = MOE_CHUNK_WARPS;
    int rt = 0;  // 0 = moe_chunk_rt(n_tok)
};

inline int env_int(const char * name, int dflt) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    const int x = std::atoi(v);
    return x > 0 ? x : dflt;
}

inline chunk_cfg moe_chunk_cfg(int n_tok) {
    chunk_cfg c;
    // mt stays 4 at every T: the tile is the weight re-read factor's only knob, but widening it costs occupancy and
    // the occupancy is what the rate is made of here. Measured at T = 256 (5.0 pairs an expert, mt8 reads 34 % fewer
    // bytes): mt4 6812 us against mt8 6975, and at T = 128 mt4 3604 against mt8 3910. The down shape's mt8 tile is
    // 33 KB of shared, which is one CTA an SM, against mt4's 17 KB and two.
    c.mt = env_int("CHONK_MOE_CHUNK_MT", MOE_CHUNK_MT);
    c.rpw = env_int("CHONK_MOE_CHUNK_RPW", MOE_CHUNK_RPW);
    c.warps = env_int("CHONK_MOE_CHUNK_WARPS", MOE_CHUNK_WARPS);
    c.rt = env_int("CHONK_MOE_CHUNK_RT", moe_chunk_rt(n_tok));
    return c;
}

// The whole union pass: histogram (rows_moe's kernel), up, down. The caller's buffers are hist_ints(n_pairs) ints,
// n_pairs * n_ff floats of gu (n_pairs = n_tok * topk), n_pairs * lat floats of y and max(rt) ints of tickets.
// Returns false when the shape is outside this path (the caller runs its per-row fused loop instead).
inline bool moe_chunk_union(int n_exp, const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                            int n_ff, int lat, const int * ids, const float * wts, int topk, int n_tok,
                            const float * x, float * gu, float * y, int * hist, int * tickets, float * accum,
                            int accum_stride, const chunk_cfg & cfg, cudaStream_t stream = nullptr) {
    const int n_pairs = n_tok * topk;
    if (n_exp <= 0 || n_exp > 1024 || n_tok <= 0 || topk <= 0 || n_pairs > 65535) return false;
    if (n_ff <= 0 || lat <= 0 || (n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) return false;
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr || gu == nullptr ||
        y == nullptr || hist == nullptr || tickets == nullptr || accum == nullptr) {
        return false;
    }
    if (cfg.rt <= 0) return false;
    if ((size_t) cfg.mt * mxfp4_half2_smem(n_ff) > 48u * 1024u) return false;

    moe_rows_hist(ids, n_pairs, n_exp, hist, stream);

    const int rt = cfg.rt;
    if (cfg.mt == 4 && cfg.rpw == 2 && cfg.warps == 8) {
        moe_chunk_up_t<4, 2, 8>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets, rt, stream);
        moe_chunk_down_t<4, 2, 8>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride, lat, topk, n_tok,
                                  n_pairs, tickets, rt, stream);
    } else if (cfg.mt == 8 && cfg.rpw == 2 && cfg.warps == 8) {
        moe_chunk_up_t<8, 2, 8>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets, rt, stream);
        moe_chunk_down_t<8, 2, 8>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride, lat, topk, n_tok,
                                  n_pairs, tickets, rt, stream);
    } else if (cfg.mt == 8 && cfg.rpw == 4 && cfg.warps == 8) {
        moe_chunk_up_t<8, 4, 8>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets, rt, stream);
        moe_chunk_down_t<8, 4, 8>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride, lat, topk, n_tok,
                                  n_pairs, tickets, rt, stream);
    } else if (cfg.mt == 4 && cfg.rpw == 2 && cfg.warps == 4) {
        moe_chunk_up_t<4, 2, 4>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets, rt, stream);
        moe_chunk_down_t<4, 2, 4>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride, lat, topk, n_tok,
                                  n_pairs, tickets, rt, stream);
    } else if (cfg.mt == 4 && cfg.rpw == 4 && cfg.warps == 8) {
        moe_chunk_up_t<4, 4, 8>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets, rt, stream);
        moe_chunk_down_t<4, 4, 8>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride, lat, topk, n_tok,
                                  n_pairs, tickets, rt, stream);
    } else if (cfg.mt == 8 && cfg.rpw == 4 && cfg.warps == 4) {
        moe_chunk_up_t<8, 4, 4>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets, rt, stream);
        moe_chunk_down_t<8, 4, 4>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride, lat, topk, n_tok,
                                  n_pairs, tickets, rt, stream);
    } else {
        return false;
    }
    return true;
}

// The default config's entry point (the call site uses this).
inline bool moe_chunk_union(int n_exp, const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                            int n_ff, int lat, const int * ids, const float * wts, int topk, int n_tok,
                            const float * x, float * gu, float * y, int * hist, int * tickets, float * accum,
                            int accum_stride, cudaStream_t stream = nullptr) {
    return moe_chunk_union(n_exp, up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, topk, n_tok, x, gu, y,
                           hist, tickets, accum, accum_stride, moe_chunk_cfg(n_tok), stream);
}

constexpr int moe_chunk_tickets(int rt) { return rt; }

}  // namespace moe_chunk
}  // namespace fnx
