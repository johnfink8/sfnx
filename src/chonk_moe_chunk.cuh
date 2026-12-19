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
// The arithmetic is moe_row_packed's, expression for expression: the block's 32 products are the same 16 __hfma2 into
// the same four f16 chains in the same eight steps, the chains close with the same f32 parenthesization and the same
// fmaf(s, scale, acc), and a row's partials close with the same fold of the same values in the same order. Which lane
// holds which partial is the only thing the shapes change:
//
//   * the down pass and the generic up pass are moe_row_packed's own map -- lane L owns blocks L, L + 32, ... of its
//     row, and the row closes with the same five-step __shfl_down tree;
//   * the up pass's four-row shape folds the tree's first two steps into the lane (moe_chunk_up_flat_kernel): lane
//     8g + t's own leaves are l_t and l_{t+16}, so A_t = l_t + l_{t+16} is the reference's shfl by 16 on lane t, and
//     A_t + l_{t+8} -- lane t + 8's other leaf being l_{t+24} = 0 for a 24-block row -- is its shfl by 8.
//
// The down pass closes with moe_down_mix_kernel's last-ticket mix, walking the pairs in each token's k order through
// pair_slot. Only which CTA runs which rows, which lane which block, and how many activations one weight-block read
// serves change, so every output float is the fused path's bit for bit (tools/chonk_moe_chunk_test.cu checks
// T = 1, 2, 16, 32, 64, 128 against the T x moe_fused loop on blk.10's real experts: zero diffs, max abs 0).
//
// Cost model, per layer and per card, an expert's up slice being 2048 x 768 and its down slice 768 x 2048 (1.671 MB
// of MXFP4 for the pair), n_pairs = T * 10:
//   bytes = (up + down) x sum over experts ceil(job_n / MT)      -> one read an expert while job_n <= MT
//   while the T x moe_fused loop reads 1.671 MB x n_pairs and chonk_rows_moe.cuh's tiles read
//   sum ceil(job_n / RMAX).
//
// What the pass costs, and what limits it. The two matvecs are not weight-bandwidth bound: reading the same bytes
// with nothing else in the loop runs at 675 GB/s (up) and 708 GB/s (down) against a 900 GB/s card, so the 273-433 GB/s
// the contraction ran at before this change was instruction issue and lane occupancy, not DRAM. A lane's instructions
// per weight byte are the decode (10 PRMT + 5 integer ops an 8-value group, 80 instructions for a block), the 16
// __hfma2, the f32 close of the four chains (8 conversions + 7 adds), the staged activation's 16 shared loads a block
// per pair, and the loads and addressing -- 48 instructions a pair per block, so ~700 warp instructions per 1.6 KB of
// weights for a 4-pair tile of the up pass's shape. So the levers are the instructions per byte and the lanes spent
// on them, not the bytes:
//
//   * the block's 16 code words are decoded once per lane and reused by every pair of the tile (a block-at-a-time
//     loop decodes them again for each pair: 80 PRMT a pair where 80 a tile does);
//   * elem_sqrelu_clamp is a double-precision tanh, ~100 instructions, and the tile's RPW * R totals go one to a lane
//     instead of all of them to lane 0: one clamp a tile rather than one a float with 31 idle lanes;
//   * the tile's pair loop is MT long with a uniform break at the pairs actually present, so acc's indices stay
//     compile-time and out of local memory, and the commonest tile at a chunk width -- one pair -- takes a path with
//     no hoisted state at all;
//   * a warp runs four up rows, eight lanes a row and three blocks a lane, so the 8 lanes a 24-block row leaves idle
//     are three other rows' blocks (below): 24 is not 32, but four rows' 96 blocks is, and the tree's first two steps
//     are already four rows' work at once;
//   * both of a lane's blocks are loaded before either is decoded, so five loads an iteration are in flight under the
//     previous one's sixteen multiply-adds rather than behind them;
//   * a packed arena (chonk_moe_pack.hpp, CHONK_MOE_PACK) reads a block as one 16-byte load and a scale byte at the
//     warp's 512 contiguous bytes, against five unaligned 32-bit loads and four PRMT gathers. What it cost was depth:
//     one load a block against five, so two blocks in flight was two requests where the 17-byte layout had ten -- which
//     is why it used to lose on the up (632.4 against 586.8 us at T = 64) and win on the down. With the p-grouped tile
//     below it wins on both, by 6-7 % (T = 64: up 485.0 against 518.5, down 481.7 against 495.2): the sixteen register
//     words a width-16 tile no longer pins are what the deeper request stream was competing for.
//   * the staged activation is p-grouped: xs[((p >> 2) * nb + kb) * 4 + (p & 3)], so a lane's sixteen half2 for a block
//     are four 16-byte shared loads instead of sixteen 32-bit ones. For a warp whose lanes hold blocks t = 0..7 the
//     four banks a load spans are disjoint across the eight lanes (4 x 16 bytes is the 32 banks, no padding needed), so
//     it is the same shared bandwidth in four instructions: ~12 fewer instructions a block, and 16 registers fewer live
//     at once, which is what let the up shape go from 80 registers and three CTAs an SM to 64 and four.
//
// What limits the pass now, measured rather than assumed. Three numbers fix it at T = 64 (305 MB up, blk.10's real
// experts, GPU1):
//   * a coalesced 16-byte stream over the same experts' slices: 347.5 us = 879 GB/s (972 at T = 128), against a 900
//     GB/s card;
//   * the same bytes through the up pass's own lane map with the decode and the dot removed: 357.8 us = 852 GB/s. So
//     the access pattern is not what costs: the 17-byte rows and the four rows a warp leave the load side within 3 % of
//     a perfect stream;
//   * the pass itself: 518.5 us. The difference is instruction issue, and the pass is at ~4 warp instructions an SM
//     cycle while it runs, i.e. issue-saturated: the whole pass is 31.5 M block-dots, each ~100 lane instructions (60
//     decode amortized over the expert's 1.77 pairs, 16 __hfma2, the 16-instruction f32 close, 16 shared loads, ~12
//     for the loads and addressing). Time decomposes as bytes/840 GB/s + block-dots x 6.6 ps, and that form predicts
//     T = 16/64/128/256 within 1-2 % (196 and 586 and 966 and 1712 us measured before this change, 143+52 and
//     382+209 and 548+418 and 875+836 predicted).
//
// So the levers are instructions per block-dot and lanes, not bytes, and the two that paid are above. What was tried
// and lost, with the numbers at T = 64 (all in the same session, same bytes):
//   * eight rows a warp (192 blocks over 32 lanes, six a lane): 116-127 registers, 16 warps an SM against 24, 746.2 us
//     against 586.9. More work a stall does not pay for a third fewer warps;
//   * the tile loop software-pipelined (two tiles' six blocks loaded before either tile's dots, so the second tile's
//     loads are in flight under the first's arithmetic): 127 registers, 16 warps, 690.3 us against 586.9 -- same
//     finding;
//   * a 48-warp shape (40 registers, six CTAs): 681.8 us, spills;
//   * a wider pair tile at the wide end, where it halves the bytes read: at T = 256 mt8 reads 922 MB against mt4's
//     1397 and runs 2974 us against 2813; the pass is issue-bound there, so fewer bytes buy nothing. mt16 needs 16 x
//     4160 B of shared for its down tile, above this header's 48 KB ceiling.
//   * __ldcs on the weights is already there (moe_load_block), the tanh clamp is 2 % of the pass (a float relu in its
//     place, same kernel: 774.5 against 789.5 us at MT = 1 on the same bytes), and the down pass wants one row a warp
//     rather than two (RPW=2 at 4 CTAs: 604.3 us; RPW=1 at 4 CTAs: 518.1).
//
// Measured (blk.10's real MXFP4 experts in the plan's card slice, 10 distinct of 512 experts a row as the router picks
// them, per layer and card, min of five blocks; tools/chonk_moe_chunk_test.cu). "before" is the header this change
// started from: both columns are the same test binary pair, interleaved, on GPU0 (the idle SXM2 card) at loadavg 3.4,
// two rounds, spread under 1 us:
//
//   T    pairs  experts   up us before  up GB/s   after  up GB/s   down us before  GB/s   after  GB/s   after packed
//   16     160      137           190.5      601   175.6      652            202.3   566   174.7   655   175.7/175.5
//   32     320      235           332.0      591   304.8      644            349.5   562   296.8   662   297.3/297.0
//   64     640      362           577.1      529   518.5      588            595.8   512   495.2   616   485.0/481.7
//   128   1280      471           965.2      454   828.0      528           1000.8   437   766.3   571   782.3/753.5
//   256   2560      511             -         -  1467.6      476                -     -  1346.2   519  1395.9/1325.1
//
//   On GPU1 alone (the card the earlier table was taken on) the same pair of binaries at T = 64 gives up 585.9 -> 536.7
//   and down 603.8 -> 536.4 with another agent's job on both cards (loadavg 5.96, so the ratio is understated; the
//   probe on the same card alone says 529.5 and 518.1).
//
// The earlier tables, for the arithmetic's sake (the same test, "before" being the header before the four-row up pass):
// Measured (GPU1 alone, blk.10's real MXFP4 experts in the plan's card slice, 10 distinct of 512 experts a row as the
// router picks them, per layer and card, min of five blocks; tools/chonk_moe_chunk_test.cu, mt4 rpw2 w8, rt above).
// "before" is the header this change started from, and both tables come from the same test in the same session:
//
//   T    pairs  experts   loop us    up us  up GB/s   down us  down GB/s   sum us   loop/chunk
//   16     160      137     619.6     329.4      348     240.3        476    569.6       1.09x
//   32     320      235    1239.0     572.1      343     414.5        474    986.5       1.26x
//   64     640      362    2478.4     977.9      312     704.4        433   1682.3       1.47x
//   128   1280      471    4961.5    1600.1      274    1068.4        410   2668.5       1.86x
//
//   ... and this change (same bytes; the last column the packed arena):
//
//   T    pairs  experts   loop us    up us  up GB/s   down us  down GB/s   sum us   packed sum   loop/chunk
//   16     160      137     622.5     195.5      586     209.3        547    404.8        428.1       1.54x
//   32     320      235    1244.8     339.8      578     359.8        546    699.5        734.6       1.78x
//   64     640      362    2488.4     586.8      520     615.1        496   1201.9       1225.1       2.07x
//   128   1280      471    4980.7     977.4      448    1029.9        425   2007.3       2022.1       2.48x
//
//   The up pass was the one with the gap, and its gap was its lane count: an up row is 24 blocks wide, so 8 of 32
//   lanes idled in every block iteration (977.9 x 24/32 = 733 against the down pass's 704). No assignment that keeps
//   moe_row_packed's tree fits 24 blocks into 32 lanes, but four rows' 96 blocks fit three to a lane, and the tree's
//   first two steps -- A_t = l_t + l_{t+16}, then A_t + l_{t+8} -- are exactly one lane's three leaves. So the pass now
//   runs four rows a warp, 520 GB/s against 312 at T = 64 (and 2.4x the fused loop at T = 128, against 1.86x). The
//   down pass had no idle lane but had neither block's loads out before the other's dots retired; with both hoisted,
//   and in a kernel of its own (127 registers against the generic body's 196, so two CTAs an SM where the down tile's
//   17 KB of shared allows two), it reads at 496 against 433. Together: 610 MB in 1201.9 us against 1682.3 at T = 64.
//
//   The small-T end gained too, where a tile is one pair deep and there is nothing to hoist: T = 16 is 404.8 us
//   against 569.6 (1.54x the fused loop against 1.09x), so the width at which the union pays starts below 16. T = 128
//   is the thinnest case (471 experts for 1280 pairs, 2.7 pairs an expert): 448 and 425 GB/s, 2007.3 us against
//   2668.5.
//
//   The mix used to cost 559 us at T = 64 and ~1.5 ms at T = 256 with one thread per output row walking 10 T
//   dependent volatile loads; it is now one thread per (row, token), which is the hist + mix ~100 us in the union
//   total above.
//
// In situ, a 2418-token prompt at the shipped chunk width of 64 (bin/chonk_rows64 --prompt 2418 --chunk 64, the two
// headers in two copies of the same tree, four interleaved rounds each): 4.597, 4.667, 4.595 and 4.602 s with the
// previous shape of this header against 4.572, 4.333, 4.336 and 4.326 s with this one -- 526 against 558 tok/s,
// 0.27 s of the prompt. The union's saving over the T x moe_fused loop, same tree and same command, grew from 1.15 s
// to 1.36 s of that prompt (5.751 s fused against 4.597 with the previous shape; 5.683 against 4.326 here).
//
// Env: CHONK_MOE_CHUNK=1 turns the union on at the call site (the patch on src/chonk_rows.cu in /tmp/patches); the
// tuning knobs CHONK_MOE_CHUNK_MT / _RPW / _RT / _WARPS select the template instance, all defaulted to the shape the
// test measured best.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_moe_tiled.cuh"
#include "chonk_mxfp4_pack.cuh"
#include "chonk_rows_moe.cuh"

namespace fnx {
namespace moe_chunk {

using rows_moe::kHistHead;
using rows_moe::hist_smem;
using rows_moe::moe_rows_hist;

// The fast fill's per-tile pair counts / offsets: one row of TL_MAXEXP ints per 256-pair tile (worst-case expert
// stride, so the buffer size does not depend on n_exp).
constexpr size_t tiled_tile_ints(int n_pairs) {
    return ((size_t) n_pairs + 255) / 256 * moe_tiled::TL_MAXEXP;
}

// The caller's hist buffer holds the scalar union's 5 * n_pairs + 8 ints, or the tiled path's job tables and h16
// scratch (chonk_moe_tiled.cuh) plus the fast fill's tile offsets. Both paths run one at a time, so the space is
// shared.
constexpr size_t hist_ints(int n_pairs) {
    const size_t base = rows_moe::hist_ints(n_pairs);
    const size_t tiled = moe_tiled::tiled_hist_ints(n_pairs) + tiled_tile_ints(n_pairs);
    return base > tiled ? base : tiled;
}

constexpr size_t union_gu_floats(int n_ff, int n_pairs) { return (size_t) n_ff * (size_t) n_pairs; }

constexpr size_t union_y_floats(int lat, int n_pairs) { return (size_t) lat * (size_t) n_pairs; }

// ------------------------------------------------------------------ the row

// One block's 16 code words in half2: 4 mxfp4p_decode8, the whole of the block's integer work (10 PRMT + 5 ops
// each). It is the same nibbles whichever activation they are multiplied by, so a tile of MT pairs pays it once a
// block and reuses the 16 words MT times; decoding per pair instead spends (MT - 1)/MT of the block's arithmetic on
// PRMTs that produce the same registers again.
__device__ __forceinline__ void chunk_decode(const moe_blk17 & b, __half2 * __restrict__ w) {
    const uint4 c = b.c;
    mxfp4p_decode8(c.x, w[0], w[1], w[2], w[3]);
    mxfp4p_decode8(c.y, w[4], w[5], w[6], w[7]);
    mxfp4p_decode8(c.z, w[8], w[9], w[10], w[11]);
    mxfp4p_decode8(c.w, w[12], w[13], w[14], w[15]);
}

// A decoded block's 32 products against the staged activation in registers, the half of the block's dot that does not
// know the block's scale. Identical to moe_block_dot (chonk_moe_fused.cuh) with the 16 half2 activation words lifted
// into `xv` by the caller: the same 16 __hfma2 into the same four chains in the same eight steps, the same f32 chain
// sum.
__device__ __forceinline__ float chunk_chain_sum(const __half2 * __restrict__ w, const __half2 * __restrict__ xv) {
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
    return ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
           ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
}

// The block's chain sum closed with the block's scale: the tail of moe_block_dot's row, expression for expression.
__device__ __forceinline__ float chunk_dot_decoded(const __half2 * __restrict__ w, float sc,
                                                   const __half2 * __restrict__ xv, float acc) {
    return fmaf(chunk_chain_sum(w, xv), sc, acc);
}

// Decode and dot in one call, for a caller with a single activation per block.
__device__ __forceinline__ float chunk_block_dot(const moe_blk17 & b, const __half2 * __restrict__ xv, float acc) {
    __half2 w[16];
    chunk_decode(b, w);
    return chunk_dot_decoded(w, b.sc, xv, acc);
}

// The staged activation's 16 half2 for block kb of one pair's row: xs[p * stride + kb], the layout moe_stage_half2
// writes, `r * stage` selecting the pair.
__device__ __forceinline__ void chunk_xv(const __half2 * __restrict__ xs, int stride, int kb,
                                        __half2 * __restrict__ xv) {
#pragma unroll
    for (int p = 0; p < 16; ++p) xv[p] = xs[p * stride + kb];
}

// One weight block, in whichever layout the plan holds the experts: ggml's 17-byte blocks (moe_load_block's five
// aligned 32-bit loads and four PRMT gathers, 408 contiguous bytes a row of the up slice) or chonk_moe_pack.hpp's
// planes (one 16-byte code load and one scale byte a block, 512 contiguous bytes a warp-load). The same bytes decode
// to the same values, so nothing below depends on the switch.
template <bool PACKED>
__device__ __forceinline__ moe_blk17 chunk_load(const uint8_t * __restrict__ ew, int64_t rowb, int nb, int rows,
                                                int row, int kb) {
    if constexpr (PACKED) {
        return moe_load_block_p(ew, nb, rows, row, kb);
    } else {
        return moe_load_block(ew + (int64_t) row * rowb + (int64_t) kb * sizeof(mxfp4_block));
    }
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

// The staged activation, p-grouped: xs[((p >> 2) * nb + kb) * 4 + (p & 3)], i.e. each block's sixteen half2 in four
// consecutive p-groups of four. A lane's sixteen words for a block are then four 16-byte loads instead of sixteen
// 32-bit ones, and for a warp whose lanes hold blocks t = 0..7 the four banks a load spans are disjoint across the
// eight lanes: 4 * 16 bytes = the 32 banks, no padding, no conflict. Same values, same order, so every dot below is
// the same computation whichever layout the tile is in.
__host__ __device__ constexpr int pgrp_word(int pg, int nb, int kb) { return (pg * nb + kb) * 4; }

__device__ __forceinline__ void chunk_stage_pair(__half2 * __restrict__ xsr, const float * __restrict__ xr, int n_in,
                                                int nb) {
    const int n4 = n_in >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = ((const float4 *) xr)[i];
        const int kb = i >> 3;      // 8 float4 per 32-value block
        const int p = 2 * (i & 7);  // half2 p holds elements 2p, 2p + 1
        __half2 * const d = xsr + pgrp_word(p >> 2, nb, kb) + (p & 3);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
}

// The up pass's flat shape launches with its own bound: 4 CTAs of 8 warps at 64 registers, against the 3 the
// unbounded 80-register form fits. 24 warps read the pass at 520 GB/s and 32 at 546, and the p-grouped tile is what
// fits in 64 without spilling.
constexpr int MOE_CHUNK_MINB_FLAT = 4;

// The down pass's two-block shape, same story: one row a warp and the p-grouped tile fit 4 CTAs of 8 warps at 64
// registers (24 warps of the unbounded form read it at 505 GB/s, 32 at 589).
constexpr int MOE_CHUNK_MINB_DOWN = 4;

// One block's 16 half2 for block kb of one pair's row, from the p-grouped tile: four 16-byte loads.
__device__ __forceinline__ void chunk_xv4(const __half2 * __restrict__ xs, int nb, int kb,
                                          __half2 * __restrict__ xv) {
    const uint4 * const q = reinterpret_cast<const uint4 *>(xs);
#pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
        const uint4 v = q[pgrp_word(pg, nb, kb) >> 2];
        xv[4 * pg + 0] = *reinterpret_cast<const __half2 *>(&v.x);
        xv[4 * pg + 1] = *reinterpret_cast<const __half2 *>(&v.y);
        xv[4 * pg + 2] = *reinterpret_cast<const __half2 *>(&v.z);
        xv[4 * pg + 3] = *reinterpret_cast<const __half2 *>(&v.w);
    }
}

// One block's MT pair leaves added into v, v[r] += fmaf(s, scale, 0): moe_block_dot with a zero accumulator, so the
// caller can fold the leaves in the order the reference's shuffle tree folds them.
template <int MT>
__device__ __forceinline__ void chunk_leaf_add(const moe_blk17 & b, const __half2 * __restrict__ xs, int nb, int stage,
                                               int kb, int R, float * __restrict__ v) {
    __half2 w[16];
    chunk_decode(b, w);
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        if (r >= R) break;  // uniform across the warp, R and not the lane
        __half2 xv[16];
        chunk_xv4(xs + r * stage, nb, kb, xv);
        v[r] += fmaf(chunk_chain_sum(w, xv), b.sc, 0.0f);
    }
}

// gu[slot * n_ff + row] = sqrelu(clamp(W_up[ent[z]] x)), one CTA per (expert, row-tile stride x), the expert's pairs
// MT at a time (one weight-block read per MT activations) and RPW rows per warp.
template <int MT, int RPW, int WARPS, int MINB, bool PACKED>
__global__ __launch_bounds__(32 * WARPS, MINB) void moe_chunk_up_kernel(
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
                    if (row < n_ff) b[a] = chunk_load<PACKED>(ew, rowb, nb, n_ff, row, kb);
                }
                if (R == 1) {
                    // The commonest tile at a chunk width (the union's pairs are 1.8 an expert at T = 64): one pair,
                    // so there is nothing to decode ahead for, and the straight decode-and-dot keeps this path the
                    // shape it had before the tile hoist.
                    __half2 xv[16];
                    chunk_xv(xs, stride, kb, xv);
#pragma unroll
                    for (int a = 0; a < RPW; ++a) {
                        if (row0 + a >= n_ff) continue;
                        acc[a][0] = chunk_block_dot(b[a], xv, acc[a][0]);
                    }
                } else {
                    __half2 w[RPW][16];  // decoded once a block, then used by every pair of the tile
#pragma unroll
                    for (int a = 0; a < RPW; ++a) chunk_decode(b[a], w[a]);
                    // The pair loop is MT long with a uniform break at R (R is the same in every lane, so the
                    // shuffle's lanes agree), which keeps acc's indices compile-time: a runtime bound puts the whole
                    // accumulator in local memory.
#pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (r >= R) break;
                        __half2 xv[16];
                        chunk_xv(xs + r * stage, stride, kb, xv);
#pragma unroll
                        for (int a = 0; a < RPW; ++a) {
                            if (row0 + a >= n_ff) continue;
                            acc[a][r] = chunk_dot_decoded(w[a], b[a].sc, xv, acc[a][r]);
                        }
                    }
                }
            }

            // The row tree leaves each (row, pair) total on lane 0. elem_sqrelu_clamp is a double-precision tanh, so
            // running it there is one active lane of a ~100-instruction sequence per output float; the tile's
            // RPW * R totals, one a lane, run it once for all of them. Same clamp, same input, so the same float.
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r >= R) break;
                    float v = acc[a][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    acc[a][r] = v;
                }
            }
            {
                static_assert(RPW * MT <= 32, "one result a lane");
                const int rows = n_ff - row0;
                float mine = 0.0f;
                int qa = 0, qr = 0;
#pragma unroll
                for (int a = 0; a < RPW; ++a) {
#pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (r >= R) break;
                        const float t = __shfl_sync(0xffffffffu, acc[a][r], 0);
                        if (a < rows && lane == a * MT + r) {
                            mine = t;
                            qa = a;
                            qr = r;
                        }
                    }
                }
                if (lane < RPW * MT && lane / MT < rows && lane % MT < R) {
                    gu[(size_t) (base + p0 + qr) * n_ff + row0 + qa] = elem_sqrelu_clamp(mine);
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }
}

// The up pass's four-row shape. The pass reads its weights at 312 GB/s against the down pass's 433, and that is its
// lane count: an up row is nb = 24 blocks wide, so 8 of 32 lanes idle on every block iteration, and no lane assignment
// that keeps moe_row_packed's tree fits a row's 24 blocks into 32 lanes. Over four rows it does: 96 blocks is three a
// lane, and the tree's first two steps are four rows' work at once. Lanes 8g..8g+7 are row row0 + g; lane 8g+t owns
// blocks t, t + 8 and t + 16 of it. Its own two leaves are A_t = l_t + l_{t+16} -- the value the reference's shfl by
// 16 leaves on lane t -- and lane t + 8's second leaf is l_{t+8} + l_{t+24}, l_{t+24} being zero for a 24-block row,
// so A_t + A_{t+8} = (l_t + l_{t+16}) + l_{t+8} is the reference's shfl by 8 as well. The rest of the tree is the same
// fold three shuffles away (4, 2, 1 within the lane's eight), over the same values in the same order, so the pass
// stays bit for bit the fused loop's. nb >= 16 keeps every lane's first two blocks inside its row; the third is masked
// for a row under 24 blocks, and a wider row keeps the generic mapping, which is full at nb = 32 and above.
template <int MT, int WARPS, int MINB, bool PACKED>
__global__ __launch_bounds__(32 * WARPS, MINB) void moe_chunk_up_flat_kernel(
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
    const int g = lane >> 3, t = lane & 7;      // the warp's row of four, and the lane's strand of three blocks
    const int per = WARPS * 4;                  // rows a CTA covers a pass
    const int ntile = (n_ff + per - 1) / per;   // the expert's row tiles

    for (int p0 = 0; p0 < np; p0 += MT) {
        const int R = (np - p0 < MT) ? np - p0 : MT;
        // the pairs' activation rows, staged once for this tile
        for (int r = 0; r < R; ++r) {
            const int64_t row = (int64_t) (pair_t[base + p0 + r] / topk);
            chunk_stage_pair(xs + r * stage, x + row * lat, lat, nb);
        }
        __syncthreads();

        for (int tile = blockIdx.x; tile < ntile; tile += rt) {
            const int row0 = tile * per + warp * 4;
            // The last tile's spare rows read a row that is there; only the store is masked.
            const int row = (row0 + g < n_ff) ? row0 + g : n_ff - 1;
            const int kb0 = t, kb1 = 8 + t, kb2 = 16 + t;
            const bool has2 = kb2 < nb;
            // The three blocks' code words first, so both later loads are in flight under the first decode.
            const moe_blk17 b0 = chunk_load<PACKED>(ew, rowb, nb, n_ff, row, kb0);
            const moe_blk17 b1 = chunk_load<PACKED>(ew, rowb, nb, n_ff, row, kb1);
            const moe_blk17 b2 = has2 ? chunk_load<PACKED>(ew, rowb, nb, n_ff, row, kb2) : moe_blk17{};
            // The three leaves in the tree's order: A_t = l_t + l_{t+16} first, then B_t = A_t + l_{t+8}.
            float v[MT];
#pragma unroll
            for (int r = 0; r < MT; ++r) v[r] = 0.0f;
            chunk_leaf_add<MT>(b0, xs, nb, stage, kb0, R, v);
            if (has2) chunk_leaf_add<MT>(b2, xs, nb, stage, kb2, R, v);
            chunk_leaf_add<MT>(b1, xs, nb, stage, kb1, R, v);

            // B_t on lane 8g + t -> the row's total on lane 8g, three shuffles: C_t = B_t + B_{t+4}, D_t = C_t + C_{t+2},
            // E = D_0 + D_1.
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (r >= R) break;
                float s = v[r];
                s += __shfl_down_sync(0xffffffffu, s, 4);
                s += __shfl_down_sync(0xffffffffu, s, 2);
                s += __shfl_down_sync(0xffffffffu, s, 1);
                v[r] = s;
            }
            // ... then one lane a (row, pair) for the clamp: the warp's four rows by R pairs, eight pairs a round (a
            // wider tile than 8 pairs takes more than one round).
            {
                constexpr int PR = MT < 8 ? MT : 8;
                const int rows = n_ff - row0;
#pragma unroll
                for (int r0 = 0; r0 < MT; r0 += 8) {
                    float mine = 0.0f;
                    int qg = 0, qr = 0;
#pragma unroll
                    for (int gg = 0; gg < 4; ++gg) {
#pragma unroll
                        for (int r = 0; r < PR; ++r) {
                            if (r0 + r >= R) break;
                            const float tv = __shfl_sync(0xffffffffu, v[r0 + r], 8 * gg);
                            if (lane == gg * PR + r) {
                                mine = tv;
                                qg = gg;
                                qr = r0 + r;
                            }
                        }
                    }
                    if (lane < 4 * PR && lane / PR < rows && r0 + lane % PR < R) {
                        gu[(size_t) (base + p0 + qr) * n_ff + row0 + qg] = elem_sqrelu_clamp(mine);
                    }
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }
}

// The last-ticket mix, shared by the down pass's two shapes: the pairs' rows reach L2 before the ticket moves and the
// last CTA of a row group reads them all back, the volatile loads bypassing whatever this SM still has cached
// (moe_down_mix_kernel's mix with kk mapped through pair_slot).
__device__ __forceinline__ void chunk_mix_tail(const int * __restrict__ n_jobs, const float * __restrict__ y,
                                               const int * __restrict__ pair_slot, const float * __restrict__ wts,
                                               float * __restrict__ accum, int accum_stride, int lat, int topk,
                                               int n_tok, int * __restrict__ tickets, int per, int ntile, int rt) {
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
            const int r = e / n_tok, tk = e - r * n_tok;
            const int rr = tile * per + r;
            float a = 0.0f;
            for (int k = 0; k < topk; ++k) {
                const int p = tk * topk + k;
                a = fmaf(vy[(size_t) pair_slot[p] * lat + rr], wts[p], a);
            }
            accum[(size_t) tk * accum_stride + rr] = a;
        }
    }
}

// y[slot * lat + row] = W_down[ent[z]] gu[slot], one CTA per (expert, row-tile stride x), the pairs MT at a time, then
// the row group's last CTA mixes the chunk's pairs into accum[t * accum_stride + rr] in each token's k order --
// moe_down_mix_kernel's last-ticket mix with kk mapped through pair_slot.
template <int MT, int RPW, int WARPS, int MINB, bool PACKED>
__global__ __launch_bounds__(32 * WARPS, MINB) void moe_chunk_down_kernel(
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
                    if (row < lat) b[a] = chunk_load<PACKED>(ew, rowb, nb, lat, row, kb);
                }
                if (R == 1) {  // the commonest tile: one pair, nothing to decode ahead for
                    __half2 xv[16];
                    chunk_xv(xs, stride, kb, xv);
#pragma unroll
                    for (int a = 0; a < RPW; ++a) {
                        if (row0 + a >= lat) continue;
                        acc[a][0] = chunk_block_dot(b[a], xv, acc[a][0]);
                    }
                } else {
                    __half2 w[RPW][16];  // decoded once a block, then used by every pair of the tile
#pragma unroll
                    for (int a = 0; a < RPW; ++a) chunk_decode(b[a], w[a]);
#pragma unroll
                    for (int r = 0; r < MT; ++r) {  // uniform break at R keeps acc's indices compile-time
                        if (r >= R) break;
                        __half2 xv[16];
                        chunk_xv(xs + r * stage, stride, kb, xv);
#pragma unroll
                        for (int a = 0; a < RPW; ++a) {
                            if (row0 + a >= lat) continue;
                            acc[a][r] = chunk_dot_decoded(w[a], b[a].sc, xv, acc[a][r]);
                        }
                    }
                }
            }

#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                if (row0 + a >= lat) continue;
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r >= R) break;
                    float v = acc[a][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0) y[(size_t) (base + p0 + r) * lat + row0 + a] = v;
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }

    chunk_mix_tail(n_jobs, y, pair_slot, wts, accum, accum_stride, lat, topk, n_tok, tickets, per, ntile, rt);
}

// The down pass's two-block shape: a down row is two blocks a lane (nb = 64 at the plan's 2048 columns), so one pass
// is a lane's whole chain and both blocks' loads go out before the first decode -- the second block's five loads in
// flight under the first block's sixteen multiply-adds instead of behind them, the hoist the up pass's three-block
// shape makes. The chain's order is untouched (block L, then L + 32, into the same acc and the same five-step tree),
// so a row is moe_row_packed's bit for bit. It is its own kernel because the generic shape's two-block decode array
// and this one's twenty load words do not share a register allocation: this one comes out at 127 registers, two CTAs
// an SM under the down tile's 17 KB of shared, where the generic shape's 196 is one.
template <int MT, int RPW, int WARPS, int MINB, bool PACKED>
__global__ __launch_bounds__(32 * WARPS, MINB) void moe_chunk_down_pf_kernel(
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
    const int kb1 = lane + 32;

    for (int p0 = 0; p0 < np; p0 += MT) {
        const int R = (np - p0 < MT) ? np - p0 : MT;
        for (int r = 0; r < R; ++r) {
            chunk_stage_pair(xs + r * stage, gu + (size_t) (base + p0 + r) * n_ff, n_ff, nb);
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
            // Both of a lane's blocks in flight before the first decode.
            moe_blk17 b0[RPW], b1[RPW];
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                const int row = row0 + a;
                if (row < lat && lane < nb) {
                    b0[a] = chunk_load<PACKED>(ew, rowb, nb, lat, row, lane);
                    if (kb1 < nb) b1[a] = chunk_load<PACKED>(ew, rowb, nb, lat, row, kb1);
                }
            }
            if (lane < nb) {
#pragma unroll
                for (int a = 0; a < RPW; ++a) {
                    if (row0 + a >= lat) continue;
                    __half2 w[16];
                    chunk_decode(b0[a], w);
#pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (r >= R) break;
                        __half2 xv[16];
                        chunk_xv4(xs + r * stage, nb, lane, xv);
                        acc[a][r] = chunk_dot_decoded(w, b0[a].sc, xv, acc[a][r]);
                    }
                    if (kb1 < nb) {  // the chain's second block, after the first
                        chunk_decode(b1[a], w);
#pragma unroll
                        for (int r = 0; r < MT; ++r) {
                            if (r >= R) break;
                            __half2 xv[16];
                            chunk_xv4(xs + r * stage, nb, kb1, xv);
                            acc[a][r] = chunk_dot_decoded(w, b1[a].sc, xv, acc[a][r]);
                        }
                    }
                }
            }

#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                if (row0 + a >= lat) continue;
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r >= R) break;
                    float v = acc[a][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0) y[(size_t) (base + p0 + r) * lat + row0 + a] = v;
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }

    chunk_mix_tail(n_jobs, y, pair_slot, wts, accum, accum_stride, lat, topk, n_tok, tickets, per, ntile, rt);
}

// ---------------------------------------------------------------- launchers

template <int MT, int RPW, int WARPS, int MINB, bool PACKED>
inline void moe_chunk_up_t(const void * up_w, int64_t up_stride, const int * hist, const float * x, int lat,
                           int topk, float * gu, int n_ff, int n_pairs, int * tickets, int rt,
                           cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_pairs <= 0 || topk <= 0 || rt <= 0) return;
    if ((lat % MXFP4_QK) != 0 || (n_ff % MXFP4_QK) != 0) return;
    if (up_w == nullptr || hist == nullptr || x == nullptr || gu == nullptr || tickets == nullptr) return;
    // An up row of 16..24 blocks is three a lane over four rows (moe_chunk_up_flat_kernel): the pass's idle-lane map
    // is worth 20-25 % there and nothing at nb >= 32, where the generic map is already full.
    const int nb = lat >> 5;
    if (nb >= 16 && nb <= 24) {
        moe_chunk_up_flat_kernel<MT, WARPS, MOE_CHUNK_MINB_FLAT, PACKED><<<dim3(rt, 1, n_pairs), 32 * WARPS,
                                                                             (size_t) MT * mxfp4_half2_smem(lat),
                                                                             stream>>>(
                static_cast<const uint8_t *>(up_w), up_stride, hist, n_pairs, x, lat, topk, gu, n_ff, tickets, rt, rt);
        return;
    }
    moe_chunk_up_kernel<MT, RPW, WARPS, MINB, PACKED><<<dim3(rt, 1, n_pairs), 32 * WARPS,
                                                       (size_t) MT * mxfp4_half2_smem(lat), stream>>>(
            static_cast<const uint8_t *>(up_w), up_stride, hist, n_pairs, x, lat, topk, gu, n_ff, tickets, rt, rt);
}

template <int MT, int RPW, int WARPS, int MINB, bool PACKED>
inline void moe_chunk_down_t(const void * down_w, int64_t down_stride, const int * hist, const float * gu, int n_ff,
                             const float * wts, float * y, float * accum, int accum_stride, int lat, int topk,
                             int n_tok, int n_pairs, int * tickets, int rt, cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_pairs <= 0 || topk <= 0 || n_tok <= 0 || rt <= 0) return;
    if ((n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) return;
    if (down_w == nullptr || hist == nullptr || gu == nullptr || wts == nullptr || y == nullptr || accum == nullptr ||
        tickets == nullptr) {
        return;
    }
    // A down row of 64 blocks or fewer is two blocks a lane (moe_chunk_down_pf_kernel); a wider one keeps the generic
    // mapping.
    const int nb = n_ff >> 5;
    if (nb <= 64) {
        // One row a warp: a 64-block down row is two blocks a lane either way, and the narrower shape's registers are
        // what let four CTAs an SM hold the p-grouped tile.
        moe_chunk_down_pf_kernel<MT, 1, WARPS, MOE_CHUNK_MINB_DOWN, PACKED><<<dim3(rt, 1, n_pairs), 32 * WARPS,
                                                               (size_t) MT * mxfp4_half2_smem(n_ff), stream>>>(
                static_cast<const uint8_t *>(down_w), down_stride, hist, n_pairs, gu, n_ff, wts, y, accum,
                accum_stride, lat, topk, n_tok, tickets, rt);
        return;
    }
    moe_chunk_down_kernel<MT, RPW, WARPS, MINB, PACKED><<<dim3(rt, 1, n_pairs), 32 * WARPS,
                                                         (size_t) MT * mxfp4_half2_smem(n_ff), stream>>>(
            static_cast<const uint8_t *>(down_w), down_stride, hist, n_pairs, gu, n_ff, wts, y, accum, accum_stride,
            lat, topk, n_tok, tickets, rt);
}

// The default shape. MT is the activation tile (the weight re-read factor is ceil(job_n / MT)); RPW rows a warp gives
// the block 5 * RPW independent 17-byte block loads in flight and amortizes the register activation tile over them;
// rt is the row-tile stride, i.e. CTAs per expert.
// The tiled GEMM's 64-pair job pays once a chunk's routed pairs are concentrated enough. On the 2418-token prompt's
// real routes (per 28-layer pass of its first T tokens, instrumented sub-stage events, tiled vs scalar union:
// T=16 11.0 vs 9.1 ms, 24 11.7 vs 12.1 (tie), 32 12.2 vs 15.9, 48 13.2 vs 22.3, 64 13.9 vs 29.4, 128 17.0 vs 75.8,
// 256 23.5 vs 97.3, 370 28.1 vs 142.7, 512 35.8 vs 201.7, 768 46.4 vs 313.7, 1024 58.4 vs 414.5). The router is
// heavily skewed (at T=1024 ~75-83 of 512 experts are active a layer and ~206-213 64-pair jobs; the prompt's
// 370-row tail has ~61 experts and ~87 jobs, against a uniform synthetic router's 512), which is why the uniform
// distribution tools/chonk_moe_tiled_test draws crosses over at T~220 instead. The default sits on the first width
// the tile clearly wins; CHONK_MOE_TILED_MIN overrides it for an A/B (1024 restores the old gate, 1 forces the
// tile).
constexpr int MOE_TILED_MIN_TOK = 32;
inline int moe_tiled_min_tok() {
    const char * v = std::getenv("CHONK_MOE_TILED_MIN");
    if (v == nullptr || *v == '\0') return MOE_TILED_MIN_TOK;
    return std::atoi(v);
}

// Default on since the quality check: the tile is not bit-identical to the scalar chain (that chain's f16 __hfma2
// rounding differs from the tile's f16 accumulation by ~1e-8 of the row's L1, and the tile is the closer of the
// two to a host fp64 reference: 8.9e-8 against 1.79e-4) and is admitted by token identity. With the 370-row tail
// now tiled at chunk 1024, the 32-token greedy continuation matches llama.cpp's (/tmp/llama_2418_65.txt) from
// token 2 on (34 "[THINK]", 1073, ...) after one leading-whitespace top-1 flip at token 1: 1266 ("\n\n") against
// llama's 2733 ("\n\n\n"), the same class the tile already ships at chunk 4096 ("\n\n\n" vs "[THINK]"). With the
// tail scalar (CHONK_MOE_TILED_MIN=371) gen 32 is 32/32 identical to llama. --check at 1024: strict baseline
// (CHONK_MOE_TILED=0 CHONK_Q8_PROJ_MMA=0 CHONK_GDP_PROJ_MMA=0) 1024/1024 bit-identical; CHONK_MOE_TILED=0 alone
// 0/1024 bit-identical, 1017/1024 top-1, max|dlogit| 7.956; default 0/1024 bit-identical, 1018/1024 top-1, max
// 8.059. The tail alone (Q8/GDP tiles off, --skip 2048 --rows 370): tiled 0/370 bit-identical, 351/370 top-1,
// max|dlogit| 14.61; scalar tail 370/370 bit-identical. CHONK_MOE_TILED=0 keeps the scalar union for a strict
// bit-identity A/B.
inline bool moe_tiled_enabled() {
    const char * v = std::getenv("CHONK_MOE_TILED");
    return v == nullptr || *v == '\0' || *v != '0';
}

constexpr int MOE_CHUNK_MT = 4;
constexpr int MOE_CHUNK_RPW = 2;
constexpr int MOE_CHUNK_WARPS = 8;

// CTAs an SM the launch bounds hold each shape to (__launch_bounds__'s second argument). The kernels come out at 75-126
// registers unbounded, so this is a ceiling that keeps a wide shape from spilling its way to one CTA an SM; the
// measured rates do not move with it (mt4 rpw2 w8 at minb 1, 2 and 3: 1162.9, 1162.6, 1166.7 us a layer), which is
// the finding that took the shape search to the instruction stream rather than the warp count.
constexpr int MOE_CHUNK_MINB_428 = 1;
constexpr int MOE_CHUNK_MINB_448 = 1;
constexpr int MOE_CHUNK_MINB_424 = 4;
constexpr int MOE_CHUNK_MINB_828 = 1;
constexpr int MOE_CHUNK_MINB_848 = 1;
constexpr int MOE_CHUNK_MINB_844 = 1;

// CTAs per expert for a chunk of n_tok rows: the union is n_jobs ~= 512 * (1 - (1 - 1/512)^(n_tok * topk)) experts,
// so pick rt to keep at least ~4 CTAs an SM at T = 16 and 1 (the union alone fills the machine) at T >= 64. At the wide
// end the experts stop being the unit of parallelism (T = 256 is 511 experts for 2560 pairs, so 20 CTAs an expert is
// all the resolution there is) and rt is the lever: a CTA walks ntile / rt row tiles per pair group, and the down
// pass's last-ticket mix is done by rt CTAs (one per blockIdx.x over the whole lat x n_tok), so its cost falls as 1/rt
// while a chunk's pairs per expert -- and so the mix -- grow with T. The two kernel passes themselves are flat in rt
// there (T = 1024, kernel passes only: 10.3 ms at rt 4 against 11.8 ms at rt 32; T = 256: 2.89 ms against 3.29), and
// in situ at 2418 tokens on the merged tree (single pass each, loadavg 1.66) rt = 4 cost 30-45 % of the chunk:
// chunk 1024 4.050 s at rt 4, 3.038 s at rt 16, 2.860 s at rt 32 (597 -> 846 tok/s); chunk 4096 4.189 s at rt 4,
// 3.082 s at rt 16, 2.907 s at rt 32. rt 32 is 512 experts x 32 = 16 K CTAs, and the tickets buffer the call site
// sizes (moe_down_blocks(LAT) = 48 ints, or moe_chunk_tickets(rt) = rt) covers it.
inline int moe_chunk_rt(int n_tok) {
    return n_tok <= 64 ? 16 : (n_tok <= 128 ? 8 : 32);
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

// One shape's two launches on one weight layout.
template <int MT, int RPW, int WARPS, int MINB>
inline void moe_chunk_launch(bool packed, const void * up_w, int64_t up_stride, const void * down_w,
                             int64_t down_stride, const int * hist, const float * x, int lat, int topk, float * gu,
                             int n_ff, const float * wts, float * y, float * accum, int accum_stride, int n_tok,
                             int n_pairs, int * tickets, int rt, cudaStream_t stream) {
    if (packed) {
        moe_chunk_up_t<MT, RPW, WARPS, MINB, true>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets, rt,
                                                   stream);
        moe_chunk_down_t<MT, RPW, WARPS, MINB, true>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride,
                                                     lat, topk, n_tok, n_pairs, tickets, rt, stream);
    } else {
        moe_chunk_up_t<MT, RPW, WARPS, MINB, false>(up_w, up_stride, hist, x, lat, topk, gu, n_ff, n_pairs, tickets,
                                                    rt, stream);
        moe_chunk_down_t<MT, RPW, WARPS, MINB, false>(down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride,
                                                      lat, topk, n_tok, n_pairs, tickets, rt, stream);
    }
}

// The tiled union's job table and mix, shared by the fast path (the gemm bodies themselves stay moe_tiled's, so the
// expert tile is untouched). The shipped job table histograms with one atomic kernel, then scans job counts, then
// fills with a block of eight warps per expert scanning every pair with two barriers a 256-pair round (64 us a
// layer a card at chunk 4096). Here the pair order is kept exactly -- so the slot assignment, and with it the
// split/non-split tile rounding, is the shipped fill's bit for bit -- but the scan is cut into 256-pair tiles:
//   * one block a tile histograms its pairs into a row of per-expert counts;
//   * a warp an expert warp-scans its tile counts into offsets (three 32-tile shuffle rounds at chunk 4096);
//   * the shipped jobbase prefix sums the totals into jbase/njobs;
//   * one block a tile scatters its pairs using a shared per-warp expert count for the in-tile rank (match.any and
//     popc), so no pair scans all the pairs of its expert.
// The mix vectorizes four latent rows a thread and loads the ten pair rows before chaining the fmaf in k order
// (same chain per output).
__global__ __launch_bounds__(256) void moe_tiled_tile_hist_kernel(const int * __restrict__ ids, int n_pairs,
                                                                  int n_exp, int * __restrict__ tile) {
    __shared__ int h[moe_tiled::TL_MAXEXP];
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x;
    for (int e = tid; e < n_exp; e += 256) h[e] = 0;
    __syncthreads();
    const int p0 = t * 256;
    const int p = p0 + tid;
    if (p < n_pairs) atomicAdd(&h[ids[p]], 1);
    __syncthreads();
    for (int e = tid; e < n_exp; e += 256) tile[(size_t) t * n_exp + e] = h[e];
}

__global__ __launch_bounds__(256) void moe_tiled_tile_scan_kernel(int n_tiles, int n_exp, int * __restrict__ tile,
                                                                  int * __restrict__ cnt_out) {
    const int lane = (int) threadIdx.x & 31;
    const int e = (int) blockIdx.x * 8 + (int) (threadIdx.x >> 5);
    if (e >= n_exp) return;
    int total = 0;
    for (int t0 = 0; t0 < n_tiles; t0 += 32) {
        const int t = t0 + lane;
        const int v = t < n_tiles ? tile[(size_t) t * n_exp + e] : 0;
        int x = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += y;
        }
        if (t < n_tiles) tile[(size_t) t * n_exp + e] = total + (x - v);
        total += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) cnt_out[e] = total;
}

__global__ __launch_bounds__(256) void moe_tiled_fill_tile_kernel(
        const int * __restrict__ ids, int n_pairs, int n_exp, int topk, const int * __restrict__ cnt,
        const int * __restrict__ jbase, const int * __restrict__ tile, moe_tiled::TiledJob * __restrict__ jobs_gu,
        moe_tiled::TiledJob * __restrict__ jobs_dn) {
    extern __shared__ int wcnt[];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int t = (int) blockIdx.x;
    const int nsh = 8 * n_exp;
    for (int i = tid; i < nsh; i += 256) wcnt[i] = 0;
    __syncthreads();
    const int p = t * 256 + tid;
    const bool valid = p < n_pairs;
    const int e = valid ? ids[p] : -1;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    if (valid && lane == (__ffs(m) - 1)) wcnt[warp * n_exp + e] = __popc(m);
    __syncthreads();
    if (valid) {
        int prior = 0;
        for (int w = 0; w < warp; ++w) prior += wcnt[w * n_exp + e];
        const int intra = __popc(m & ((1u << lane) - 1u));
        const int rank = tile[(size_t) t * n_exp + e] + prior + intra;
        const int q = rank >> 6, k = rank & 63;
        const int j = jbase[e] + q;
        jobs_gu[j].y[k] = p / topk;
        jobs_gu[j].out[k] = p;
        jobs_dn[j].y[k] = p;
        jobs_dn[j].out[k] = p;
        if (k == 0) {
            const int rem = cnt[e] - (q << 6);
            const int n = rem < moe_tiled::TL_JOB ? rem : moe_tiled::TL_JOB;
            jobs_gu[j].w = e;
            jobs_gu[j].n = n;
            jobs_dn[j].w = e;
            jobs_dn[j].n = n;
        }
    }
}

__global__ void moe_tiled_mix_fast_kernel(const float * __restrict__ y, const float * __restrict__ wts, int topk,
                                          int n_tok, int lat, float * __restrict__ accum, int stride) {
    const int lv = lat >> 2;
    const size_t n4 = (size_t) n_tok * (size_t) lv;
    const size_t gs = (size_t) gridDim.x * blockDim.x;
    const float4 * const y4 = reinterpret_cast<const float4 *>(y);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + (size_t) threadIdx.x; i < n4; i += gs) {
        const int t = (int) (i / (size_t) lv), r4 = (int) (i - (size_t) t * (size_t) lv);
        const size_t base = (size_t) t * (size_t) topk;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (topk == 10) {
            float4 v[10];
#pragma unroll
            for (int k = 0; k < 10; ++k) v[k] = y4[(base + k) * (size_t) lv + r4];
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const float w = wts[base + k];
                a.x = fmaf(v[k].x, w, a.x);
                a.y = fmaf(v[k].y, w, a.y);
                a.z = fmaf(v[k].z, w, a.z);
                a.w = fmaf(v[k].w, w, a.w);
            }
        } else {
            for (int k = 0; k < topk; ++k) {
                const float4 v = y4[(base + k) * (size_t) lv + r4];
                const float w = wts[base + k];
                a.x = fmaf(v.x, w, a.x);
                a.y = fmaf(v.y, w, a.y);
                a.z = fmaf(v.z, w, a.z);
                a.w = fmaf(v.w, w, a.w);
            }
        }
        reinterpret_cast<float4 *>(accum + (size_t) t * (size_t) stride)[r4] = a;
    }
}

inline bool moe_tiled_union_fast(int n_exp, const void * up_w, int64_t up_stride, const void * down_w,
                                 int64_t down_stride, int n_ff, int lat, const int * ids, const float * wts, int topk,
                                 int n_tok, const float * x, float * gu, float * y, int * hist, float * accum,
                                 int accum_stride, MoeLayout lay = MoeLayout{}, cudaStream_t stream = nullptr) {
    const int n_pairs = n_tok * topk;
    if (n_exp <= 0 || n_exp > moe_tiled::TL_MAXEXP || n_tok <= 0 || topk <= 0) return false;
    if (n_ff <= 0 || lat <= 0 || (n_ff % moe_tiled::TL_BM) != 0 || (lat % moe_tiled::TL_BM) != 0) return false;
    if (n_ff > moe_tiled::TL_NFF_CAP) return false;
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr || gu == nullptr ||
        y == nullptr || hist == nullptr || accum == nullptr) {
        return false;
    }
    if (lay.up && (!moe_pack_ok(lat / MXFP4_QK, n_ff) || !moe_pack_ok(n_ff / MXFP4_QK, lat))) return false;
    if ((int64_t) n_tok * lat > (int64_t) n_pairs * n_ff) return false;

    const size_t jobs_alloc = moe_tiled::tiled_jobs_alloc(n_pairs);
    int * const njobs = hist;
    int * const cnt = hist + moe_tiled::TL_CNT_OFF;
    int * const jbase = hist + moe_tiled::TL_JBASE_OFF;
    moe_tiled::TiledJob * const jobs_gu = reinterpret_cast<moe_tiled::TiledJob *>(hist + moe_tiled::TL_JOBS_OFF);
    moe_tiled::TiledJob * const jobs_dn = jobs_gu + jobs_alloc;
    __half * const h16 = reinterpret_cast<__half *>(hist + moe_tiled::tiled_h16_off_ints(n_pairs));
    __half * const x16 = reinterpret_cast<__half *>(gu);
    int * const tile = hist + moe_tiled::tiled_hist_ints(n_pairs);
    const int grid_jobs =
            (int) ((size_t) std::min(n_exp, n_pairs) + ((size_t) n_pairs + moe_tiled::TL_JOB - 1) / moe_tiled::TL_JOB);
    const int n_tiles = (n_pairs + 255) / 256;

    moe_tiled_tile_hist_kernel<<<n_tiles, 256, 0, stream>>>(ids, n_pairs, n_exp, tile);
    moe_tiled_tile_scan_kernel<<<(n_exp + 7) / 8, 256, 0, stream>>>(n_tiles, n_exp, tile, cnt);
    moe_tiled::k_tiled_jobbase<<<1, ((n_exp + 31) / 32) * 32, 0, stream>>>(cnt, n_exp, jbase, njobs);
    moe_tiled_fill_tile_kernel<<<n_tiles, 256, (size_t) 8 * n_exp * sizeof(int), stream>>>(
            ids, n_pairs, n_exp, topk, cnt, jbase, tile, jobs_gu, jobs_dn);
    moe_tiled::k_tiled_f16<<<moe_tiled::tl_blocks(((size_t) n_tok * (size_t) lat + 7) / 8), 256, 0, stream>>>(
            x, x16, (size_t) n_tok * (size_t) lat);
    if (lay.up) {
        moe_tiled::tiled_gemm_launch<true, true, true>(up_w, up_stride, jobs_gu, njobs, x16, lat, h16, n_ff, lat,
                                                       grid_jobs, stream);
    } else {
        moe_tiled::tiled_gemm_launch<false, true, true>(up_w, up_stride, jobs_gu, njobs, x16, lat, h16, n_ff, lat,
                                                        grid_jobs, stream);
    }
    if (lay.down) {
        moe_tiled::tiled_gemm_launch<true, false, false>(down_w, down_stride, jobs_dn, njobs, h16, n_ff, y, lat,
                                                         n_ff, grid_jobs, stream);
    } else {
        moe_tiled::tiled_gemm_launch<false, false, false>(down_w, down_stride, jobs_dn, njobs, h16, n_ff, y, lat,
                                                          n_ff, grid_jobs, stream);
    }
    if ((accum_stride % 4) == 0) {
        const size_t n4 = (size_t) n_tok * (size_t) (lat >> 2);
        moe_tiled_mix_fast_kernel<<<moe_tiled::tl_blocks(n4), 256, 0, stream>>>(y, wts, topk, n_tok, lat, accum,
                                                                                accum_stride);
    } else {
        moe_tiled::k_tiled_mix<<<moe_tiled::tl_blocks((size_t) n_tok * (size_t) lat), 256, 0, stream>>>(
                y, wts, topk, n_tok, lat, accum, accum_stride);
    }
    return true;
}

// The whole union pass: histogram (rows_moe's kernel), up, down. The caller's buffers are hist_ints(n_pairs) ints,
// n_pairs * n_ff floats of gu (n_pairs = n_tok * topk), n_pairs * lat floats of y and max(rt) ints of tickets.
// `lay` names each routed matrix's layout, as moe_fused_ex does: a packed one is chonk_moe_pack.hpp's planes, in
// place, the same bytes a block. Returns false when the shape is outside this path (the caller runs its per-row fused
// loop instead), including the mixed layout this kernel cannot serve.
inline bool moe_chunk_union(int n_exp, const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                            int n_ff, int lat, const int * ids, const float * wts, int topk, int n_tok,
                            const float * x, float * gu, float * y, int * hist, int * tickets, float * accum,
                            int accum_stride, const chunk_cfg & cfg, MoeLayout lay = MoeLayout{},
                            cudaStream_t stream = nullptr) {
    const int n_pairs = n_tok * topk;
    if (n_exp <= 0 || n_exp > 1024 || n_tok <= 0 || topk <= 0 || n_pairs > 65535) return false;
    if (n_ff <= 0 || lat <= 0 || (n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) return false;
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr || gu == nullptr ||
        y == nullptr || hist == nullptr || tickets == nullptr || accum == nullptr) {
        return false;
    }
    // The tensor-core tiled path (chonk_moe_tiled.cuh), default on behind CHONK_MOE_TILED and the measured width
    // threshold (CHONK_MOE_TILED_MIN lets an A/B force either path).
    if (n_tok >= moe_tiled_min_tok() && moe_tiled_enabled()) {
        if (moe_tiled_union_fast(n_exp, up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, topk, n_tok, x,
                                 gu, y, hist, accum, accum_stride, lay, stream)) {
            return true;
        }
    }
    if (cfg.rt <= 0) return false;
    // The down tile is mt * 4160 B at n_ff = 2048 (mt8 33 KB, mt16 65 KB): 48 KB is the ceiling the shape search
    // settled on, and a wider tile than 8 reads fewer bytes and runs no faster (measured at T = 256 below).
    if ((size_t) cfg.mt * mxfp4_half2_smem(n_ff) > 48u * 1024u) return false;

    if (lay.up != lay.down) return false;  // one kernel body reads both matrices, so it reads them the same way
    if (lay.up && (!moe_pack_ok(lat / MXFP4_QK, n_ff) || !moe_pack_ok(n_ff / MXFP4_QK, lat))) return false;

    moe_rows_hist(ids, n_pairs, n_exp, hist, stream);

    const int rt = cfg.rt;
    const bool pk = lay.up;
    switch (cfg.mt * 100 + cfg.rpw * 10 + cfg.warps) {
        case 424:
            moe_chunk_launch<4, 2, 4, MOE_CHUNK_MINB_424>(pk, up_w, up_stride, down_w, down_stride, hist, x, lat,
                                                          topk, gu, n_ff, wts, y, accum, accum_stride, n_tok,
                                                          n_pairs, tickets, rt, stream);
            return true;
        case 428:
            moe_chunk_launch<4, 2, 8, MOE_CHUNK_MINB_428>(pk, up_w, up_stride, down_w, down_stride, hist, x, lat,
                                                          topk, gu, n_ff, wts, y, accum, accum_stride, n_tok,
                                                          n_pairs, tickets, rt, stream);
            return true;
        case 448:
            moe_chunk_launch<4, 4, 8, MOE_CHUNK_MINB_448>(pk, up_w, up_stride, down_w, down_stride, hist, x, lat,
                                                          topk, gu, n_ff, wts, y, accum, accum_stride, n_tok,
                                                          n_pairs, tickets, rt, stream);
            return true;
        case 828:
            moe_chunk_launch<8, 2, 8, MOE_CHUNK_MINB_828>(pk, up_w, up_stride, down_w, down_stride, hist, x, lat,
                                                          topk, gu, n_ff, wts, y, accum, accum_stride, n_tok,
                                                          n_pairs, tickets, rt, stream);
            return true;
        case 848:
            moe_chunk_launch<8, 4, 8, MOE_CHUNK_MINB_848>(pk, up_w, up_stride, down_w, down_stride, hist, x, lat,
                                                          topk, gu, n_ff, wts, y, accum, accum_stride, n_tok,
                                                          n_pairs, tickets, rt, stream);
            return true;
        case 844:
            moe_chunk_launch<8, 4, 4, MOE_CHUNK_MINB_844>(pk, up_w, up_stride, down_w, down_stride, hist, x, lat,
                                                          topk, gu, n_ff, wts, y, accum, accum_stride, n_tok,
                                                          n_pairs, tickets, rt, stream);
            return true;
        default:
            return false;
    }
}

// The default config's entry point (the call site uses this).
inline bool moe_chunk_union(int n_exp, const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                            int n_ff, int lat, const int * ids, const float * wts, int topk, int n_tok,
                            const float * x, float * gu, float * y, int * hist, int * tickets, float * accum,
                            int accum_stride, MoeLayout lay = MoeLayout{}, cudaStream_t stream = nullptr) {
    return moe_chunk_union(n_exp, up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, topk, n_tok, x, gu, y,
                           hist, tickets, accum, accum_stride, moe_chunk_cfg(n_tok), lay, stream);
}

constexpr int moe_chunk_tickets(int rt) { return rt; }

}  // namespace moe_chunk
}  // namespace fnx
