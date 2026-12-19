// One MoE layer's routed experts in two launches, the router's ids and weights read on the device.
//
// The loop this replaces (chonk_forward.cu's moe_part1) copies the ten ids to the host and then, per expert, launches
// an up matvec, a squared-relu, a down matvec and an axpy: one blocking 40-byte D2H, one memset and 40 kernels for
// each layer and card, 28 layers a token. Here the same work is two kernels and no host round trip:
//
//   launch 1  moe_up_act_kernel     grid (blocks(n_ff), 1, n_exp)    gu[k] = sqrelu(clamp(W_up[ids[k]] x))
//   launch 2  moe_down_mix_kernel   grid (blocks(lat), 1, n_exp)     accum  = sum_k wts[k] * W_down[ids[k]] gu[k]
//
// The activation is staged once per block as transposed half2 (moe_stage_half2), a warp's lane takes every 32nd
// block of its row, four half2 accumulators per block so the four f16 chains stay independent, the block scale in
// f32 and a warp shuffle reduce.
//
// The weights are the GGUF's own 17-byte MXFP4 blocks: a card's expert stack is 24 of the 26.8 GB its arena holds,
// so a packed copy (codes and scales in separate arrays, 17 bytes a block still) does not fit, and the layout is not
// repacked in place because the arena is the loader's and other paths may read it. What the 17-byte block costs a
// kernel is the *shape* of its load: `mxfp4_block` is 1-byte aligned, so a struct copy compiles to 17 `LDG.E.U8`
// (17 memory instructions for 17 bytes, each spreading over the warp's 544-byte span). moe_codes16 instead takes
// the block's 16 code bytes as five 4-byte-aligned `LDG.E.U32` and four PRMT byte gathers, so a block is 5 aligned
// 32-bit loads.
//
// The nibbles are then decoded with the PRMT table trick (mxfp4p_decode8 in chonk_mxfp4_pack.cuh): the doubled E2M1
// magnitudes 0,1,2,3,4,6,8,12 fit the high byte of their f16 pattern, so 10 PRMT + 5 integer ops turn 4 packed
// nibble bytes into the four __half2 pairs of their 8 values, with no lookup in memory and no indexed constant load
// (the half2 kernel's mxfp4_e2m1_half_bits serializes the warp on a per-lane table index). The f16 rounding per
// product is unchanged, and the eight accumulation steps are fed to the four h0..h3 chains in the half2 kernel's
// order, so a row is bit for bit mxfp4_matvec_half2_kernel's own but for nibble 8 (the decoder's -0.0 against the
// int8 table's +0.0, which no f16 sum can tell apart).
//
// Launch 2's weighted add is the reference's order: the axpy loop adds expert k with fmaf(y_k, wts[k], accum) for k
// ascending, so the block that finishes an output row group last sums the ten experts' rows in that same order. The
// last-block ticket is a per-row-group counter the up kernel zeroes, so a call needs no memset, no D2H and no second
// round of launches.
//
// The loader can also hold the experts in the prepacked MXFP4 layout (chonk_moe_pack.hpp: an expert's 16 code bytes a
// block ascending, then its block scales, 17 bytes a block still, repacked in place while the arena is staged). It is
// the ninfer-volta load-time prepack ported to these shapes, and like the Q8 32+4 arena it is a switch: with
// CHONK_NOPACK or without CHONK_MOE_PACK the arena is ggml's 17-byte blocks and this header's default path is the one
// below, bit for bit. With it, a block is one LDG.E.128 and one scale byte instead of five 32-bit loads and four PRMT,
// and the nibbles are the same bytes in the same order, so moe_block_dot and the result are unchanged.
//
// The splits the forward uses are the plan's: a card holds a row range of every expert's up matrix (n_ff rows of 768)
// and a compacted column range of every expert's down matrix (n_ff of 4096 columns, rows contiguous), i.e. the up
// rows and the down columns both number n_ff and an expert's block is w + ids[k] * stride.

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_pack.hpp"
#include "chonk_mxfp4.cuh"
#include "chonk_mxfp4_pack.cuh"

namespace fnx {

// One warp per row, WARPS rows per block. tools/chonk_moe_fused_test.cu -sweep on ten real blk.10 experts, GPU1, min
// of five blocks each, the card's 2048 / 2048 slice (up / down, us):
//
//   warps/block    4       8      16      32
//   up          20.3    19.8    20.3    22.0
//   down        21.5    18.9    16.8    16.5
//
// The up matvec's rows are 24 blocks wide, so its 256 blocks an expert keep the grid wide and it gains nothing from
// wider blocks; the down matvec stages twice the activation (2048 values against 768) for half as many rows, so its
// per-block cost falls with width, and 16 keeps the whole 4096-row expert shape near its own best (31.8 us at 16
// against 37.9 at 4).
constexpr int MOE_FUSED_UP_WARPS = 8;
// The four-row shape (moe_up_act4_kernel): eight warps a block, four rows a warp, so a block covers 32 up rows.
constexpr int MOE_FUSED_UP4_WARPS = 8;
constexpr int MOE_FUSED_DOWN_WARPS = 16;

// Rows a warp, and the width x rows sweep that picks them (tools/chonk_moe_fused2_test.cu -sweep, blk.10's real
// weights, the plan's two-card split, min of 400 round-robin rounds on two V100s, us a call, GB/s in brackets):
//
//   kernel                  w8/r1      w4/r1   w16/r1   w8/r2   w16/r2      w16/r4   w16/r6   w32/r3
//   moe_up_act (8.36 MB)  23.6 [355]  23.6    24.6     22.5    23.6        -        -        -
//   moe_down   (15.0 MB)  36.9 [408]   -      32.9     38.9    29.6 [508]  30.7     29.7     29.7
//
// Both matvecs read their weights at 355-508 GB/s of a card's ~725, and the sweep says that is not the load pattern's
// doing: reading these matrices with the same 17-byte-stride loads and nothing else comes out at 705-717 GB/s, and the
// up kernel takes 22.3 us on its 8.36 MB against 21.5 us on a 0.84 MB working set that stays in L2. What is left is the
// staged activation and the decode's integer work, which is why the two levers here are the ones that cut both per
// row: rows a warp (the staging is amortized over more rows, and a warp has a second row's loads in flight while the
// first decodes) and the width (16 warps amortize the down matvec's 8 KB stage over 32 rows instead of 16). The up
// matvec's rows are 24 blocks wide, so a warp already covers a row's whole block list: two rows a warp, 22.5 us. The
// down matvec's 768 rows reach a block 32 at a time at 16 warps and two rows a warp, 29.6 us against 32.9 for one;
// four and six rows measure 30.7 and 29.7, so two keeps the smaller grid step. The tail (q8) keeps one row a warp --
// at 16 warps its quantize is already amortized over 16 rows, and two rows only halves the block count (21.5 against
// 19.4 us).
constexpr int MOE_FUSED_UP_ROWS = 2;
constexpr int MOE_FUSED_DOWN_ROWS = 2;

// At decode's width (tools/chonk_moe_fused2_test.cu -sweep, blk.10's two-card slice, ten experts, min of 5 blocks of
// 100, GPU1, loadavg 2.9):
//
//   up, 8.36 MB              w8/r2 17-byte     packed       four-row 17-byte   four-row packed
//   us / GB/s                21.1 [395]        21.9 [381]   16.4 [509]         15.1 [555]
//   down + shared up, 15.04 MB   16 warps, two rows 17-byte 27.2 [553]    packed down 27.1 [555]
//
// The four-row shape (moe_up_act4_kernel) is the chunk union's: a 24-block row leaves 8 of 32 lanes idle on the
// row-a-warp map, so a warp takes four rows, eight lanes a row and three blocks a lane, and the p-grouped activation
// tile lets a block's sixteen half2 come as four 16-byte shared loads. It uses 60 registers, so an SM holds four
// blocks of eight warps (32 warps) against the row-a-warp kernel's six (48): the served path still takes it. The
// packed arena wins only on this shape -- on the row-a-warp map a lane has one block's two loads in flight against
// five, so packed read 381 against 395 GB/s. On the four-row shape it reads 555 against 509.
//
// In the served path (nsys, 1904 calls = 28 layers x 2 cards x 34 tokens; base -> this header, loadavg 2.8-3.4) the
// up goes 20.56 -> 17.42 us (406 -> 480 GB/s), the down/shared-up 27.93 -> 28.11 (538 -> 535), the tail 18.13 ->
// 17.67 (438 -> 449), and two interleaved runs each at 256 tokens (loadavg 3.6-3.9) read 8.680 -> 8.530 ms a token
// (115.0-115.5 -> 117.2 tok/s). Packing the routed pair as well through moe_fused2's MoeLayout (CHONK_MOE_PACK) took
// the up to 16.90 us but the down to 28.90 and the token to 8.625 against 8.563 ms before the Q8 reader change, so the
// default keeps ggml's 17-byte blocks; the packed readers are there for a caller that wants them. The ten experts are
// already one launch (grid.z): a flat job-table grid measured 21.7 against 21.1 us, so the z dimension is not the cost.

// A block's staged activation as half2: xs[p * (nb + 1) + kb] for half2 p of block kb, the odd stride putting lanes on
// distinct banks. The same bytes mxfp4_matvec_half2_kernel stages, from a float4 read of x (16-byte aligned, n_in a
// multiple of 4).
__device__ __forceinline__ void moe_stage_half2(__half2 * xs, const float * __restrict__ x, int n_in) {
    const int stride = (n_in >> 5) + 1;
    const int n4 = n_in >> 2;
    const float4 * x4 = (const float4 *) x;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        const int kb = i >> 3;      // 8 float4 per 32-value block
        const int p = 2 * (i & 7);  // half2 p holds elements 2p, 2p + 1
        xs[p * stride + kb] = __floats2half2_rn(v.x, v.y);
        xs[(p + 1) * stride + kb] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
}

// A block's 16 code bytes from the 17-byte layout, p pointing at the first of them: an aligned LDG.E.128 needs a
// 16-byte boundary the block does not have (its codes start at 17 * kb + 1), so read the five 32-bit words from the
// 4-byte-aligned base and gather each output word with one PRMT (the byte selector is that base's offset, 0..3, so
// the four bytes always come from one 8-byte window). Five aligned 32-bit loads per block against the 17 bytes of a
// struct copy. The fifth word is only needed when the codes start off a 4-byte boundary; its load is clamped to the
// fourth word otherwise, which the same selector turns into the fourth word again. Note the fifth word reaches at
// most 3 bytes past the block's codes (the next block's scale byte and codes) -- the last block of an expert stack
// reads its last 4 bytes from whatever the caller's stack is followed by.
__device__ __forceinline__ uint4 moe_codes16(const uint8_t * __restrict__ p) {
    const unsigned o = (unsigned) ((uintptr_t) p & 3u);
    const uint32_t * w = (const uint32_t *) ((uintptr_t) p & ~(uintptr_t) 3u);
    const uint32_t sel = 0x3210u + o * 0x1111u;  // bytes o..o+3, o+4.. of the two operands
    const uint32_t w0 = __ldcs(w + 0), w1 = __ldcs(w + 1), w2 = __ldcs(w + 2);
    const uint32_t w3 = __ldcs(w + 3), w4 = __ldcs(w + (o != 0 ? 4 : 3));
    uint4 c;
    c.x = __byte_perm(w0, w1, sel);
    c.y = __byte_perm(w1, w2, sel);
    c.z = __byte_perm(w2, w3, sel);
    c.w = __byte_perm(w3, w4, sel);
    return c;
}

// A block's 16 code bytes and its E8M0 scale in one go: moe_codes16's five aligned 32-bit loads taken at the block's
// own 4-byte-aligned base, so the scale byte is a shift of the first word rather than a sixth load of its own. The
// window is the same 20 bytes moe_codes16 reads -- for the last block of an expert stack that is three bytes past the
// block's codes.
struct moe_blk17 {
    uint4 c;
    float sc;
};

__device__ __forceinline__ moe_blk17 moe_load_block(const uint8_t * __restrict__ blk) {
    const unsigned o = (unsigned) ((uintptr_t) blk & 3u);
    const uint32_t * w = (const uint32_t *) ((uintptr_t) blk & ~(uintptr_t) 3u);
    const uint32_t sel = 0x3210u + (o + 1u) * 0x1111u;  // the codes start one byte into the window
    const uint32_t w0 = __ldcs(w + 0), w1 = __ldcs(w + 1), w2 = __ldcs(w + 2);
    const uint32_t w3 = __ldcs(w + 3), w4 = __ldcs(w + 4);
    moe_blk17 b;
    b.c.x = __byte_perm(w0, w1, sel);
    b.c.y = __byte_perm(w1, w2, sel);
    b.c.z = __byte_perm(w2, w3, sel);
    b.c.w = __byte_perm(w3, w4, sel);
    b.sc = mxfp4_scale((uint8_t) (w0 >> (8 * o)));
    return b;
}

// A block from the prepacked layout (chonk_moe_pack.hpp): off an expert's slice base `ew`, block kb of row r has its
// 16 code bytes at ew + (r * nb + kb) * 16 -- one 16-byte-aligned LDG.E.128 -- and its scale at ew + rows * nb * 16,
// which a warp reads as 32 consecutive bytes.
__device__ __forceinline__ moe_blk17 moe_load_block_p(const uint8_t * __restrict__ ew, int nb, int rows, int r,
                                                      int kb) {
    moe_blk17 b;
    b.c = __ldcs(reinterpret_cast<const uint4 *>(ew + ((size_t) r * nb + kb) * MOE_PACK_CODE_BYTES));
    b.sc = mxfp4_scale(__ldg(ew + (size_t) rows * (size_t) nb * MOE_PACK_CODE_BYTES + (size_t) r * nb + kb));
    return b;
}

// One block's 32 products against the staged activation, added to acc: 16 __hfma2, the four f16 chains fed in the
// mxfp4_matvec_half2_kernel/step order (steps i = 0..7: the low nibbles of code word i for i < 4, the high nibbles of
// word i - 4 above that, half2 pairs 2i and 2i + 1), and the block scale multiplying the chain sum in f32.
__device__ __forceinline__ float moe_block_dot(const moe_blk17 & b, const __half2 * __restrict__ xs, int stride,
                                               int kb, float acc) {
    const uint4 c = b.c;
    __half2 w[16];  // word j: values 4j,4j+1 | 4j+2,4j+3 | 16+4j,16+4j+1 | 16+4j+2,16+4j+3
    mxfp4p_decode8(c.x, w[0], w[1], w[2], w[3]);
    mxfp4p_decode8(c.y, w[4], w[5], w[6], w[7]);
    mxfp4p_decode8(c.z, w[8], w[9], w[10], w[11]);
    mxfp4p_decode8(c.w, w[12], w[13], w[14], w[15]);
    const __half2 zero = __floats2half2_rn(0.0f, 0.0f);
    __half2 h0 = zero, h1 = zero, h2 = zero, h3 = zero;
    h0 = __hfma2(w[0], xs[0 * stride + kb], h0);   // i = 0: word 0, values 0..3
    h1 = __hfma2(w[1], xs[1 * stride + kb], h1);
    h2 = __hfma2(w[4], xs[2 * stride + kb], h2);   // i = 1: word 1, values 4..7
    h3 = __hfma2(w[5], xs[3 * stride + kb], h3);
    h0 = __hfma2(w[8], xs[4 * stride + kb], h0);   // i = 2: word 2, values 8..11
    h1 = __hfma2(w[9], xs[5 * stride + kb], h1);
    h2 = __hfma2(w[12], xs[6 * stride + kb], h2);  // i = 3: word 3, values 12..15
    h3 = __hfma2(w[13], xs[7 * stride + kb], h3);
    h0 = __hfma2(w[2], xs[8 * stride + kb], h0);   // i = 4: word 0, values 16..19
    h1 = __hfma2(w[3], xs[9 * stride + kb], h1);
    h2 = __hfma2(w[6], xs[10 * stride + kb], h2);  // i = 5: word 1, values 20..23
    h3 = __hfma2(w[7], xs[11 * stride + kb], h3);
    h0 = __hfma2(w[10], xs[12 * stride + kb], h0);  // i = 6: word 2, values 24..27
    h1 = __hfma2(w[11], xs[13 * stride + kb], h1);
    h2 = __hfma2(w[14], xs[14 * stride + kb], h2);  // i = 7: word 3, values 28..31
    h3 = __hfma2(w[15], xs[15 * stride + kb], h3);
    const float s = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                    ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
    return fmaf(s, b.sc, acc);
}

// One row of an MXFP4 matrix times the staged activation; the sum is the row's dot product on lane 0 (a warp takes a
// row). A lane's blocks are every 32nd of the row, ascending, so the block chain order and the scale fma are the
// reference's whatever the schedule: the next block's five loads are issued before the current block's decode, which
// keeps two blocks' worth of them in flight per lane.
__device__ __forceinline__ float moe_row_packed(const uint8_t * __restrict__ row_w, const __half2 * __restrict__ xs,
                                                int nb, int lane) {
    const int stride = nb + 1;
    float acc = 0.0f;
    int kb = lane;
    moe_blk17 b;
    if (kb < nb) {
        b = moe_load_block(row_w + (size_t) kb * sizeof(mxfp4_block));
    }
    while (kb < nb) {
        const int kb_next = kb + 32;
        moe_blk17 bn;
        if (kb_next < nb) {
            bn = moe_load_block(row_w + (size_t) kb_next * sizeof(mxfp4_block));
        }
        acc = moe_block_dot(b, xs, stride, kb, acc);
        b = bn;
        kb = kb_next;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return acc;
}

// moe_row_packed on the prepacked layout: row r of the expert at `ew` (rows * nb blocks a plane), the same lane
// schedule, the same chain order and the same two-block prefetch, so a row's result is the unpacked read's bit for bit.
__device__ __forceinline__ float moe_row_packed_p(const uint8_t * __restrict__ ew, const __half2 * __restrict__ xs,
                                                  int nb, int rows, int r, int lane) {
    const int stride = nb + 1;
    float acc = 0.0f;
    int kb = lane;
    moe_blk17 b;
    if (kb < nb) {
        b = moe_load_block_p(ew, nb, rows, r, kb);
    }
    while (kb < nb) {
        const int kb_next = kb + 32;
        moe_blk17 bn;
        if (kb_next < nb) {
            bn = moe_load_block_p(ew, nb, rows, r, kb_next);
        }
        acc = moe_block_dot(b, xs, stride, kb, acc);
        b = bn;
        kb = kb_next;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return acc;
}

// The layout switch: PACKED reads chonk_moe_pack.hpp's planes off the expert's base (w + ids[k] * w_stride), false
// ggml's 17-byte blocks off the row's base.
template <bool PACKED>
__device__ __forceinline__ float moe_row_any(const uint8_t * __restrict__ ew, const __half2 * __restrict__ xs,
                                             int nb, int rows, int r, int lane) {
    if constexpr (PACKED) {
        return moe_row_packed_p(ew, xs, nb, rows, r, lane);
    } else {
        return moe_row_packed(ew + (size_t) r * nb * sizeof(mxfp4_block), xs, nb, lane);
    }
}

// gu[k * n_out + row] = sqrelu(clamp(W_up[ids[k]] x)) for every up row of every selected expert. Activations are the
// shared latent, staged once per block. Block (0, 0, 0) also zeroes the down launch's tickets, which run after.
//
// ROWS rows a warp, the warp's rows WARPS apart, so a block takes WARPS * ROWS rows and stages the activation over
// more of them.
template <int WARPS, int ROWS = 1, bool PACKED = false>
__global__ __launch_bounds__(32 * WARPS) void moe_up_act_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ ids,
        const float * __restrict__ x, float * __restrict__ gu, int n_out, int n_in,
        int * __restrict__ tickets, int n_tickets) {
    extern __shared__ __half2 xs[];
    if (blockIdx.x == 0 && blockIdx.z == 0) {
        for (int i = threadIdx.x; i < n_tickets; i += blockDim.x) tickets[i] = 0;
    }
    moe_stage_half2(xs, x, n_in);

    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const int row0 = blockIdx.x * (WARPS * ROWS) + (threadIdx.x >> 5);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = row0 + r * WARPS;
        if (row >= n_out) {
            break;  // uniform across the warp, so moe_row_packed's shuffle still sees every lane
        }
        const uint8_t * ew = w + (size_t) ids[blockIdx.z] * (size_t) w_stride;
        const float acc = moe_row_any<PACKED>(ew, xs, nb, n_out, row, lane);
        if (lane == 0) {
            gu[(size_t) blockIdx.z * n_out + row] = elem_sqrelu_clamp(acc);
        }
    }
}

// The chunk union's four-row up geometry at decode's one pair an expert (chonk_moe_chunk.cuh's
// moe_chunk_up_flat_kernel): a warp runs four output rows, eight lanes a row and three blocks a lane, so a 24-block
// row's eight idle lanes become three other rows' blocks and the tree's shfl-by-16 and shfl-by-8 steps are those
// lanes' own leaves. Only shapes whose rows are 16..24 blocks use it (as the chunk launcher does); wider rows keep
// moe_up_act_kernel's full lane map.
//
// The activation is staged p-grouped -- xs[((pg * nb) + kb) * 4 + (p & 3)] -- so a lane's sixteen half2 for a block
// are four 16-byte shared loads (chunk_xv4's layout). The block's 32 products and the four f16 chains are
// moe_block_dot's, expression for expression, and the leaves enter in the reference's tree order (block t and t + 16
// first, then t + 8), so a row is moe_row_packed's value bit for bit whatever the layout.
__host__ __device__ constexpr int moe4_pgrp(int pg, int nb, int kb) { return (pg * nb + kb) * 4; }

__device__ __forceinline__ void moe4_stage(__half2 * __restrict__ xs, const float * __restrict__ x, int n_in,
                                           int nb) {
    const int n4 = n_in >> 2;
    const float4 * x4 = (const float4 *) x;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        const int kb = i >> 3, p = 2 * (i & 7);
        __half2 * d = xs + moe4_pgrp(p >> 2, nb, kb) + (p & 3);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
}

// A block's 16 half2 from the p-grouped tile: four 16-byte loads.
__device__ __forceinline__ void moe4_xv(const __half2 * __restrict__ xs, int nb, int kb, __half2 * __restrict__ xv) {
    const uint4 * q = reinterpret_cast<const uint4 *>(xs);
#pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
        const uint4 v = q[moe4_pgrp(pg, nb, kb) >> 2];
        xv[4 * pg + 0] = *reinterpret_cast<const __half2 *>(&v.x);
        xv[4 * pg + 1] = *reinterpret_cast<const __half2 *>(&v.y);
        xv[4 * pg + 2] = *reinterpret_cast<const __half2 *>(&v.z);
        xv[4 * pg + 3] = *reinterpret_cast<const __half2 *>(&v.w);
    }
}

// moe_block_dot's chain sum with the activation already in registers.
__device__ __forceinline__ float moe4_chain_sum(const __half2 * __restrict__ w, const __half2 * __restrict__ xv) {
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

// One block's leaf of a row, added to v: moe_block_dot with a zero accumulator, so the caller can fold the leaves in
// the reference shuffle tree's order.
__device__ __forceinline__ void moe4_leaf_add(const moe_blk17 & b, const __half2 * __restrict__ xs, int nb, int kb,
                                              float & v) {
    __half2 w[16];
    mxfp4p_decode8(b.c.x, w[0], w[1], w[2], w[3]);
    mxfp4p_decode8(b.c.y, w[4], w[5], w[6], w[7]);
    mxfp4p_decode8(b.c.z, w[8], w[9], w[10], w[11]);
    mxfp4p_decode8(b.c.w, w[12], w[13], w[14], w[15]);
    __half2 xv[16];
    moe4_xv(xs, nb, kb, xv);
    v += fmaf(moe4_chain_sum(w, xv), b.sc, 0.0f);
}

// One block from either layout, as moe_row_any's readers take it.
template <bool PACKED>
__device__ __forceinline__ moe_blk17 moe4_load(const uint8_t * __restrict__ ew, int nb, int rows, int r, int kb) {
    if constexpr (PACKED) {
        return moe_load_block_p(ew, nb, rows, r, kb);
    } else {
        return moe_load_block(ew + (size_t) r * nb * sizeof(mxfp4_block) + (size_t) kb * sizeof(mxfp4_block));
    }
}

// gu[k * n_out + row] = sqrelu(clamp(W_up[ids[k]] x)) with WARPS warps a block, four rows a warp and eight lanes a
// row. Only rows of 16..24 blocks a lane are this shape; n_out must be at least 1.
template <int WARPS, bool PACKED = false>
__global__ __launch_bounds__(32 * WARPS, 4) void moe_up_act4_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ ids,
        const float * __restrict__ x, float * __restrict__ gu, int n_out, int n_in,
        int * __restrict__ tickets, int n_tickets) {
    extern __shared__ __half2 xs[];
    if (blockIdx.x == 0 && blockIdx.z == 0) {
        for (int i = threadIdx.x; i < n_tickets; i += blockDim.x) tickets[i] = 0;
    }
    const int nb = n_in >> 5;
    moe4_stage(xs, x, n_in, nb);
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 3, t = lane & 7;
    const int row0 = blockIdx.x * (WARPS * 4) + warp * 4;
    const int row = row0 + g < n_out ? row0 + g : n_out - 1;
    const int kb0 = t, kb1 = 8 + t, kb2 = 16 + t;
    const bool has2 = kb2 < nb;
    const uint8_t * ew = w + (size_t) ids[blockIdx.z] * (size_t) w_stride;
    const moe_blk17 b0 = moe4_load<PACKED>(ew, nb, n_out, row, kb0);
    const moe_blk17 b1 = moe4_load<PACKED>(ew, nb, n_out, row, kb1);
    const moe_blk17 b2 = has2 ? moe4_load<PACKED>(ew, nb, n_out, row, kb2) : moe_blk17{};
    float v = 0.0f;
    moe4_leaf_add(b0, xs, nb, kb0, v);
    if (has2) moe4_leaf_add(b2, xs, nb, kb2, v);
    moe4_leaf_add(b1, xs, nb, kb1, v);

    // The rest of the reference tree: shfl by 4, 2 and 1 within each eight-lane row. Lane 8g's value is the row's
    // total; one lane a row collects it for the clamp.
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    const float lead = __shfl_sync(0xffffffffu, v, 8 * (lane & 3));
    if (lane < 4 && row0 + lane < n_out) {
        gu[(size_t) blockIdx.z * n_out + row0 + lane] = elem_sqrelu_clamp(lead);
    }
}

// One output row of the routed mix: sum_k wts[k] * y[k][rr] in ascending k with the reference's fmaf chain. y is
// read through a volatile pointer (it was written by other blocks before the ticket), and four of its loads are
// issued before their fmafs so the last block's ten L2 round trips overlap instead of serialising behind the chain.
__device__ __forceinline__ float moe_mix_row(const volatile float * __restrict__ vy, const float * __restrict__ wts,
                                             int n_out, int n_exp, int rr) {
    float a = 0.0f;
    int kk = 0;
    for (; kk + 3 < n_exp; kk += 4) {
        const float y0 = vy[(size_t) kk * n_out + rr];
        const float y1 = vy[(size_t) (kk + 1) * n_out + rr];
        const float y2 = vy[(size_t) (kk + 2) * n_out + rr];
        const float y3 = vy[(size_t) (kk + 3) * n_out + rr];
        a = fmaf(y0, wts[kk], a);
        a = fmaf(y1, wts[kk + 1], a);
        a = fmaf(y2, wts[kk + 2], a);
        a = fmaf(y3, wts[kk + 3], a);
    }
    for (; kk < n_exp; ++kk) {
        a = fmaf(vy[(size_t) kk * n_out + rr], wts[kk], a);
    }
    return a;
}

// y[k * n_out + row] = W_down[ids[k]] gu[k]; the block that finishes an output row group last adds the ten experts'
// rows with their weights, in id order, into accum. ROWS rows a warp, the warp's rows WARPS apart.
template <int WARPS, int ROWS = 1, bool PACKED = false>
__global__ __launch_bounds__(32 * WARPS) void moe_down_mix_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ ids,
        const float * __restrict__ gu, int gu_n, const float * __restrict__ wts,
        float * __restrict__ y, float * __restrict__ accum, int n_out, int n_in, int n_exp,
        int * __restrict__ tickets) {
    extern __shared__ __half2 xs[];
    const int k = blockIdx.z;
    moe_stage_half2(xs, gu + (size_t) k * gu_n, n_in);

    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const int row0 = blockIdx.x * (WARPS * ROWS) + (threadIdx.x >> 5);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = row0 + r * WARPS;
        if (row >= n_out) {
            break;  // uniform across the warp
        }
        const uint8_t * ew = w + (size_t) ids[k] * (size_t) w_stride;
        const float acc = moe_row_any<PACKED>(ew, xs, nb, n_out, row, lane);
        if (lane == 0) {
            y[(size_t) k * n_out + row] = acc;
        }
    }

    // The experts' rows reach L2 before the ticket moves; the last block of a row group reads them all back, the
    // volatile loads bypassing whatever this SM still has cached.
    __shared__ int s_done;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_done = atomicAdd(tickets + blockIdx.x, 1) + 1;
    }
    __syncthreads();
    if (s_done != n_exp) {
        return;
    }
    const volatile float * vy = y;
    for (int r = threadIdx.x; r < WARPS * ROWS; r += blockDim.x) {
        const int rr = blockIdx.x * (WARPS * ROWS) + r;
        if (rr >= n_out) {
            continue;
        }
        accum[rr] = moe_mix_row(vy, wts, n_out, n_exp, rr);
    }
}

// What one call needs beside the weights: the ten experts' activations, their down rows, and one ticket per down row
// group. gu is n_exp * n_ff floats, y is n_exp * lat floats, tickets moe_down_blocks(lat) ints (the up kernel zeroes
// them on every call).
struct MoeFusedScratch {
    float * gu = nullptr;
    float * y = nullptr;
    int * tickets = nullptr;
};

// One warp per ROWS rows, so a block of 32 * WARPS threads takes WARPS * ROWS rows. The fused launches below run one
// row a warp; tools/chonk_moe_fused2_test.cu's -sweep measures the ROWS > 1 shapes against them.
constexpr int moe_up_blocks(int n_ff) {
    return (n_ff + MOE_FUSED_UP_WARPS - 1) / MOE_FUSED_UP_WARPS;
}

constexpr int moe_down_blocks(int lat) {
    return (lat + MOE_FUSED_DOWN_WARPS - 1) / MOE_FUSED_DOWN_WARPS;
}

// The same for the launches that pass ROWS. moe_up_blocks and moe_down_blocks stay the one-row-a-warp counts above:
// they size the tickets (a count that is only ever slack) and chonk_moe_sort.cuh's grid, whose kernels are one row a
// warp. Two rows a warp halves both, so the ticket count these launches need is met by the one-row count.
constexpr int moe_up_row_blocks(int n_ff) {
    return (n_ff + MOE_FUSED_UP_WARPS * MOE_FUSED_UP_ROWS - 1) / (MOE_FUSED_UP_WARPS * MOE_FUSED_UP_ROWS);
}

constexpr int moe_down_row_blocks(int lat) {
    return (lat + MOE_FUSED_DOWN_WARPS * MOE_FUSED_DOWN_ROWS - 1) / (MOE_FUSED_DOWN_WARPS * MOE_FUSED_DOWN_ROWS);
}

constexpr size_t moe_fused_gu_floats(int n_ff, int n_exp) { return (size_t) n_ff * (size_t) n_exp; }

constexpr size_t moe_fused_y_floats(int lat, int n_exp) { return (size_t) lat * (size_t) n_exp; }

// Which layout each routed expert matrix is in: false is ggml's 17-byte blocks, true chonk_moe_pack.hpp's planes.
// The loader packs them together (CHONK_MOE_PACK), so the two differ only while a caller converts one at a time.
struct MoeLayout {
    bool up = false;
    bool down = false;
};

// The two launches, on one layout pair.
template <bool UP_PACKED, bool DOWN_PACKED>
inline void moe_fused_launch(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                             int n_ff, int lat, const int * ids, const float * wts, int n_exp, const float * x,
                             float * accum, const MoeFusedScratch & s, cudaStream_t stream) {
    moe_up_act_kernel<MOE_FUSED_UP_WARPS, MOE_FUSED_UP_ROWS, UP_PACKED>
            <<<dim3(moe_up_row_blocks(n_ff), 1, n_exp), 32 * MOE_FUSED_UP_WARPS, mxfp4_half2_smem(lat), stream>>>(
                    (const uint8_t *) up_w, up_stride, ids, x, s.gu, n_ff, lat, s.tickets, moe_down_blocks(lat));
    moe_down_mix_kernel<MOE_FUSED_DOWN_WARPS, MOE_FUSED_DOWN_ROWS, DOWN_PACKED>
            <<<dim3(moe_down_row_blocks(lat), 1, n_exp), 32 * MOE_FUSED_DOWN_WARPS, mxfp4_half2_smem(n_ff), stream>>>(
                    (const uint8_t *) down_w, down_stride, ids, s.gu, n_ff, wts, s.y, accum, lat, n_ff, n_exp,
                    s.tickets);
}

inline bool moe_fused_shape_ok(int n_ff, int lat, int n_exp, const void * up_w, const void * down_w,
                               const int * ids, const float * wts, const float * x, const float * accum,
                               const MoeFusedScratch & s) {
    if (n_ff <= 0 || lat <= 0 || n_exp <= 0 || (n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) {
        return false;
    }
    return up_w != nullptr && down_w != nullptr && ids != nullptr && wts != nullptr && x != nullptr &&
           accum != nullptr && s.gu != nullptr && s.y != nullptr && s.tickets != nullptr;
}

// The same with each matrix's layout named: a packed one is the loader's planes (up_w and down_w point at the packed
// slices; the strides and every byte count are unchanged). A no-op on a shape the layout cannot hold (moe_pack_ok), so
// a caller that passes a packed tag for a shape the loader never packs cannot read past a plane.
inline void moe_fused_ex(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride, int n_ff,
                         int lat, const int * ids, const float * wts, int n_exp, const float * x, float * accum,
                         const MoeFusedScratch & s, MoeLayout lay, cudaStream_t stream = nullptr) {
    if (!moe_fused_shape_ok(n_ff, lat, n_exp, up_w, down_w, ids, wts, x, accum, s)) {
        return;
    }
    if (lay.up && !moe_pack_ok(lat / MXFP4_QK, n_ff)) return;
    if (lay.down && !moe_pack_ok(n_ff / MXFP4_QK, lat)) return;
    if (lay.up) {
        if (lay.down) moe_fused_launch<true, true>(up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, n_exp, x,
                                                   accum, s, stream);
        else moe_fused_launch<true, false>(up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, n_exp, x, accum,
                                           s, stream);
    } else if (lay.down) {
        moe_fused_launch<false, true>(up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, n_exp, x, accum, s,
                                      stream);
    } else {
        moe_fused_launch<false, false>(up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, n_exp, x, accum, s,
                                       stream);
    }
}

// accum[lat] = sum_k wts[k] * W_down[ids[k]] sqrelu(clamp(W_up[ids[k]] x)), two launches, ggml's 17-byte blocks. x is
// the latent, n_ff the card's expert width (up rows = down columns), lat the latent width (up columns = down rows). ids
// and wts are device arrays of n_exp; nothing is copied to the host. A no-op on a shape this path cannot take (n_ff or
// lat not a multiple of 32, or a null buffer), as the single-expert kernels are.
inline void moe_fused(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride, int n_ff,
                      int lat, const int * ids, const float * wts, int n_exp, const float * x, float * accum,
                      const MoeFusedScratch & s, cudaStream_t stream = nullptr) {
    moe_fused_ex(up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, n_exp, x, accum, s, MoeLayout{}, stream);
}

// Both matrices in the prepacked layout: the loader's pair, when CHONK_MOE_PACK stages them.
inline void moe_fused_packed(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                             int n_ff, int lat, const int * ids, const float * wts, int n_exp, const float * x,
                             float * accum, const MoeFusedScratch & s, cudaStream_t stream = nullptr) {
    moe_fused_ex(up_w, up_stride, down_w, down_stride, n_ff, lat, ids, wts, n_exp, x, accum, s, MoeLayout{true, true},
                 stream);
}

}  // namespace fnx
