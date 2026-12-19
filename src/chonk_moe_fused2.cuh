// The MoE layer's shared expert folded into the fused MoE's kernels.
//
// The structure is a port from ninfer-volta (https://github.com/drcain1/ninfer-volta, Apache License 2.0, Copyright
// the ninfer-volta authors): src/ops/moe/routed_swiglu/cuda/nvfp4/v100/softcap.cu -- group_small's grouped counters
// that need no cudaMemsetAsync (:255), vector_gate (:112), the grouped decode pair (:349, :570) and the partitioned
// down epilogue (:164, :236) -- and the same structure in src/ops/moe/kernels/cuda/block_scaled/nvfp4/v100/
// h2048_i512_e256_k8.cu (:256, :406, :487, :686, :844): one launch for the router and the shared expert's gate|up, the
// down epilogue writing its own sum instead of a partition buffer, and no memset of the counters. The kernels below are
// chonk's own; see NOTICE for the attribution.
//
// chonk_moe_fused.cuh runs the ten routed experts in two launches. What the forward does around it, per card and per
// MoE layer, is fifteen launches:
//
//    1  chonk_router            ids and weights for this row                    (moe_part1)
//    2  quantize sc             q8_1 blocks for the latent down matvec
//    3  latent down             latent = W_latent_down sc
//    4  moe_up_act              gu[k] = sqrelu(clamp(W_up[ids[k]] latent))
//    5  moe_down_mix            accum = sum_k wts[k] W_down[ids[k]] gu[k]
//       ---- the cards' 768-wide sum, then moe_part2 ----
//    6  elem_rms_norm           ln = rms(accum) * routed_norm
//    7  memset upd              0
//    8  quantize ln             q8_1 blocks for the latent up matvec
//    9  latent up               upd[row0..] = W_latent_up ln        (this card's rows)
//   10  quantize cur            q8_1 blocks for the shared up matvec
//   11  shared up               gu = W_up_sh cur                    (this card's rows)
//   12  sqrelu                  gu = sqrelu(gu)
//   13  quantize gu             q8_1 blocks for the shared down matvec
//   14  shared down             sh = W_down_sh gu                   (every output row, this card's columns)
//   15  add                     upd += sh
//
// This header folds the shared up into the fused MoE's second launch (5) and moe_part2's 7..15 into one launch after
// the norm, so a MoE layer is seven launches a card -- router, quantize sc, latent down, up, down + shared up, norm,
// tail -- fifteen before. Nothing is copied to the host and no shape changes. The one constraint is the split: a
// card's down columns and the shared up's activation must stay within ELEM_N values, which every two-card-and-up
// split of this model's 4096-value FF does (see moe2_shapes_ok).
//
// Measured (tools/chonk_moe_fused2_test.cu -reps 60, blk.10's real weights, ten real experts, min of five blocks, V100
// -- the shared expert and the latent up are this header's, the routed pair chonk_moe_fused.cuh's, both as they are):
//
//   per card, per MoE layer      part 1          part 2 (10 -> 2 launches)   layer
//     two cards (plan's split)   40.2 -> 50.6     50.2 -> 22.7               90.1 -> 73.1 us  (-17.0)
//     four cards                 25.6 -> 33.8     39.4 -> 15.2               64.7 -> 49.0 us  (-15.7)
//
// The run was taken while GPU0 was shared (46% in use), so the absolutes are high; the deltas are the card's own, and
// they are the same shape on a quiet card (part 1 grows by the shared up, part 2 falls by the eight launches it folds).
// Part 1 grows by the shared up's 18.1 us, which is what its own three launches cost, so the shared up is free of
// overhead inside the routed launch. Part 2's 39-50 us is the reference's ten launches: its norm is 3.5 us and its
// three q8 matvecs (13.8 MB of weights on two cards) run at 270-280 GB/s, which is not bandwidth but the 34-byte
// blocks' sixteen 2-byte loads a block -- matvec's shape, not this fold's (a whole 2048-wide q8 row takes that path at
// the same rate). The tail is 18.9 us for the same rows from two launches. The fold's gain is the launches: 8 a MoE
// layer a card (15 -> 7), so 8 x 28 MoE layers = 224 launches a token on two cards, 17-18 us a layer.
//
// Placement. The shared up needs `cur` (ready before moe_part1) and writes gu (2048 floats a card) that only the
// shared down reads, so it can join the down/mix launch: same stream, later launch, no dependency between the two
// halves. It cannot join the up launch: that launch runs eight warps to a block, two rows a warp, and a shared up block
// quantizes its whole 3072-wide activation first, which is the one cost here that wants eight warps to amortize (that
// launch's rows are 24 blocks wide, so a block per activation costs it nothing). The latent up is the opposite: its
// input is ln, the norm of the cards' summed routed output, so it can only run after the sum and the norm, i.e. after
// moe_part1's launches -- and the shared down's input gu is produced by that same shared up, so the shared down is in
// the same post-norm launch with no barrier between them.
//
// Decode MoE rates (2xV100-32GB, real blk.10 weights, two-card split; a single-card round-robin microbench of 20-call
// blocks vs the same kernels before, then CHONK_DECODE_PROF on the served path):
//   * the routed up's four-row kernel stays at 16.6 us (502 GB/s): its decode-only body is 9.5 us and its weight
//     load-only 12.0 us, and a coalesced uint4 weight copy into shared or a 4-PRMT decode measured no faster.
//   * down + shared up: 27.5 -> 25.0 us (547 -> 601 GB/s) with moe_down_shared_fold_kernel, bit-identical accum and
//     shgu. The 128 appended shared-up blocks were a second wave of 1.6 blocks an SM after the routed 240 (3 an SM);
//     spreading the 2048 shared-up rows over all 240 routed blocks removes that wave and the per-block quantize of
//     cur is one lane a block (warps 0..2, overlapped with the routed matvec).
//   * tail: 17.5 -> 15.6 us (452 -> 509 GB/s), bit-identical upd. moe2_quantize_fast replaces the per-block warp
//     quantize (its quantize-only kernel measured 5.6 us, 3.9 us of work) with one lane a block, and the two-card
//     split orders the latent and non-latent row blocks alternately so each SM's blocks get the same heavy/light mix.
//   * served decode: moe_fused 1.409 -> 1.370 ms/token and moe_tail 0.579 -> 0.560 ms/token (64 profiled tokens,
//     two cards, loadavg 5.4-6.8), the 256-token greedy bench 8.07 -> 7.96-7.98 ms/token (loadavg 5.4-6.0).
//
// Exactness. Every value here is the reference's, not merely close to it:
//   * the q8_1 blocks are q8_1_quantize_kernel's: one warp to a 32-value block, the same five xor-shuffled fmaxf
//     steps, d = m / 127, d == 0 stored as 1 and inverted to 0, rintf and the +-127 clamp (moe2_quantize_fast
//     computes the same max, scale and rounded-to-nearest-even integer with one lane a block and the float clamp
//     folded before the conversion);
//   * the q8_0 rows are q8_0_matvec_dp4a_kernel's: a lane takes every 32nd block of its row, dp4a into an int
//     accumulator, the block scale as q8_0_scale_kb(row) * xq.d, fmaf into the f32 accumulator, then the same
//     five-step shuffle reduce -- the same value whichever layout the row is in, since a dp4a group is exact whatever
//     it covers: the 34-byte reader's groups are its nine loads' four-byte windows (moe2_q8_row says why that is the
//     same sum), the packed reader's are the block's own ascending 32 codes, which is the reference's grouping;
//   * the activation is elem_sqrelu_clamp's own function, on the up row's f32 result;
//   * the add is the reference's order: upd[row] = (latent | 0.0f) + sh, the memset's +0 for the rows this card's
//     latent up does not write, then `a[i] += b[i]`.
// The redundant quantization (one per block, from an activation that is L2-resident -- 4.2 KB for cur, 2.8 KB for gu,
// 1 KB for ln as moe2_quantize stages them) is what buys the launches: the blocks that pay it write the blocks their own
// rows read, so no kernel barrier and no host round trip is needed.
//
// The weights are the plan's slices: a card's up_sh rows [row0, row0 + up_rows), its latent up rows [lat_row0,
// lat_row0 + lat_rows), and all of down_sh's output rows over its columns [col0, col0 + down_in). The shared up's rows
// are the shared down's columns (one ffn_up_shexp row per ffn_down_shexp column), so a card's gu is exactly the
// activation its own down rows read.
//
// The routed pair carries its own layout switch, as chonk_moe_fused.cuh's moe_fused_ex does: with CHONK_MOE_PACK's
// arena the up reads one LDG.E.128 and one scale byte a block instead of five aligned 32-bit loads and four PRMT, and
// the down the same, while a 34-byte block's planes are the default. moe_fused2 takes the pair's layout, and a packed
// tag on a shape moe_pack_ok rejects is a no-op rather than a read past a plane.
//
// The layout switch. Each of the three matrices carries its layout (chonk_q8_pack.cuh's 32+4 arena or ggml's 34-byte
// block) and the kernels are instantiated for it: moe2_q8p_row reads a packed block as two aligned LDG.E.128 and its
// fp32 scale, a warp's 1024 contiguous code bytes a step against the 34-byte reader's nine loads a block, and the staged
// activation follows the weights (a 48-byte slot a block, its scale in the plane behind them, against 44-byte slots
// with the block's d inline). Measured (tools/chonk_moe_fused2_test.cu, two-card split, min of 30 interleaved rounds,
// the same rows in 8.40 MB against 7.94): the tail 18.4 -> 17.4 us (431 -> 483 GB/s), the down + shared up launch
// 30.7 -> 28.7 (490 -> 538). In the served path (nsys, 1904 calls of each kernel) the tail 17.95 -> 17.42 us but the
// down/shared-up launch 27.91 -> 28.65: that launch is bandwidth-bound at 539 GB/s either way, so the packed copy's
// +5.9% bytes cost it 0.74 us and the MoE layer is a wash (66.5 -> 66.7 us, the token 8.60 -> 8.58 ms within noise).
// What the tail spends is worth stating: a bare read of the same rows is 10.1 us (694 GB/s; a plain uint4 stream of
// them is 11.0), the dp4a and the epilogue add 1.1, and quantizing the two activations is 3.2 of its 18.3. (Each of the
// tail's 192 blocks re-quantizes the same 2048-value gu and 768-value ln.) Quantizing them once and staging the codes was
// built and measured, in every placement: it does not pay on the shipped (34-byte) weights. The tail drops 18.28 ->
// 15.85 us (nsys, 2352 calls a binary), but gu's producer has to own 32 consecutive rows a block to write a 32-value q8
// block, which halves launch 2's shared-up blocks and costs it 27.54 -> 30.59 us -- the layer is +0.6 us. An extra
// launch after the norm costs 3.5 us whatever it holds (a one-block norm is 3.5 us) and +2.9 in the chain; electing the
// producer's last block with a ticket over 128 blocks costs +3.3 us in launch 2. With the packed arena the two-row
// geometry is free (28.7 -> 28.7) and the tail still drops 2 us, so packed plus staging would gain about 2 us a layer --
// but the packed shared slice is off (a wash on its own, 24 MB VRAM) and nothing here turns it back on.
//
// Launch 2's routed half is chonk_moe_fused.cuh's, unchanged: one block per row group and expert, the ticket that
// makes the last block of a row group add the ten experts' rows in id order. The shared up's blocks are appended to
// the same grid, so its grid is n_routed_blocks * n_exp + sh_blocks.

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"

namespace fnx {

// A card's slice of the shared expert and of the latent up projection, all Q8_0, rows compacted as chonk_load's ROWS
// and COLS slices write them. Each matrix is in one of the two layouts the forward can hold it in and its `*_packed`
// flag names which: chonk_q8_pack.cuh's 32+4 arena (a block's 32 codes as one aligned group, its fp32 scale in a plane
// of its own, which is what moe2_q8p_row reads) or ggml's 34-byte block (row_bytes = n_in / 32 * 34, so a block is
// 2-byte aligned: the arena's slices are 32-byte aligned and a row's length a multiple of 4, which is what
// moe2_q8_row's four-byte groups need). Both carry the same f16 scale through the same exact conversion, so the two
// readers write the same bits.
struct MoeSharedSlice {
    const void * up = nullptr;      // ffn_up_shexp: up_rows rows of up_in values
    int up_rows = 0, up_in = 0;
    const float * up_x = nullptr;   // [up_in] the up's activation, the FF norm
    const void * down = nullptr;    // ffn_down_shexp: down_out rows, columns [col0, col0 + down_in)
    int down_in = 0, down_out = 0;
    const void * lat_up = nullptr;  // ffn_latent_up: lat_rows rows of lat_in values
    int lat_rows = 0, lat_in = 0, lat_row0 = 0;
    float * gu = nullptr;           // [up_rows] the up's rows after sqrelu; launch 2 writes, the tail reads
    bool up_packed = false;         // each matrix's layout: true for chonk_q8_pack.cuh's 32+4 planes
    bool down_packed = false;
    bool lat_packed = false;
};

// One warp per row, so a block of 32 * WARPS threads takes WARPS rows. The shapes are the test's sweep (min of 400
// round-robin rounds on two V100s, blk.10's weights, the two-card split, tools/chonk_moe_fused2_test.cu -sweep): the
// tail's 7.94 MB a call came out 21.5 / 19.4 / 19.5 / 19.5 us at 8 / 16 / 32 warps and 16 warps two rows a warp, so 16
// warps one row (its quantization is what a wider block amortizes); the shared up's half of launch 2 rides the routed
// down's 16, and two rows a warp for it measured nothing (29.6 against 29.7 a call) so it keeps one.
//
// What the launches cost, per card and per MoE layer, as the served path runs them (chonk_bench's decode, nsys's
// per-kernel mean of 1904 calls -- 28 MoE layers x 2 cards x 34 tokens -- base -> this header, loadavg 2.8-3.4): up
// 20.56 -> 17.42 us (8.36 MB: 406 -> 480 GB/s), down + shared up 27.93 -> 28.11 us (15.04 MB: 538 -> 535), tail 18.13
// -> 17.67 us (7.94 MB: 438 -> 449). Two interleaved runs each at 256 tokens (loadavg 3.6-3.9) read 8.680 -> 8.530 ms a
// token (115.0-115.5 -> 117.2 tok/s). The tail's read is nine 4-byte loads a block (against sixteen 2-byte ones). Its
// down rows with no arithmetic were 12.2 us (548 GB/s) at ten loads against 15.0 (446) with the sixteen, and a
// 34-byte block is 2-byte aligned so four is as wide as an aligned load can be.
//
// The up pass at decode's width is moe_up_act4_kernel for a 16..24-block row (moe_up_act_kernel otherwise): the chunk
// union's four-row, eight-lanes-a-row geometry, three blocks a lane, with the p-grouped activation tile. An earlier
// four-row form (64 registers, 32 warps an SM) lost in the served path at 23.3 against 20.6 us; this one is 60
// registers and reads 21.1 -> 16.5 us (395 -> 509 GB/s) in the test and 20.56 -> 17.42 in the served path, so the
// occupancy drop to 32 warps (from 48 at 40 registers) is worth less than the lane fill and four 16-byte shared loads
// a block. The packed arena (CHONK_MOE_PACK through moe_fused2's MoeLayout) takes the four-row up to 15.1 us
// (555 GB/s) in the test and 16.90 in the served path, but its down read measured 28.90 against 28.54 and the token
// 8.625 ms against 8.563 before the Q8 reader change, so the routed pair defaults to ggml's 17-byte blocks; the layout
// switch is there for a caller that wants it, and moe_fused2_up/down check moe_pack_ok before taking a packed tag.
constexpr int MOE2_SHARED_WARPS = MOE_FUSED_DOWN_WARPS;  // the shared up's blocks, appended to launch 2
constexpr int MOE2_TAIL_WARPS = 16;                      // the tail's blocks, one per WARPS output rows
constexpr int moe2_up_blocks(int up_rows) { return (up_rows + MOE2_SHARED_WARPS - 1) / MOE2_SHARED_WARPS; }

constexpr int moe2_tail_blocks(int n_out) { return (n_out + MOE2_TAIL_WARPS - 1) / MOE2_TAIL_WARPS; }

// A Q8_0 block as the staged activation this header reads: MOE2_QSTRIDE bytes, its 32 int8 codes at the offset where
// they start in the block's own 4-byte-aligned window (MOE2_QE(b), 2 or 4), zeros either side, and its d in the last
// word. 44 bytes is 11 words, so a warp's per-lane blocks (44 bytes apart) land in distinct shared banks, and the group
// words moe2_q8_row reads are the slot's own words 0..8, four-byte aligned and at compile-time offsets.
constexpr int MOE2_QSTRIDE = 44;  // bytes a block: 9 group words, d, pad
__host__ __device__ constexpr int MOE2_QE(int b) { return (int) (((size_t) b * sizeof(q8_0_block)) & 3u) + 2; }
constexpr int MOE2_QD = 36;  // the block's d, as a float
__host__ __device__ constexpr size_t moe2_q_smem(int nb) { return (size_t) nb * MOE2_QSTRIDE; }

// The same activation for the packed weights (chonk_q8_pack.cuh): a block's 32 codes in a MOE2P_QSTRIDE-byte slot and
// its scale in a plane after them, so a lane's weight and activation blocks are the same two 128-bit vectors and a
// scale. 48 bytes is 12 words and 12L is a permutation of the 32 banks over eight lanes, so a phase of four 128-bit
// loads covers every bank once: conflict-free. (The 34-byte reader's odd-word 44 works for 32-bit loads only; a uint4
// needs a 16-byte slot, and no odd-word stride is one.) The scale sits in a plane of its own for the same reason: 4-byte
// loads spread over 32 banks only at an odd word stride.
constexpr int MOE2P_QSTRIDE = 48;  // bytes a block: the 32 codes, then 16 bytes of pad
__host__ __device__ constexpr size_t moe2p_q_d(int nb) {
    return (size_t) nb * MOE2P_QSTRIDE;  // where the scale plane starts
}
__host__ __device__ constexpr size_t moe2p_q_smem(int nb) {
    return ((size_t) nb * (MOE2P_QSTRIDE + 4) + 15) & ~(size_t) 15;  // codes, scales, 16-byte aligned
}
// Bytes the staged activation of one slice takes in whichever layout its weights are.
__host__ __device__ constexpr size_t moe2_act_smem(int nb, bool packed) {
    return packed ? moe2p_q_smem(nb) : moe2_q_smem(nb);
}

// A Q8_0 matrix this header's reader can stage: a row is n_in / 32 blocks of 34 bytes, so a row's byte length is a
// multiple of 4 (which moe2_q8_row's four-byte groups need) iff n_in is a multiple of 64.
__host__ __device__ constexpr bool moe2_q8_ok(int n_in) { return n_in > 0 && (n_in % 64) == 0; }

// The activation as those slots, the values and scales q8_1_quantize_kernel writes: warp `warp` takes block b = warp,
// warp + warps, ... and its 32 lanes take the block's 32 values, with the kernel's xor-shuffled fmaxf tree, and lane 0
// of each block writes the zeros either side of its codes (it alone, and before its own code byte, so no lane's store is
// raced). MOE2_QE assumes every row of the matrix starts 4-byte aligned, i.e. that a row's 34 * nb bytes are, i.e. nb
// even -- moe2_q8_ok's `n_in % 64`, which the two callers below check. Callers synchronize.
__device__ __forceinline__ void moe2_quantize(uint8_t * __restrict__ dst, const float * __restrict__ x, int nb,
                                             int warp, int warps, int lane) {
    for (int b = warp; b < nb; b += warps) {
        const float v = x[(size_t) b * Q8_0_QK + lane];
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        const float d = m / 127.0f;
        uint8_t * blk = dst + (size_t) b * MOE2_QSTRIDE;
        const int e = MOE2_QE(b);
        if (lane == 0) {
            const float dd = d == 0.0f ? 1.0f : d;
            memcpy(blk + MOE2_QD, &dd, sizeof dd);
            // the zeros before the codes and after them: lane 0 owns them, and it writes the codes' first byte
            // after, so no other lane's store is raced
            blk[0] = 0;
            blk[1] = 0;
            if (e == 4) {
                blk[2] = 0;
                blk[3] = 0;
            } else {
                blk[MOE2_QD - 2] = 0;
                blk[MOE2_QD - 1] = 0;
            }
        }
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        int q = (int) rintf(v * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        blk[e + lane] = (int8_t) q;
    }
}

// One lane's q8_1 block: q8_1_quantize_kernel's max / d / dd / inv, the clamp folded into the float before the
// integer conversion (for any float x, rintf(clamp(x)) == clamp(rintf(x)) to +-127, and +-inf/NaN land on the same
// +-127 the integer clamp gives), writing moe2_quantize's 44-byte slot: the zeros around the codes, the 32 codes at
// the block's window offset and d at MOE2_QD. One lane per block rather than a warp per block removes the five-step
// shuffle tree and lets the 32 blocks of a warp do their division and rintf in parallel.
__device__ __forceinline__ int moe2_qcvt(float x) {
    x = fminf(fmaxf(x, -127.0f), 127.0f);
    return __float2int_rn(x);
}

__device__ __forceinline__ void moe2_quant_store4(uint8_t * __restrict__ dst, const float4 & v, float inv) {
    dst[0] = (int8_t) moe2_qcvt(v.x * inv);
    dst[1] = (int8_t) moe2_qcvt(v.y * inv);
    dst[2] = (int8_t) moe2_qcvt(v.z * inv);
    dst[3] = (int8_t) moe2_qcvt(v.w * inv);
}

__device__ __forceinline__ void moe2_quantize_fast(uint8_t * __restrict__ dst, const float * __restrict__ x, int nb,
                                                   int chunk, int lane) {
    const int b = chunk * 32 + lane;
    if (b >= nb) return;
    const float4 * p = reinterpret_cast<const float4 *>(x + (size_t) b * Q8_0_QK);
    const float4 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
    const float4 v4 = p[4], v5 = p[5], v6 = p[6], v7 = p[7];
    float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v1.x)), fmaxf(fabsf(v2.x), fabsf(v3.x)));
    float m1 = fmaxf(fmaxf(fabsf(v0.y), fabsf(v1.y)), fmaxf(fabsf(v2.y), fabsf(v3.y)));
    float m2 = fmaxf(fmaxf(fabsf(v0.z), fabsf(v1.z)), fmaxf(fabsf(v2.z), fabsf(v3.z)));
    float m3 = fmaxf(fmaxf(fabsf(v0.w), fabsf(v1.w)), fmaxf(fabsf(v2.w), fabsf(v3.w)));
    float m4 = fmaxf(fmaxf(fabsf(v4.x), fabsf(v5.x)), fmaxf(fabsf(v6.x), fabsf(v7.x)));
    float m5 = fmaxf(fmaxf(fabsf(v4.y), fabsf(v5.y)), fmaxf(fabsf(v6.y), fabsf(v7.y)));
    float m6 = fmaxf(fmaxf(fabsf(v4.z), fabsf(v5.z)), fmaxf(fabsf(v6.z), fabsf(v7.z)));
    float m7 = fmaxf(fmaxf(fabsf(v4.w), fabsf(v5.w)), fmaxf(fabsf(v6.w), fabsf(v7.w)));
    const float m = fmaxf(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)), fmaxf(fmaxf(m4, m5), fmaxf(m6, m7)));
    const float d = m / 127.0f;
    uint8_t * blk = dst + (size_t) b * MOE2_QSTRIDE;
    const int e = MOE2_QE(b);
    const float dd = d == 0.0f ? 1.0f : d;
    memcpy(blk + MOE2_QD, &dd, sizeof dd);
    blk[0] = 0;
    blk[1] = 0;
    if (e == 4) {
        blk[2] = 0;
        blk[3] = 0;
    } else {
        blk[MOE2_QD - 2] = 0;
        blk[MOE2_QD - 1] = 0;
    }
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    uint8_t * out = blk + e;
    moe2_quant_store4(out + 0, v0, inv);
    moe2_quant_store4(out + 4, v1, inv);
    moe2_quant_store4(out + 8, v2, inv);
    moe2_quant_store4(out + 12, v3, inv);
    moe2_quant_store4(out + 16, v4, inv);
    moe2_quant_store4(out + 20, v5, inv);
    moe2_quant_store4(out + 24, v6, inv);
    moe2_quant_store4(out + 28, v7, inv);
}

// The values q8_1_quantize_kernel writes, in the packed layout: the block's 32 codes at dst + b * 48 (one byte a lane,
// the store the 34-byte slot takes too), its scale in the plane at dst + nb * 48. No zeros are needed around the codes:
// a packed block's 32 codes are its whole group list.
__device__ __forceinline__ void moe2p_quantize(uint8_t * __restrict__ dst, const float * __restrict__ x, int nb,
                                               int warp, int warps, int lane) {
    float * d = reinterpret_cast<float *>(dst + moe2p_q_d(nb));
    for (int b = warp; b < nb; b += warps) {
        const float v = x[(size_t) b * Q8_0_QK + lane];
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        const float s = m / 127.0f;
        if (lane == 0) {
            d[b] = s == 0.0f ? 1.0f : s;
        }
        const float inv = s == 0.0f ? 0.0f : 1.0f / s;
        int q = (int) rintf(v * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        dst[(size_t) b * MOE2P_QSTRIDE + lane] = (int8_t) q;
    }
}

// A block's nine 32-bit words: nine aligned loads from the block's own 4-byte-aligned base. A 34-byte block starts 0
// or 2 bytes into that window; an odd block (all that a nb-even row's last block can be) ends at its ninth word, and
// an even one's ninth word's high two bytes are the next block's scale, which the staged slot's zero word masks out.
// Sixteen 2-byte loads a block become nine 4-byte ones, none past the row.
__device__ __forceinline__ void moe2_q8_load(const uint8_t * __restrict__ row_w, int kb, uint32_t c[9]) {
    const uint8_t * p = row_w + (size_t) kb * sizeof(q8_0_block);
    const uint32_t * w = (const uint32_t *) (const void *) ((uintptr_t) p & ~(uintptr_t) 3);
#pragma unroll
    for (int m = 0; m < 9; ++m) {
        c[m] = __ldcs(w + m);
    }
}

// One row of a Q8_0 matrix times the staged activation, the value q8_0_matvec_dp4a_kernel writes.
//
// A 34-byte block is 2-byte aligned, so the sixteen 2-byte loads a lane used to need were four times the load
// instructions the bytes want, and each spread over the warp's whole 1088-byte span. Nine 4-byte loads replace them:
// the block's own 4-byte-aligned window, w = p & ~3, words 0..8, and the scale as a shift of word 0. The odd block
// ends at word 8; the even one's word 8's high two bytes are the next block's scale, which the staged slot's zero
// word masks out (and an even block is never the row's last, nb being even). The dp4a groups are then the *loads'*
// four-byte groups, not the codes': group m holds the block's code bytes 4m - e .. 4m - e + 4 for e = MOE2_QE(kb).
// dp4a's integer sum is exact whatever the grouping, so the row is still q8_0_matvec_dp4a_kernel's value as long as
// the fmaf chain over ascending blocks and the warp reduce are kept, which they are. Group m's activation word is the
// staged slot's word m -- exactly the values at that shift, the slot's zeros standing in for the partial groups.
//
// The next block's nine words are loaded before this block's dp4a run, so a lane has two blocks in flight.
__device__ __forceinline__ float moe2_q8_row(const uint8_t * __restrict__ row_w, const uint32_t * __restrict__ aq,
                                             int nb, int lane) {
    float acc = 0.0f;
    int kb = lane;
    uint32_t c[9];
    if (kb < nb) {
        moe2_q8_load(row_w, kb, c);
    }
    while (kb < nb) {
        const int kb_next = kb + 32;
        uint32_t cn[9];
        if (kb_next < nb) {
            moe2_q8_load(row_w, kb_next, cn);
        }
        const uint32_t * blk = aq + (size_t) kb * (MOE2_QSTRIDE / 4);
        const int o = (int) ((uintptr_t) (row_w + (size_t) kb * sizeof(q8_0_block)) & 3);
        int isum = 0;
#pragma unroll
        for (int m = 0; m < 9; ++m) {
            isum = __dp4a((int) c[m], (int) blk[m], isum);
        }
        const uint32_t dw = blk[MOE2_QD / 4];
        float ad;
        memcpy(&ad, &dw, sizeof ad);
        const float d = q8_0_f16_to_f32((uint16_t) (c[0] >> (8 * o))) * ad;
        acc = fmaf((float) isum, d, acc);
        if (kb_next >= nb) {
            break;
        }
#pragma unroll
        for (int m = 0; m < 9; ++m) {
            c[m] = cn[m];
        }
        kb = kb_next;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return acc;
}

// A block of a packed Q8_0 row (chonk_q8_pack.cuh): its 32 codes as one aligned group, two LDG.E.128, and its fp32
// scale from the scale plane -- the shape moe_load_block_p reads for the experts.
struct moe2_q8p_blk {
    uint4 a, b;
    float d;
};

__device__ __forceinline__ moe2_q8p_blk moe2_q8p_load(const int8_t * __restrict__ rq, const float * __restrict__ rd,
                                                      int kb) {
    moe2_q8p_blk w;
    w.a = __ldcs(reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK));
    w.b = __ldcs(reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK + 16));
    w.d = __ldcs(rd + kb);
    return w;
}

// One row's code plane and scale plane in a packed slice: chonk_q8_pack.cuh's carve puts the scale plane nblocks * 32
// bytes past the codes, so a reader needs the slice's row count as well as its block count.
__device__ __forceinline__ void moe2_q8p_row_ptr(const uint8_t * __restrict__ w, int nb, int rows, int row,
                                                 const int8_t *& rq, const float *& rd) {
    rq = reinterpret_cast<const int8_t *>(w) + (size_t) row * (size_t) nb * Q8P_QK;
    rd = reinterpret_cast<const float *>(w + (size_t) rows * (size_t) nb * Q8P_QK) + (size_t) row * (size_t) nb;
}

// One row of a packed Q8_0 matrix times the staged activation, the value q8_0_matvec_dp4a_kernel writes. A warp takes a
// row, lane kb = lane, lane + 32, ..., so a warp reads 32 consecutive code groups (1024 contiguous bytes) and 32
// consecutive scales a step: three loads a block instead of the 34-byte reader's nine, and none of them a gather. The
// eight dp4a groups are the block's own ascending 4-byte groups, i.e. the reference's, so the integer sum is the same
// integer; the fmaf chain over ascending blocks and the five-step reduce are the ones the 34-byte reader keeps.
//
// The next block's three loads issue before this block's dp4a run, so a lane has two blocks in flight.
__device__ __forceinline__ float moe2_q8p_row(const int8_t * __restrict__ rq, const float * __restrict__ rd,
                                              const uint8_t * __restrict__ aq, const float * __restrict__ ad,
                                              int nb, int lane) {
    float acc = 0.0f;
    int kb = lane;
    moe2_q8p_blk w;
    if (kb < nb) {
        w = moe2_q8p_load(rq, rd, kb);
    }
    while (kb < nb) {
        const int kb_next = kb + 32;
        moe2_q8p_blk wn;
        if (kb_next < nb) {
            wn = moe2_q8p_load(rq, rd, kb_next);
        }
        const uint8_t * xs = aq + (size_t) kb * MOE2P_QSTRIDE;
        const uint4 xa = *reinterpret_cast<const uint4 *>(xs);
        const uint4 xb = *reinterpret_cast<const uint4 *>(xs + 16);
        const int isum = q8p_dp4a8(w.a, w.b, xa, xb);
        acc = fmaf((float) isum, w.d * ad[kb], acc);
        if (kb_next >= nb) {
            break;
        }
        w = wn;
        kb = kb_next;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return acc;
}

// One row of whichever layout the slice's weights are in: `packed` is a compile-time constant at the call sites (the
// kernels' template parameter), so each instantiation keeps one reader's code.
__device__ __forceinline__ float moe2_q8_row_any(bool packed, const uint8_t * __restrict__ w, int nb, int rows,
                                                 int row, const uint8_t * __restrict__ aq, int lane) {
    if (packed) {
        const int8_t * rq = nullptr;
        const float * rd = nullptr;
        moe2_q8p_row_ptr(w, nb, rows, row, rq, rd);
        return moe2_q8p_row(rq, rd, aq, reinterpret_cast<const float *>(aq + moe2p_q_d(nb)), nb, lane);
    }
    return moe2_q8_row(w + (size_t) row * (size_t) nb * sizeof(q8_0_block),
                       reinterpret_cast<const uint32_t *>(aq), nb, lane);
}

// chonk_moe_fused.cuh's moe_down_mix_kernel plus the shared expert's up rows, appended to the same grid:
// blocks [0, n_routed_blocks * n_exp) are the routed down/mix (block b: expert b / n_routed_blocks, row group
// b % n_routed_blocks), the rest are the shared up: gu[row] = sqrelu(W_up_sh[row] cur) for row block (b -
// n_routed_blocks * n_exp). Both halves stage into the same dynamic shared memory: the routed half its transposed
// half2 activation (mxfp4_half2_smem(gu_n) bytes, moe2_down_smem), the shared half its q8 activation
// (moe2_q_smem(up_in / 32) bytes). The shared up's WARPS rows reach the activation one to a lane, so a block pays one
// clamp's latency rather than one a warp.
template <int WARPS, int ROWS = 1, bool UP_PACKED = false, bool DOWN_PACKED = false>
__global__ __launch_bounds__(32 * WARPS) void moe_down_shared_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ ids,
        const float * __restrict__ gu, int gu_n, const float * __restrict__ wts,
        float * __restrict__ y, float * __restrict__ accum, int n_out, int n_in, int n_exp,
        int * __restrict__ tickets, int n_routed_blocks,
        const uint8_t * __restrict__ sh_w, int sh_rows, int sh_in,
        const float * __restrict__ sh_x, float * __restrict__ sh_gu) {
    extern __shared__ __half2 xs[];

    if (blockIdx.x >= (unsigned) (n_routed_blocks * n_exp)) {
        // the shared up: this block's warps quantize `sh_in` values, then each takes a row
        uint8_t * xq = (uint8_t *) xs;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int nb = sh_in / Q8_0_QK;
        if constexpr (UP_PACKED) {
            moe2p_quantize(xq, sh_x, nb, warp, WARPS, lane);
        } else {
            moe2_quantize(xq, sh_x, nb, warp, WARPS, lane);
        }
        __syncthreads();
        const int row0 = ((int) blockIdx.x - n_routed_blocks * n_exp) * WARPS;
        const int row = row0 + warp;
        float acc = 0.0f;
        if (row < sh_rows) {
            acc = moe2_q8_row_any(UP_PACKED, sh_w, nb, sh_rows, row, xq, lane);
        }
        // one row a lane: the block's WARPS sums go through one clamp each, in parallel
        __shared__ float s_acc[WARPS];
        if (lane == 0) {
            s_acc[warp] = acc;
        }
        __syncthreads();
        if (threadIdx.x < WARPS) {
            const int r = row0 + (int) threadIdx.x;
            if (r < sh_rows) {
                sh_gu[r] = elem_sqrelu_clamp(s_acc[threadIdx.x]);
            }
        }
        return;
    }

    const int k = (int) blockIdx.x / n_routed_blocks;
    const int xb = (int) blockIdx.x - k * n_routed_blocks;
    moe_stage_half2(xs, gu + (size_t) k * gu_n, n_in);

    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const int row0 = (xb * ROWS) * WARPS + (threadIdx.x >> 5);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = row0 + r * WARPS;
        if (row >= n_out) {
            break;  // uniform across the warp, so moe_row_packed's shuffle still sees every lane
        }
        const uint8_t * ew = w + (size_t) ids[k] * (size_t) w_stride;
        const float acc = moe_row_any<DOWN_PACKED>(ew, xs, nb, n_out, row, lane);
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
        s_done = atomicAdd(tickets + xb, 1) + 1;
    }
    __syncthreads();
    if (s_done != n_exp) {
        return;
    }
    const volatile float * vy = y;
    for (int r = threadIdx.x; r < WARPS * ROWS; r += blockDim.x) {
        const int rr = xb * (WARPS * ROWS) + r;
        if (rr >= n_out) {
            continue;
        }
        accum[rr] = moe_mix_row(vy, wts, n_out, n_exp, rr);
    }
}

// chonk_moe_fused.cuh's moe_down_mix_kernel with the shared expert's up rows spread over every routed block instead
// of appended as extra blocks. Every routed block (n_routed_blocks * n_exp, 16 warps, 32 rows) stages one expert's
// gu, quantizes the shared up's activation with moe2_quantize_fast (warps 0..2, overlapped with the routed matvec)
// and takes its strided share of the shared up's rows (row = blockIdx.x + warp * gridDim.x) after the routed rows.
// Same 240 blocks on the two-card split as the routed half alone, so the grid stays a multiple of the SM count with
// no separate shared-up tail wave; the shared rows' sqrelu clamps are batched in the first warp like the old kernel.
template <int WARPS, int ROWS>
__global__ __launch_bounds__(32 * WARPS, 3) void moe_down_shared_fold_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ ids,
        const float * __restrict__ gu, int gu_n, const float * __restrict__ wts,
        float * __restrict__ y, float * __restrict__ accum, int n_out, int n_in, int n_exp,
        int * __restrict__ tickets, int n_routed_blocks,
        const uint8_t * __restrict__ sh_w, int sh_rows, int sh_in,
        const float * __restrict__ sh_x, float * __restrict__ sh_gu) {
    extern __shared__ __half2 smem[];
    const int nb = n_in >> 5;
    const size_t act_bytes = (size_t) (MXFP4_QK / 2) * ((size_t) n_in / MXFP4_QK + 1) * sizeof(__half2);
    uint8_t * xq = (uint8_t *) smem + act_bytes;
    const int sh_nb = sh_in / Q8_0_QK;
    const int k = (int) blockIdx.x / n_routed_blocks;
    const int xb = (int) blockIdx.x - k * n_routed_blocks;
    moe_stage_half2(smem, gu + (size_t) k * gu_n, n_in);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp * 32 < sh_nb) moe2_quantize_fast(xq, sh_x, sh_nb, warp, lane);
    const int row0 = (xb * ROWS) * WARPS + warp;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = row0 + r * WARPS;
        if (row >= n_out) break;
        const uint8_t * ew = w + (size_t) ids[k] * (size_t) w_stride;
        const float acc = moe_row_any<false>(ew, smem, nb, n_out, row, lane);
        if (lane == 0) y[(size_t) k * n_out + row] = acc;
    }
    __shared__ float s_acc[WARPS];
    const int G = (int) gridDim.x;
    __syncthreads();
    const int srow_local = (int) blockIdx.x + warp * G;
    float sacc = 0.0f;
    if (srow_local < sh_rows) sacc = moe2_q8_row_any(false, sh_w, sh_nb, sh_rows, srow_local, xq, lane);
    if (lane == 0) s_acc[warp] = sacc;
    __threadfence();
    __syncthreads();
    if (threadIdx.x < WARPS) {
        const int sr = (int) blockIdx.x + (int) threadIdx.x * G;
        if (sr < sh_rows) sh_gu[sr] = elem_sqrelu_clamp(s_acc[threadIdx.x]);
    }
    __shared__ int s_done;
    if (threadIdx.x == 0) s_done = atomicAdd(tickets + xb, 1) + 1;
    __syncthreads();
    if (s_done != n_exp) return;
    const volatile float * vy = y;
    for (int r = threadIdx.x; r < WARPS * ROWS; r += blockDim.x) {
        const int rr = xb * (WARPS * ROWS) + r;
        if (rr >= n_out) continue;
        accum[rr] = moe_mix_row(vy, wts, n_out, n_exp, rr);
    }
}

// The shared expert's down projection and the latent up projection, then their sum into upd -- the launch after the
// routed norm. Every output row of this card's down columns is written, so the reference's memset of upd disappears:
// upd[row] = (this card's latent up row, or the memset's +0) + sh, the add the reference's k_add makes.
template <int WARPS, int ROWS = 1, bool DOWN_PACKED = false, bool LAT_PACKED = false>
__global__ __launch_bounds__(32 * WARPS) void moe_shared_tail_kernel(
        const uint8_t * __restrict__ down_w, int down_nb,
        const uint8_t * __restrict__ lat_w, int lat_nb,
        const float * __restrict__ gu, const float * __restrict__ ln,
        int n_out, int lat_row0, int lat_rows,
        float * __restrict__ upd) {
    extern __shared__ __half2 smem[];
    uint8_t * xg = (uint8_t *) smem;                                 // gu, down_nb blocks
    uint8_t * xl = xg + moe2_act_smem(down_nb, DOWN_PACKED);         // ln, lat_nb blocks
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if constexpr (DOWN_PACKED) {
        moe2p_quantize(xg, gu, down_nb, warp, WARPS, lane);
    } else {
        moe2_quantize(xg, gu, down_nb, warp, WARPS, lane);
    }
    if constexpr (LAT_PACKED) {
        moe2p_quantize(xl, ln, lat_nb, warp, WARPS, lane);
    } else {
        moe2_quantize(xl, ln, lat_nb, warp, WARPS, lane);
    }
    __syncthreads();

    const int row0 = blockIdx.x * (WARPS * ROWS) + warp;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = row0 + r * WARPS;
        if (row >= n_out) {
            break;  // uniform across the warp
        }
        const float sh = moe2_q8_row_any(DOWN_PACKED, down_w, down_nb, n_out, row, xg, lane);
        float a = 0.0f;
        if (row >= lat_row0 && row < lat_row0 + lat_rows) {
            a = moe2_q8_row_any(LAT_PACKED, lat_w, lat_nb, lat_rows, row - lat_row0, xl, lane);
        }
        if (lane == 0) {
            upd[row] = a + sh;
        }
    }
}

// moe_shared_tail_kernel's unpacked path with the per-lane quantizer and a row order that mixes the two halves
// across the grid: when the latent rows are half of n_out and aligned to WARPS (the two-card split), block 2j takes
// latent row block j and block 2j + 1 takes the same index in the non-latent half, so each SM's 2-3 blocks get the
// same heavy/light mix instead of all of one kind. Same moe2_q8_row arithmetic and a + sh epilogue -> bit-identical.
template <int WARPS, bool ALT>
__global__ __launch_bounds__(32 * WARPS, 2) void moe_shared_tail_fast_kernel(
        const uint8_t * __restrict__ down_w, int down_nb,
        const uint8_t * __restrict__ lat_w, int lat_nb,
        const float * __restrict__ gu, const float * __restrict__ ln,
        int n_out, int lat_row0, int lat_rows,
        float * __restrict__ upd) {
    extern __shared__ __half2 smem[];
    uint8_t * xg = (uint8_t *) smem;
    uint8_t * xl = xg + (size_t) down_nb * MOE2_QSTRIDE;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = (int) blockIdx.x;
    int row0;
    if constexpr (ALT) {
        if ((b & 1) == 0) {
            row0 = lat_row0 + (b >> 1) * WARPS;
        } else {
            const int li = (b >> 1) * WARPS;
            row0 = li < lat_row0 ? li : li + lat_rows;
        }
    } else {
        row0 = b * WARPS;
    }
    const bool need_lat = row0 + WARPS > lat_row0 && row0 < lat_row0 + lat_rows;
    const int c_down = (down_nb + 31) / 32;
    const int c_lat = need_lat ? (lat_nb + 31) / 32 : 0;
    const int c_tot = c_down + c_lat;
    for (int c = warp; c < c_tot; c += WARPS) {
        if (c < c_down) moe2_quantize_fast(xg, gu, down_nb, c, lane);
        else moe2_quantize_fast(xl, ln, lat_nb, c - c_down, lane);
    }
    __syncthreads();
    const int row = row0 + warp;
    if (row >= n_out) return;
    const float sh = moe2_q8_row_any(false, down_w, down_nb, n_out, row, xg, lane);
    float a = 0.0f;
    if (row >= lat_row0 && row < lat_row0 + lat_rows) {
        a = moe2_q8_row_any(false, lat_w, lat_nb, lat_rows, row - lat_row0, xl, lane);
    }
    if (lane == 0) upd[row] = a + sh;
}

constexpr size_t moe2_down_smem(int n_in, int sh_in, bool sh_packed) {
    const size_t half2 = mxfp4_half2_smem(n_in);
    const size_t q8 = moe2_act_smem(sh_in / Q8_0_QK, sh_packed);
    return half2 > q8 ? half2 : q8;
}

constexpr size_t moe2_tail_smem(int down_in, int lat_in, bool down_packed, bool lat_packed) {
    return moe2_act_smem(down_in / Q8_0_QK, down_packed) + moe2_act_smem(lat_in / Q8_0_QK, lat_packed);
}

// Whether this path can take the shapes: the routed pair's (n_ff and lat multiples of 32) and the shared expert's
// (every activation moe2_q8_ok and no wider than ELEM_N, at least one row). The width bound is the reference's own:
// matvec only takes Q8_0's dp4a path for n_in <= ELEM_N and falls back to the f32 kernel above it, which this path
// does not reproduce -- so a split that leaves a card with more than ELEM_N down columns must not use it. A false
// answer is the reference's no-op.
inline bool moe2_shapes_ok(int n_ff, int lat, const MoeSharedSlice & s) {
    return n_ff > 0 && lat > 0 && (n_ff % MXFP4_QK) == 0 && (lat % MXFP4_QK) == 0 &&
           s.up_rows > 0 && s.up_in > 0 && moe2_q8_ok(s.up_in) && s.up_in <= ELEM_N &&
           s.down_out > 0 && s.down_in > 0 && moe2_q8_ok(s.down_in) && s.down_in <= ELEM_N &&
           s.lat_rows > 0 && s.lat_in > 0 && moe2_q8_ok(s.lat_in);
}

// Launch 1 (chonk_moe_fused.cuh's up kernel, which also zeroes the down launch's tickets). `up_packed` names the
// routed up's layout: false is ggml's 17-byte blocks, true chonk_moe_pack.hpp's code/scale planes.
inline void moe_fused2_up(const void * up_w, int64_t up_stride, const int * ids, const float * x, float * gu,
                          int n_ff, int lat, int n_exp, int * tickets, cudaStream_t stream = nullptr,
                          bool up_packed = false) {
    if (n_ff <= 0 || lat <= 0 || n_exp <= 0 || (n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) {
        return;
    }
    if (up_w == nullptr || ids == nullptr || x == nullptr || gu == nullptr || tickets == nullptr) {
        return;
    }
    if (up_packed && !moe_pack_ok(lat / MXFP4_QK, n_ff)) {
        return;
    }
    // A 16..24-block up row is the four-row shape: eight idle lanes of a 24-block row become three other rows' blocks,
    // and the p-grouped activation is four 16-byte shared loads a block. It reads 429-480 GB/s against the row-a-warp
    // map's 371-380 at decode's width, in either layout (tools/chonk_moe_fused2_test.cu -sweep).
    const int nb = lat >> 5;
    if (nb >= 16 && nb <= 24) {
        const unsigned blocks = (unsigned) ((n_ff + MOE_FUSED_UP4_WARPS * 4 - 1) / (MOE_FUSED_UP4_WARPS * 4));
        if (up_packed) {
            moe_up_act4_kernel<MOE_FUSED_UP4_WARPS, true>
                    <<<dim3(blocks, 1, n_exp), 32 * MOE_FUSED_UP4_WARPS, mxfp4_half2_smem(lat), stream>>>(
                            (const uint8_t *) up_w, up_stride, ids, x, gu, n_ff, lat, tickets, moe_down_blocks(lat));
        } else {
            moe_up_act4_kernel<MOE_FUSED_UP4_WARPS, false>
                    <<<dim3(blocks, 1, n_exp), 32 * MOE_FUSED_UP4_WARPS, mxfp4_half2_smem(lat), stream>>>(
                            (const uint8_t *) up_w, up_stride, ids, x, gu, n_ff, lat, tickets, moe_down_blocks(lat));
        }
        return;
    }
    if (up_packed) {
        moe_up_act_kernel<MOE_FUSED_UP_WARPS, MOE_FUSED_UP_ROWS, true>
                <<<dim3(moe_up_row_blocks(n_ff), 1, n_exp), 32 * MOE_FUSED_UP_WARPS, mxfp4_half2_smem(lat), stream>>>(
                        (const uint8_t *) up_w, up_stride, ids, x, gu, n_ff, lat, tickets, moe_down_blocks(lat));
    } else {
        moe_up_act_kernel<MOE_FUSED_UP_WARPS, MOE_FUSED_UP_ROWS, false>
                <<<dim3(moe_up_row_blocks(n_ff), 1, n_exp), 32 * MOE_FUSED_UP_WARPS, mxfp4_half2_smem(lat), stream>>>(
                        (const uint8_t *) up_w, up_stride, ids, x, gu, n_ff, lat, tickets, moe_down_blocks(lat));
    }
}

// Launch 2: the routed down/mix and the shared expert's up, one launch.
inline void moe_fused2_down(const void * down_w, int64_t down_stride, const int * ids, const float * gu, int n_ff,
                            const float * wts, float * y, float * accum, int lat, int n_exp, int * tickets,
                            const MoeSharedSlice & s, cudaStream_t stream = nullptr, bool down_packed = false) {
    if (n_exp <= 0 || s.up_rows <= 0 || !moe2_q8_ok(s.up_in) || down_w == nullptr || ids == nullptr ||
        gu == nullptr || wts == nullptr || y == nullptr || accum == nullptr || tickets == nullptr ||
        s.up == nullptr || s.up_x == nullptr || s.gu == nullptr) {
        return;
    }
    // The kernel's WARPS is MOE2_SHARED_WARPS for both halves, so the row groups count off that width.
    constexpr int rows = MOE2_SHARED_WARPS * MOE_FUSED_DOWN_ROWS;
    const int nb_routed = (lat + rows - 1) / rows;
    const unsigned blocks = (unsigned) (nb_routed * n_exp + moe2_up_blocks(s.up_rows));
    const size_t smem = moe2_down_smem(n_ff, s.up_in, s.up_packed);
    if (down_packed && !moe_pack_ok(n_ff / MXFP4_QK, lat)) {
        return;
    }
    if (!down_packed && !s.up_packed) {
        // Every routed block also takes a strided slice of the shared up's rows, so the grid is only the routed
        // half's and stays a multiple of the SM count with no appended shared-up tail wave. Needs one shared row a
        // warp at most and the per-lane quantizer's 32-block chunks to fit the block's WARPS.
        const int sh_nb = s.up_in / Q8_0_QK;
        const unsigned grid = (unsigned) (nb_routed * n_exp);
        if (nb_routed > 0 && grid > 0 && (n_ff % MXFP4_QK) == 0 && sh_nb > 0 &&
            sh_nb <= MOE2_SHARED_WARPS * 32 && s.up_rows <= (int) (grid * MOE2_SHARED_WARPS)) {
            const size_t fold_smem =
                    (size_t) (MXFP4_QK / 2) * ((size_t) n_ff / MXFP4_QK + 1) * sizeof(__half2) +
                    moe2_act_smem(sh_nb, false);
            moe_down_shared_fold_kernel<MOE2_SHARED_WARPS, MOE_FUSED_DOWN_ROWS>
                    <<<grid, 32 * MOE2_SHARED_WARPS, fold_smem, stream>>>(
                            (const uint8_t *) down_w, down_stride, ids, gu, n_ff, wts, y, accum, lat, n_ff, n_exp,
                            tickets, nb_routed, (const uint8_t *) s.up, s.up_rows, s.up_in, s.up_x, s.gu);
            return;
        }
    }
    if (s.up_packed) {
        if (down_packed) {
            moe_down_shared_kernel<MOE2_SHARED_WARPS, MOE_FUSED_DOWN_ROWS, true, true>
                    <<<blocks, 32 * MOE2_SHARED_WARPS, smem, stream>>>(
                            (const uint8_t *) down_w, down_stride, ids, gu, n_ff, wts, y, accum, lat, n_ff, n_exp,
                            tickets, nb_routed, (const uint8_t *) s.up, s.up_rows, s.up_in, s.up_x, s.gu);
        } else {
            moe_down_shared_kernel<MOE2_SHARED_WARPS, MOE_FUSED_DOWN_ROWS, true, false>
                    <<<blocks, 32 * MOE2_SHARED_WARPS, smem, stream>>>(
                            (const uint8_t *) down_w, down_stride, ids, gu, n_ff, wts, y, accum, lat, n_ff, n_exp,
                            tickets, nb_routed, (const uint8_t *) s.up, s.up_rows, s.up_in, s.up_x, s.gu);
        }
    } else if (down_packed) {
        moe_down_shared_kernel<MOE2_SHARED_WARPS, MOE_FUSED_DOWN_ROWS, false, true>
                <<<blocks, 32 * MOE2_SHARED_WARPS, smem, stream>>>(
                        (const uint8_t *) down_w, down_stride, ids, gu, n_ff, wts, y, accum, lat, n_ff, n_exp,
                        tickets, nb_routed, (const uint8_t *) s.up, s.up_rows, s.up_in, s.up_x, s.gu);
    } else {
        moe_down_shared_kernel<MOE2_SHARED_WARPS, MOE_FUSED_DOWN_ROWS, false, false>
                <<<blocks, 32 * MOE2_SHARED_WARPS, smem, stream>>>(
                        (const uint8_t *) down_w, down_stride, ids, gu, n_ff, wts, y, accum, lat, n_ff, n_exp,
                        tickets, nb_routed, (const uint8_t *) s.up, s.up_rows, s.up_in, s.up_x, s.gu);
    }
}

// Both launches of the routed pair with the shared up folded into the second.
// The routed pair's own layout is `lay` (chonk_moe_fused.cuh's MoeLayout): the shared expert's three matrices carry
// theirs in `s`. The layout arguments follow the stream so an existing call site compiles unchanged and reads ggml's
// blocks.
inline void moe_fused2(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride, int n_ff,
                       int lat, const int * ids, const float * wts, int n_exp, const float * x, float * accum,
                       const MoeFusedScratch & sc, const MoeSharedSlice & s, cudaStream_t stream = nullptr,
                       MoeLayout lay = {}) {
    if (n_exp <= 0 || !moe2_shapes_ok(n_ff, lat, s)) {
        return;
    }
    moe_fused2_up(up_w, up_stride, ids, x, sc.gu, n_ff, lat, n_exp, sc.tickets, stream, lay.up);
    moe_fused2_down(down_w, down_stride, ids, sc.gu, n_ff, wts, sc.y, accum, lat, n_exp, sc.tickets, s, stream,
                    lay.down);
}

// The launch after the routed norm: upd[N] = this card's latent up rows + the shared expert's down rows.
inline void moe_shared_tail(const MoeSharedSlice & s, const float * ln, float * upd, int n_out,
                            cudaStream_t stream = nullptr) {
    if (s.down == nullptr || s.lat_up == nullptr || s.gu == nullptr || ln == nullptr || upd == nullptr) {
        return;
    }
    if (n_out <= 0 || !moe2_q8_ok(s.down_in) || !moe2_q8_ok(s.lat_in) || s.down_in > ELEM_N || s.up_in > ELEM_N) {
        return;
    }
    const unsigned blocks = moe2_tail_blocks(n_out);
    const size_t smem = moe2_tail_smem(s.down_in, s.lat_in, s.down_packed, s.lat_packed);
    const int down_nb = s.down_in / Q8_0_QK, lat_nb = s.lat_in / Q8_0_QK;
    const uint8_t * dw = (const uint8_t *) s.down;
    const uint8_t * lw = (const uint8_t *) s.lat_up;
    if (!s.down_packed && !s.lat_packed) {
        const bool alt = s.lat_rows > 0 && n_out == 2 * s.lat_rows &&
                         (n_out % MOE2_TAIL_WARPS) == 0 && (s.lat_rows % MOE2_TAIL_WARPS) == 0 &&
                         (s.lat_row0 == 0 || s.lat_row0 == s.lat_rows);
        if (alt) {
            moe_shared_tail_fast_kernel<MOE2_TAIL_WARPS, true>
                    <<<blocks, 32 * MOE2_TAIL_WARPS, smem, stream>>>(
                            dw, down_nb, lw, lat_nb, s.gu, ln, n_out, s.lat_row0, s.lat_rows, upd);
        } else {
            moe_shared_tail_fast_kernel<MOE2_TAIL_WARPS, false>
                    <<<blocks, 32 * MOE2_TAIL_WARPS, smem, stream>>>(
                            dw, down_nb, lw, lat_nb, s.gu, ln, n_out, s.lat_row0, s.lat_rows, upd);
        }
        return;
    }
    if (s.down_packed) {
        if (s.lat_packed) {
            moe_shared_tail_kernel<MOE2_TAIL_WARPS, 1, true, true><<<blocks, 32 * MOE2_TAIL_WARPS, smem, stream>>>(
                    dw, down_nb, lw, lat_nb, s.gu, ln, n_out, s.lat_row0, s.lat_rows, upd);
        } else {
            moe_shared_tail_kernel<MOE2_TAIL_WARPS, 1, true, false><<<blocks, 32 * MOE2_TAIL_WARPS, smem, stream>>>(
                    dw, down_nb, lw, lat_nb, s.gu, ln, n_out, s.lat_row0, s.lat_rows, upd);
        }
    } else if (s.lat_packed) {
        moe_shared_tail_kernel<MOE2_TAIL_WARPS, 1, false, true><<<blocks, 32 * MOE2_TAIL_WARPS, smem, stream>>>(
                dw, down_nb, lw, lat_nb, s.gu, ln, n_out, s.lat_row0, s.lat_rows, upd);
    } else {
        moe_shared_tail_kernel<MOE2_TAIL_WARPS, 1, false, false><<<blocks, 32 * MOE2_TAIL_WARPS, smem, stream>>>(
                dw, down_nb, lw, lat_nb, s.gu, ln, n_out, s.lat_row0, s.lat_rows, upd);
    }
}

}  // namespace fnx
