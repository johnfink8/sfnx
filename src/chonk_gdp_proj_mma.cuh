// The GDN layer's ten projections at chunk width on the tensor cores: y[row][t] = sum_k W[row][k] * x[t][k] with W
// Q8_0 and x the layer's q8_1 activation, as a tile GEMM in mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 -- the
// instruction chonk_moe_tiled.cuh's expert tile runs, with its fragment map and its warp layout.
//
// Why: at chunk width the batched dp4a matvecs (chonk_rows_mm.cuh) are the GDN layer's whole cost -- 9312 rows of
// Q8_0 weights a layer a card, and a pass moves them 3x at 4096 rows for 302.4 ms at 15.8 TFLOPS, a quarter of what
// dp4a can issue. The same rows on HMMA.884 are 4x the peak on the same clock (2048 FLOP an instruction); the tile
// measured here reaches 33 TFLOPS (tools/chonk_gdp_proj_test.cu below).
//
// The arithmetic is the dp4a chain's, not a dequantization. A Q8_0 weight's value is qs * dw (qs an int8, dw the
// block's f16 scale) and a q8_1 activation's is qx * dx (qx an int8, dx the block's f32 scale). Both int8 ranges are
// exact in f16 (|qs| <= 128 < 2048), so a block's 32 products in f16 x f16 -> f32 are exact integers, and their sum
// is exact in f32 too (|sum| <= 32 * 128 * 128 = 524288 < 2^24). So the tile reproduces q8_0_matvec_dp4a_kernel's
// isum bit for bit, and then applies the block's own product of the two scales with the same fmaf:
//
//     acc = fmaf((float) isum, __half2float(dw) * dx, acc)          (gdp_mix_row)
//     acc = fmaf(tmp,          wd * xd,            acc)             (pj_block's flush, the same operands)
//
// A block's sum therefore has to leave the tensor accumulator before the next block's, which is the only extra work
// the exact form costs: one f32 mul and fma an output element a block (96 for n_in = 3072). Every output element sums
// its blocks in ascending k, on every tile, whatever warp or CTA computes it, so the result depends on the tiling
// only through that order -- no split-k, no per-tile partial. Against the dp4a chain the difference is then the f32
// rounding order of the 96 fmas (the chain stripes a lane's blocks 32 apart and closes them with a shuffle tree);
// against a host fp64 dot of the same q8 values it is the same order.
//
// Measured (tools/chonk_gdp_proj_test.cu, blk.10's real weights, one card's 9312 rows in one launch, GPU1, min of
// interleaved windows, loadavg ~2.3; a co-tenant moves the two paths together, the ratio holds):
//   T      dp4a      tile      speedup  tile TFLOPS
//   64     495.6 us  190.9 us  2.60x    19.2
//   1024   4573 us   2086 us   2.19x    28.1
//   4096   15851 us  7046 us   2.25x    33.3
//   max |diff| tile-dp4a over all ten projections and every row: 2.86e-6 (T = 64, 1024 and 4096; f32 ordering only)
//   vs host fp64 dot of the same q8 values: dp4a 5e-9..8e-9 of the row's L1, tile 1.8e-8..2.4e-8 of L1 (the expert
//   tile's f16 chain is 8.9e-8 of L1; both here are below it, the tile ~3x the chain's own rounding)
//   through the model (2418-token prompt, GPUs 1,2): the prefill rate goes 1315.5 -> 1448.3 tok/s at chunk 1024 and
//   1460.4 -> 1630.2 at chunk 4096 with the expert tile on (the pass's 314 ms of dp4a projections becomes ~145 ms),
//   and 936.6 -> 1012.2 / 954.6 -> 1023.2 with CHONK_MOE_TILED=0. --check there is the chain's 0.000e+00; with this
//   tile at chunk 64 (CHONK_MOE_TILED=0) 64/64 rows keep their top-1, max|dlogit| 6.54, and at chunk 1024 1021/1024
//   keep their top-1, max|dlogit| 7.54 -- the 10-of-512 router turns a 1e-9-of-L1 change into a different expert
//   pick (the expert tile's recorded check there is 0/1024, max|dlogit| 5.13). A 32-token generation through rows()
//   is identical at chunk 1024 and 4096; at chunk 64 one prompt's near-tie first token flips (2733 vs 1266, the rest
//   of the 32 agree) -- the default chunk is 1024.
//
// Layout: a CTA computes a kPjRows = 128 output rows x kPjTok = 64 tokens tile with 8 warps, each a 32-row x 32-token
// corner (4 HMMAs: two 16-row halves x two 16-token halves, an instruction 16 rows x 16 columns through its four 8x8
// quadrants). k is staged kPjKC = 64 values (two Q8_0 blocks) a step, both operands as f16 in shared memory with the
// moe tile's padded row stride (kPjLD = KC + 8 halves: 144 B, so a row's bank offset is 4) and its lane->fragment map
// (q = quadrant, rl = row/column inside a quadrant, r0/cb = the accumulator's row pair and column quad), sw4 = the
// column xor that keeps the B reads off each other's banks). Shared memory is 29 KB, two CTAs an SM at 128
// registers.
//
// Staging reads 4-byte words of the q8 bytes rather than bytes: a row's two Q8_0 blocks are 68 bytes (17 words) with
// word 0 holding the first block's scale and values 0..1 and word 8 the values 30..31 and the second block's scale;
// word 0 / word 8 / the 15 middle words are handled without a lane-divergent branch (the middle words are mapped
// across 16 lanes a row, coalesced, with a fixed word and k offset a lane). The weight arena's rows are only 2-byte
// aligned (the loader packs tensors back to back, 17-byte MXFP4 blocks among them), so each weight word is two
// 2-byte loads. Conversion of the int8 into f16 is exact and done in two byte perms and a half2 subtract instead of
// cvt.rn.f16.s32 (a 16-per-clock pipe; it cost 3x the staging time): q8 + 128 in [0, 255] is the low byte of the
// half 0x6400 + q8 + 128 = 0x6480 + q8 = 1152 + q8, and subtracting 1152 gives q8. The activation's q8_1 blocks are
// 36 bytes (9 words, 4-byte aligned) and their values go the same way.
//
// What runs it: src/chonk_rows.cu's rows_gdp builds the layer's ten projections as one descriptor set and calls
// gdp_proj_mm, which dispatches here for a chunk of at least kPjMinT = 64 tokens, for Q8_0 slices and a width the
// word map covers, and to chonk::rows_q8_mm (the dp4a chain's own row loop) otherwise. CHONK_GDP_PROJ_MMA=0 keeps
// the dp4a tile at every width. All ten run in one launch, ordered into kPjSR x kPjST super-tiles of row tiles x token
// tiles (8 x 8: one super-tile's 8 weight tiles + 8 activation tiles = 3.3 + 1.8 MB, inside the card's 6 MB L2) so a
// launch's waves share their reads through L2 instead of re-reading a band from DRAM per CTA. The launch count of the
// layer's projection stage is 10 -> 1, which is also what makes the small projections (ssm_alpha's 24 rows,
// ssm_beta's 72) free at T = 64: two of the 74 row tiles, no launch of their own.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_q8.cuh"
#include "chonk_proj_f16_stage.cuh"
#include "chonk_rows_mm.cuh"

namespace fnx {
namespace gdpproj {

constexpr int kPjThreads = 256;
constexpr int kPjWarps = kPjThreads / 32;  // 8
constexpr int kPjRows = 128;               // output rows a CTA computes
constexpr int kPjTok = 64;                 // tokens a CTA computes
constexpr int kPjKC = 64;                  // k values staged a step (two Q8_0 blocks)
constexpr int kPjNB = kPjKC / Q8_0_QK;     // blocks a step
constexpr int kPjLD = kPjKC + 8;           // shared row stride, halves: 144 B, 16-byte aligned, 4 banks a row
constexpr int kPjRG = 4;                   // warps down a CTA: 4 row groups of 32 output rows
constexpr int kPjTG = 2;                   // warps across a CTA: 2 token groups of 32 tokens
constexpr int kPjMinT = 64;                // the chunk width from which the tensor cores pay
// The grid's super-tile: kPjSR row tiles by kPjST token tiles, consecutive CTAs in launch order. A wave of CTAs
// inside one super-tile reads its kPjSR weight tiles and kPjST activation tiles through L2 once instead of from
// DRAM per CTA. With the pre-converted f16 arena (chonk_proj_f16_stage.cuh) a weight tile is 128 x 3072 x 2 B =
// 786 KB, double the packed q8 tile the 8 x 8 shape was sized for: 8 x 786 KB + 8 x 221 KB = 8.1 MB overflows the
// card's 6 MB L2, while 4 x 8 is 4 x 786 KB + 8 x 221 KB = 4.9 MB and fits. Measured (GPU0 V100, T = 4096, ten GDN
// projections, f16 arena, min of reps): 8 x 8 5905-5921 us, 4 x 8 5862-5874 us (about 0.8%; source 34-byte tile
// 7020 -> 7012 us).
constexpr int kPjSR = 4;
constexpr int kPjST = 8;
constexpr int kPjWordR = (int) ((2 * sizeof(q8_0_block) + 3) / 4);  // 4-byte words in a row's two Q8_0 blocks (68 bytes)
constexpr int kPjWordX = (int) ((2 * sizeof(q8_1_block) + 3) / 4);  // ... and in a row's two q8_1 blocks (72 bytes)

static_assert(kPjRG * kPjTG == kPjWarps, "one warp a 32-row x 32-token corner");
static_assert(kPjRG * 32 == kPjRows && kPjTG * 32 == kPjTok, "the CTA tile is the warp grid");
static_assert(kPjLD * sizeof(__half) == 144 && (kPjLD * sizeof(__half)) % 16 == 0, "fragments read 16 bytes");
static_assert(sizeof(q8_0_block) == 34 && sizeof(q8_1_block) == 36, "the word maps below are for Q8_0 and q8_1");
static_assert(kPjWordR == 17 && kPjWordX == 18, "a row's two blocks are 17 and 18 words");

// One k-step's staged operands. w is the weight tile (a row a weight row of the projection), x the token tile (a row
// a token); wd/xd are the two blocks' scales, [row][block].
struct PjSmem {
    __half w[kPjRows * kPjLD];
    __half x[kPjTok * kPjLD];
    float wd[kPjRows * kPjNB];
    float xd[kPjTok * kPjNB];
};

// One projection of the layer: its n_out x n_in Q8_0 rows, the output column the layer writes it at (y, with the
// offset already applied) and the floats between row-columns (the chunk row's stride: ld for wq/wk/wv, the latent for
// wg, 24 and 72 for ssm_alpha/beta). The ten are one grid: the row tiles of all of them run in one launch, so the
// small ones (24 and 72 rows) share the large ones' waves instead of paying a launch each.
struct GdpProjDesc {
    const q8_0_block * w;
    float * y;
    int n_out;
    int ystride;
    // Pre-converted f16 plane and f32 block-scale plane (chonk_proj_f16_stage.cuh): both set = stage f16 directly,
    // null = stage from the source Q8_0 rows (the original path).
    const __half * w16 = nullptr;
    const float * d = nullptr;
};

constexpr int kPjMaxDesc = 16;
struct GdpProjDescs {
    GdpProjDesc d[kPjMaxDesc];
};

// ---------------------------------------------------------------- conversions

// Two signed int8 in a 16-bit word (low byte first, the qs order) as the pair of halves a fragment holds. An int8 in
// [-128, 127] is exact in f16, and so is 1152 + q (1152 = 1024 + 128, exponent 25, mantissa 128: the half bits are
// 0x6480 + q for q in [-128, 127]): the bytes' sign bits flipped (q + 128), placed as a half's low byte under 0x64,
// give 1152 + q and one half2 subtract yields q. Two byte perms and an hsub2 instead of two cvt.rn.f16.s32, which is
// the 16-per-clock conversion pipe; __int2half_rn's version cost 3x the staging time.
__device__ __forceinline__ __half2 pj_h2(uint32_t v) {
    const uint32_t a = v ^ 0x80808080u;
    const uint32_t p = __byte_perm(a, 0x64646464u, 0x4140);   // bytes: q0 + 0x80, 0x64, q1 + 0x80, 0x64
    const uint32_t k = 0x64806480u;                           // 1152.0h twice
    return __hsub2(*reinterpret_cast<const __half2 *>(&p), *reinterpret_cast<const __half2 *>(&k));
}

__device__ __forceinline__ uint32_t pj_u32(__half2 v) { return *reinterpret_cast<const uint32_t *>(&v); }

// ---------------------------------------------------------------- the HMMA

// d (each quadrant's 8 x 8) += a (16 rows x 4 k, row-major halves) * b (4 k x 16 columns, column-major halves), f16
// products into f32 accumulators: Volta's HMMA.884, chonk_moe_tiled.cuh's tl_hmma.
__device__ __forceinline__ void pj_hmma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// The same with a zero C: a block's first 4 k write their exact integer sum rather than adding to a stale one, which
// saves zeroing the accumulator every block.
__device__ __forceinline__ void pj_hmma0(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%12,%13,%14,%15,%16,%17,%18,%19};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f),
                   "f"(0.0f), "f"(0.0f), "f"(0.0f));
}

// ---------------------------------------------------------------- staging

// A k-step's raw words as this thread loads them, before conversion: the weight tile and the token tile.
// The weight map: kPjRows rows' two Q8_0 blocks are 68 bytes, 17 four-byte words a row; word 0 is the first block's
// scale and values 0..1, word 8 values 30..31 and the second block's scale, and the 15 words between are 4 values
// each. A warp step covers 2 rows with 16 lanes a row (lane p = 15 idle) on consecutive words of each row -- a
// coalesced 60-byte read a row -- and every lane has a fixed word and k offset, so nothing diverges.
// The token map: 2 q8_1 blocks are 72 bytes, 18 words a token; words 0 and 9 are the scales and the 16 between are 4
// values each, mapped the same way over 2 tokens a warp step.
struct PjWords {
    uint32_t wv[8];   // this lane's eight middle words (the rows of the warp's 16 it takes)
    uint32_t ws;      // its boundary word: word 0 (tid < 128) or word 8 (the rest)
    uint32_t xv[4];   // its four activation words
    uint32_t xs;      // its scale word: word 0 (tid < 128) or word 9 (the rest)
};

// A 4-byte word from two 2-byte loads: a Q8_0 slice's rows are only 2-byte aligned in the arena (the loader packs
// the tensors back to back, and the tensors ahead of it are 17-byte MXFP4 blocks), so a 32-bit load would fault.
__device__ __forceinline__ uint32_t pj_ld32(const uint16_t * p) {
    return (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 16);
}

__device__ __forceinline__ void pj_load_w(PjWords & r, const q8_0_block * __restrict__ w, int nb, int row0, int n_out,
                                          int kb0, int tid) {
    const uint16_t * const wbase = (const uint16_t *) (const void *) w;
    const int rw = (nb / kPjNB) * (2 * kPjWordR);   // halfwords a row (nb is even: whole 17-word pairs)
    const int bw = (kb0 / kPjNB) * (2 * kPjWordR);  // halfwords to this k-step's first block
    const int warp = tid >> 5, lane = tid & 31;
    const int sel = lane >> 4, p = lane & 15;
    const int wi = p + 1 + (p >= 7);             // the middle words: 1..7, 9..16 (p = 15 never read)
    const int rbase = warp * 16;
    const bool mid = p < 15;
    const int hf = tid >> 7, rs = tid & 127;
    const int grows = row0 + rs < n_out ? row0 + rs : n_out - 1;
    r.ws = pj_ld32(wbase + (size_t) grows * rw + bw + (hf ? 16 : 0));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gr = row0 + rbase + i * 2 + sel;
        const int grow = gr < n_out ? gr : n_out - 1;
        r.wv[i] = mid ? pj_ld32(wbase + (size_t) grow * rw + bw + 2 * wi) : 0u;
    }
}

__device__ __forceinline__ void pj_put_w(PjSmem & sm, const PjWords & r, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    const int sel = lane >> 4, p = lane & 15;
    const int wi = p + 1 + (p >= 7);
    const int k = wi < 8 ? 4 * wi - 2 : 4 * wi - 4;
    const int rbase = warp * 16;
    const int hf = tid >> 7, rs = tid & 127;
    if (hf == 0) {
        sm.wd[rs * kPjNB + 0] = __half2float(__ushort_as_half((uint16_t) (r.ws & 0xffffu)));
        *reinterpret_cast<uint32_t *>(sm.w + rs * kPjLD) = pj_u32(pj_h2(r.ws >> 16));
    } else {
        *reinterpret_cast<uint32_t *>(sm.w + rs * kPjLD + 30) = pj_u32(pj_h2(r.ws & 0xffffu));
        sm.wd[rs * kPjNB + 1] = __half2float(__ushort_as_half((uint16_t) (r.ws >> 16)));
    }
    if (p < 15) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half * dst = sm.w + (rbase + i * 2 + sel) * kPjLD + k;
            *reinterpret_cast<uint32_t *>(dst) = pj_u32(pj_h2(r.wv[i] & 0xffffu));
            *reinterpret_cast<uint32_t *>(dst + 2) = pj_u32(pj_h2(r.wv[i] >> 16));
        }
    }
}

__device__ __forceinline__ void pj_load_x(PjWords & r, const q8_1_block * __restrict__ xq, int nb, int t0, int nt,
                                          int kb0, int tid) {
    const uint32_t * const xbase = (const uint32_t *) (const void *) xq;
    const int rx = (nb / kPjNB) * kPjWordX;
    const int bx = (kb0 / kPjNB) * kPjWordX;
    const int warp = tid >> 5, lane = tid & 31;
    const int sel = lane >> 4, p = lane & 15;
    const int wi = p < 8 ? p + 1 : p + 2;
    const int tbase = warp * 8;
    const int hf = tid >> 6, ts = tid & 63;
    r.xs = 0u;
    if (hf < 2 && ts < nt) r.xs = __ldg(xbase + (size_t) (t0 + ts) * rx + bx + (hf ? 9 : 0));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = tbase + i * 2 + sel;
        r.xv[i] = t < nt ? __ldg(xbase + (size_t) (t0 + t) * rx + bx + wi) : 0u;
    }
}

// The pre-converted plane's staging: a k-step's 128 rows x 64 halves are 1024 16-byte chunks; four a thread, 8
// chunks (one row's k-step) to a row, 8 consecutive threads covering a row's 128 bytes. The scale plane is row-major
// [row][block] like the packed arena's d: thread tid owns row (tid & 127)'s block (tid >> 7).
__device__ __forceinline__ void pj_stage_w16(PjSmem & sm, const __half * __restrict__ w16, const float * __restrict__ d,
                                             int n_in, int nb, int row0, int n_out, int kb0, int tid) {
    const int k0 = kb0 * Q8_0_QK;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * kPjThreads;
        const int rr = idx >> 3, kg = idx & 7;
        const int gr = row0 + rr;
        const int grow = gr < n_out ? gr : n_out - 1;
        const uint4 v = __ldg(reinterpret_cast<const uint4 *>(w16 + (size_t) grow * (size_t) n_in + k0 + kg * 8));
        *reinterpret_cast<uint4 *>(sm.w + rr * kPjLD + kg * 8) = v;
    }
    const int hf = tid >> 7, rs = tid & 127;
    const int gr = row0 + rs;
    const int grow = gr < n_out ? gr : n_out - 1;
    sm.wd[rs * kPjNB + hf] = __ldg(d + (size_t) grow * (size_t) nb + kb0 + hf);
}

__device__ __forceinline__ void pj_put_x(PjSmem & sm, const PjWords & r, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    const int sel = lane >> 4, p = lane & 15;
    const int k = p < 8 ? 4 * p : 32 + 4 * (p - 8);
    const int tbase = warp * 8;
    const int hf = tid >> 6, ts = tid & 63;
    if (hf < 2 && ts < kPjTok) sm.xd[ts * kPjNB + hf] = __uint_as_float(r.xs);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = tbase + i * 2 + sel;
        __half * dst = sm.x + t * kPjLD + k;
        *reinterpret_cast<uint32_t *>(dst) = pj_u32(pj_h2(r.xv[i] & 0xffffu));
        *reinterpret_cast<uint32_t *>(dst + 2) = pj_u32(pj_h2(r.xv[i] >> 16));
    }
}

// ---------------------------------------------------------------- the block

// One Q8 block (32 k) of a warp's 32-row x 32-token corner: eight HMMAs into the block's temp accumulators, then the
// block's scale into the running one, per output element in ascending k.
__device__ __forceinline__ void pj_block(PjSmem & sm, int blk, int warp_row0, int warp_tok0, const __half * arow,
                                         const __half * bcol, float (&acc)[2][2][8], float (&tmp)[2][2][8], int q,
                                         int r0, int cb, int sw4) {
    // a 16-byte fragment read is 8 k halves, i.e. two k4 HMMAs (kh picks which four); the block's 32 k are four reads
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kk = blk * 32 + i * 8;
        uint4 a[2], b[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) a[r] = *reinterpret_cast<const uint4 *>(arow + r * 8 * kPjLD + kk);
#pragma unroll
        for (int t = 0; t < 2; ++t) b[t] = *reinterpret_cast<const uint4 *>(bcol + t * 8 * kPjLD + kk);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const bool first = i == 0 && kh == 0;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 & A = a[r];
                    const uint4 & B = b[t];
                    if (first) {
                        pj_hmma0(tmp[r][t], kh ? A.z : A.x, kh ? A.w : A.y, kh ? B.z : B.x, kh ? B.w : B.y);
                    } else {
                        pj_hmma(tmp[r][t], kh ? A.z : A.x, kh ? A.w : A.y, kh ? B.z : B.x, kh ? B.w : B.y);
                    }
                }
            }
        }
    }
    // the block's scales, then the same fmaf the dp4a row loop closes each block with
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int rbase = (q >> 1) * 16 + r * 8 + r0;
        const float w0 = sm.wd[(warp_row0 + rbase) * kPjNB + blk];
        const float w2 = sm.wd[(warp_row0 + rbase + 2) * kPjNB + blk];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int cbase = (q & 1) * 16 + t * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int x = cb + (j & 1) + ((j >> 2) & 1) * 4;
                const float wd = ((j >> 1) & 1) ? w2 : w0;
                const float dx = sm.xd[(warp_tok0 + cbase + (x ^ sw4)) * kPjNB + blk];
                acc[r][t][j] = fmaf(tmp[r][t][j], wd * dx, acc[r][t][j]);
            }
        }
    }
}

// ---------------------------------------------------------------- the kernel

// Each CTA computes one 128-row x 64-token tile of one descriptor: y[row][token] with ystride between tokens (the
// projection's column offset inside a chunk row already in y). blockIdx.x is the slot inside a kPjSR x kPjST
// super-tile (row tile fastest, then token tile, so a super-tile's CTAs launch together), blockIdx.y the super-tile;
// the row tile walks the descriptors' row-tile prefix to find its projection.
template <bool F16W>
__global__ __launch_bounds__(kPjThreads, 2) void k_gdp_proj_mma(GdpProjDescs desc, int n_desc,
                                                             const q8_1_block * __restrict__ xq, int n_in,
                                                             int n_rows) {
    __shared__ PjSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % kPjRG, tg = warp / kPjRG;
    const int nb = n_in / Q8_0_QK;
    int n_rt = 0;
    for (int i = 0; i < n_desc; ++i) n_rt += (desc.d[i].n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;   // a partial super-tile's spare slots
    // the descriptor of this row tile: the layer's ten in order, walking their row-tile prefix (n_desc integer steps)
    int di = 0, base = 0;
    for (; di < n_desc; ++di) {
        const int n = (desc.d[di].n_out + kPjRows - 1) / kPjRows;
        if (rt < base + n) break;
        base += n;
    }
    const GdpProjDesc e = desc.d[di];
    const q8_0_block * w = e.w;
    float * y = e.y;
    const int n_out = e.n_out, ystride = e.ystride;
    const int t0 = tt * kPjTok;
    const int row0 = (rt - base) * kPjRows;
    const int nt = min(kPjTok, n_rows - t0);

    // the measured fragment roles (chonk_moe_tiled.cuh, src/moe_mma.cuh): q the quadrant, rl the row and column
    // inside it, r0/cb where this lane's eight accumulators sit, sw4 the column xor of the B row map
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const __half * const arow = sm.w + (warp_row0 + (q >> 1) * 16 + rl) * kPjLD;
    const __half * const bcol = sm.x + (warp_tok0 + (q & 1) * 16 + (rl ^ sw4)) * kPjLD;

    // a short tile's last token group: its columns are never written to y, and a zero activation keeps whatever they
    // accumulate finite and out of the real columns' way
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
            pj_stage_w16(sm, e.w16, e.d, n_in, nb, row0, n_out, kb0, tid);
            pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
            pj_put_x(sm, tx, tid);
        } else {
            PjWords t;
            pj_load_w(t, w, nb, row0, n_out, kb0, tid);
            pj_load_x(t, xq, nb, t0, nt, kb0, tid);
            pj_put_w(sm, t, tid);
            pj_put_x(sm, t, tid);
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < kPjNB; ++b) pj_block(sm, b, warp_row0, warp_tok0, arow, bcol, acc, tmp, q, r0, cb, sw4);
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

// ---------------------------------------------------------------- launchers

inline bool gdp_proj_mma_shape(int n_in, int n_rows, int n_desc) {
    return n_rows >= kPjMinT && n_desc > 0 && n_desc <= kPjMaxDesc && n_in > 0 &&
           (n_in % (2 * kPjNB * Q8_0_QK)) == 0;
}

// The projections over n_rows activation rows: desc[0..n_desc) are the layer's projections (each its n_out x n_in Q8_0
// rows, output column and stride), xq the n_rows x n_in q8_1 activation. The shape must satisfy gdp_proj_mma_shape.
inline void gdp_proj_mma(const GdpProjDesc * d, int n_desc, const q8_1_block * xq, int n_in, int n_rows,
                         cudaStream_t stream = nullptr) {
    if (n_desc <= 0 || n_rows <= 0) return;
    int n_rt = 0;
    for (int i = 0; i < n_desc; ++i) n_rt += (d[i].n_out + kPjRows - 1) / kPjRows;
    if (n_rt <= 0) return;
    GdpProjDescs pack;
    bool all16 = true;
    for (int i = 0; i < n_desc; ++i) {
        pack.d[i] = d[i];
        if (pack.d[i].w16 == nullptr) {
            const projf16::Slice * v = projf16::find(pack.d[i].w);
            if (v != nullptr) {
                pack.d[i].w16 = v->w;
                pack.d[i].d = v->d;
            }
        }
        all16 = all16 && pack.d[i].w16 != nullptr;
    }
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    if (all16)
        k_gdp_proj_mma<true><<<grid, kPjThreads, 0, stream>>>(pack, n_desc, xq, n_in, n_rows);
    else
        k_gdp_proj_mma<false><<<grid, kPjThreads, 0, stream>>>(pack, n_desc, xq, n_in, n_rows);
}

// CHONK_GDP_PROJ_MMA=0 keeps the dp4a tile at every width.
inline bool gdp_proj_mma_on() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_GDP_PROJ_MMA");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

// The layer's projections over n_rows activation rows: the tensor-core tile for a wide chunk, chonk::rows_q8_mm (the
// dp4a chain's own row loop) per projection below kPjMinT, for a shape the tile does not cover, or with
// CHONK_GDP_PROJ_MMA=0.
inline void gdp_proj_mm(const GdpProjDesc * d, int n_desc, const q8_1_block * xq, int n_in, int n_rows,
                        cudaStream_t stream = nullptr) {
    if (gdp_proj_mma_on() && gdp_proj_mma_shape(n_in, n_rows, n_desc)) {
        gdp_proj_mma(d, n_desc, xq, n_in, n_rows, stream);
    } else {
        for (int i = 0; i < n_desc; ++i)
            chonk::rows_q8_mm(d[i].w, xq, d[i].y, d[i].n_out, n_in, n_rows, d[i].ystride, stream);
    }
}

}  // namespace gdpproj
}  // namespace fnx
