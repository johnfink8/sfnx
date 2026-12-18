// The batched prompt pass's routed MXFP4 experts on the tensor cores, with the weight tile kept 4-bit packed in
// shared memory: each lane unpacks the block it needs into half2 registers and feeds HMMA.884 directly, so the
// f16 weight tile the prompt path dequantizes into shared memory today (one half per weight: twice the bytes and
// ~4x the shared-memory traffic) never exists.
//
// Structure (one GEMM: one expert's 64-row tile x up to MMA4_PAIRS pairs of one histogram job):
//
//   * the job table is rows_moe's histogram (chonk_rows_moe.cuh): n_jobs, ent[], job_n[], job_b[], pair_t[] in the
//     caller's int buffer, built by moe_rows_hist on the device from the router's ids;
//   * grid = (row tiles, 1, n_pairs); a CTA takes MMA4_BM = 64 rows and walks its expert's pairs MMA4_PAIRS at a time;
//   * a k-step is two MXFP4 blocks (64 columns). The weights are staged as their own 16 code bytes + one E8M0 scale
//     per (row, block), 16-byte-aligned per block -- 34 bytes a row against the 128 bytes of the f16 tile, so the
//     block moves 3.8x fewer shared bytes per weight;
//   * the HMMA is mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 with src/moe_mma.cuh's fragment mapping
//     (tools/m884_probe.cu): quad-pair q holds rows 16 (q >> 1) and tokens 8 TT (q & 1) of an 8 x 8 tile;
//   * a lane's four k values for one HMMA are 4 consecutive columns, and mxfp4p_decode8 (chonk_mxfp4_pack.cuh)
//     decodes a 32-bit code word into exactly those four (v01, v23 for the block's columns 4w..4w+3, v16, v18 for
//     16 + 4w..) with 10 PRMT + 5 integer ops and no lookup in memory: one 32-value weight block costs a lane one
//     LDS.128 and 4 * (decode + 4 HMUL2), against the four LDS.128 of the f16 tile. The k-group order is the same
//     4-consecutive-column order the f16 tile would feed, so both paths issue their HMMAs in one order and their
//     f32 accumulators are bit-identical;
//   * the block's E8M0 scale (2^(e-128), exactly representable in f16 for every real MXFP4 scale) multiplies the
//     decoded doubled-E2M1 halves with four HMUL2 per word -- ninfer's nvfp4_word_to_half2x4 approach applied to
//     MXFP4's nibble order;
//   * the epilogue applies the activation (elem_sqrelu_clamp, the fused path's) and writes it as f16, so the down
//     pass reads 2 bytes per product instead of the 4 of the f32 gu the current up/then-activate pair writes. The
//     product's scale is an exact power of two carried per pair (x_scale, ninfer's prescale): activations are
//     staged as f16(x * x_scale) and the epilogue multiplies the f32 accumulator by 1/x_scale (exact) before the
//     activation, so the fp16 emission adds no rounding of its own beyond the one the down pass's f16 staging
//     already applies today. chonk's activation is sqrelu(clamp(.)) inside f16's range, so the prod_max /
//     f32-fallback machinery ninfer needs for its unbounded gate*up product has nothing to select here.
//
// Both staged forms are the same kernel (PACKED): the reference is the f16 tile built by dequantizing each staged
// block exactly as this file's register path does, so tools/chonk_moe_mma4_test.cu's before/after comparison
// isolates the staging change and nothing else.
//
// Measured (blk.10's real MXFP4 experts in the plan's card slice, 2048 up rows x 768 and 768 down rows x 2048, the
// chunk's 10-distinct-of-512 routes, min of five blocks, tools/chonk_moe_mma4_test.cu, us per layer per card):
//
//   T    pairs   up f16   up packed   down f16   down packed   today's scalar union (up / down)
//   16     160    673.5       756.1      671.7         672.7                  315.0 / 250.4
//   64     640   1737.4      1956.6     1783.9        1763.6                 1112.5 / 767.5
//   256   2560   2605.4      2906.5     2491.5        2465.1                 4247.6 / 2283.4
//
// Every up, down and mix output element is bit-identical between the two staged forms (as is the 2^8 prescale
// run), and the up is within 9.4e-9 of the row's L1 of a host f64 dot product. The packed staging's 3.8x fewer
// shared-memory weight bytes is real, but on this shape it is not the limiter: HMMA.884's A fragment makes both
// quad-parity lanes of a warp hold the same weight row, so the per-lane register decode runs twice where the f16
// tile's staging decode runs once, and at chonk's 1-5 pairs an expert the kernel is bound by the weight loads and
// that decode, not by SMEM. The up projection is 12% slower for it; the down projection's larger k=2048 staging
// makes the two forms a wash (0.99x). Against the scalar union the tensor-core form only wins on the up projection
// from T = 256 (2906 against 4248 us); the union's per-block half2 dots are cheaper at short widths. Keep this
// file's kernels for the bit-exact pair and as the 4-bit-staged reference; the f16 tile remains the better staging
// for chonk's routing.
//
// Derived from drcain1/ninfer-volta (Apache-2.0, commit 9ef68b8):
//   src/ops/moe/kernels/cuda/block_scaled/nvfp4/v100/h2048_i512_e256_k8.cu
//     grouped_gate_up_prefill_bn32_v100 / grouped_down_prefill_bn32_v100 (4.25-bit staged tiles, register decode,
//     HMMA.884, fused fp16 product) and their epilogue's exact power-of-two product prescale;
//   src/ops/moe/routed_swiglu/cuda/v100_softcap_common.cuh
//     nvfp4_word_to_half2x4 (nibble -> half2 in registers, HMUL2, no LUT, no branch).
// The nibble decoder itself is this repository's mxfp4p_decode8 (MIT); see NOTICE.

#pragma once

#include <algorithm>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_mxfp4_pack.cuh"
#include "chonk_rows_moe.cuh"

namespace fnx {
namespace moe_mma4 {

using rows_moe::hist_ints;
using rows_moe::kHistHead;

constexpr int MMA4_THREADS = 128;
constexpr int MMA4_BM = 64;                     // rows of the output per CTA
constexpr int MMA4_KC = 64;                     // k per step: two 32-value MXFP4 blocks
constexpr int MMA4_NB = MMA4_KC / MXFP4_QK;     // blocks per step
constexpr int MMA4_LD = MMA4_KC + 8;            // activation tile row stride, halves (16-byte aligned)
constexpr int MMA4_SLD = MMA4_BM + 8;           // epilogue tile row stride, floats
constexpr int MMA4_WR = 2;                      // warps per row group
constexpr int MMA4_WT = MMA4_THREADS / 32 / MMA4_WR;
constexpr int MMA4_TT = 4 / MMA4_WT;            // 8-token tiles per warp in one token group
constexpr int MMA4_V8 = MMA4_KC / 8;            // activation uint4s per row
constexpr int MMA4_PAIRS = 64;                  // pairs a CTA walks at a time (a 64-row activation tile)
constexpr int MMA4_XV = MMA4_PAIRS * MMA4_KC / 8 / MMA4_THREADS;
static_assert(MMA4_WR * MMA4_WT == MMA4_THREADS / 32 && MMA4_TT * MMA4_WT == 4, "warp layout");
static_assert(MMA4_PAIRS == 64, "the job table and the activation tile are MMA4_PAIRS pairs wide");
static_assert(MMA4_KC == 2 * MXFP4_QK, "a k-step is two MXFP4 blocks");

// Shared memory: the staged weights and activation rows, then the epilogue tile over them (as src/moe_mma.cuh).
constexpr size_t mma4_smem_bytes() {
    const size_t packed = (size_t) MMA4_NB * MMA4_BM * 16 + (size_t) MMA4_NB * MMA4_BM * sizeof(__half) +
                          (size_t) MMA4_PAIRS * MMA4_LD * sizeof(__half);
    const size_t f16tile = (size_t) MMA4_BM * MMA4_LD * sizeof(__half) + (size_t) MMA4_PAIRS * MMA4_LD * sizeof(__half);
    const size_t out = (size_t) MMA4_PAIRS * MMA4_SLD * sizeof(float);
    const size_t stage = packed > f16tile ? packed : f16tile;
    return stage > out ? stage : out;
}

// d (each quad-pair's 8 x 8) += a (8 x 4 row-major: this lane's row, 4 halves) b (4 x 8 col-major: this lane's
// column), f16 products with f32 accumulation: Volta's HMMA.884, src/moe_mma.cuh's mapping.
__device__ __forceinline__ void mma4_hmma(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// ninfer's inverse_pow2: 1/2^k for a normal power-of-two f32, by negating the exponent field.
__device__ __forceinline__ float mma4_inv_pow2(float s) {
    return __uint_as_float((254u - (__float_as_uint(s) >> 23)) << 23);
}

__device__ __forceinline__ uint32_t mma4_h2u(__half2 h) { return *reinterpret_cast<const uint32_t *>(&h); }

// One 32-bit code word of a block: its low nibbles are the block's columns 4w..4w+3 (mxfp4p_decode8's v01, v23)
// and its high nibbles columns 16 + 4w..16 + 4w + 3 (v16, v18). Each half2 is one HMMA operand; the E8M0 scale
// s2 = 2^(e-128) multiplies the decoded doubled-E2M1 values, which is exactly the f16 weight the f16-staged path
// would store (the product is exact: an integer <= 12 times a power of two).
__device__ __forceinline__ void mma4_word(uint32_t q, __half2 s2, __half2 (&lo)[2], __half2 (&hi)[2]) {
    __half2 v01, v23, v16, v18;
    mxfp4p_decode8(q, v01, v23, v16, v18);
    lo[0] = __hmul2(v01, s2);
    lo[1] = __hmul2(v23, s2);
    hi[0] = __hmul2(v16, s2);
    hi[1] = __hmul2(v18, s2);
}

// One block's codes from global (moe_codes16: five aligned 32-bit loads and four PRMT gathers) and its E8M0 scale.
struct Mma4W {
    uint4 c;
    __half s;
};

__device__ __forceinline__ Mma4W mma4_wload(const uint8_t * __restrict__ w, size_t row_a, int row, int blk,
                                            int nrows) {
    Mma4W r;
    if (row < nrows) {
        const uint8_t * b = w + (size_t) row * row_a + (size_t) blk * sizeof(mxfp4_block);
        r.c = moe_codes16(b + 1);
        r.s = __float2half(mxfp4_scale(__ldg(b)));
    } else {
        r.c = make_uint4(0, 0, 0, 0);
        r.s = __ushort_as_half(0);
    }
    return r;
}

// The one block a thread stages into the f16 tile (the reference form): its columns b * 32 .. b * 32 + 31 with the
// block's scale applied, exactly the value the packed path's register decode produces.
__device__ __forceinline__ void mma4_put_f16(__half * __restrict__ wf, int row, int b, const Mma4W & w) {
    const __half2 s2 = __half2half2(w.s);
    const uint32_t words[4] = {w.c.x, w.c.y, w.c.z, w.c.w};
    __half2 lo[8], hi[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        __half2 v01, v23, v16, v18;
        mxfp4p_decode8(words[q], v01, v23, v16, v18);
        lo[2 * q + 0] = __hmul2(v01, s2);
        lo[2 * q + 1] = __hmul2(v23, s2);
        hi[2 * q + 0] = __hmul2(v16, s2);
        hi[2 * q + 1] = __hmul2(v18, s2);
    }
    __half * dst = wf + (size_t) row * MMA4_LD + b * 32;
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(lo);
    *reinterpret_cast<uint4 *>(dst + 8) = *reinterpret_cast<const uint4 *>(lo + 4);
    *reinterpret_cast<uint4 *>(dst + 16) = *reinterpret_cast<const uint4 *>(hi);
    *reinterpret_cast<uint4 *>(dst + 24) = *reinterpret_cast<const uint4 *>(hi + 4);
}

// The activation tile's elements this thread owns: 8 columns of MMA4_XV rows (src/moe_mma.cuh's MmX mapping).
__device__ __forceinline__ int mma4_xrow(int i) { return (threadIdx.x + i * MMA4_THREADS) / MMA4_V8; }
__device__ __forceinline__ int mma4_xcol() { return (threadIdx.x % MMA4_V8) * 8; }

// out[j < n][row] = ACT(sum_k W[row0 + row][k] * x[src[j]][k]) for the pairs j of one histogram job. x is f32
// [n_tok][ncols] when XF32 (the up projection, from the latent rows) and f16 [n_pairs][ncols] otherwise (the down
// projection, whose activations are the up pass's fp16 products). PACKED keeps the weight tile 4-bit in shared
// memory; !PACKED builds the f16 tile the prompt path uses today. src_div maps a pair to its activation row
// (topk for the up pass's token rows, 1 for the down pass's pair rows).
template <bool PACKED, bool XF32, bool ACT>
__global__ __launch_bounds__(MMA4_THREADS) void k_mma4(
        const uint8_t * __restrict__ w, size_t sa, size_t row_a, const int * __restrict__ hist, int n_pairs,
        const void * __restrict__ x, int ldx, const float * __restrict__ xscale, int src_div,
        uint16_t * __restrict__ out16, float * __restrict__ out32, int nrows, int ncols, int topk) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int z = blockIdx.z;
    if (z >= hist[0]) return;
    const int * ent = hist + kHistHead;
    const int * job_n = ent + n_pairs;
    const int * job_b = job_n + n_pairs;
    const int * pair_t = job_b + n_pairs;
    const int e = ent[z], np = job_n[z], base = job_b[z];
    const uint8_t * ew = w + (size_t) e * sa;
    const int row0 = blockIdx.x * MMA4_BM;

    // staged weights: packed codes + scales, or the f16 tile the reference path builds
    uint8_t * codes = smem;
    __half * swf = reinterpret_cast<__half *>(smem);
    const size_t wbytes = PACKED ? (size_t) MMA4_NB * MMA4_BM * 16 + MMA4_NB * MMA4_BM * sizeof(__half)
                                 : (size_t) MMA4_BM * MMA4_LD * sizeof(__half);
    __half * sws = reinterpret_cast<__half *>(smem + (size_t) MMA4_NB * MMA4_BM * 16);
    __half * sx = reinterpret_cast<__half *>(smem + wbytes);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rg = warp % MMA4_WR, tg = warp / MMA4_WR;
    const int q = (lane >> 2) & 3, rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int sw4 = (q & 1) << 2;
    const int ra0 = rg * 32 + (q >> 1) * 16 + rl;   // the lane's two rows (the second is +8)
    const int ra1 = ra0 + 8;
    const int tb16 = tg * MMA4_TT * 16;
    const int tw0 = tb16 + (q & 1) * 8 * MMA4_TT;   // the lane's first token tile base, +8 per t
    int tokr[MMA4_TT];
#pragma unroll
    for (int t = 0; t < MMA4_TT; ++t) tokr[t] = tw0 + t * 8 + (rl ^ sw4);

    // weight staging: the two lanes of a row take its two consecutive blocks, so a warp's 32 lanes read 16 rows'
    // 34-byte spans instead of 32 rows' first bytes 408 apart (an 8x sector overfetch)
    const int wrow = threadIdx.x >> 1, wblk = threadIdx.x & 1;
    Mma4W pref;
    uint4 xv[MMA4_XV];
    int xrow[MMA4_XV];
    float xsc[MMA4_XV];
    const int xcol = mma4_xcol();

    for (int p0 = 0; p0 < np; p0 += MMA4_PAIRS) {
        const int n = (np - p0 < MMA4_PAIRS) ? np - p0 : MMA4_PAIRS;
        // mma.sync needs the whole warp: the token tile guard below is uniform per warp (tg, t), so every lane
        // executes it and the activation tile is zero-filled over the warp's whole 32-token span
        const int npad = (n + 31) & ~31;
        bool live[MMA4_TT];
#pragma unroll
        for (int t = 0; t < MMA4_TT; ++t) live[t] = (tb16 + t * 8) < n;
#pragma unroll
        for (int i = 0; i < MMA4_XV; ++i) {
            const int j = mma4_xrow(i);
            if (j < n) {
                const int pair = pair_t[base + p0 + j];
                xrow[i] = pair / src_div;
                xsc[i] = xscale ? xscale[pair] : 1.0f;
            } else {
                xrow[i] = -1;
                xsc[i] = 1.0f;
            }
        }
        auto fetch_x = [&](int k0) {
#pragma unroll
            for (int i = 0; i < MMA4_XV; ++i) {
                xv[i] = make_uint4(0, 0, 0, 0);
                const int j = mma4_xrow(i);
                if (j < npad && xrow[i] >= 0) {
                    if (XF32) {
                        const float * p = reinterpret_cast<const float *>(x) + (size_t) xrow[i] * ldx + k0 + xcol;
                        const float4 a = *reinterpret_cast<const float4 *>(p);
                        const float4 b = *reinterpret_cast<const float4 *>(p + 4);
                        const float s = xsc[i];
                        xv[i] = make_uint4(mma4_h2u(__floats2half2_rn(a.x * s, a.y * s)),
                                           mma4_h2u(__floats2half2_rn(a.z * s, a.w * s)),
                                           mma4_h2u(__floats2half2_rn(b.x * s, b.y * s)),
                                           mma4_h2u(__floats2half2_rn(b.z * s, b.w * s)));
                    } else {
                        xv[i] = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(x) +
                                                                 (size_t) xrow[i] * ldx + k0 + xcol);
                    }
                }
            }
        };
        auto put_x = [&]() {
#pragma unroll
            for (int i = 0; i < MMA4_XV; ++i) {
                const int j = mma4_xrow(i);
                if (j < npad) *reinterpret_cast<uint4 *>(sx + (size_t) j * MMA4_LD + xcol) = xv[i];
            }
        };
        auto fetch_w = [&](int k0) { pref = mma4_wload(ew, row_a, row0 + wrow, k0 / MXFP4_QK + wblk, nrows); };
        auto put_w = [&]() {
            if (PACKED) {
                *reinterpret_cast<uint4 *>(codes + (size_t) (wblk * MMA4_BM + wrow) * 16) = pref.c;
                sws[wblk * MMA4_BM + wrow] = pref.s;
            } else {
                mma4_put_f16(swf, wrow, wblk, pref);
            }
        };

        float acc[2][MMA4_TT][8];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int t = 0; t < MMA4_TT; ++t)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[r][t][j] = 0.f;

        fetch_w(0);
        fetch_x(0);
        for (int k0 = 0; k0 < ncols; k0 += MMA4_KC) {
            put_w();
            put_x();
            __syncthreads();
            if (k0 + MMA4_KC < ncols) {
                fetch_w(k0 + MMA4_KC);
                fetch_x(k0 + MMA4_KC);
            }
#pragma unroll
            for (int b = 0; b < MMA4_NB; ++b) {
                // the lane's two weight rows as the operands of the block's eight HMMAs: [row tile][word][reg]
                __half2 lo[2][4][2], hi[2][4][2];
                const int rowsel[2] = {ra0, ra1};
                if (PACKED) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const __half2 s2 = __half2half2(sws[b * MMA4_BM + rowsel[r]]);
                        const uint4 c = *reinterpret_cast<const uint4 *>(codes + (size_t) (b * MMA4_BM + rowsel[r]) * 16);
                        const uint32_t words[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) mma4_word(words[w], s2, lo[r][w], hi[r][w]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const __half * dst = swf + (size_t) rowsel[r] * MMA4_LD + b * 32;
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint2 l = *reinterpret_cast<const uint2 *>(dst + 4 * w);
                            const uint2 h = *reinterpret_cast<const uint2 *>(dst + 16 + 4 * w);
                            lo[r][w][0] = *reinterpret_cast<const __half2 *>(&l.x);
                            lo[r][w][1] = *reinterpret_cast<const __half2 *>(&l.y);
                            hi[r][w][0] = *reinterpret_cast<const __half2 *>(&h.x);
                            hi[r][w][1] = *reinterpret_cast<const __half2 *>(&h.y);
                        }
                    }
                }
#pragma unroll
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int t = 0; t < MMA4_TT; ++t) {
                        if (!live[t]) continue;
                        const __half * xp = sx + (size_t) tokr[t] * MMA4_LD + b * 32 + 4 * w;
                        const uint2 bl = *reinterpret_cast<const uint2 *>(xp);
                        const uint2 bh = *reinterpret_cast<const uint2 *>(xp + 16);
                        const unsigned bl0 = bl.x, bl1 = bl.y, bh0 = bh.x, bh1 = bh.y;
                        mma4_hmma(acc[0][t], mma4_h2u(lo[0][w][0]), mma4_h2u(lo[0][w][1]), bl0, bl1);
                        mma4_hmma(acc[1][t], mma4_h2u(lo[1][w][0]), mma4_h2u(lo[1][w][1]), bl0, bl1);
                        mma4_hmma(acc[0][t], mma4_h2u(hi[0][w][0]), mma4_h2u(hi[0][w][1]), bh0, bh1);
                        mma4_hmma(acc[1][t], mma4_h2u(hi[1][w][0]), mma4_h2u(hi[1][w][1]), bh0, bh1);
                    }
                }
            }
            __syncthreads();
        }

        // the output through shared memory over the tiles, token-major [token][row] with rows padded (moe_mma's
        // measured fragment map: rows r0, r0 + 2 and columns cb, cb + 1, cb + 4, cb + 5)
        float * so = reinterpret_cast<float *>(smem);
        const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
        float * sob = so + tb16 * MMA4_SLD + rg * 32 + (q >> 1) * 16;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int t = 0; t < MMA4_TT; ++t)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row = r * 8 + r0 + ((j >> 1) & 1) * 2;
                    const int tok = (q & 1) * 8 * MMA4_TT + t * 8 + ((cb + (j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                    sob[tok * MMA4_SLD + row] = acc[r][t][j];
                }
        __syncthreads();
        for (int el = threadIdx.x; el < n * MMA4_BM; el += MMA4_THREADS) {
            const int j = el / MMA4_BM, r = el % MMA4_BM, row = row0 + r;
            if (row >= nrows) continue;
            float v = so[j * MMA4_SLD + r];
            const int pair = pair_t[base + p0 + j];
            if (xscale) v *= mma4_inv_pow2(xscale[pair]);
            if (ACT) v = elem_sqrelu_clamp(v);
            if (out16) out16[(size_t) pair * nrows + row] = __half_as_ushort(__float2half_rn(v));
            if (out32) out32[(size_t) pair * nrows + row] = v;
        }
        __syncthreads();
    }
}

// y[t][r] = sum_k wts[t * topk + k] * y[(t * topk + k)][r], k ascending (moe_down_mix_kernel's order).
__global__ void k_mma4_mix(const float * __restrict__ y, const float * __restrict__ wts, int topk, int n_tok, int lat,
                           float * __restrict__ accum, int stride) {
    const size_t n = (size_t) n_tok * lat;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / lat), r = (int) (i % lat);
        float v = 0.f;
        for (int k = 0; k < topk; ++k) v = fmaf(y[(size_t) (t * topk + k) * lat + r], wts[t * topk + k], v);
        accum[(size_t) t * stride + r] = v;
    }
}

template <bool PACKED, bool XF32, bool ACT>
inline void mma4_launch(const void * w, int64_t sa, int64_t row_a, const int * hist, int n_pairs, const void * x,
                        int ldx, const float * xscale, int src_div, uint16_t * out16, float * out32, int nrows,
                        int ncols, int topk, cudaStream_t stream) {
    k_mma4<PACKED, XF32, ACT><<<dim3((nrows + MMA4_BM - 1) / MMA4_BM, 1, n_pairs), MMA4_THREADS, mma4_smem_bytes(),
                               stream>>>(static_cast<const uint8_t *>(w), (size_t) sa, (size_t) row_a, hist, n_pairs,
                                         x, ldx, xscale, src_div, out16, out32, nrows, ncols, topk);
}

constexpr bool mma4_shape_ok(int nrows, int ncols) {
    return nrows > 0 && ncols > 0 && (ncols % MMA4_KC) == 0 && nrows <= 65535;
}

// The up projection: gu[pair][row] = sqrelu(clamp(sum_k up_w[e][row][k] * x[pair / topk][k])), fp16 (and f32
// when gu32 is given). hist is rows_moe's table over n_pairs = n_tok * topk; x_scale, when given, is a per-pair
// power of two applied to the staged activations and undone exactly in the epilogue.
inline bool moe_up_mma4(const void * up_w, int64_t up_stride, const int * hist, int n_pairs, const float * x, int lat,
                        const float * x_scale, int topk, uint16_t * gu16, float * gu32, int n_ff,
                        bool packed, cudaStream_t stream = nullptr) {
    if (!mma4_shape_ok(n_ff, lat) || n_pairs <= 0 || n_pairs > 65535 || topk <= 0) return false;
    if (up_w == nullptr || hist == nullptr || x == nullptr || gu16 == nullptr) return false;
    const int64_t row_a = (int64_t) lat / MXFP4_QK * sizeof(mxfp4_block);
    if (packed) {
        mma4_launch<true, true, true>(up_w, up_stride, row_a, hist, n_pairs, x, lat, x_scale, topk, gu16, gu32, n_ff,
                                      lat, topk, stream);
    } else {
        mma4_launch<false, true, true>(up_w, up_stride, row_a, hist, n_pairs, x, lat, x_scale, topk, gu16, gu32, n_ff,
                                       lat, topk, stream);
    }
    return true;
}

// The down projection: y[pair][row] = sum_k down_w[e][row][k] * gu[pair][k], f32. gu16 is the up pass's fp16
// product (PACKED, or not: both read the same values); gu32 is the f32 form the prompt path writes today.
inline bool moe_down_mma4(const void * down_w, int64_t down_stride, const int * hist, int n_pairs, const void * gu,
                          int n_ff, float * y, int lat, int topk, bool packed, cudaStream_t stream = nullptr) {
    if (!mma4_shape_ok(lat, n_ff) || n_pairs <= 0 || n_pairs > 65535 || topk <= 0) return false;
    if (down_w == nullptr || hist == nullptr || gu == nullptr || y == nullptr) return false;
    const int64_t row_a = (int64_t) n_ff / MXFP4_QK * sizeof(mxfp4_block);
    if (packed) {
        mma4_launch<true, false, false>(down_w, down_stride, row_a, hist, n_pairs, gu, n_ff, nullptr, 1, nullptr, y,
                                        lat, n_ff, topk, stream);
    } else {
        mma4_launch<false, true, false>(down_w, down_stride, row_a, hist, n_pairs, gu, n_ff, nullptr, 1, nullptr, y,
                                        lat, n_ff, topk, stream);
    }
    return true;
}

inline void moe_mma4_mix(const float * y, const float * wts, int topk, int n_tok, int lat, float * accum,
                         int accum_stride, cudaStream_t stream = nullptr) {
    if (y == nullptr || wts == nullptr || accum == nullptr || n_tok <= 0 || lat <= 0 || topk <= 0) return;
    const size_t n = (size_t) n_tok * lat;
    const unsigned blocks = (unsigned) std::min<size_t>(4096, (n + 255) / 256);
    k_mma4_mix<<<blocks, 256, 0, stream>>>(y, wts, topk, n_tok, lat, accum, accum_stride);
}

// The whole pass: histogram, up, down, mix. The caller's buffers are hist_ints(n_pairs) ints, n_pairs * n_ff
// uint16s of gu, n_pairs * lat floats of y and n_tok * accum_stride floats of accum.
inline bool moe_mma4_union(int n_exp, const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                           int n_ff, int lat, const int * ids, const float * wts, int topk, int n_tok,
                           const float * x, const float * x_scale, uint16_t * gu16, float * y, int * hist,
                           float * accum, int accum_stride, bool packed, cudaStream_t stream = nullptr) {
    const int n_pairs = n_tok * topk;
    if (n_exp <= 0 || n_exp > 1024 || n_tok <= 0 || topk <= 0 || n_pairs > 65535) return false;
    if (!mma4_shape_ok(n_ff, lat) || !mma4_shape_ok(lat, n_ff)) return false;
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr || gu16 == nullptr ||
        y == nullptr || hist == nullptr || accum == nullptr) {
        return false;
    }
    rows_moe::moe_rows_hist(ids, n_pairs, n_exp, hist, stream);
    if (!moe_up_mma4(up_w, up_stride, hist, n_pairs, x, lat, x_scale, topk, gu16, nullptr, n_ff, packed, stream)) {
        return false;
    }
    if (!moe_down_mma4(down_w, down_stride, hist, n_pairs, gu16, n_ff, y, lat, topk, packed, stream)) return false;
    moe_mma4_mix(y, wts, topk, n_tok, lat, accum, accum_stride, stream);
    return true;
}

}  // namespace moe_mma4
}  // namespace fnx
