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
// MXFP4 note. A block is 17 bytes (so no single block read can be wider than a byte load) and a
// decode-free diagnostic runs 0.064 ms of the shipped 0.092 ms, so the shape axis (ROWS, WARPS, and
// how many expert rows go into one launch) matters far more than the load width. The table variant
// replaces the
// per-nibble E2M1 code (8 ALU ops per value) with a 256-entry shared half2 table indexed by the
// block's byte: table[b] = half2(value(lo nibble of b), value(hi nibble of b)) = exactly the pair
// (j, j+16) that a halved block needs, so the activations are staged transposed as
// xs[j][kb] = half2(x[kb*32 + j], x[kb*32 + j + 16]) and a block costs 16 table loads, 16 staged
// loads and 16 __hfma2 instead of ~150 ALU ops. Both decode the same values (nibble 8 -> +0).

// Measured on GPU0 (min of 5, interleaved) at the decode shapes, against the shipped kernels of
// chonk_q8.cuh / chonk_mxfp4.cuh (d1f5127, the 16-bit-load dp4a kernel):
//
//   Q8 3072x3072 (9.56 MB)            ms       GB/s   vs shipped
//     shipped q8_0_matvec_dp4a      0.0181     553        1.00x
//     q8_rows<1,2,1>                0.0166     604        1.09x   <-- best
//     q8_rows<1,5,1>                0.0167     600        1.09x
//     q8_rows<2,4,1>                0.0171     586        1.05x
//     q8_stage<1,1>                 0.0178     563        1.02x
//     q8_pair32<2,*>                0.0386     260        0.47x
//     q8_vec128<*>                  0.0347     289        0.52x
//
//   MXFP4 10 x 4096x768 (15.94 MB, 24 blocks/row)   ms       GB/s   vs shipped
//     shipped half2, 10 launches    0.0916     182        1.00x
//     shipped half2, 1 launch       0.0573     291        1.60x
//     mxfp4_half2_rows<4,4,1> 1 launch  0.0425  393       2.16x   <-- best
//     mxfp4_half2_rows<4,3,1> 1 launch  0.0430  383       2.13x
//     mxfp4_half2_rows<4,8,3> 1 launch  0.0466  359       1.97x
//     mxfp4_half2_tbl<1,8,1>  1 launch  0.0522  320       1.75x
//
//   MXFP4 10 x 3072x4096 (125.8 MB, 128 blocks/row)  ms      GB/s   vs shipped
//     shipped half2, 10 launches    0.2089     320        1.00x
//     shipped half2, 1 launch       0.1510     443        1.38x
//     mxfp4_half2_rows<2,4,1> 1 launch  0.1459  458       1.43x   <-- best
//     mxfp4_half2_rows<2,6,1> 1 launch  0.1464  457       1.43x
//     mxfp4_half2_rows<4,4,1> 1 launch  0.1684  397       1.24x
//
//   The best ROWS depends on how many blocks a row has: 4 rows/warp (3 blocks per lane, all 32
//   lanes busy) wins at 24 blocks/row, 2 rows/warp (4 blocks per lane) wins at 128 blocks/row.
//   Both want WARPS=4 and no unrolling.
//
// What the sweep says:
//   * Q8 is load-issue bound, not bandwidth bound: a warp's 32 per-block reads can never be
//     coalesced (a 34-byte block start is 2-byte aligned), and the one-row-per-warp strided read
//     pattern tops out near 600 GB/s on this GPU (a flat 40 MB stream probe: 788 GB/s). The
//     coalesced ceiling for the same row-per-warp shape is 576-612 GB/s, so the winner is within
//     ~2% of what the shape allows; staging the row through shared memory (q8_stage) buys nothing
//     (the LDS reads cost what the coalescing saves). Wider loads lose outright: 32-bit pair loads
//     (q8_pair32) and 128-bit 8-block runs (q8_vec128) both halve-or-worse the achieved rate,
//     because widening the per-lane load widens the warp instruction's sector footprint (a 128-bit
//     run makes one instruction touch the whole 3264-byte row) and the L1 cannot replay that.
//   * The CTA width matters more than the row mapping: one row per warp with two warps per CTA
//     (64 resident warps/SM at 32 CTAs) beats both one warp per CTA (32 CTAs, half the warps) and
//     eight warps per CTA (grid too small to fill the machine: 3072/8 = 384 CTAs).
//   * MXFP4 is limited by neither the decode nor the loads but by the launch/residency shape of the
//     routed-expert matvec: 4096 rows per expert is only 512 CTAs, so ten expert launches leave the
//     SMs at ~6 CTAs each. The decode is worth ~0.03 ms (a no-decode diagnostic runs 0.064 ms vs
//     0.092 ms), so the cheap table decode helps the one-block-per-lane shapes (~10%) but loses to
//     the plain E2M1 code once a lane has three blocks; what pays is 4 rows per warp (8 lanes/row,
//     3 blocks/lane, so all 32 lanes work) plus issuing the ten experts as one launch over their
//     contiguous row range (n_out = 10 * 4096): 1.60x from the batching alone.
//   * Unrolling the per-lane block loop never paid: u1 was best or tied everywhere, u3/u6 lost.
//
// Exact rows-in-flight variants (the new section at the bottom of the file). ROWS above trades a row
// away to 8 or 16 lanes and reduces each row over fewer lanes, so it cannot be bit-identical to the
// one-row kernel; the two variants below keep one warp per row (lane L owns blocks L, L + 32, ...) and
// are bit-identical by construction. tools/chonk_rows_tune_test.cu's run_exact_rows checks the f32
// bits (not a tolerance) of every variant at RPW / rows 1..4 and WARPS 4, 8, 16, 32 on real blk.10
// routed experts at T = 16, plus a 137-row guard shape. Measured on GPU1, 10 replicas of that expert
// per timed region, min of 3, quiet (the reference moves 0.094-0.107 ms between shapes and runs; the
// ratios do not):
//
//   up 4096x768, expert 7 (24 blocks/row, 15.94 MB/call)            ms      GB/s   vs 1 row/warp
//     reference mxfp4_half2_rows<1,4,1> (2.17x path is NOT exact)  0.0942   177.3      1.00x
//     rpw<1,8>                                                     0.0942   177.4      1.00x  <-- best RPW
//     rpw<2,8>                                                     0.0993   168.2      0.95x
//     rpw<3,8>                                                     0.1096   152.5      0.86x
//     rpw<4,8>                                                     0.1116   149.7      0.84x
//     trow<rows=4,warps=16>, 16 rows per call                      0.3820    43.8      3.62x
//       (the same 16 rows as 16 single-row calls: 1.3834 ms, i.e. 12.1 GB/s of weights per row)
//
//   down 768x4096, expert 3 (128 blocks/row, 15.94 MB/call)         ms      GB/s   vs 1 row/warp
//     reference mxfp4_half2_rows<1,4,1>                            0.1075   155.4      1.00x
//     rpw<1,4>                                                     0.1085   154.0      0.99x  <-- best RPW
//     rpw<2,4>                                                     0.1475   113.3      0.73x
//     rpw<3,4>                                                     0.1864    89.7      0.58x
//     rpw<4,4>                                                     0.2294    72.8      0.47x
//     trow<rows=4,warps=16>, 16 rows per call                      0.5069    33.0      3.12x
//       (the same 16 rows as 16 single-row calls: 1.5790 ms, i.e. 10.6 GB/s of weights per row)
//
// What the rows sweep says:
//   * More output rows per warp does not pay on this GPU. The warps in flight are n_out / RPW whatever
//     the CTA width, so RPW buys ILP by taking warps away from a matvec that already has ~40 warps/SM
//     at RPW = 1 (4096 rows is 4096 warps), and RPW = 4 costs 127 registers (16 warps/SM): rpw<4>
//     loses 16-19% at 24 blocks/row and 53-88% at 128, and 32 warps per CTA with RPW = 4 collapses to
//     0.35 / 0.87 ms. RPW = 1 is the best point, i.e. the reference's mapping with the staged pair
//     read inline (hoisting it into 16 registers costs 2-8% there). The 8-lane ROWS = 4 winner above
//     is faster for a different reason: one launch over ten experts' rows, which RPW cannot change.
//   * The 17-byte weight block *is* shareable, but only across activation rows: for the prompt pass's
//     rows path (y[t] = W x_t, one expert) block kb of a weight row is the same 17 bytes for all
//     T = 16 rows, so it is loaded and decoded once and feeds 16 f16 chains. That is 3.6x / 3.1x the
//     16 single-row matvecs, and the arithmetic per row is the reference's (the f16 chain order, the
//     4-way partial-sum tree and the per-block scale fma are unchanged). ROWS (1..4 chains in
//     flight) is worth 0-2%: 3.62x at rows=4 vs 3.59x at rows=1 up the short 24-block rows, 3.12x vs
//     3.11x down the long 128-block rows; WARPS is the real lever (4 -> 16 warps per CTA: 1.59x ->
//     3.62x), because the T-row staging (33.8 KB at T = 16) holds one CTA per SM.
//   * Sharing across *experts* is not bit-safe and would be wrong: expert e and expert e' each own the
//     17 bytes at (row, kb), so one load cannot serve both and the rows of different experts must
//     still reduce separately. mxfp4_half2_trow is therefore a rows-path kernel (T activation rows of
//     one expert), not a decode matvec; mxfp4_half2_rpw is the one that can replace the decode matvec
//     bit for bit, and it does not pay.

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
        const q8_0_block * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int LANES = 32 / ROWS;
    const int lane = threadIdx.x & 31;
    const int sub = lane & (LANES - 1);
    const int row = blockIdx.x * (WARPS * ROWS) + (threadIdx.x >> 5) * ROWS + (lane / LANES);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const uint8_t * row_w = (const uint8_t *) (w + (size_t) row * nb);

    float acc = 0.0f;
#pragma unroll(UNROLL)
    for (int kb = sub; kb < nb; kb += LANES) {
        // 34-byte blocks: qs sits at offset 2, so 17 __ldg(uint16_t) joined by __byte_perm are the
        // fast path (a memcpy here becomes 34 LDG.U8).
        const uint16_t * wh =
                (const uint16_t *) (const void *) (row_w + (size_t) kb * sizeof(q8_0_block) + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
        }
        const uint32_t * xw = (const uint32_t *) (const void *) xq[kb].qs;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) __ldg(xw + k), isum);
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
// Requires an even block count and a 4-byte-aligned weight base; the launcher falls back to
// q8_rows_kernel when either does not hold.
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
            (const q8_0_block *) w, xq, y, n_out, n_in);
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

// Warp-cooperative row: the warp stages the whole row into shared memory with coalesced 16-byte
// loads, then each lane dots every 32nd block out of shared memory. A per-block read can never be
// coalesced (a 34-byte block start is only 2-byte aligned, so a warp's 32 block reads straddle ~1 KB
// of address space per instruction); staging makes each weight request 512 contiguous bytes.
// Requires row_bytes % 16 == 0 (nb % 8 == 0) and a 16-byte-aligned base.
template <int WARPS, int UNROLL>
__global__ __launch_bounds__(32 * WARPS) void q8_stage_kernel(
        const q8_0_block * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    const int nb = n_in >> 5;
    const int nch = (nb * (int) sizeof(q8_0_block)) >> 4;
    extern __shared__ uint4 srow[];  // WARPS * nch
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    uint4 * const s = srow + (size_t) (threadIdx.x >> 5) * nch;
    const bool live = row < n_out;
    if (live) {
        const uint4 * rp = (const uint4 *) (const void *) (w + (size_t) row * nb);
        for (int c = lane; c < nch; c += 32) {
            s[c] = __ldg(rp + c);
        }
    }
    __syncwarp();
    if (!live) {
        return;
    }
    const uint8_t * row_w = (const uint8_t *) (const void *) s;

    float acc = 0.0f;
#pragma unroll(UNROLL)
    for (int kb = lane; kb < nb; kb += 32) {
        const uint16_t * wh =
                (const uint16_t *) (const void *) (row_w + (size_t) kb * sizeof(q8_0_block) + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(wh[2 * k], wh[2 * k + 1], 0x5410);
        }
        const uint32_t * xw = (const uint32_t *) (const void *) xq[kb].qs;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) __ldg(xw + k), isum);
        }
        uint16_t dh;
        memcpy(&dh, row_w + (size_t) kb * sizeof(q8_0_block), 2);
        acc = fmaf((float) isum, q8_0_f16_to_f32(dh) * xq[kb].d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// Bytes of shared memory the staged kernel needs for n_in values and WARPS warps per CTA.
inline size_t q8_stage_smem(int n_in, int warps) {
    return (size_t) warps * ((size_t) (n_in >> 5) * sizeof(q8_0_block) / 16) * sizeof(uint4);
}

template <int WARPS, int UNROLL>
inline void q8_stage(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                     cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) return;
    const size_t smem = q8_stage_smem(n_in, WARPS);
    if (((uintptr_t) w % 16 != 0) || ((n_in >> 5) % 8 != 0) || smem > 48 * 1024) {
        q8_rows<1, WARPS, UNROLL>(w, xq, y, n_out, n_in, stream);
        return;
    }
    q8_stage_kernel<WARPS, UNROLL><<<(n_out + WARPS - 1) / WARPS, 32 * WARPS, smem, stream>>>(
            (const q8_0_block *) w, xq, y, n_out, n_in);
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
    // One dynamic buffer for the 256-entry table and the staged activations: a static array plus an
    // extern one of the same type can be laid out on top of each other.
    extern __shared__ __half2 smem[];
    __half2 * const tbl = smem;
    __half2 * const xs = smem + 256;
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

// Bytes of shared memory the table variant needs: the 256 half2 table plus the staged activations.
inline size_t mxfp4_half2_tbl_smem(int n_in) {
    return 256 * sizeof(__half2) + mxfp4_half2_smem(n_in);
}

template <int ROWS, int WARPS, int UNROLL>
inline void mxfp4_half2_tbl(const mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                            cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) return;
    const int per = WARPS * ROWS;
    mxfp4_half2_tbl_kernel<ROWS, WARPS, UNROLL>
            <<<(n_out + per - 1) / per, 32 * WARPS, mxfp4_half2_tbl_smem(n_in), stream>>>(w, x, y, n_out,
                                                                                           n_in);
}

// ------------------------------------------------------- exact rows-in-flight variants (MXFP4)

// Both variants below keep the single-row kernel's row mapping exactly -- one warp per row, lane L
// owning blocks L, L + 32, ... and the 32-lane shfl_down tree -- so every row is bit-identical to
// mxfp4_half2_rows_kernel<1, W, U> (mxfp4_rows<1, *, *>) on the same activation. The sweep's ROWS=4
// (8 lanes per row) variant above is 2.16x but each row spans 8 lanes and is reduced over 8, so it is
// not. Neither kernel below stages the activation differently from the reference: xs[p][kb] is that
// block's half2 (x[kb*32 + 2p], x[kb*32 + 2p + 1]) for p = 0..15, exactly as mxfp4_half2_rows_kernel
// stages it, so the f16 rounding of every operand is the reference's.

// RPW *output* rows per warp: the rows of a matvec are different weight rows of (possibly) different
// experts, so block kb is different 17 bytes for every row and nothing can be shared across them; what
// the variant buys is RPW independent block loads and decode chains in flight per lane at the same kb.
// The staged activation pair at kb is shared by the RPW rows -- the same x, loaded once, bit-safe.
// Drop-in for the one-row-per-warp MXFP4 half2 matvec: same signature, bit-identical output.
template <int RPW, int WARPS, int UNROLL>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_half2_rpw_kernel(
        const mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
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
    const int row0 = blockIdx.x * (WARPS * RPW) + (tid >> 5) * RPW;
    const mxfp4_block * row_w[RPW];
    bool live[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        live[r] = row0 + r < n_out;
        row_w[r] = w + (size_t) (row0 + r) * nb;
    }

    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }

#pragma unroll(UNROLL)
    for (int kb = lane; kb < nb; kb += 32) {
        // All RPW rows' 17-byte blocks are loaded before any is decoded, so the loads overlap.
        mxfp4_block b[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (live[r]) {
                b[r] = row_w[r][kb];
            }
        }
        // The activation pair at kb is the same for every row. Hoisting it into registers pays for
        // RPW > 1 (one shared read feeds RPW chains); with one row per warp it is the reference's own
        // inline read, and holding 16 registers there only costs occupancy.
        __half2 xa[16];
        if (RPW > 1) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                xa[j] = xs[j * stride + kb];
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (!live[r]) {
                continue;
            }
            __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
            for (int i = 0; i < MXFP4_QK / 4; ++i) {
                const int q = i & 3;
                const int sh = (i & 4) ? 4 : 0;
                const unsigned n0 = b[r].qs[4 * q + 0] >> sh, n1 = b[r].qs[4 * q + 1] >> sh;
                const unsigned n2 = b[r].qs[4 * q + 2] >> sh, n3 = b[r].qs[4 * q + 3] >> sh;
                const __half2 w0 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n0)),
                                                 __ushort_as_half(mxfp4_e2m1_half_bits(n1)));
                const __half2 w1 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n2)),
                                                 __ushort_as_half(mxfp4_e2m1_half_bits(n3)));
                const __half2 a0 = RPW > 1 ? xa[2 * i] : xs[(2 * i) * stride + kb];
                const __half2 a1 = RPW > 1 ? xa[2 * i + 1] : xs[(2 * i + 1) * stride + kb];
                if ((i & 1) == 0) {
                    h0 = __hfma2(w0, a0, h0);
                    h1 = __hfma2(w1, a1, h1);
                } else {
                    h2 = __hfma2(w0, a0, h2);
                    h3 = __hfma2(w1, a1, h3);
                }
            }
            const float s =
                    ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                    ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
            acc[r] = fmaf(s, mxfp4_scale(b[r].e), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (live[r] && lane == 0) {
            y[row0 + r] = v;
        }
    }
}

// T *activation* rows per weight row -- the prompt pass's rows path (y[t] = W x_t for one expert). Here
// block kb of the weight row is the same 17 bytes for all T rows, so it is loaded and decoded once and
// feeds T f16 chains: the load and the nibble decode per row drop by up to T. That sharing is bit-safe
// precisely because the T rows are one expert's same weight row -- the values are the reference's, read
// once. It is NOT bit-safe, or even possible, across different experts: expert e and expert e' each have
// their own 17-byte block at the same (row, kb), so a shared load would be the wrong weights, and the
// rows of one warp must still reduce independently. ROWS keeps 1..4 of the T rows' chains in flight
// (T need not be a multiple of ROWS: a short last group's rows are dropped at compile time).
//
// Activations are staged transposed in 32-block chunks, one block per lane, so a lane's block order
// stays lane, lane + 32, ... (a smaller chunk would reorder the f16 sums). Smem: T * 16 * 33 half2 =
// 33.8 KB at T = 16, i.e. one CTA per SM; the launcher falls back to one row at a time above 48 KB.
template <int ROWS, int WARPS, int T>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_half2_trow_kernel(
        const mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in, int xstride, int ystride) {
    static_assert(ROWS >= 1 && ROWS <= 4, "ROWS in 1..4");
    constexpr int CH = 32;  // blocks per chunk: one block per lane, so a lane's block order is kept
    constexpr int PAD = CH + 1;
    const int nb = n_in >> 5;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS + (tid >> 5);
    extern __shared__ __half2 xs[];  // [T][16][PAD]
    const bool live = row < n_out;
    const mxfp4_block * row_w = w + (size_t) row * nb;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

    for (int c0 = 0; c0 < nb; c0 += CH) {
        const int nch = (nb - c0) < CH ? (nb - c0) : CH;
        for (int t = 0; t < T; ++t) {
            const float * xt = x + (size_t) t * xstride + (size_t) c0 * MXFP4_QK;
            for (int i = tid; i < nch * 16; i += 32 * WARPS) {
                const int p = i & 15, c = i >> 4;
                const float * xb = xt + (size_t) c * MXFP4_QK + 2 * p;
                xs[(t * 16 + p) * PAD + c] = __floats2half2_rn(xb[0], xb[1]);
            }
        }
        __syncthreads();
        if (live && lane < nch) {
            const mxfp4_block b = row_w[c0 + lane];
            __half2 wv[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int i = j >> 1, q = i & 3, sh = (i & 4) ? 4 : 0;
                const unsigned n0 = b.qs[4 * q + 2 * (j & 1) + 0] >> sh;
                const unsigned n1 = b.qs[4 * q + 2 * (j & 1) + 1] >> sh;
                wv[j] = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n0)),
                                       __ushort_as_half(mxfp4_e2m1_half_bits(n1)));
            }
            const float sc = mxfp4_scale(b.e);
#pragma unroll
            for (int tg = 0; tg < T; tg += ROWS) {
                __half2 h[ROWS][4];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    h[r][0] = __floats2half2_rn(0.0f, 0.0f);
                    h[r][1] = h[r][0];
                    h[r][2] = h[r][0];
                    h[r][3] = h[r][0];
                }
                // Rows past T in a short last group do not exist; the guards fold away for full groups.
#pragma unroll
                for (int j = 0; j < 16; ++j) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (tg + r < T) {
                            h[r][j & 3] =
                                    __hfma2(wv[j], xs[((tg + r) * 16 + j) * PAD + lane], h[r][j & 3]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    if (tg + r < T) {
                        const float s = ((__low2float(h[r][0]) + __high2float(h[r][0])) +
                                         (__low2float(h[r][1]) + __high2float(h[r][1]))) +
                                        ((__low2float(h[r][2]) + __high2float(h[r][2])) +
                                         (__low2float(h[r][3]) + __high2float(h[r][3])));
                        acc[tg + r] = fmaf(s, sc, acc[tg + r]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (live && lane == 0) {
            y[(size_t) t * ystride + row] = v;
        }
    }
}

// Dynamic shared memory both variants need: the staged activation row for rpw (the reference's size) and
// the T-row chunked staging for trow.
inline size_t mxfp4_half2_rpw_smem(int n_in) { return mxfp4_half2_smem(n_in); }

inline size_t mxfp4_half2_trow_smem(int T) { return (size_t) T * 16 * 33 * sizeof(__half2); }

template <int RPW, int WARPS, int UNROLL>
inline void mxfp4_half2_rpw(const mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                            cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) return;
    const size_t smem = mxfp4_half2_rpw_smem(n_in);
    if (smem > 48 * 1024) {
        mxfp4_half2_rows<1, WARPS, UNROLL>(w, x, y, n_out, n_in, stream);
        return;
    }
    const int per = WARPS * RPW;
    mxfp4_half2_rpw_kernel<RPW, WARPS, UNROLL>
            <<<(n_out + per - 1) / per, 32 * WARPS, smem, stream>>>(w, x, y, n_out, n_in);
}

template <int ROWS, int WARPS, int T>
inline void mxfp4_half2_trow(const mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                             int xstride, int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) return;
    const size_t smem = mxfp4_half2_trow_smem(T);
    if (smem > 48 * 1024) {
        for (int t = 0; t < T; ++t) {
            mxfp4_half2_rows<1, WARPS, 1>(w, x + (size_t) t * xstride, y + (size_t) t * ystride, n_out,
                                          n_in, stream);
        }
        return;
    }
    mxfp4_half2_trow_kernel<ROWS, WARPS, T>
            <<<(n_out + WARPS - 1) / WARPS, 32 * WARPS, smem, stream>>>(w, x, y, n_out, n_in, xstride,
                                                                       ystride);
}

}  // namespace tune
}  // namespace fnx
