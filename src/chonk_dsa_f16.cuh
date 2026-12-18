// NemoChonk's DSA lightning indexer with an f16 key cache (sm_70).
//
// Same pipeline, weights, ordering and top-k contract as chonk_dsa.cuh; the single change is the
// key cache, where row j is 128 __half values at kc[j * 128] (256 B) instead of 128 floats
// (512 B). A key is rounded to half once, when it is appended (__float2half_rn); the score kernel
// converts each half back to f32 and accumulates the four head dots in f32, so the scores,
// the descending ranking with the smaller-index tie-break, the 0/-inf mask, the compacted ids and
// n_kept all keep the f32 path's meaning. Kernel for the key projection, the query path
// (LayerNorm_3072, Wq_b, Wproj * 1/sqrt(512)) and the top-k selection are the shared ones from
// chonk_dsa.cuh, including its production chonk_dsa_topk_fast; only the LayerNorm_128's store, the
// score kernel and the key layout differ.
//
// What the rounding costs: at 32k and 262k cached positions the f16 top-2048 differs from the f32
// one by 0-2 ids out of 2048 (mean 1.0 / 1.25 over 10 independent key draws in
// tools/chonk_dsa_f16_test.cu). The reason it is that small is not slack in the rounding but that
// the score gap at rank 2048 is already ~1e-4 while the f16 score error is ~2e-4 RMS: the kept set
// is a boundary that any score perturbation reshuffles, so the count, not a tolerance, is the
// measure. n_kept stays min(n_pos, 2048), exactly as in the f32 path.
//
// The score kernel is shaped around the narrow rows: a warp covers 8 positions, four lanes per
// position, so each lane holds 32 of the 128 key dims as four 16-byte loads (16-element-aligned and
// 64 B-contiguous per group of four lanes) and the dim reduction is a 2-step shuffle instead of the
// f32 kernel's 5-step one -- at one warp per position that 20-shuffle reduction, not the bytes,
// was what the f32 kernel spent its time on. Block 256 threads -> 64 positions. kc must be 16-byte
// aligned (a cudaMalloc'd buffer is; the 256 B row stride keeps every row aligned).

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_dsa.cuh"

namespace fnx {

constexpr int CHONK_DSA_F16_SCORE_THREADS = CHONK_DSA_SCORE_THREADS;

// Scratch for chonk_dsa_f16_step: [kraw 128][qn 3072][q 512][w 4][score max_pos], then the fast
// top-k's int words, as chonk_dsa_workspace_floats does it (score lands at float 3716 = 14864 B,
// 16 B aligned). Same size as the f32 path: the key is stored as half straight out of the norm, so
// there is no f32 key row to hold.
inline size_t chonk_dsa_f16_workspace_floats(int max_pos) {
    if (max_pos <= 0) {
        return 0;
    }
    const size_t base = (size_t) CHONK_DSA_KEYDIM + CHONK_DSA_NEMBD + CHONK_DSA_QDIM + CHONK_DSA_QHEADS +
                        (size_t) max_pos;
    return base + (chonk_dsa_workspace_ints(max_pos) * sizeof(int) + sizeof(float) - 1) / sizeof(float);
}

namespace dsa_f16_detail {

constexpr int SCORE_WARPS         = CHONK_DSA_F16_SCORE_THREADS / 32;
constexpr int SCORE_POS_PER_WARP  = 8;  // four lanes per position
constexpr int SCORE_POS_PER_BLOCK = SCORE_POS_PER_WARP * SCORE_WARPS;

// Eight positions per warp, four lanes per position; the block stages q and w once and covers
// SCORE_POS_PER_BLOCK positions. Lane (pos_in_warp, sub) owns dims sub*8 + 32k, k < 4, i.e. four
// 8-half uint4 loads whose four-lane groups are 64 B contiguous. score[j] is written by sub == 0.
__global__ __launch_bounds__(CHONK_DSA_F16_SCORE_THREADS) void score_kernel(
        const float * __restrict__ q, const float * __restrict__ w, const __half * __restrict__ kc,
        int n_pos, float * __restrict__ score) {
    __shared__ __align__(16) float sq[CHONK_DSA_QDIM];
    __shared__ float sw[CHONK_DSA_QHEADS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < CHONK_DSA_QDIM; i += CHONK_DSA_F16_SCORE_THREADS) {
        sq[i] = q[i];
    }
    if (tid < CHONK_DSA_QHEADS) {
        sw[tid] = w[tid];
    }
    __syncthreads();

    const int row = lane >> 2;  // position within this warp's eight
    const int sub = lane & 3;   // this lane's 8-dim slice of each 32-dim quarter
    const int pos = blockIdx.x * SCORE_POS_PER_BLOCK + warp * SCORE_POS_PER_WARP + row;
    const bool active = pos < n_pos;
    const unsigned amask = __ballot_sync(0xffffffffu, active);
    if (!active) {
        return;
    }

    const __half * krow = kc + (size_t) pos * CHONK_DSA_KEYDIM;
    uint4 rawk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        rawk[k] = *reinterpret_cast<const uint4 *>(krow + sub * 8 + k * 32);  // 8 halves each
    }
    float dot[CHONK_DSA_QHEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = sub * 8 + k * 32;
        const uint4 raw = rawk[k];
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.z));
        const float2 k3 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.w));
#pragma unroll
        for (int h = 0; h < CHONK_DSA_QHEADS; ++h) {
            const float4 qa = *reinterpret_cast<const float4 *>(sq + h * CHONK_DSA_KEYDIM + d);
            const float4 qb = *reinterpret_cast<const float4 *>(sq + h * CHONK_DSA_KEYDIM + d + 4);
            float acc = fmaf(qa.x, k0.x, dot[h]);
            acc = fmaf(qa.y, k0.y, acc);
            acc = fmaf(qa.z, k1.x, acc);
            acc = fmaf(qa.w, k1.y, acc);
            acc = fmaf(qb.x, k2.x, acc);
            acc = fmaf(qb.y, k2.y, acc);
            acc = fmaf(qb.z, k3.x, acc);
            dot[h] = fmaf(qb.w, k3.y, acc);
        }
    }
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
#pragma unroll
        for (int h = 0; h < CHONK_DSA_QHEADS; ++h) {
            dot[h] += __shfl_down_sync(amask, dot[h], off);
        }
    }
    if (sub == 0) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < CHONK_DSA_QHEADS; ++h) {
            s = fmaf(fmaxf(dot[h], 0.0f), sw[h], s);
        }
        score[pos] = s;
    }
}

// One block per row: y = ((x - mean) * 1/sqrt(var + eps)) * gamma + beta, stored as half.
// dsa_detail::ln_kernel's body with the store rounded once to half: the same double sums, the same
// single f32 rounding of mean and var, the same per-element f32 result, so the half row is exactly
// __float2half_rn of what the f32 kernel would have written.
__global__ __launch_bounds__(CHONK_DSA_LN_THREADS) void ln_half_kernel(
        const float * __restrict__ x, const float * __restrict__ gamma,
        const float * __restrict__ beta, __half * __restrict__ y, int n, float eps) {
    __shared__ double red[dsa_detail::LN_NWARPS];
    const int tid = threadIdx.x;

    double s = 0.0;
    for (int i = tid; i < n; i += CHONK_DSA_LN_THREADS) {
        s += (double) x[i];
    }
    const float mean = (float) (dsa_detail::block_sum_d(s, red, dsa_detail::LN_NWARPS) / (double) n);

    double v2 = 0.0;
    for (int i = tid; i < n; i += CHONK_DSA_LN_THREADS) {
        const double d = (double) x[i] - (double) mean;
        v2 += d * d;
    }
    const float var = (float) (dsa_detail::block_sum_d(v2, red, dsa_detail::LN_NWARPS) / (double) n);

    const float scale = 1.0f / sqrtf(var + eps);
    for (int i = tid; i < n; i += CHONK_DSA_LN_THREADS) {
        const float c = __fsub_rn(x[i], mean);
        const float t = __fmul_rn(c, scale);
        y[i] = __float2half_rn(__fadd_rn(__fmul_rn(t, gamma[i]), beta[i]));
    }
}

}  // namespace dsa_f16_detail

// k_row[128] = LayerNorm_128(Wk * x), stored as half. scratch is 128 floats (the projection output);
// two launches, as chonk_dsa_key's.
inline void chonk_dsa_f16_key(const float * x, const chonk_dsa_weights & wt, __half * k_row,
                              float * scratch, cudaStream_t stream = nullptr) {
    dsa_detail::matvec_kernel<<<(CHONK_DSA_KEYDIM + 7) / 8, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            wt.wk, x, scratch, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f);
    dsa_f16_detail::ln_half_kernel<<<1, CHONK_DSA_LN_THREADS, 0, stream>>>(
            scratch, wt.gk, wt.bk, k_row, CHONK_DSA_KEYDIM, CHONK_DSA_EPS);
}

// score[j] = sum_h relu(q[h] . kc[j]) * w[h], j < n_pos, with kc rows of 128 halves.
inline void chonk_dsa_f16_scores(const float * q, const float * w, const __half * kc, int n_pos,
                                 float * score, cudaStream_t stream = nullptr) {
    if (n_pos <= 0) {
        return;
    }
    const int blocks = (n_pos + dsa_f16_detail::SCORE_POS_PER_BLOCK - 1) /
                       dsa_f16_detail::SCORE_POS_PER_BLOCK;
    dsa_f16_detail::score_kernel<<<blocks, CHONK_DSA_F16_SCORE_THREADS, 0, stream>>>(q, w, kc, n_pos,
                                                                                    score);
}

// Append the token's indexer key at pos (as half) and index the pos + 1 cached positions.
// work: chonk_dsa_f16_workspace_floats(max_pos) floats; mask: max_pos floats; ids: CHONK_DSA_TOPK
// ints; n_kept: one int. pos must be in [0, max_pos).
inline void chonk_dsa_f16_step(const float * x, __half * kc, int max_pos, int pos,
                               const chonk_dsa_weights & wt, float * mask, int * ids, int * n_kept,
                               float * work, cudaStream_t stream = nullptr) {
    if (pos < 0 || pos >= max_pos) {
        return;
    }
    float * qn = work + CHONK_DSA_KEYDIM;
    float * q = qn + CHONK_DSA_NEMBD;
    float * w4 = q + CHONK_DSA_QDIM;
    float * score = w4 + CHONK_DSA_QHEADS;

    chonk_dsa_f16_key(x, wt, kc + (size_t) pos * CHONK_DSA_KEYDIM, work, stream);
    chonk_dsa_query(x, wt, q, w4, qn, stream);
    chonk_dsa_f16_scores(q, w4, kc, pos + 1, score, stream);
    int * tws = (int *) (score + (size_t) max_pos);   // the fast topk's scratch, after the scores
    chonk_dsa_topk_fast(score, pos + 1, pos + 1 < CHONK_DSA_TOPK ? pos + 1 : CHONK_DSA_TOPK, tws, mask, ids,
                        n_kept, stream);
}

}  // namespace fnx
