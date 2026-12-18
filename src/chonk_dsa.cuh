// NemoChonk's DSA lightning indexer (sm_70), one token at one cache position per call.
//
// Per attention layer, for the token x[3072] at cache position pos, with that layer's indexer
// weights:
//
//   k_idx[128] = LayerNorm_128(Wk[128][3072] * x; gamma_k, beta_k, eps = 1e-6)
//   qn[3072]   = LayerNorm_3072(x; gamma_q, beta_q, eps = 1e-6)
//   q[4][128]  = Wq_b[512][3072] * qn                    (row h*128 + d belongs to head h)
//   w[4]       = (Wproj[4][3072] * x) * (1 / sqrt(512))
//   score[j]   = sum_h relu(dot(q[h], k_cache[j])) * w[h]      for j < n_pos
//   kept       = the top min(n_pos, 2048) positions by score
//   mask[j]    = 0 for kept, -inf otherwise; ids = kept positions in ascending order; n_kept = count
//
// The normalisation is the affine LayerNorm, not RMSNorm, with the biased (1/n) variance and eps
// inside the square root:
//
//   y[i] = ((x[i] - mean) * 1/sqrt(var + eps)) * gamma[i] + beta[i]
//
// (llama.cpp's LLM_NORM followed by its separate ggml_mul / ggml_add; sums in double, mean and
// variance each rounded once to f32, then the 1/sqrt and the two multiplies rounded per element.)
//
// Ordering is fixed and differs between the two norms: the key path projects first (Wk*x) and
// LayerNorm_128 runs on the projection, while the query path normalises x first (LayerNorm_3072)
// and Wq_b consumes the normalised row; Wproj consumes raw x. eps sits inside the square root of
// the biased variance, and 1/sqrt(512) scales the projection weights after the Wproj matvec.
//
// The five launches that produce k_idx, qn, q and w (the key projection, LayerNorm_128, LayerNorm_3072,
// Wq_b and Wproj) are also available as two: chonk_dsa_index runs the key projection and then one post
// kernel that does both norms and both remaining matvecs, and chonk_dsa_step_fused is chonk_dsa_step
// through it -- same workspace, same values bit for bit (tools/chonk_dsa_fuse_test.cu checks max abs 0
// on every layer).
//
// The key cache is f32 with one 128-float row per position: row j at kc[j * 128]. The appended row
// pos is exactly k_idx. Ranking is by score with ties broken by the smaller position index, so the
// kept set is deterministic; n_pos <= 2048 keeps every position (mask all zero, ids 0..n_pos-1).
//
// Weights are [n_out][n_in] row-major f32 (ggml's dequantized layout, n_in contiguous), which is
// what src/chonk_q8.cuh's q8_0_dequant produces from the Q8_0 tensors of the MXFP4 build.

#pragma once

#include "chonk_dsa_topk_fast.cuh"

#include <cstddef>

#include <cuda_runtime.h>

namespace fnx {

constexpr int   CHONK_DSA_NEMBD      = 3072;  // n_embd
constexpr int   CHONK_DSA_KEYDIM     = 128;   // indexer head size == indexer key length
constexpr int   CHONK_DSA_QHEADS     = 4;     // indexer head count
constexpr int   CHONK_DSA_QDIM       = CHONK_DSA_QHEADS * CHONK_DSA_KEYDIM;
constexpr int   CHONK_DSA_TOPK       = 2048;  // positions kept once the context outgrows this
constexpr float CHONK_DSA_EPS        = 1e-6f;
constexpr float CHONK_DSA_SCALE      = 0.044194173824159216f;  // 1 / sqrt(512)
constexpr int   CHONK_DSA_LN_THREADS = 256;
constexpr int   CHONK_DSA_MATVEC_THREADS = 256;
constexpr int   CHONK_DSA_SCORE_THREADS  = 256;
constexpr int   CHONK_DSA_TOPK_THREADS   = 256;

static_assert(CHONK_DSA_QHEADS == 4, "score_kernel keeps the four head dots in registers");
static_assert(CHONK_DSA_TOPK_THREADS == 256, "topk_kernel clears and scans 256 histogram bins");

// The indexer weights of one layer, f32 and row-major as described above.
struct chonk_dsa_weights {
    const float * wk;     // [128][3072]
    const float * gk;     // [128]  key norm weight
    const float * bk;     // [128]  key norm bias
    const float * wq_b;   // [512][3072]
    const float * gq;     // [3072] query norm weight
    const float * bq;     // [3072] query norm bias
    const float * wproj;  // [4][3072]
};

// Scratch for chonk_dsa_step: kraw[128] qn[3072] q[512] w[4] score[max_pos].
// The three fast-topk scratch arrays (ints) ride at the end of the float workspace, 16-byte aligned.
inline size_t chonk_dsa_workspace_ints(int max_pos) {
    return max_pos <= 0 ? 0 : chonk_dsa_topk_fast_workspace_ints(max_pos);
}

inline size_t chonk_dsa_workspace_floats(int max_pos) {
    if (max_pos <= 0) {
        return 0;
    }
    const size_t base = (size_t) CHONK_DSA_KEYDIM + CHONK_DSA_NEMBD + CHONK_DSA_QDIM + CHONK_DSA_QHEADS +
                        (size_t) max_pos;
    return base + (chonk_dsa_workspace_ints(max_pos) * sizeof(int) + sizeof(float) - 1) / sizeof(float);
}

namespace dsa_detail {

constexpr int LN_NWARPS    = CHONK_DSA_LN_THREADS / 32;
constexpr int SCORE_WARPS  = CHONK_DSA_SCORE_THREADS / 32;
constexpr int TOPK_NWARPS  = CHONK_DSA_TOPK_THREADS / 32;

// Block-wide sum of a double in shared slots [0, nwarp). All threads must call it.
__device__ __forceinline__ double block_sum_d(double v, double * s, int nwarp) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    __syncthreads();
    if (lane == 0) {
        s[wid] = v;
    }
    __syncthreads();
    if (tid < 32) {
        double t = tid < nwarp ? s[tid] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t += __shfl_down_sync(0xffffffffu, t, off);
        }
        __syncwarp();
        if (tid == 0) {
            s[0] = t;
        }
    }
    __syncthreads();
    return s[0];
}

// Block-wide exclusive scan of an int, in thread order; returns the exclusive prefix of this
// thread's value and leaves the total in s[nwarp - 1]. All threads must call it.
__device__ __forceinline__ int block_scan_i(int v, int * s, int nwarp) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __syncthreads();
    int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) {
            x += y;
        }
    }
    if (lane == 31) {
        s[wid] = x;
    }
    __syncthreads();
    if (tid < 32) {
        int t = tid < nwarp ? s[tid] : 0;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, off);
            if (lane >= off) {
                t += y;
            }
        }
        __syncwarp();
        if (tid < nwarp) {
            s[tid] = t;
        }
    }
    __syncthreads();
    const int base = wid ? s[wid - 1] : 0;
    return base + x - v;
}

// Monotonic map of a float onto uint32 (larger float -> larger key), so unsigned radix selection
// can order the scores. -inf maps to 0x007fffff, +0 to 0x80000000.
__device__ __forceinline__ unsigned sort_key(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The affine LayerNorm of one row, as the indexer's two norms compute it: y = ((x - mean) *
// 1/sqrt(var + eps)) * gamma + beta with the sums in double, mean and variance each rounded once to
// f32 and the 1/sqrt and the two multiplies rounded per element. red is LN_NWARPS doubles of
// block-shared scratch and every thread of the block must call it.
__device__ __forceinline__ void ln_f32(const float * __restrict__ x, const float * __restrict__ gamma,
                                       const float * __restrict__ beta, float * __restrict__ y, int n,
                                       float eps, double * red) {
    const int tid = threadIdx.x;

    double s = 0.0;
    for (int i = tid; i < n; i += CHONK_DSA_LN_THREADS) {
        s += (double) x[i];
    }
    const float mean = (float) (block_sum_d(s, red, LN_NWARPS) / (double) n);

    double v2 = 0.0;
    for (int i = tid; i < n; i += CHONK_DSA_LN_THREADS) {
        const double d = (double) x[i] - (double) mean;
        v2 += d * d;
    }
    const float var = (float) (block_sum_d(v2, red, LN_NWARPS) / (double) n);

    const float scale = 1.0f / sqrtf(var + eps);
    for (int i = tid; i < n; i += CHONK_DSA_LN_THREADS) {
        const float c = __fsub_rn(x[i], mean);
        const float t = __fmul_rn(c, scale);
        y[i] = __fadd_rn(__fmul_rn(t, gamma[i]), beta[i]);
    }
}

// One block per row: y = ((x - mean) * 1/sqrt(var + eps)) * gamma + beta.
__global__ __launch_bounds__(CHONK_DSA_LN_THREADS) void ln_kernel(
        const float * __restrict__ x, const float * __restrict__ gamma,
        const float * __restrict__ beta, float * __restrict__ y, int n, float eps) {
    __shared__ double red[LN_NWARPS];
    ln_f32(x, gamma, beta, y, n, eps, red);
}

// One row of a matvec, reduced by one warp: y[row] = post_scale * sum_i w[row][i] * x[i], f32 fma
// lane-strided by 32 then the shuffle tree. Every thread of the warp must call it.
__device__ __forceinline__ void matvec_row(const float * __restrict__ w, const float * __restrict__ x,
                                           float * __restrict__ y, int row, int n_in, float post_scale) {
    const int lane = threadIdx.x & 31;
    const float * wr = w + (size_t) row * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        acc = fmaf(wr[i], x[i], acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc * post_scale;
    }
}

// One warp per output row: y[row] = post_scale * sum_i w[row][i] * x[i].
__global__ __launch_bounds__(CHONK_DSA_MATVEC_THREADS) void matvec_kernel(
        const float * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in, float post_scale) {
    const int row = blockIdx.x * (CHONK_DSA_MATVEC_THREADS / 32) + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    matvec_row(w, x, y, row, n_in, post_scale);
}

// The indexer's weight/norm remainder in one launch, after the key projection has written kraw:
// LayerNorm_128(kraw) -> k_idx (block 0), LayerNorm_3072(x) -> qn (every block, into shared; block 0
// also stores it at qn_out), Wq_b * qn -> q[512] (eight rows per block) and (Wproj * x) *
// 1/sqrt(512) -> w[4] (block 0). The norms are the shared ln_f32 and the rows the shared
// matvec_row, so every value is bit-identical to ln_kernel's and matvec_kernel's five launches.
// Replicating LayerNorm_3072 costs each block one pass over x, gamma and beta (36 KiB) against the
// 98 KiB of Wq_b it reads, and saves staging qn through global memory behind a grid-wide barrier.
constexpr int POST_ROWS_PER_BLOCK = CHONK_DSA_MATVEC_THREADS / 32;
constexpr int POST_BLOCKS = (CHONK_DSA_QDIM + POST_ROWS_PER_BLOCK - 1) / POST_ROWS_PER_BLOCK;

__global__ __launch_bounds__(CHONK_DSA_MATVEC_THREADS) void post_kernel(
        const float * __restrict__ x, const float * __restrict__ kraw, chonk_dsa_weights wt,
        float * __restrict__ k_idx, float * __restrict__ qn_out, float * __restrict__ q,
        float * __restrict__ w) {
    __shared__ double red[LN_NWARPS];
    __shared__ float qn[CHONK_DSA_NEMBD];
    const int tid = threadIdx.x;

    if (blockIdx.x == 0) {
        ln_f32(kraw, wt.gk, wt.bk, k_idx, CHONK_DSA_KEYDIM, CHONK_DSA_EPS, red);
    }
    ln_f32(x, wt.gq, wt.bq, qn, CHONK_DSA_NEMBD, CHONK_DSA_EPS, red);
    __syncthreads();
    if (blockIdx.x == 0) {
        for (int i = tid; i < CHONK_DSA_NEMBD; i += CHONK_DSA_MATVEC_THREADS) {
            qn_out[i] = qn[i];
        }
    }
    const int row = blockIdx.x * POST_ROWS_PER_BLOCK + (tid >> 5);
    if (row < CHONK_DSA_QDIM) {
        matvec_row(wt.wq_b, qn, q, row, CHONK_DSA_NEMBD, 1.0f);
    }
    if (blockIdx.x == 0 && (tid >> 5) < CHONK_DSA_QHEADS) {
        matvec_row(wt.wproj, x, w, tid >> 5, CHONK_DSA_NEMBD, CHONK_DSA_SCALE);
    }
}

// One warp per cached position; the block stages q and w once. score[j] is written by lane 0.
__global__ __launch_bounds__(CHONK_DSA_SCORE_THREADS) void score_kernel(
        const float * __restrict__ q, const float * __restrict__ w,
        const float * __restrict__ kc, int n_pos, float * __restrict__ score) {
    __shared__ float sq[CHONK_DSA_QDIM];
    __shared__ float sw[CHONK_DSA_QHEADS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < CHONK_DSA_QDIM; i += CHONK_DSA_SCORE_THREADS) {
        sq[i] = q[i];
    }
    if (tid < CHONK_DSA_QHEADS) {
        sw[tid] = w[tid];
    }
    __syncthreads();

    const int pos = blockIdx.x * SCORE_WARPS + warp;
    if (pos >= n_pos) {
        return;
    }
    const float * k = kc + (size_t) pos * CHONK_DSA_KEYDIM;

    float dot[CHONK_DSA_QHEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = lane; d < CHONK_DSA_KEYDIM; d += 32) {
        const float kv = k[d];
#pragma unroll
        for (int h = 0; h < CHONK_DSA_QHEADS; ++h) {
            dot[h] = fmaf(sq[h * CHONK_DSA_KEYDIM + d], kv, dot[h]);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int h = 0; h < CHONK_DSA_QHEADS; ++h) {
            dot[h] += __shfl_down_sync(0xffffffffu, dot[h], off);
        }
    }
    if (lane == 0) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < CHONK_DSA_QHEADS; ++h) {
            s = fmaf(fmaxf(dot[h], 0.0f), sw[h], s);
        }
        score[pos] = s;
    }
}

// Top-k selection on the f32 scores, one block. Ranking is by score descending, ties by smaller
// index: the k-th largest key is found with a 4-pass 8-bit radix select, then every position with
// a larger key and the first (k - #larger) positions with the k-th key are kept. mask is written in
// index order, ids compacted in index order. With k >= n everything is kept.
__global__ __launch_bounds__(CHONK_DSA_TOPK_THREADS) void topk_kernel(
        const float * __restrict__ score, int n, int k, float * __restrict__ mask,
        int * __restrict__ ids, int * __restrict__ n_kept) {
    __shared__ unsigned hist[256];
    __shared__ int scan[TOPK_NWARPS];
    __shared__ int sel[2];
    const int tid = threadIdx.x;
    const float drop = __int_as_float(0xFF800000u);  // -inf

    if (k >= n) {
        for (int i = tid; i < n; i += CHONK_DSA_TOPK_THREADS) {
            mask[i] = 0.0f;
            ids[i] = i;
        }
        if (tid == 0) {
            *n_kept = n;
        }
        return;
    }

    unsigned prefix = 0;
    int rank = k;  // 1-based rank of the key we are after, within the current prefix bucket
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) {
            hist[tid] = 0u;
        }
        __syncthreads();
        const int pshift = shift + 8;
        const unsigned hp = pshift >= 32 ? 0u : (prefix >> pshift);
        for (int i = tid; i < n; i += CHONK_DSA_TOPK_THREADS) {
            const unsigned key = sort_key(score[i]);
            const unsigned hk = pshift >= 32 ? 0u : (key >> pshift);
            if (hk == hp) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            for (int d = 255; d >= 0; --d) {
                const int c = (int) hist[d];
                if (acc + c >= rank) {
                    chosen = d;
                    break;
                }
                acc += c;
            }
            sel[0] = chosen;
            sel[1] = acc;
        }
        __syncthreads();
        prefix |= (unsigned) sel[0] << shift;
        rank -= sel[1];
        __syncthreads();
    }

    const unsigned thr = prefix;  // the k-th largest key
    const int quota = rank;       // how many positions holding exactly thr to keep (>= 1)

    // Contiguous chunk per thread so the tie quota is applied in ascending index order.
    const int chunk = (n + CHONK_DSA_TOPK_THREADS - 1) / CHONK_DSA_TOPK_THREADS;
    const int lo = tid * chunk;
    const int hi = lo + chunk < n ? lo + chunk : n;

    int ties = 0;
    for (int i = lo; i < hi; ++i) {
        ties += sort_key(score[i]) == thr ? 1 : 0;
    }
    const int tie_base = block_scan_i(ties, scan, TOPK_NWARPS);

    int kept = 0;
    {
        int run = 0;
        for (int i = lo; i < hi; ++i) {
            const unsigned key = sort_key(score[i]);
            bool keep = key > thr;
            if (!keep && key == thr) {
                keep = tie_base + run < quota;
                ++run;
            }
            mask[i] = keep ? 0.0f : drop;
            kept += keep ? 1 : 0;
        }
    }
    const int kept_base = block_scan_i(kept, scan, TOPK_NWARPS);
    const int kept_total = scan[TOPK_NWARPS - 1];

    {
        int run = 0, wr = 0;
        for (int i = lo; i < hi; ++i) {
            const unsigned key = sort_key(score[i]);
            bool keep = key > thr;
            if (!keep && key == thr) {
                keep = tie_base + run < quota;
                ++run;
            }
            if (keep) {
                ids[kept_base + wr++] = i;
            }
        }
    }
    if (tid == 0) {
        *n_kept = kept_total;
    }
}

}  // namespace dsa_detail

// k_idx[128] = LayerNorm_128(Wk * x); norm_work is 128 floats.
inline void chonk_dsa_key(const float * x, const chonk_dsa_weights & wt, float * k_idx,
                          float * norm_work, cudaStream_t stream = nullptr) {
    dsa_detail::matvec_kernel<<<(CHONK_DSA_KEYDIM + 7) / 8, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            wt.wk, x, norm_work, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f);
    dsa_detail::ln_kernel<<<1, CHONK_DSA_LN_THREADS, 0, stream>>>(
            norm_work, wt.gk, wt.bk, k_idx, CHONK_DSA_KEYDIM, CHONK_DSA_EPS);
}

// q[512] = Wq_b * LayerNorm_3072(x); w[4] = (Wproj * x) * 1/sqrt(512); norm_work is 3072 floats.
inline void chonk_dsa_query(const float * x, const chonk_dsa_weights & wt, float * q, float * w,
                            float * norm_work, cudaStream_t stream = nullptr) {
    dsa_detail::ln_kernel<<<1, CHONK_DSA_LN_THREADS, 0, stream>>>(
            x, wt.gq, wt.bq, norm_work, CHONK_DSA_NEMBD, CHONK_DSA_EPS);
    dsa_detail::matvec_kernel<<<(CHONK_DSA_QDIM + 7) / 8, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            wt.wq_b, norm_work, q, CHONK_DSA_QDIM, CHONK_DSA_NEMBD, 1.0f);
    dsa_detail::matvec_kernel<<<1, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            wt.wproj, x, w, CHONK_DSA_QHEADS, CHONK_DSA_NEMBD, CHONK_DSA_SCALE);
}

// The indexer's weights and norms in two launches instead of chonk_dsa_key's and chonk_dsa_query's
// five: the key projection into kraw, then dsa_detail::post_kernel for LayerNorm_128(kraw) ->
// k_idx, LayerNorm_3072(x) -> qn, Wq_b * qn -> q[512] and (Wproj * x) * 1/sqrt(512) -> w[4].
// Every output, kraw and qn included, is bit-identical to the five-launch path's.
inline void chonk_dsa_index(const float * x, const chonk_dsa_weights & wt, float * k_idx, float * q,
                            float * w, float * kraw, float * qn, cudaStream_t stream = nullptr) {
    dsa_detail::matvec_kernel<<<(CHONK_DSA_KEYDIM + 7) / 8, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            wt.wk, x, kraw, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f);
    dsa_detail::post_kernel<<<dsa_detail::POST_BLOCKS, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            x, kraw, wt, k_idx, qn, q, w);
}

// score[j] = sum_h relu(q[h] . kc[j]) * w[h], j < n_pos.
inline void chonk_dsa_scores(const float * q, const float * w, const float * kc, int n_pos,
                             float * score, cudaStream_t stream = nullptr) {
    if (n_pos <= 0) {
        return;
    }
    const int blocks = (n_pos + dsa_detail::SCORE_WARPS - 1) / dsa_detail::SCORE_WARPS;
    dsa_detail::score_kernel<<<blocks, CHONK_DSA_SCORE_THREADS, 0, stream>>>(q, w, kc, n_pos, score);
}

// Top-k over score[0..n), k clamped to [0, n]: mask (0 kept / -inf dropped), compacted ids, count.
inline void chonk_dsa_topk(const float * score, int n, int k, float * mask, int * ids,
                           int * n_kept, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    if (k > n) {
        k = n;
    }
    if (k <= 0) {
        return;
    }
    dsa_detail::topk_kernel<<<1, CHONK_DSA_TOPK_THREADS, 0, stream>>>(score, n, k, mask, ids, n_kept);
}

// Append the token's indexer key at position pos and index the pos + 1 cached positions.
// work: chonk_dsa_workspace_floats(max_pos) floats; mask: max_pos floats; ids: CHONK_DSA_TOPK ints;
// n_kept: one int. pos must be in [0, max_pos).
inline void chonk_dsa_step(const float * x, float * kc, int max_pos, int pos,
                           const chonk_dsa_weights & wt, float * mask, int * ids, int * n_kept,
                           float * work, cudaStream_t stream = nullptr) {
    if (pos < 0 || pos >= max_pos) {
        return;
    }
    float * kraw = work;
    float * qn = kraw + CHONK_DSA_KEYDIM;
    float * q = qn + CHONK_DSA_NEMBD;
    float * w4 = q + CHONK_DSA_QDIM;
    float * score = w4 + CHONK_DSA_QHEADS;

    chonk_dsa_key(x, wt, kc + (size_t) pos * CHONK_DSA_KEYDIM, kraw, stream);
    chonk_dsa_query(x, wt, q, w4, qn, stream);
    chonk_dsa_scores(q, w4, kc, pos + 1, score, stream);
    int * tws = (int *) (score + (size_t) max_pos);   // the fast topk's scratch, after the scores
    chonk_dsa_topk_fast(score, pos + 1, pos + 1 < CHONK_DSA_TOPK ? pos + 1 : CHONK_DSA_TOPK, tws, mask, ids,
                        n_kept, stream);
}

// chonk_dsa_step through chonk_dsa_index: four launches per layer where the five-launch path takes
// seven, the same workspace layout, and bit-identical keys, q, w, scores, mask, ids and n_kept.
inline void chonk_dsa_step_fused(const float * x, float * kc, int max_pos, int pos,
                                 const chonk_dsa_weights & wt, float * mask, int * ids, int * n_kept,
                                 float * work, cudaStream_t stream = nullptr) {
    if (pos < 0 || pos >= max_pos) {
        return;
    }
    float * kraw = work;
    float * qn = kraw + CHONK_DSA_KEYDIM;
    float * q = qn + CHONK_DSA_NEMBD;
    float * w4 = q + CHONK_DSA_QDIM;
    float * score = w4 + CHONK_DSA_QHEADS;

    chonk_dsa_index(x, wt, kc + (size_t) pos * CHONK_DSA_KEYDIM, q, w4, kraw, qn, stream);
    chonk_dsa_scores(q, w4, kc, pos + 1, score, stream);
    int * tws = (int *) (score + (size_t) max_pos);   // the fast topk's scratch, after the scores
    chonk_dsa_topk_fast(score, pos + 1, pos + 1 < CHONK_DSA_TOPK ? pos + 1 : CHONK_DSA_TOPK, tws, mask, ids,
                        n_kept, stream);
}

}  // namespace fnx
