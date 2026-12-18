// The attention layer's pre-attention work at chunk width: the K/V cache appends and the DSA rows' indexer
// selection, issued once for a chunk's rows instead of once per row.
//
// rows_attn (src/chonk_rows.cu) ran three kernels per row over a chunk: chonk_attn_append for the row's K and V
// into the [dim][pos] f16 cache, then -- past CHONK_ATTN_MAXPOS -- chonk_dsa_scores and chonk_dsa_topk_fast (four
// launch passes) for the row's kept columns. The projections and the indexer's key/query writes were already chunk
// width (rows_mm, rows_dsa_key, rows_dsa_index); these are the rest, and none of the row work depends on another
// row's result: the cache is written before anything reads it, every DSA row's scores read only the keys the
// indexer writes wrote for the whole stretch, and the top-k reads only its own row's scores.
//
// Every output element is computed by the same arithmetic as its per-row call:
//
//   - chonk_attn_append_rows_kernel stores __float2half_rn(k[t][d]) at kc[d * max_pos + pos0 + t] -- the value
//     chonk_attn_append_kernel stores. The cache's layout ([dim][pos], positions contiguous) is the transpose of
//     the rows' [t][dim], so the block loads a 32-position by 256-dim tile row-major from the rows (coalesced) into
//     shared memory and writes it column-major into the cache (consecutive threads writing consecutive positions,
//     coalesced along the cache's contiguous axis) -- where the per-row kernel wrote 256 single half-words at a
//     4 KiB stride, one cache-line sector per element.
//   - chonk_dsa_scores_rows_kernel stages the queries and weights of a small row tile (two rows) and walks each
//     position once for both (the key read once, query in the lane's registers), with dsa_detail::score_kernel's
//     lane-strided fmaf chain, warp shuffle tree and lane-0 relu-weight sum per (row, position).
//   - chonk_dsa_topk_rows's kernel is one block per row running chonk_dsa_topk_fast.cuh's four radix passes over
//     that row's score slice in shared memory (keys staged when n fits), then the tie quota and the ascending
//     compaction, through the same tf_sort_key and tf_prefix_select decisions. Each row's ranking, tie rule and
//     ascending compaction are its own call's, bit for bit. The row's mask output is not read by the rows path (the
//     attention reads the ids and a fixed CHONK_DSA_TOPK count), so it is not given a buffer of its own: it aliases
//     the row's score slice and is written only after that element's last read, and the kept count lands in the
//     row's workspace header. The DSA rows of a chunk start at CHONK_ATTN_MAXPOS or above, so every row's
//     n = pos + 1 is strictly greater than CHONK_DSA_TOPK and the k == n all-kept path never applies; a call whose
//     first row is inside that range falls back to one chonk_dsa_topk_fast per row.
//
// Chunk width is bounded by the selection scratch: a group of rows is at most kDsaSelGroup, fewer when a wide
// context makes a per-row score slice and workspace large (the caller sizes the group, chonk_attn_pre_test.cu
// checks the arithmetic is the per-row path's for every shape).
//
// Bit identity is measured by tools/chonk_attn_pre_test.cu: the same cache bytes, score vectors, kept ids and
// counts as the per-row kernels on the same inputs.

#pragma once

#include <cstddef>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_attn.cuh"
#include "chonk_dsa.cuh"
#include "chonk_dsa_topk_fast.cuh"

namespace fnx {

// ---- the K/V appends over a chunk's rows --------------------------------------------------------------

constexpr int CHONK_AP_POS_TILE = 32;  // positions one block transposes at once
constexpr int CHONK_AP_THREADS = CHONK_ATTN_HDIM;

__global__ __launch_bounds__(CHONK_AP_THREADS) void chonk_attn_append_rows_kernel(
        __half * __restrict__ kc, __half * __restrict__ vc, const float * __restrict__ k,
        const float * __restrict__ v, int pos0, int n, int max_pos) {
    __shared__ float tile[CHONK_ATTN_HDIM * CHONK_AP_POS_TILE];  // [dim][pos], the cache's order
    const int tid = threadIdx.x;
    const int p0 = (int) blockIdx.x * CHONK_AP_POS_TILE;
    for (int which = 0; which < 2; ++which) {
        const float * src = which == 0 ? k : v;
        __half * dst = which == 0 ? kc : vc;
        // rows of [pos][dim]: a row's CHONK_ATTN_HDIM floats are consecutive, so consecutive threads read them
        for (int e = tid; e < CHONK_AP_POS_TILE * CHONK_ATTN_HDIM; e += CHONK_AP_THREADS) {
            const int p = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const int t = p0 + p;
            tile[d * CHONK_AP_POS_TILE + p] = t < n ? src[(size_t) t * CHONK_ATTN_HDIM + d] : 0.0f;
        }
        __syncthreads();
        // columns of [dim][pos]: consecutive threads write consecutive cache positions of one dim
        for (int e = tid; e < CHONK_AP_POS_TILE * CHONK_ATTN_HDIM; e += CHONK_AP_THREADS) {
            const int p = e % CHONK_AP_POS_TILE, d = e / CHONK_AP_POS_TILE;
            const int pos = pos0 + p0 + p;
            if (p0 + p < n && pos >= 0 && pos < max_pos) {
                dst[(size_t) d * max_pos + pos] = __float2half_rn(tile[d * CHONK_AP_POS_TILE + p]);
            }
        }
        __syncthreads();
    }
}

// Append rows t = 0..n-1 at positions pos0 + t into both [dim][max_pos] caches, one launch (rows whose position
// falls outside [0, max_pos) are skipped, as chonk_attn_append skips them).
inline void chonk_attn_append_rows(__half * kc, __half * vc, const float * k, const float * v,
                                   int pos0, int n, int max_pos, cudaStream_t stream = nullptr) {
    if (n <= 0 || max_pos <= 0) {
        return;
    }
    const int ntiles = (n + CHONK_AP_POS_TILE - 1) / CHONK_AP_POS_TILE;
    chonk_attn_append_rows_kernel<<<ntiles, CHONK_AP_THREADS, 0, stream>>>(kc, vc, k, v, pos0, n, max_pos);
}

// ---- the DSA rows' scores -----------------------------------------------------------------------------

// Row e (blockIdx.y / kRows) has n = n_base + e cached positions; its query is q + e * qstride and its four weights
// w + e * wstride; its scores land in score + e * score_stride. The block stages the queries and weights of kRows
// rows, puts one row's query in registers per lane (4 heads x 4 dimension slots) and walks the positions of its tile
// (kPos per warp, warps strided): each cached key is read once for all kRows rows instead of once per row, and every
// (row, position) still runs dsa_detail::score_kernel's lane-strided fmaf chain, 16..1 shuffle tree and lane-0
// relu-weight sum on the same values.
constexpr int CHONK_AP_SCORE_ROWS = 2;
constexpr int CHONK_AP_SCORE_POSW = 8;
constexpr int CHONK_AP_SCORE_TILE = dsa_detail::SCORE_WARPS * CHONK_AP_SCORE_POSW;
static_assert(CHONK_DSA_KEYDIM == 4 * 32, "one lane holds four key dimension slots");

__global__ __launch_bounds__(CHONK_DSA_SCORE_THREADS) void chonk_dsa_scores_rows_kernel(
        const float * __restrict__ q, int qstride, const float * __restrict__ w, int wstride,
        const float * __restrict__ kc, int n_base, int nrows, float * __restrict__ score, int score_stride) {
    __shared__ float sq[CHONK_AP_SCORE_ROWS * CHONK_DSA_QDIM];
    __shared__ float sw[CHONK_AP_SCORE_ROWS * CHONK_DSA_QHEADS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = (int) blockIdx.y * CHONK_AP_SCORE_ROWS;
    const int gv = nrows - e0 < CHONK_AP_SCORE_ROWS ? nrows - e0 : CHONK_AP_SCORE_ROWS;
    if (gv <= 0) {
        return;
    }
    for (int i = tid; i < CHONK_AP_SCORE_ROWS * CHONK_DSA_QDIM; i += CHONK_DSA_SCORE_THREADS) {
        const int r = i / CHONK_DSA_QDIM, d = i % CHONK_DSA_QDIM;
        sq[i] = r < gv ? q[(size_t) (e0 + r) * qstride + d] : 0.0f;
    }
    if (tid < CHONK_AP_SCORE_ROWS * CHONK_DSA_QHEADS) {
        const int r = tid / CHONK_DSA_QHEADS, h = tid % CHONK_DSA_QHEADS;
        sw[tid] = r < gv ? w[(size_t) (e0 + r) * wstride + h] : 0.0f;
    }
    __syncthreads();

    float qr[CHONK_AP_SCORE_ROWS][CHONK_DSA_QHEADS][4];
#pragma unroll
    for (int r = 0; r < CHONK_AP_SCORE_ROWS; ++r)
#pragma unroll
        for (int h = 0; h < CHONK_DSA_QHEADS; ++h)
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
                qr[r][h][kk] = sq[r * CHONK_DSA_QDIM + h * CHONK_DSA_KEYDIM + lane + 32 * kk];

    const int base = (int) blockIdx.x * CHONK_AP_SCORE_TILE;
    const int n_lim = n_base + e0 + gv - 1;   // this tile's widest row: positions < n_lim are valid for it
#pragma unroll
    for (int j = 0; j < CHONK_AP_SCORE_POSW; ++j) {
        const int pos = base + j * dsa_detail::SCORE_WARPS + warp;
        if (pos >= n_lim) {
            break;
        }
        const float * k = kc + (size_t) pos * CHONK_DSA_KEYDIM;
        float kv[4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) kv[kk] = k[kk * 32 + lane];

#pragma unroll
        for (int r = 0; r < CHONK_AP_SCORE_ROWS; ++r) {
            float dot[CHONK_DSA_QHEADS];
#pragma unroll
            for (int h = 0; h < CHONK_DSA_QHEADS; ++h) dot[h] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
#pragma unroll
                for (int h = 0; h < CHONK_DSA_QHEADS; ++h)
                    dot[h] = fmaf(qr[r][h][kk], kv[kk], dot[h]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int h = 0; h < CHONK_DSA_QHEADS; ++h)
                    dot[h] += __shfl_down_sync(0xffffffffu, dot[h], off);
            if (lane == 0) {
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < CHONK_DSA_QHEADS; ++h)
                    s = fmaf(fmaxf(dot[h], 0.0f), sw[r * CHONK_DSA_QHEADS + h], s);
                if (r < gv && pos < n_base + e0 + r) {
                    score[(size_t) (e0 + r) * score_stride + pos] = s;
                }
            }
        }
    }
}

// Scores for nrows rows, row e at positions 0..n_base + e - 1; one launch. score_stride is a multiple of four floats.
inline void chonk_dsa_scores_rows(const float * q, int qstride, const float * w, int wstride, const float * kc,
                                  int n_base, int nrows, float * score, int score_stride,
                                  cudaStream_t stream = nullptr) {
    if (nrows <= 0 || n_base <= 0) {
        return;
    }
    const int n_max = n_base + nrows - 1;
    const int blocks = (n_max + CHONK_AP_SCORE_TILE - 1) / CHONK_AP_SCORE_TILE;
    const int rows = (nrows + CHONK_AP_SCORE_ROWS - 1) / CHONK_AP_SCORE_ROWS;
    chonk_dsa_scores_rows_kernel<<<dim3(blocks, rows), CHONK_DSA_SCORE_THREADS, 0, stream>>>(
            q, qstride, w, wstride, kc, n_base, nrows, score, score_stride);
}

// ---- the DSA rows' top-k ------------------------------------------------------------------------------

// One block per row (blockIdx.x): the four fast-topk passes' radix work over the row's n = n_base + row score
// values, then the tie quota and the ascending compaction. Every decision is the same integer comparison on
// tf_sort_key(score) searched from the largest bin down through tf_detail::tf_prefix_select; the k-th key and its
// tie quota select the same kept set (the first ids holding the k-th key), the mask is 0.0f / -inf and the ids come
// out ascending, as chonk_dsa_topk_fast's four launches produce. Row e's keys are staged in shared when n <=
// TK_CACHE (the common chunks) and read from the score slice otherwise; the mask aliases the score slice and is
// written only after that element's last read. The kept count lands in ws[tf_detail::TF_S_BASE - 1].
namespace ap_detail {

constexpr int TK_CACHE = 4096;

__global__ __launch_bounds__(tf_detail::TF_THREADS) void tk_rows_kernel(
        float * __restrict__ score0, int score_stride, int n_base, int * __restrict__ ws0, int ws_stride,
        int * __restrict__ ids0, int ids_stride) {
    __shared__ int sh[tf_detail::TF_BINS + 1];
    __shared__ int sscan[tf_detail::TF_WARPS + 1];
    __shared__ int out[4];
    __shared__ int s_chunk, s_rank;
    __shared__ unsigned s_limit;
    __shared__ unsigned skey[TK_CACHE];
    const int tid = threadIdx.x;
    const int row = (int) blockIdx.x;
    const int n = n_base + row;
    float * score = score0 + (size_t) row * score_stride;
    float * mask = score;   // aliases the row's scores; written only in the last pass
    int * ws = ws0 + (size_t) row * ws_stride;
    int * ids = ids0 + (size_t) row * ids_stride;
    const float drop = __int_as_float(0xFF800000u);
    const bool cached = n <= TK_CACHE;
    if (cached) {
        for (int i = tid; i < n; i += tf_detail::TF_THREADS) skey[i] = tf_sort_key(score[i]);
    }
    __syncthreads();
    auto key_at = [&](int i) -> unsigned { return cached ? skey[i] : tf_sort_key(score[i]); };

    // One 8-bit digit of the rank-th key inside the current prefix bucket (strictly larger keys are counted before
    // it), through the same 256-bin prefix select the fast-topk passes use.
    auto select_digit = [&](int shift, bool filter, unsigned pfx_hi, int rank) {
        __syncthreads();   // the caller reads out[0..1] of the previous level before this zeroes them
        if (tid == 0) {
            out[0] = 0;
            out[1] = 0;
        }
        for (int i = tid; i <= tf_detail::TF_BINS; i += tf_detail::TF_THREADS) sh[i] = 0;
        __syncthreads();
        for (int b = 0; b < n; b += tf_detail::TF_THREADS) {
            const int i = b + tid;
            unsigned bin = (unsigned) tf_detail::TF_BINS;
            if (i < n) {
                const unsigned key = key_at(i);
                if (!filter || (key >> (shift + 8)) == pfx_hi) bin = (key >> shift) & 0xFFu;
            }
            tf_detail::tf_hist_add((unsigned *) sh, bin);
        }
        __syncthreads();
        tf_detail::tf_prefix_select(sh, tf_detail::TF_BINS, rank, true, sscan, out);
    };

    select_digit(24, false, 0u, CHONK_DSA_TOPK);
    unsigned pfx = (unsigned) out[0] << 24;
    int rank = CHONK_DSA_TOPK - out[1];
    select_digit(16, true, pfx >> 24, rank);
    pfx |= (unsigned) out[0] << 16;
    rank -= out[1];
    select_digit(8, true, pfx >> 16, rank);
    pfx |= (unsigned) out[0] << 8;
    rank -= out[1];
    select_digit(0, true, pfx >> 8, rank);
    const unsigned thr = pfx | (unsigned) out[0];
    const int quota = rank - out[1];

    // Contiguous chunks in thread order: the tie quota is the quota-th smallest id holding thr, and the kept ids
    // compact in ascending order.
    const int chunk = (n + tf_detail::TF_THREADS - 1) / tf_detail::TF_THREADS;
    const int lo = tid * chunk;
    const int hi = lo + chunk < n ? lo + chunk : n;
    int ties = 0;
    for (int i = lo; i < hi; ++i) ties += key_at(i) == thr;
    const int tie_base = tf_detail::tf_block_scan(ties, sscan);
    const int tie_total = sscan[tf_detail::TF_WARPS];
    if (tid == 0) {
        s_chunk = -1;
        s_rank = 0;
        s_limit = 0xFFFFFFFFu;
    }
    __syncthreads();
    if (tie_base < quota && quota <= tie_base + ties) {
        s_chunk = tid;
        s_rank = quota - tie_base;
    }
    __syncthreads();
    if (tie_total > quota && tid == s_chunk) {
        int want = s_rank;
        unsigned lim = 0;
        for (int i = lo; i < hi; ++i) {
            if (key_at(i) == thr && --want == 0) {
                lim = (unsigned) i;
                break;
            }
        }
        s_limit = lim;
    }
    __syncthreads();
    const unsigned id_limit = s_limit;

    int kept = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned key = key_at(i);
        if (key > thr || (key == thr && (unsigned) i <= id_limit)) ++kept;
    }
    const int kept_base = tf_detail::tf_block_scan(kept, sscan);
    const int kept_total = sscan[tf_detail::TF_WARPS];
    {
        int wr = kept_base;
        for (int i = lo; i < hi; ++i) {
            const unsigned key = key_at(i);
            const bool keep = key > thr || (key == thr && (unsigned) i <= id_limit);
            mask[i] = keep ? 0.0f : drop;
            if (keep) ids[wr++] = i;
        }
    }
    if (tid == 0) ws[tf_detail::TF_S_BASE - 1] = kept_total;
}

}  // namespace ap_detail

// Top-k for nrows rows: row e's scores are score + e * score_stride over n_base + e elements, its compacted kept
// ids land in ids + e * ids_stride (capacity CHONK_DSA_TOPK); ws holds one
// chonk_dsa_topk_fast_workspace_ints(max_pos) slice of ws_stride ints per row (only the kept count word is used).
// One launch for the whole group (one block a row). n_base <= CHONK_DSA_TOPK (a row still inside the dense range)
// falls back to chonk_dsa_topk_fast a row, as the one-token path does; the rows_attn caller never takes it.
inline void chonk_dsa_topk_rows(const float * score, int score_stride, int n_base, int nrows, int * ws, int ws_stride,
                                int * ids, int ids_stride, cudaStream_t stream = nullptr) {
    if (nrows <= 0 || n_base <= 0) {
        return;
    }
    if (n_base <= CHONK_DSA_TOPK) {
        for (int e = 0; e < nrows; ++e) {
            const int n = n_base + e;
            const int k = n < CHONK_DSA_TOPK ? n : CHONK_DSA_TOPK;
            chonk_dsa_topk_fast(score + (size_t) e * score_stride, n, k, ws + (size_t) e * ws_stride,
                                const_cast<float *>(score) + (size_t) e * score_stride, ids + (size_t) e * ids_stride,
                                ws + (size_t) e * ws_stride + (tf_detail::TF_S_BASE - 1), stream);
        }
        return;
    }
    const int n_max = n_base + nrows - 1;
    const size_t need = chonk_dsa_topk_fast_workspace_ints(n_max);
    if (ws_stride < 0 || (size_t) ws_stride < need) {
        return;   // the caller's slice is too narrow for its widest row's n
    }
    ap_detail::tk_rows_kernel<<<nrows, tf_detail::TF_THREADS, 0, stream>>>(
            const_cast<float *>(score), score_stride, n_base, ws, ws_stride, ids, ids_stride);
}

// The number of rows' score slices and workspaces that fit in about 48 MiB together: a group is widened to
// CHONK_DSA_SEL_GROUP (64) when a row's slice is small (a 2434-position context: 6 MiB) and halved as the context
// grows (a 128K context: 8 rows, a 1M one: 1), so the scratch never scales with the context length.
constexpr int CHONK_DSA_SEL_GROUP = 64;
constexpr size_t CHONK_DSA_SEL_BYTES = (size_t) 48 << 20;

inline int chonk_dsa_sel_rows(int max_pos, int score_stride) {
    if (max_pos <= 0 || score_stride <= 0) {
        return 1;
    }
    const size_t per = (size_t) score_stride * sizeof(float) +
                       chonk_dsa_topk_fast_workspace_ints(max_pos) * sizeof(int);
    int rows = CHONK_DSA_SEL_GROUP;
    while (rows > 1 && (size_t) rows * per > CHONK_DSA_SEL_BYTES) {
        rows >>= 1;
    }
    return rows;
}

}  // namespace fnx
