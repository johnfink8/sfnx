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
//   - chonk_dsa_scores_rows_kernel is dsa_detail::score_kernel with the row as blockIdx.y: the same shared staging of
//     q and w, the same lane-strided fmaf chain and warp shuffle tree, the same single write by lane 0.
//   - chonk_dsa_topk_rows_kernel's four passes are chonk_dsa_topk_fast.cuh's tf_hist1/tf_hist2/tf_final/tf_resolve
//     with blockIdx.y as the row and that row's score slice, workspace slice and ids slice; the helper device
//     functions (tf_block_hist, tf_select_rows, tf_prefix_select, tf_block_scan) are the same ones. Each row's
//     ranking, tie rule and ascending compaction are therefore its own call's, bit for bit. The row's mask output
//     is not read by the rows path (the attention reads the ids and a fixed CHONK_DSA_TOPK count), so it is not
//     given a buffer of its own: it aliases the row's score slice -- every pass reads a score element before writing
//     that element's mask, and the resolve pass reads only the gathered candidates -- and the kept count lands in
//     the row's workspace header. The DSA rows of a chunk start at CHONK_ATTN_MAXPOS or above, so every row's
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

// Row e (blockIdx.y) has n = n_base + e cached positions; its query is q + e * qstride and its four weights
// w + e * wstride; its scores land in score + e * score_stride. dsa_detail::score_kernel's arithmetic.
__global__ __launch_bounds__(CHONK_DSA_SCORE_THREADS) void chonk_dsa_scores_rows_kernel(
        const float * __restrict__ q, int qstride, const float * __restrict__ w, int wstride,
        const float * __restrict__ kc, int n_base, float * __restrict__ score, int score_stride) {
    __shared__ float sq[CHONK_DSA_QDIM];
    __shared__ float sw[CHONK_DSA_QHEADS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e = (int) blockIdx.y;
    const float * qr = q + (size_t) e * qstride;
    const float * wr = w + (size_t) e * wstride;
    for (int i = tid; i < CHONK_DSA_QDIM; i += CHONK_DSA_SCORE_THREADS) {
        sq[i] = qr[i];
    }
    if (tid < CHONK_DSA_QHEADS) {
        sw[tid] = wr[tid];
    }
    __syncthreads();

    const int n_pos = n_base + e;
    const int pos = (int) blockIdx.x * dsa_detail::SCORE_WARPS + warp;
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
        score[(size_t) e * score_stride + pos] = s;
    }
}

// Scores for nrows rows, row e at positions 0..n_base + e - 1; one launch. score needs 16-byte aligned rows:
// score_stride is a multiple of four floats.
inline void chonk_dsa_scores_rows(const float * q, int qstride, const float * w, int wstride, const float * kc,
                                  int n_base, int nrows, float * score, int score_stride,
                                  cudaStream_t stream = nullptr) {
    if (nrows <= 0 || n_base <= 0) {
        return;
    }
    const int n_max = n_base + nrows - 1;
    const int blocks = (n_max + dsa_detail::SCORE_WARPS - 1) / dsa_detail::SCORE_WARPS;
    chonk_dsa_scores_rows_kernel<<<dim3(blocks, nrows), CHONK_DSA_SCORE_THREADS, 0, stream>>>(
            q, qstride, w, wstride, kc, n_base, score, score_stride);
}

// ---- the DSA rows' top-k ------------------------------------------------------------------------------

// chonk_dsa_topk_fast.cuh's four passes with blockIdx.y as the row: each block works on row e's own slices.
// n = n_base + e and k = CHONK_DSA_TOPK (the caller guarantees n_base > CHONK_DSA_TOPK, so k < n for every row).
namespace ap_detail {

__global__ __launch_bounds__(tf_detail::TF_THREADS) void tf_hist1_rows_kernel(
        const float * __restrict__ score0, int score_stride, int n_base, int * __restrict__ ws0, int ws_stride) {
    __shared__ unsigned sh[tf_detail::TF_BINS + 1];
    const int row = (int) blockIdx.y;
    const int n = n_base + row;
    const float * score = score0 + (size_t) row * score_stride;
    int * gh = ws0 + (size_t) row * ws_stride + tf_detail::TF_S_BASE;
    const int tid = threadIdx.x;
    for (int i = tid; i <= tf_detail::TF_BINS; i += tf_detail::TF_THREADS) {
        sh[i] = 0u;
    }
    __syncthreads();
    const int chunk = (int) tf_detail::tf_chunk((size_t) n);
    const int lo = blockIdx.x * chunk;
    const int hi = lo < n ? (lo + chunk < n ? lo + chunk : n) : lo;
    tf_detail::tf_block_hist<false, 24>(score, lo, hi, 0u, sh, tid & 31, tid >> 5);
    __syncthreads();
    for (int i = tid; i < tf_detail::TF_BINS; i += tf_detail::TF_THREADS) {
        gh[blockIdx.x * tf_detail::TF_BINS + i] = (int) sh[i];
    }
}

__global__ __launch_bounds__(tf_detail::TF_THREADS) void tf_hist2_rows_kernel(
        const float * __restrict__ score0, int score_stride, int n_base, int * __restrict__ ws0, int ws_stride) {
    __shared__ unsigned sh[tf_detail::TF_BINS + 1];
    __shared__ int sscan[tf_detail::TF_WARPS + 1];
    __shared__ int out[4];
    const int tid = threadIdx.x;
    const int row = (int) blockIdx.y;
    const int n = n_base + row;
    const float * score = score0 + (size_t) row * score_stride;
    int * ws = ws0 + (size_t) row * ws_stride;
    int * gh1 = ws + tf_detail::TF_S_BASE;
    int * gh2 = gh1 + tf_detail::TF_GRID * tf_detail::TF_BINS;

    tf_detail::tf_select_rows(gh1, CHONK_DSA_TOPK, (int *) sh, out, sscan);
    const unsigned pfx1 = (unsigned) out[0] << 24;
    const int rank1 = CHONK_DSA_TOPK - out[1];
    if (blockIdx.x == 0 && tid == 0) {
        ws[tf_detail::TF_S_PFX1] = (int) pfx1;
        ws[tf_detail::TF_S_RANK1] = rank1;
        ws[tf_detail::TF_S_NCAND] = 0;
    }

    for (int i = tid; i <= tf_detail::TF_BINS; i += tf_detail::TF_THREADS) {
        sh[i] = 0u;
    }
    __syncthreads();
    const int chunk = (int) tf_detail::tf_chunk((size_t) n);
    const int lo = blockIdx.x * chunk;
    const int hi = lo < n ? (lo + chunk < n ? lo + chunk : n) : lo;
    tf_detail::tf_block_hist<true, 16>(score, lo, hi, pfx1 >> 24, sh, tid & 31, tid >> 5);
    __syncthreads();
    for (int i = tid; i < tf_detail::TF_BINS; i += tf_detail::TF_THREADS) {
        gh2[blockIdx.x * tf_detail::TF_BINS + i] = (int) sh[i];
    }
}

// The mask output aliases the row's score slice (see the file note): it is written after the element is read.
__global__ __launch_bounds__(tf_detail::TF_THREADS) void tf_final_rows_kernel(
        const float * __restrict__ score0, int score_stride, int n_base, int * __restrict__ ws0, int ws_stride) {
    __shared__ int sh[tf_detail::TF_BINS];
    __shared__ int sscan[tf_detail::TF_WARPS + 1];
    __shared__ int out[4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float drop = __int_as_float(0xFF800000u);
    const int row = (int) blockIdx.y;
    const int n = n_base + row;
    const float * score = score0 + (size_t) row * score_stride;
    float * mask = (float *) score;   // aliases the row's scores; only written here and in resolve
    int * ws = ws0 + (size_t) row * ws_stride;
    int * gh1 = ws + tf_detail::TF_S_BASE;
    int * gh2 = gh1 + tf_detail::TF_GRID * tf_detail::TF_BINS;
    unsigned * ck = (unsigned *) (gh2 + tf_detail::TF_GRID * tf_detail::TF_BINS);
    int * cid = (int *) (ck + (size_t) n);
    unsigned * kept_bits = (unsigned *) (cid + (size_t) n);

    const unsigned pfx1 = (unsigned) ws[tf_detail::TF_S_PFX1];
    const int rank1 = ws[tf_detail::TF_S_RANK1];
    tf_detail::tf_select_rows(gh2, rank1, sh, out, sscan);
    const unsigned pfx2 = pfx1 | ((unsigned) out[0] << 16);
    const int rank2 = rank1 - out[1];
    if (blockIdx.x == 0 && tid == 0) {
        ws[tf_detail::TF_S_PFX2] = (int) pfx2;
        ws[tf_detail::TF_S_RANK2] = rank2;
        ws[tf_detail::TF_S_CNT2] = out[2];
    }
    const unsigned p16 = pfx2 >> 16;

    const int chunk = (int) tf_detail::tf_chunk((size_t) n);
    const int lo = blockIdx.x * chunk;
    const int hi = lo < n ? (lo + chunk < n ? lo + chunk : n) : lo;
    const int hi_pad = lo + (((hi - lo) + 31) & ~31);
    const int step = tf_detail::TF_WARPS * 32;

    auto one = [&](int base, unsigned key) {
        const int idx = base + lane;
        const bool valid = idx < hi;
        const bool keep = valid && (key >> 16) > p16;
        const unsigned kept = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) {
            kept_bits[base >> 5] = kept;
        }
        const bool cand = valid && (key >> 16) == p16;
        const unsigned bcand = __ballot_sync(0xffffffffu, cand);
        if (bcand) {
            const int first = __ffs((int) bcand) - 1;
            int slot = 0;
            if (lane == first) {
                slot = atomicAdd(&ws[tf_detail::TF_S_NCAND], __popc(bcand));
            }
            slot = __shfl_sync(0xffffffffu, slot, first);
            if (cand) {
                slot += __popc(bcand & ((1u << lane) - 1u));
                ck[slot] = key;
                cid[slot] = idx;
            }
        }
        if (valid) {
            mask[idx] = keep ? 0.0f : drop;
        }
    };

    int base = lo + warp * 32;
    for (; base + 3 * step + 32 <= hi; base += 4 * step) {
        const int i0 = base + lane;
        const unsigned k0 = tf_sort_key(score[i0]);
        const unsigned k1 = tf_sort_key(score[i0 + step]);
        const unsigned k2 = tf_sort_key(score[i0 + 2 * step]);
        const unsigned k3 = tf_sort_key(score[i0 + 3 * step]);
        one(base, k0);
        one(base + step, k1);
        one(base + 2 * step, k2);
        one(base + 3 * step, k3);
    }
    for (; base < hi_pad; base += step) {
        const int idx = base + lane;
        one(base, idx < hi ? tf_sort_key(score[idx]) : 0u);
    }
}

__global__ __launch_bounds__(tf_detail::TF_THREADS) void tf_resolve_rows_kernel(
        const float * __restrict__ score0, int score_stride, int n_base, int * __restrict__ ws0, int ws_stride,
        int * __restrict__ ids0, int ids_stride) {
    __shared__ int sh[tf_detail::TF_IDBINS];
    __shared__ int sscan[tf_detail::TF_WARPS + 1];
    __shared__ int out[4];
    __shared__ int s_min;
    __shared__ unsigned scache[tf_detail::TF_CACHE];
    const int tid = threadIdx.x;
    const int row = (int) blockIdx.y;
    const int n = n_base + row;
    float * mask = (float *) (score0 + (size_t) row * score_stride);
    int * ws = ws0 + (size_t) row * ws_stride;
    int * ids = ids0 + (size_t) row * ids_stride;
    int * gh1 = ws + tf_detail::TF_S_BASE;
    int * gh2 = gh1 + tf_detail::TF_GRID * tf_detail::TF_BINS;
    const unsigned * ck = (const unsigned *) (gh2 + tf_detail::TF_GRID * tf_detail::TF_BINS);
    const int * cid = (const int *) (ck + (size_t) n);
    unsigned * kept_bits = (unsigned *) (cid + (size_t) n);
    int * n_kept = ws + (tf_detail::TF_S_BASE - 1);   // a header word no pass reads

    unsigned pfx = (unsigned) ws[tf_detail::TF_S_PFX2];
    int rank = ws[tf_detail::TF_S_RANK2];
    const int ncand = ws[tf_detail::TF_S_NCAND];
    const bool cached = ncand <= tf_detail::TF_CACHE;
    if (cached) {
#pragma unroll 4
        for (int i = tid; i < ncand; i += tf_detail::TF_THREADS) {
            scache[i] = ck[i];
        }
    }
    __syncthreads();
    const unsigned * keys = cached ? scache : ck;

    for (int shift = 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < tf_detail::TF_BINS; i += tf_detail::TF_THREADS) {
            sh[i] = 0;
        }
        if (tid == 0) {
            out[0] = 0;
            out[1] = 0;
        }
        __syncthreads();
        const int hi_shift = shift + 8;
        const unsigned pfx_hi = pfx >> hi_shift;
#pragma unroll 4
        for (int i = tid; i < ncand; i += tf_detail::TF_THREADS) {
            const unsigned key = keys[i];
            if ((key >> hi_shift) == pfx_hi) {
                atomicAdd(&sh[(key >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        tf_detail::tf_prefix_select(sh, tf_detail::TF_BINS, rank, true, sscan, out);
        pfx |= (unsigned) out[0] << shift;
        rank -= out[1];
        __syncthreads();
    }
    const unsigned thr = pfx;
    const int quota = rank;

    if (tid == 0) {
        out[2] = 0;
    }
    __syncthreads();
    {
        int n_tie = 0;
#pragma unroll 4
        for (int i = tid; i < ncand; i += tf_detail::TF_THREADS) {
            n_tie += keys[i] == thr ? 1 : 0;
        }
        atomicAdd(&out[2], n_tie);
    }
    __syncthreads();
    unsigned id_limit = 0xFFFFFFFFu;
    if (out[2] > quota) {
        if (quota == 1) {
            if (tid == 0) {
                s_min = 0x7FFFFFFF;
            }
            __syncthreads();
            for (int i = tid; i < ncand; i += tf_detail::TF_THREADS) {
                if (keys[i] == thr) {
                    atomicMin(&s_min, cid[i]);
                }
            }
            __syncthreads();
            id_limit = (unsigned) s_min;
        } else {
            int bits = 0;
            for (int v = n - 1; v > 0; v >>= 1) {
                ++bits;
            }
            int irank = quota;
            unsigned ipfx = 0;
            for (int shift = ((bits + 10) / 11 - 1) * 11; shift >= 0; shift -= 11) {
                for (int i = tid; i < tf_detail::TF_IDBINS; i += tf_detail::TF_THREADS) {
                    sh[i] = 0;
                }
                if (tid == 0) {
                    out[0] = 0;
                    out[1] = 0;
                }
                __syncthreads();
                const unsigned ipfx_hi = ipfx >> (shift + 11);
                const bool top = shift + 11 >= 32;
                for (int i = tid; i < ncand; i += tf_detail::TF_THREADS) {
                    if (keys[i] != thr) {
                        continue;
                    }
                    const unsigned id = (unsigned) cid[i];
                    if (!top && (id >> (shift + 11)) != ipfx_hi) {
                        continue;
                    }
                    atomicAdd(&sh[(id >> shift) & 0x7FFu], 1);
                }
                __syncthreads();
                tf_detail::tf_prefix_select(sh, tf_detail::TF_IDBINS, irank, false, sscan, out);
                ipfx |= (unsigned) out[0] << shift;
                irank -= out[1];
                __syncthreads();
            }
            id_limit = ipfx;
        }
    }

#pragma unroll 4
    for (int i = tid; i < ncand; i += tf_detail::TF_THREADS) {
        const unsigned key = keys[i];
        bool keep = key > thr;
        if (!keep && key == thr) {
            keep = (unsigned) cid[i] <= id_limit;
        }
        if (keep) {
            const int id = cid[i];
            mask[id] = 0.0f;
            atomicOr(&kept_bits[id >> 5], 1u << (id & 31));
        }
    }
    __syncthreads();

    const int nwords = (n + 31) / 32;
    const int wpt = (nwords + tf_detail::TF_THREADS - 1) / tf_detail::TF_THREADS;
    const int wlo = tid * wpt;
    const int whi = wlo + wpt < nwords ? wlo + wpt : nwords;
    int cnt = 0;
    int w = wlo;
    for (; w + 3 < whi; w += 4) {
        cnt += __popc(__ldcg(&kept_bits[w])) + __popc(__ldcg(&kept_bits[w + 1])) +
               __popc(__ldcg(&kept_bits[w + 2])) + __popc(__ldcg(&kept_bits[w + 3]));
    }
    for (; w < whi; ++w) {
        cnt += __popc(__ldcg(&kept_bits[w]));
    }
    const int base = tf_detail::tf_block_scan(cnt, sscan);
    int wr = base;
    for (w = wlo; w + 3 < whi; w += 4) {
        unsigned quad[4] = {__ldcg(&kept_bits[w]), __ldcg(&kept_bits[w + 1]),
                            __ldcg(&kept_bits[w + 2]), __ldcg(&kept_bits[w + 3])};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned b = quad[j];
            while (b) {
                const int l = __ffs((int) b) - 1;
                ids[wr++] = ((w + j) << 5) + l;
                b &= b - 1;
            }
        }
    }
    for (; w < whi; ++w) {
        unsigned b = __ldcg(&kept_bits[w]);
        while (b) {
            const int l = __ffs((int) b) - 1;
            ids[wr++] = (w << 5) + l;
            b &= b - 1;
        }
    }
    if (tid == 0) {
        *n_kept = sscan[tf_detail::TF_WARPS];
    }
}

}  // namespace ap_detail

// Top-k for nrows rows: row e's scores are score + e * score_stride over n_base + e elements, its compacted kept
// ids land in ids + e * ids_stride (capacity CHONK_DSA_TOPK); ws holds one
// chonk_dsa_topk_fast_workspace_ints(max_pos) slice of ws_stride ints per row. Four launches for the whole group.
// n_base <= CHONK_DSA_TOPK (a row still inside the dense range) falls back to chonk_dsa_topk_fast a row, as the
// one-token path does; the rows_attn caller never takes it.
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
    ap_detail::tf_hist1_rows_kernel<<<dim3(tf_detail::TF_GRID, nrows), tf_detail::TF_THREADS, 0, stream>>>(
            score, score_stride, n_base, ws, ws_stride);
    ap_detail::tf_hist2_rows_kernel<<<dim3(tf_detail::TF_GRID, nrows), tf_detail::TF_THREADS, 0, stream>>>(
            score, score_stride, n_base, ws, ws_stride);
    ap_detail::tf_final_rows_kernel<<<dim3(tf_detail::TF_GRID, nrows), tf_detail::TF_THREADS, 0, stream>>>(
            score, score_stride, n_base, ws, ws_stride);
    ap_detail::tf_resolve_rows_kernel<<<dim3(1, nrows), tf_detail::TF_THREADS, 0, stream>>>(
            score, score_stride, n_base, ws, ws_stride, ids, ids_stride);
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
