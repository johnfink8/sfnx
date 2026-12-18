// The decode token's body as a captured CUDA graph: the device half.
//
// Forward::token() issues ~950 kernels a card and 100 cross-card ring launches; a graph replay is one launch a card,
// which takes the host's issue out of the token's critical path (the measured host submit goes 2.3 -> 0.4 ms) and
// makes the whole body one node pair a speculation round can launch.  What a capture cannot do is see a host
// argument change, so every value a token's kernels differ by has to arrive through device memory.  Three do:
//
//   pos, n_pos   ctl (int2, below): chonk_attn_append_dev reads the position, chonk_attn_mma_dev takes the pair as
//                one int2, and this file's DSA launchers read the same word.  One 8-byte pinned H2D a card a token.
//   ring tag     not here: chonk_ring.cuh's exchange takes tag = tagw[0] + 1 and the kernel advances its own device
//                word, so a replay publishes a fresh tag with no host write at all (sum_across's dev_seq path).
//   embedding    chonk_embed.cuh: the loader's arena already holds each card's token_embd rows as the GGUF's raw
//                Q8_0 rows, the id crosses as four pinned bytes, and one launch a card dequantizes the row into the
//                three residual streams.  The host dequant, the pageable 12 KB H2D and the stream drain before the
//                first layer are gone (tools/chonk_graph2_test.cu's part 1 checks the launch against the host read).
//
// What is left are capture-time constants, legal because they cannot change between replays: nsplit
// (ATTN_MMA_MAXSPLIT for the dense attention, the kept count for the DSA gather), the DSA candidate bucket (below),
// max_pos, the number of layers, and the branch a position takes.  A position's branch is decided on the host and
// frozen into a graph, which is why there are two families:
//
//   dense   pos <  CHONK_ATTN_MAXPOS: chonk_attn_append_dev + chonk_attn_mma_dev, and the indexer's key for the
//           position (chonk_dsa_key_dev, when the cache is longer than the dense cap).
//   DSA     pos >= CHONK_ATTN_MAXPOS: the indexer scores its candidates, keeps CHONK_DSA_TOPK, and the attention
//           reads those by id (chonk_attn_gather_mma, whose kept count is the constant).  The candidate count is the
//           one value the indexer's kernels take on their launch geometry, so it is a capture-time constant and each
//           bucket gets its own graph: dsa_bucket() picks the smallest power of two above pos + 1, and the score
//           kernel pads the candidates past the position with -inf, so the top-k over the bucket is exactly the
//           top-k over pos + 1.  A bucket graph is captured the first time a position needs it (max_pos 262144 is
//           eight of them, ~7 ms of capture each) and the states are left as they were, because a capture records
//           and executes nothing.
//
// NOT here, and why: rows() (the batched prompt path) has its own scratch and kernel set; the non-peer configuration
// cannot capture sum_across's host fallback (an event sync is refused inside a capture) and stays eager; a dump or
// a trace runs blocking copies inside the body, so those also stay eager.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#include "chonk_attn.cuh"   // CHONK_ATTN_MAXPOS: the dense range's cap, and the bucket floor
#include "chonk_dsa.cuh"
#include "chonk_dsa_topk_fast.cuh"
#include "chonk_graph.cuh"

namespace fnx::chonk {

// The two scalars a decode token's attention differs by, in device memory, in this order. ctl->x is the position and
// ctl->y the range the dense attention may read (min(CHONK_ATTN_MAXPOS, max_pos), a constant of the graph), so the
// pair is one int2, which is exactly what chonk_attn_mma_dev takes. The address never changes, so one 8-byte async
// copy a card a token stages it; the kernels read it on the device, which is what makes a replay see a new position.
inline int2 ctl_make(int pos, int n_pos) {
    int2 c{pos, n_pos};
    return c;
}

// The candidate count a position's DSA graph must be captured for: 0 for the dense range, else the smallest power of
// two above pos + 1 (capped at max_pos).  Monotone in pos, so a sequence walks the buckets once, and the padding the
// score kernel writes for the candidates past pos is at most the bucket's own size (2x the work at worst).
inline int dsa_bucket(int pos, int max_pos) {
    if (pos < CHONK_ATTN_MAXPOS) return 0;
    int64_t c = CHONK_ATTN_MAXPOS;
    while (c < (int64_t) pos + 1) c <<= 1;
    return (int) (c < (int64_t) max_pos ? c : (int64_t) max_pos);
}

// One captured token body per card, for one branch: cand == 0 is the dense range, cand > 0 one DSA bucket.
struct BodyGraph {
    int cand = 0;
    std::vector<TokenGraph> g;   // [card]

    bool ready() const {
        if (g.empty()) return false;
        for (const TokenGraph& x : g)
            if (!x.valid()) return false;
        return true;
    }
    size_t nodes() const { return g.empty() ? 0 : g[0].nodes; }
    void destroy() {
        for (TokenGraph& x : g) x.destroy();
        g.clear();
    }
};

namespace dsa2 {

// LayerNorm into the indexer's key cache at the position ctl holds -- chonk_dsa_key's second launch with the
// address (k_base + pos * CHONK_DSA_KEYDIM) computed on the device instead of on the host.
__global__ __launch_bounds__(CHONK_DSA_LN_THREADS) void ln_at_pos_kernel(
        const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
        float* __restrict__ k_base, const int* __restrict__ posp, int n, float eps) {
    __shared__ double red[dsa_detail::LN_NWARPS];
    dsa_detail::ln_f32(x, gamma, beta, k_base + (size_t) (*posp) * CHONK_DSA_KEYDIM, n, eps, red);
}

// dsa_detail::post_kernel with the key's address from the device: every other value, the shared-memory layout and the
// launch are its own, so the key, q, w and qn are bit-identical to chonk_dsa_index's.
__global__ __launch_bounds__(CHONK_DSA_MATVEC_THREADS) void post_at_pos_kernel(
        const float* __restrict__ x, const float* __restrict__ kraw, chonk_dsa_weights wt,
        float* __restrict__ k_base, const int* __restrict__ posp, float* __restrict__ qn_out,
        float* __restrict__ q, float* __restrict__ w) {
    __shared__ double red[dsa_detail::LN_NWARPS];
    __shared__ float qn[CHONK_DSA_NEMBD];
    const int tid = threadIdx.x;

    if (blockIdx.x == 0) {
        dsa_detail::ln_f32(kraw, wt.gk, wt.bk, k_base + (size_t) (*posp) * CHONK_DSA_KEYDIM, CHONK_DSA_KEYDIM,
                           CHONK_DSA_EPS, red);
    }
    dsa_detail::ln_f32(x, wt.gq, wt.bq, qn, CHONK_DSA_NEMBD, CHONK_DSA_EPS, red);
    __syncthreads();
    if (blockIdx.x == 0) {
        for (int i = tid; i < CHONK_DSA_NEMBD; i += CHONK_DSA_MATVEC_THREADS) {
            qn_out[i] = qn[i];
        }
    }
    const int row = blockIdx.x * dsa_detail::POST_ROWS_PER_BLOCK + (tid >> 5);
    if (row < CHONK_DSA_QDIM) {
        dsa_detail::matvec_row(wt.wq_b, qn, q, row, CHONK_DSA_NEMBD, 1.0f);
    }
    if (blockIdx.x == 0 && (tid >> 5) < CHONK_DSA_QHEADS) {
        dsa_detail::matvec_row(wt.wproj, x, w, tid >> 5, CHONK_DSA_NEMBD, CHONK_DSA_SCALE);
    }
}

// dsa_detail::score_kernel over a capture-time candidate count, with the position on the device: the candidates up to
// it are scored by its own arithmetic, and those past it are -inf, so a top-k over `n` is the top-k over pos + 1.
__global__ __launch_bounds__(CHONK_DSA_SCORE_THREADS) void score_pad_kernel(
        const float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ kc, int n,
        const int* __restrict__ posp, float* __restrict__ score) {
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

    const int pos = blockIdx.x * dsa_detail::SCORE_WARPS + warp;
    if (pos >= n) {
        return;
    }
    if (pos > *posp) {   // a candidate the token has not written yet: below every real score, never kept
        if (lane == 0) score[pos] = -INFINITY;
        return;
    }
    const float* k = kc + (size_t) pos * CHONK_DSA_KEYDIM;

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

}  // namespace dsa2

// The indexer's key at the device position: chonk_dsa_key with k_base + pos * CHONK_DSA_KEYDIM computed on the device.
// norm_work is CHONK_DSA_KEYDIM floats; the two launches are the same two, in the same order.
inline void chonk_dsa_key_dev(const float* x, const chonk_dsa_weights& wt, float* k_base, const int* posp,
                              float* norm_work, cudaStream_t stream = nullptr) {
    if (k_base == nullptr || posp == nullptr || norm_work == nullptr) return;
    dsa_detail::matvec_kernel<<<(CHONK_DSA_KEYDIM + 7) / 8, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            wt.wk, x, norm_work, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f);
    dsa2::ln_at_pos_kernel<<<1, CHONK_DSA_LN_THREADS, 0, stream>>>(norm_work, wt.gk, wt.bk, k_base, posp,
                                                                  CHONK_DSA_KEYDIM, CHONK_DSA_EPS);
}

// chonk_dsa_step_fused at the device position, over `n_cand` candidates (>= pos + 1, a capture-time constant): the
// indexer's key at kc + pos * CHONK_DSA_KEYDIM, q and w, the scores up to pos, and the top CHONK_DSA_TOPK of them.
// n_cand and the kept count are both constants of the launch, which is what lets a graph replay it; the kept set and
// the ids are chonk_dsa_step_fused's own.
inline void chonk_dsa_step_dev(const float* x, float* kc, int max_pos, int n_cand, const int* posp,
                               const chonk_dsa_weights& wt, float* mask, int* ids, int* n_kept, float* work,
                               cudaStream_t stream = nullptr) {
    if (kc == nullptr || posp == nullptr || max_pos <= 0 || n_cand <= 0) return;
    float* kraw = work;
    float* qn = kraw + CHONK_DSA_KEYDIM;
    float* q = qn + CHONK_DSA_NEMBD;
    float* w4 = q + CHONK_DSA_QDIM;
    float* score = w4 + CHONK_DSA_QHEADS;

    dsa_detail::matvec_kernel<<<(CHONK_DSA_KEYDIM + 7) / 8, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            wt.wk, x, kraw, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f);
    dsa2::post_at_pos_kernel<<<dsa_detail::POST_BLOCKS, CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            x, kraw, wt, kc, posp, qn, q, w4);
    const int blocks = (n_cand + dsa_detail::SCORE_WARPS - 1) / dsa_detail::SCORE_WARPS;
    dsa2::score_pad_kernel<<<blocks, CHONK_DSA_SCORE_THREADS, 0, stream>>>(q, w4, kc, n_cand, posp, score);
    int* tws = (int*) (score + (size_t) max_pos);   // the fast topk's scratch, after the scores
    chonk_dsa_topk_fast(score, n_cand, CHONK_DSA_TOPK, tws, mask, ids, n_kept, stream);
}

}  // namespace fnx::chonk
