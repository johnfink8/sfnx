// One tensor-core attention call for a whole prefill chunk: every row of [pos0, pos0 + n_tok) in one grid.
//
// A chunk's rows are not all the same shape.  A row below CHONK_ATTN_MAXPOS attends the dense causal cache
// (positions 0..its own, i.e. chonk_attn_mma.cuh's kernel); a row at or above it attends the indexer's kept
// set (the top CHONK_DSA_TOPK cache positions its own query ranked), which chonk_attn_gather_fused.cuh's
// kernel reads by id.  chonk_rows.cu used to run the first family as one batched call and the second as two
// launches per row, so a 64-row chunk that straddles the boundary issued 1 + 2 * 64 launches there.
//
// This entry point is the one launch instead: grid (split, token), exactly chonk_attn_mma.cuh's shape, with
// token tok's block running the body its row needs.  Rows [0, n_dense) run the dense body over the causal
// range; rows [n_dense, n_tok) run the gather body over ids[tok * n_ids .. tok * n_ids + n_ids), which is
// that row's selection -- the mask the indexer already applied -- read inside the kernel, one row's own
// list per block.  The split count is one number for the chunk: the widest row's, so a row that would get
// fewer splits alone gets empty ones here, which contribute exp(-inf - max) = 0 to the normaliser and are
// skipped by the fold's add.  That is the same rounding chonk_rows.cu's dense chunk already relied on, and
// it is why this call is bit-identical to T single-row calls rather than merely close.
//
// Nothing downstream is re-implemented: both branches are the existing device bodies verbatim (their
// staging, fragment layout, hi + lo f16 split of q and of the softmax probabilities, per-split softmax,
// split buffers and normalisation), and the split fold is chonk_attn_mma.cuh's kernel, so the values are
// the ones the per-row launches produced.  The shared memory is AttnGatherSmem for either branch (the
// gather body's kept-column list rides after the dense tile), and the workspace layout is
// chonk_attn_mma_workspace's.

#pragma once

#include <cstddef>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_attn_gather_fused.cuh"
#include "chonk_attn_mma.cuh"

namespace fnx {

// blockIdx.x = split, blockIdx.y = token.  Rows [0, n_dense) are dense causal; the rest are gather rows and
// read their own ids row.  MIXED is false for a chunk with no gather row, so the dense-only launch compiles
// without the gather body and its kept-column staging.
template <bool MIXED>
__global__ void __launch_bounds__(ATTN_MMA_THREADS) chonk_attn_chunk_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, int n_dense, const int * __restrict__ ids, int n_ids,
        float * __restrict__ part, float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    AttnGatherSmem & gs = *reinterpret_cast<AttnGatherSmem *>(smem_raw);
    if (MIXED && blockIdx.y >= n_dense) {
        // This row's kept columns, ascended by the indexer: the gather body treats them as a compact cache
        // of n_ids positions, which is what chonk_attn_gather_mma does for one row.
        chonk_attn_gather_body(q, kc, vc, max_pos, ids + (size_t) blockIdx.y * n_ids, n_ids, nsplit, part, pm,
                               pl, out, gs);
    } else {
        chonk_attn_mma_body(q, kc, vc, pos0, n_pos, max_pos, nsplit, part, pm, pl, out, gs.mma);
    }
}

// Splits the chunk needs: the widest row's count, i.e. the dense range's ceil over ATTN_MMA_CH or the kept
// list's, whichever is larger.  Both are capped by ATTN_MMA_MAXSPLIT because neither the dense range
// (n_pos <= CHONK_ATTN_MAXPOS) nor the kept list (n_ids <= CHONK_ATTN_MAXPOS) can need more.
inline int chonk_attn_chunk_splits(int pos0, int n_pos, int n_dense, int n_ids) {
    int s = 1;
    if (n_dense > 0) {
        const int maxvalid = min(pos0 + n_dense, n_pos);
        s = max(1, (maxvalid + ATTN_MMA_CH - 1) / ATTN_MMA_CH);
    }
    if (n_ids > 0) s = max(s, (n_ids + ATTN_MMA_CH - 1) / ATTN_MMA_CH);
    return min(s, ATTN_MMA_MAXSPLIT);
}

// Floats the split buffers need, the same layout chonk_attn_mma_workspace gives.
inline size_t chonk_attn_chunk_workspace(int n_tok, int nsplit) {
    return chonk_attn_mma_workspace(n_tok, nsplit);
}

// One-time opt-in to the shared memory both instantiations want (the 48 KiB default is not enough).
inline cudaError_t chonk_attn_chunk_init() {
    cudaError_t e = cudaFuncSetAttribute((const void *) chonk_attn_chunk_kernel<false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_GATHER_SMEM);
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute((const void *) chonk_attn_chunk_kernel<true>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_GATHER_SMEM);
}

// Causal attention for n_tok query tokens in one grid.  Token tok sits at position pos0 + tok.  Rows
// [0, n_dense) see positions 0..pos0+tok limited to the n_pos cached ones; rows [n_dense, n_tok) see the
// n_ids cache positions ids[tok * n_ids .. + n_ids), ascending -- each row's own kept set (ids may be null
// only when n_dense == n_tok).  n_pos <= CHONK_ATTN_MAXPOS and n_ids <= CHONK_ATTN_MAXPOS; max_pos is the
// cache's row stride and may exceed the dense cap.  ws must hold chonk_attn_chunk_workspace(n_tok,
// chonk_attn_chunk_splits(...)) bytes whenever that is more than one split.  Appends (and the indexer's
// per-row top-k) must be issued first on the same stream.
inline void chonk_attn_chunk(const float * q, const __half * kc, const __half * vc, int pos0, int n_pos,
                             int max_pos, int n_tok, int n_dense, const int * ids, int n_ids, float * out,
                             float * ws, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || pos0 < 0 || max_pos <= 0 || n_dense < 0 || n_dense > n_tok || pos0 + n_tok > max_pos) {
        return;
    }
    if (n_dense > 0 && (n_pos <= 0 || n_pos > max_pos || n_pos > CHONK_ATTN_MAXPOS)) {
        return;
    }
    if (n_dense < n_tok && (ids == nullptr || n_ids <= 0 || n_ids > CHONK_ATTN_MAXPOS || n_ids > max_pos)) {
        return;
    }
    static const cudaError_t init = chonk_attn_chunk_init();
    if (init != cudaSuccess) {
        return;
    }
    const int nsplit = chonk_attn_chunk_splits(pos0, n_pos, n_dense, n_ids);
    float * part = ws;
    float * pm = ws + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS;
    if (n_dense == n_tok) {
        chonk_attn_chunk_kernel<false><<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATTN_GATHER_SMEM, stream>>>(
                q, kc, vc, pos0, n_pos, max_pos, nsplit, n_dense, nullptr, 0, part, pm, pl, out);
    } else {
        chonk_attn_chunk_kernel<true><<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATTN_GATHER_SMEM, stream>>>(
                q, kc, vc, pos0, n_pos, max_pos, nsplit, n_dense, ids, n_ids, part, pm, pl, out);
    }
    if (nsplit > 1) {
        chonk_attn_mma_fold_kernel<<<dim3(CHONK_ATTN_HEADS, n_tok), 64, 0, stream>>>(part, pm, pl, nsplit, out);
    }
}

}  // namespace fnx
