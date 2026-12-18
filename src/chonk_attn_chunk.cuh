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
#include <cstdlib>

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

// ---------------------------------------------------------------------------------------------------------------
// Fast path: the per-card head slice, two query tokens per block for dense rows, conflict-free swizzled shared
// tiles, and (gated) hi/lo-packed gather rows.  Every piece is the dense/gather body's own arithmetic, so the
// dense and 8-head gather paths are bit-identical to chonk_attn_mma_body/chonk_attn_gather_body above; the gather
// hi/lo packing (CHONK_ATTN_HP) changes only the hi/lo accumulation order and is gated like the other tiles.
//
// Steady state at chunk 4096: 8 of the 16 query heads are live on a two-card plan (attn_q / attn_output split 8
// heads a card, the single KV head replicated), so the old 16-head grid computed half dead rows.  Dense pairs put
// token A's 8 heads in A rows 0..7 and token B's in rows 8..15: one KV tile serves both tokens.  The shared tile
// is 48 KiB exactly (q/score/probability union 16 KiB + swizzled 128x128 f16 KV tile 32 KiB), with 128 registers,
// so two blocks (16 warps) are resident per SM; the swizzle keeps the fragment and softmax reads bank-conflict
// free without padding.

constexpr int ATN_NT_POS = 128;                    // positions per split (= ATTN_MMA_CH)
constexpr int ATN_SQ_LD = CHONK_ATTN_HDIM;          // halves per q row (swizzled words)
constexpr int ATN_SV_LD = ATN_NT_POS;              // halves per KV dim row (swizzled words)
constexpr int ATN_SS_LD = ATN_NT_POS + 16;         // floats per score row (16 mod 32 banks)
constexpr int ATN_SP_LD = ATN_NT_POS + 4;          // halves per p row (66 words, 2 mod 32 banks)
constexpr size_t ATN_REGION = 16384;               // q hi/lo (16 rows x 256 x 2 x 2 B) / score / p union
constexpr size_t ATN_KV_BYTES = (size_t) 128 * ATN_SV_LD * sizeof(__half);
constexpr size_t ATN_FAST_SMEM = ATN_REGION + ATN_KV_BYTES;
static_assert(ATN_NT_POS == ATTN_MMA_CH, "same split width as the reference kernel");
static_assert(ATN_FAST_SMEM == 49152, "exactly 48 KiB: two blocks per SM on Volta");

struct AttnFastSmem {
    __align__(16) unsigned char region[ATN_REGION];
    __align__(16) __half kv[(size_t) 128 * ATN_SV_LD];
};
static_assert(sizeof(AttnFastSmem) == ATN_FAST_SMEM, "no struct padding");

// Row-swizzled q: logical word (dim/2) is stored at word ^ ((row & 15) << 1).  Row stride is 256 halves.
__device__ __forceinline__ __half * atn_qptr(__half * arr, int row, int dim) {
    const int w = (dim >> 1) ^ ((row & 15) << 1);
    return arr + row * ATN_SQ_LD + (w << 1);
}
__device__ __forceinline__ const __half * atn_qptr(const __half * arr, int row, int dim) {
    const int w = (dim >> 1) ^ ((row & 15) << 1);
    return arr + row * ATN_SQ_LD + (w << 1);
}
// Swizzled KV: logical word (col/2) of dim row dim is stored at word ^ ((dim & 15) << 1).  Row stride 128 halves.
__device__ __forceinline__ __half atn_kv_ld(const __half * kv, int dim, int col) {
    const int w = (col >> 1) ^ ((dim & 15) << 1);
    return kv[(size_t) dim * ATN_SV_LD + (w << 1) + (col & 1)];
}
__device__ __forceinline__ const __half * atn_kvptr(const __half * kv, int dim, int col) {
    const int w = (col >> 1) ^ ((dim & 15) << 1);
    return kv + (size_t) dim * ATN_SV_LD + (w << 1);
}
__device__ __forceinline__ __half * atn_kvptr(__half * kv, int dim, int col) {
    const int w = (col >> 1) ^ ((dim & 15) << 1);
    return kv + (size_t) dim * ATN_SV_LD + (w << 1);
}

// One dense tile copied through registers: 8 rows of 8 halves a thread.  Mapping: group g = tid>>4 (0..15),
// lane l = tid&15; dims g*8+i (i=0..7), columns l*8..l*8+7.  Load global is 16 coalesced bytes a thread.
struct AtnFastTile {
    uint4 v[8];
};
__device__ __forceinline__ void atn_tile_load(AtnFastTile & t, const __half * __restrict__ src, int dchunk, int p0,
                                              int np, int max_pos, bool zero_pad, int tid) {
    const int g = tid >> 4, l = tid & 15;
    const int po = l * 8, gp = p0 + po;
    const bool fast = ((max_pos & 7) == 0) && gp + 8 <= max_pos && (!zero_pad || gp + 8 <= p0 + np);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = g * 8 + i;
        const __half * row = src + (size_t) (dchunk + d) * max_pos + gp;
        if (fast) {
            t.v[i] = *reinterpret_cast<const uint4 *>(row);
        } else {
            const __half h0 = gp + 0 < max_pos && (!zero_pad || gp + 0 < p0 + np) ? row[0] : __ushort_as_half(0);
            const __half h1 = gp + 1 < max_pos && (!zero_pad || gp + 1 < p0 + np) ? row[1] : __ushort_as_half(0);
            const __half h2 = gp + 2 < max_pos && (!zero_pad || gp + 2 < p0 + np) ? row[2] : __ushort_as_half(0);
            const __half h3 = gp + 3 < max_pos && (!zero_pad || gp + 3 < p0 + np) ? row[3] : __ushort_as_half(0);
            const __half h4 = gp + 4 < max_pos && (!zero_pad || gp + 4 < p0 + np) ? row[4] : __ushort_as_half(0);
            const __half h5 = gp + 5 < max_pos && (!zero_pad || gp + 5 < p0 + np) ? row[5] : __ushort_as_half(0);
            const __half h6 = gp + 6 < max_pos && (!zero_pad || gp + 6 < p0 + np) ? row[6] : __ushort_as_half(0);
            const __half h7 = gp + 7 < max_pos && (!zero_pad || gp + 7 < p0 + np) ? row[7] : __ushort_as_half(0);
            t.v[i] = make_uint4(attn_pack2(h0, h1), attn_pack2(h2, h3), attn_pack2(h4, h5), attn_pack2(h6, h7));
        }
    }
}
__device__ __forceinline__ void atn_tile_store(__half * __restrict__ kv, const AtnFastTile & t, int tid) {
    const int g = tid >> 4, l = tid & 15;
    const int po = l * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = g * 8 + i;
        const int mask = (d & 15) << 1;
        __half * base = kv + (size_t) d * ATN_SV_LD;
        const int w0 = (po >> 1) ^ mask;
        const int w1 = ((po + 4) >> 1) ^ mask;
        *reinterpret_cast<uint2 *>(base + (w0 << 1)) = make_uint2(t.v[i].x, t.v[i].y);
        *reinterpret_cast<uint2 *>(base + (w1 << 1)) = make_uint2(t.v[i].z, t.v[i].w);
    }
}

// Gather tile: 32 packed half-pairs a thread (8 dims x 4 column words), loaded coalesced by walking each dim
// row's ascending id list across the 16 lanes of a half-warp (lane l takes column words l + 16k).
struct AtnGatherTile {
    unsigned w[8][4];
};
__device__ __forceinline__ void atn_gtile_load(AtnGatherTile & t, const __half * __restrict__ src, int dchunk,
                                               int max_pos, const int (&cola)[8], int np, bool zero_pad, int tid) {
    const int g = tid >> 4, l = tid & 15;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = g * 8 + i;
        const __half * row = src + (size_t) (dchunk + d) * max_pos;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c0 = 2 * (l + 16 * k), c1 = c0 + 1;
            const __half lo = zero_pad && c0 >= np ? __ushort_as_half(0) : row[cola[2 * k]];
            const __half hi = zero_pad && c1 >= np ? __ushort_as_half(0) : row[cola[2 * k + 1]];
            t.w[i][k] = attn_pack2(lo, hi);
        }
    }
}
__device__ __forceinline__ void atn_gtile_store(__half * __restrict__ kv, const AtnGatherTile & t, int tid) {
    const int g = tid >> 4, l = tid & 15;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = g * 8 + i;
        const int mask = (d & 15) << 1;
        unsigned * base = reinterpret_cast<unsigned *>(kv + (size_t) d * ATN_SV_LD);
#pragma unroll
        for (int k = 0; k < 4; ++k) base[(l + 16 * k) ^ mask] = t.w[i][k];
    }
}

// Dense body: block (split, tok_base) covers NT = 16/NH consecutive tokens (NH heads each, 16 A rows).  Rows
// r = tl*NH + h; every row's arithmetic is the reference body's for its token's split (same k4 order, same
// softmax loops, same hi/lo splits).
template <int NH>
__device__ __forceinline__ void atn_dense_body(
        const float * __restrict__ q, int qld, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, int n_tok, int ndlim,
        float * __restrict__ part, float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out,
        int old, int tok_base, AttnFastSmem & s) {
    constexpr int NT = 16 / NH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x;
    const int p0 = spl * ATN_NT_POS;
    int npvA = 0, npvB = 0;
    {
        const int tok = tok_base;
        if (tok < ndlim) {
            const int valid = min(pos0 + tok + 1, n_pos);
            npvA = max(0, min(ATN_NT_POS, valid - p0));
        }
        if (NT == 2) {
            const int tok1 = tok_base + 1;
            if (tok1 < ndlim) {
                const int valid = min(pos0 + tok1 + 1, n_pos);
                npvB = max(0, min(ATN_NT_POS, valid - p0));
            }
        }
    }
    const int npmax = NT == 2 ? max(npvA, npvB) : npvA;

    if (npmax <= 0) {
        if (nsplit > 1) {
            if (tid < NH * NT) {
                const int r = tid, tl = (NH == 16) ? 0 : (r >> 3), h = (NH == 16) ? r : (r & 7);
                const int tok = tok_base + tl;
                if (tok < ndlim) {
                    const size_t k = ((size_t) tok * nsplit + spl) * NH + h;
                    pm[k] = -INFINITY;
                    pl[k] = 0.0f;
                }
            }
        }
        return;
    }

    unsigned char * region = s.region;
    __half * qh = reinterpret_cast<__half *>(region);
    __half * ql = qh + 16 * ATN_SQ_LD;
    __half * kv = s.kv;
    float * score = reinterpret_cast<float *>(region);
    __half * ph = reinterpret_cast<__half *>(region);
    __half * pl_s = ph + 16 * ATN_SP_LD;
    float * ls = reinterpret_cast<float *>(region + 9216);

    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = (quad >> 1) * 8 + rl;
    const int bc = (quad & 1) * 8 + rl;
    const int wpos = warp * 16;

    // K stage 0 loaded into registers, then q staged while it is in flight.
    AtnFastTile tk;
    atn_tile_load(tk, kc, 0, p0, npmax, max_pos, false, tid);
    {
        const int d = (tid & 63) * 4;
        const int rbase = tid >> 6;   // 0..3; 4 iterations cover 16 rows
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = rbase + 4 * j;
            const int tl = (NH == 16) ? 0 : (r >> 3);
            const int h = (NH == 16) ? r : (r & 7);
            const int tok = tok_base + tl;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tok < ndlim) {
                x = *reinterpret_cast<const float4 *>(q + (size_t) tok * qld + h * CHONK_ATTN_HDIM + d);
            }
            __half hi[4], lo[4];
            const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                hi[e] = __float2half_rn(xv[e]);
                lo[e] = __float2half_rn(xv[e] - __half2float(hi[e]));
            }
            *reinterpret_cast<uint2 *>(atn_qptr(qh, r, d)) =
                    make_uint2(attn_pack2(hi[0], hi[1]), attn_pack2(hi[2], hi[3]));
            *reinterpret_cast<uint2 *>(atn_qptr(ql, r, d)) =
                    make_uint2(attn_pack2(lo[0], lo[1]), attn_pack2(lo[2], lo[3]));
        }
    }
    atn_tile_store(kv, tk, tid);
    __syncthreads();

    // Score pass: two 128-dim stages, k4 order 0..31 in each (the reference order 0..63).
    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < npmax;
#pragma unroll 1
    for (int st = 0; st < 2; ++st) {
        const int dchunk = st * 128;
        if (st == 0) atn_tile_load(tk, kc, 128, p0, npmax, max_pos, false, tid);
        if (active) {
            const int col = wpos + bc;
            for (int k4 = 0; k4 < 32; ++k4) {
                const int kl = 4 * k4;
                unsigned a0, a1, a0l, a1l;
                attn_ld4(atn_qptr(qh, hd_a, dchunk + kl), a0, a1);
                attn_ld4(atn_qptr(ql, hd_a, dchunk + kl), a0l, a1l);
                const unsigned b0 = attn_pack2(atn_kv_ld(kv, kl, col), atn_kv_ld(kv, kl + 1, col));
                const unsigned b1 = attn_pack2(atn_kv_ld(kv, kl + 2, col), atn_kv_ld(kv, kl + 3, col));
                attn_mma884(sc, a0, a1, b0, b1);
                attn_mma884(sc, a0l, a1l, b0, b1);
            }
        }
        __syncthreads();
        if (st == 0) {
            atn_tile_store(kv, tk, tid);
            __syncthreads();
        }
    }

    // Scatter scores (1/16 scale) over the now-free q region; positions past a row's np are -inf.
    if (active) {
        const int hd0 = (quad >> 1) * 8 + r0;
        const int npr = (NH == 16) ? npvA : (hd0 >= 8 ? npvB : npvA);
        const int po0 = wpos + (quad & 1) * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        float * s0 = score + hd0 * ATN_SS_LD;
        float * s1 = score + (hd0 + 2) * ATN_SS_LD;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
            s0[po] = po < npr ? sc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
            s1[po] = po < npr ? sc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
        }
    }

    // V stage 0 issued into registers before softmax; the barrier makes the scatter visible and frees kv.
    AtnFastTile tv;
    atn_tile_load(tv, vc, 0, p0, npmax, max_pos, true, tid);
    __syncthreads();

    // Softmax: one row a half-warp, 16 threads x up to 8 positions.  Reads the whole row into sv[] first, so
    // after the barrier the probability buffers can reuse the score region.
    float sv[8];
    float mx = -INFINITY;
    const int row = tid >> 4, slot = tid & 15;
    const int npr = (NH == 16) ? npvA : (row >= 8 ? npvB : npvA);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = slot + 16 * k;
        if (i < npr) {
            const float v = score[row * ATN_SS_LD + i];
            sv[k] = v;
            mx = fmaxf(mx, v);
        }
    }
    __syncthreads();
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = slot + 16 * k;
        if (i < npr) {
            const float e = expf(sv[k] - mx);
            sv[k] = e;
            sum += e;
        }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = slot + 16 * k;
        __half hi = __ushort_as_half(0), lo = __ushort_as_half(0);
        if (i < npr) {
            const float e = sv[k];
            hi = __float2half_rn(e);
            lo = __float2half_rn(e - __half2float(hi));
        }
        ph[row * ATN_SP_LD + i] = hi;
        pl_s[row * ATN_SP_LD + i] = lo;
    }
    if (slot == 0) {
        ls[row] = sum;
        if (nsplit > 1) {
            const int tl = (NH == 16) ? 0 : (row >= 8 ? 1 : 0);
            const int tok = tok_base + tl;
            const int h = (NH == 16) ? row : (row & 7);
            if (tok < ndlim) {
                const size_t k = ((size_t) tok * nsplit + spl) * NH + h;
                pm[k] = mx;
                pl[k] = sum;
            }
        }
    }

    // Store V stage 0 into kv; the barrier makes the probabilities (which overlay score) visible too.
    atn_tile_store(kv, tv, tid);
    __syncthreads();

    // PV pass: warp w owns dim groups w (stage 0) and 8+w (stage 1) of all 16 rows.  Same k4 order, hi then lo.
    float acc[2][8];
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st == 0) atn_tile_load(tv, vc, 128, p0, npmax, max_pos, true, tid);
        float (&a)[8] = acc[st];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        const __half * aph = ph + hd_a * ATN_SP_LD;
        const __half * apl = pl_s + hd_a * ATN_SP_LD;
        const int nk4 = (npmax + 3) / 4;
        for (int k4 = 0; k4 < nk4; ++k4) {
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn_ld4(aph + 4 * k4, a0, a1);
            attn_ld4(apl + 4 * k4, a0l, a1l);
            // atn_kvptr was swizzled for col 0; the k4 position advances word by 1, so recompute via the
            // swizzled address of 4*k4.  (dk4 word step stays contiguous inside the row.)
            attn_ld4(atn_kvptr(kv, warp * 16 + bc, 4 * k4), b0, b1);
            attn_mma884(a, a0, a1, b0, b1);
            attn_mma884(a, a0l, a1l, b0, b1);
        }
        __syncthreads();
        if (st == 0) {
            atn_tile_store(kv, tv, tid);
            __syncthreads();
        }
    }

    // Output staging over the free kv region: 16 rows x (256+8) floats, then contiguous float4 stores.
    float * so = reinterpret_cast<float *>(kv);
    const int hd0 = (quad >> 1) * 8 + r0;
    const int dm0 = (quad & 1) * 8 + cb;
    const int off[4] = {0, 1, 4, 5};
    const float inv0 = nsplit == 1 ? 1.0f / ls[hd0] : 1.0f;
    const float inv1 = nsplit == 1 ? 1.0f / ls[hd0 + 2] : 1.0f;
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        float * o0 = so + hd0 * (CHONK_ATTN_HDIM + 8) + st * 128 + warp * 16 + dm0;
        float * o1 = so + (hd0 + 2) * (CHONK_ATTN_HDIM + 8) + st * 128 + warp * 16 + dm0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o0[off[j]] = acc[st][off[j]] * inv0;
            o1[off[j]] = acc[st][off[j] + 2] * inv1;
        }
    }
    __syncthreads();
    for (int e = tid; e < 16 * CHONK_ATTN_HDIM / 4; e += ATTN_MMA_THREADS) {
        const int r = e >> 6, d = (e & 63) * 4;
        const int tl = (NH == 16) ? 0 : (r >> 3);
        const int h = (NH == 16) ? r : (r & 7);
        const int tok = tok_base + tl;
        if (tok >= ndlim) continue;
        float * dst = nsplit == 1
                              ? out + (size_t) tok * old + h * CHONK_ATTN_HDIM
                              : part + (((size_t) tok * nsplit + spl) * NH + h) * CHONK_ATTN_HDIM;
        *reinterpret_cast<float4 *>(dst + d) =
                *reinterpret_cast<const float4 *>(so + r * (CHONK_ATTN_HDIM + 8) + d);
    }
}

// Gather body: one token, NH heads (rows 0..NH-1).  HP=false keeps the reference 16-row layout with dead rows
// zero (bit-identical); HP=true (NH=8 only) packs q_hi/q_lo into rows 0..7 / 8..15 and p_hi/p_lo likewise, so one
// HMMA covers all 8 heads' hi and lo against the same KV tile (one mma per k4 instead of two).
template <int NH, bool HP>
__device__ __forceinline__ void atn_gather_body(
        const float * __restrict__ q, int qld, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int max_pos, const int * __restrict__ ids, int n_ids, int nsplit,
        float * __restrict__ part, float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out,
        int old, int tok, AttnFastSmem & s) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x;
    const int p0 = spl * ATN_NT_POS;
    const int np = min(ATN_NT_POS, n_ids - p0);
    if (np <= 0) {
        if (nsplit > 1 && tid < NH) {
            const size_t k = ((size_t) tok * nsplit + spl) * NH + tid;
            pm[k] = -INFINITY;
            pl[k] = 0.0f;
        }
        return;
    }

    unsigned char * region = s.region;
    __half * qa = reinterpret_cast<__half *>(region);               // hi array (rows 0..NH-1) or packed 16 rows
    __half * qb = qa + 16 * ATN_SQ_LD;                              // lo array (bit-identical mode; rows 0..NH-1)
    __half * kv = s.kv;
    float * score = reinterpret_cast<float *>(region);
    __half * ph = reinterpret_cast<__half *>(region);
    __half * pl_s = ph + 16 * ATN_SP_LD;
    float * ls = reinterpret_cast<float *>(region + 9216);

    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = (quad >> 1) * 8 + rl;
    const int bc = (quad & 1) * 8 + rl;
    const int wpos = warp * 16;

    // q staging: NH heads x 256 dims, QV = NH/4 float4s a thread (head = tid/64 + 4*j, dim = (tid&63)*4).
    {
        const int d = (tid & 63) * 4;
        constexpr int QV = NH / 4;
#pragma unroll
        for (int j = 0; j < QV; ++j) {
            const int h = (tid >> 6) + 4 * j;
            const float4 x = *reinterpret_cast<const float4 *>(q + (size_t) tok * qld + h * CHONK_ATTN_HDIM + d);
            __half hi[4], lo[4];
            const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                hi[e] = __float2half_rn(xv[e]);
                lo[e] = __float2half_rn(xv[e] - __half2float(hi[e]));
            }
            if (HP) {
                *reinterpret_cast<uint2 *>(atn_qptr(qa, h, d)) =
                        make_uint2(attn_pack2(hi[0], hi[1]), attn_pack2(hi[2], hi[3]));
                *reinterpret_cast<uint2 *>(atn_qptr(qa, h + 8, d)) =
                        make_uint2(attn_pack2(lo[0], lo[1]), attn_pack2(lo[2], lo[3]));
            } else {
                *reinterpret_cast<uint2 *>(atn_qptr(qa, h, d)) =
                        make_uint2(attn_pack2(hi[0], hi[1]), attn_pack2(hi[2], hi[3]));
                *reinterpret_cast<uint2 *>(atn_qptr(qb, h, d)) =
                        make_uint2(attn_pack2(lo[0], lo[1]), attn_pack2(lo[2], lo[3]));
            }
        }
    }

    // The thread's eight kept columns: column words l+16k, halves 2*word and 2*word+1.
    const int l16 = tid & 15;
    const int * idrow = ids + (size_t) tok * n_ids;
    int cola[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c0 = p0 + 2 * (l16 + 16 * k), c1 = c0 + 1;
        cola[2 * k] = idrow[c0 < n_ids ? c0 : n_ids - 1];
        cola[2 * k + 1] = idrow[c1 < n_ids ? c1 : n_ids - 1];
    }

    // K stage 0, then score pass over the two dim stages.
    AtnGatherTile tk;
    atn_gtile_load(tk, kc, 0, max_pos, cola, np, false, tid);
    atn_gtile_store(kv, tk, tid);
    __syncthreads();

    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < np;
#pragma unroll 1
    for (int st = 0; st < 2; ++st) {
        const int dchunk = st * 128;
        if (st == 0) atn_gtile_load(tk, kc, 128, max_pos, cola, np, false, tid);
        if (active) {
            const int col = wpos + bc;
            if (HP) {
                for (int k4 = 0; k4 < 32; ++k4) {
                    const int kl = 4 * k4;
                    unsigned a0, a1;
                    attn_ld4(atn_qptr(qa, hd_a, dchunk + kl), a0, a1);
                    const unsigned b0 = attn_pack2(atn_kv_ld(kv, kl, col), atn_kv_ld(kv, kl + 1, col));
                    const unsigned b1 = attn_pack2(atn_kv_ld(kv, kl + 2, col), atn_kv_ld(kv, kl + 3, col));
                    attn_mma884(sc, a0, a1, b0, b1);
                }
            } else {
                const bool live = NH == 16 || (quad >> 1) == 0;
                for (int k4 = 0; k4 < 32; ++k4) {
                    const int kl = 4 * k4;
                    unsigned a0 = 0, a1 = 0, a0l = 0, a1l = 0;
                    if (live) {
                        attn_ld4(atn_qptr(qa, hd_a, dchunk + kl), a0, a1);
                        attn_ld4(atn_qptr(qb, hd_a, dchunk + kl), a0l, a1l);
                    }
                    const unsigned b0 = attn_pack2(atn_kv_ld(kv, kl, col), atn_kv_ld(kv, kl + 1, col));
                    const unsigned b1 = attn_pack2(atn_kv_ld(kv, kl + 2, col), atn_kv_ld(kv, kl + 3, col));
                    attn_mma884(sc, a0, a1, b0, b1);
                    attn_mma884(sc, a0l, a1l, b0, b1);
                }
            }
        }
        __syncthreads();
        if (st == 0) {
            atn_gtile_store(kv, tk, tid);
            __syncthreads();
        }
    }

    // Scatter scores over the now-free q region.
    if (active) {
        const int po0 = wpos + (quad & 1) * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        if (HP) {
            float csc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) csc[j] = sc[j] + __shfl_xor_sync(0xffffffffu, sc[j], 8);
            if ((quad >> 1) == 0) {
                const int hd0 = r0;
                float * s0 = score + hd0 * ATN_SS_LD;
                float * s1 = score + (hd0 + 2) * ATN_SS_LD;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int po = po0 + off[j];
                    s0[po] = po < np ? csc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
                    s1[po] = po < np ? csc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
                }
            }
        } else {
            const int hd0 = (quad >> 1) * 8 + r0;
            if (hd0 < NH) {
                float * s0 = score + hd0 * ATN_SS_LD;
                float * s1 = score + (hd0 + 2) * ATN_SS_LD;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int po = po0 + off[j];
                    s0[po] = po < np ? sc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
                    s1[po] = po < np ? sc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
                }
            }
        }
    }

    // V stage 0 issued before softmax.
    AtnGatherTile tv;
    atn_gtile_load(tv, vc, 0, max_pos, cola, np, true, tid);
    __syncthreads();

    // Softmax: NH rows (8 or 16), 16 threads a row.  All threads hit the overlay barrier.
    const int row = tid >> 4, slot = tid & 15;
    const bool live_row = row < NH;
    float sv[8];
    float mx = -INFINITY;
    if (live_row) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = slot + 16 * k;
            if (i < np) {
                const float v = score[row * ATN_SS_LD + i];
                sv[k] = v;
                mx = fmaxf(mx, v);
            }
        }
    }
    __syncthreads();
    if (live_row) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = slot + 16 * k;
            if (i < np) {
                const float e = expf(sv[k] - mx);
                sv[k] = e;
                sum += e;
            }
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
        const int h = row;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = slot + 16 * k;
            __half hi = __ushort_as_half(0), lo = __ushort_as_half(0);
            if (i < np) {
                const float e = sv[k];
                hi = __float2half_rn(e);
                lo = __float2half_rn(e - __half2float(hi));
            }
            if (HP) {
                ph[h * ATN_SP_LD + i] = hi;
                ph[(h + 8) * ATN_SP_LD + i] = lo;
            } else {
                ph[h * ATN_SP_LD + i] = hi;
                pl_s[h * ATN_SP_LD + i] = lo;
            }
        }
        if (slot == 0) {
            ls[h] = sum;
            if (nsplit > 1) {
                const size_t k = ((size_t) tok * nsplit + spl) * NH + h;
                pm[k] = mx;
                pl[k] = sum;
            }
        }
    }

    atn_gtile_store(kv, tv, tid);
    __syncthreads();

    // PV pass: two 128-dim stages; warp w owns 16 dims of each stage.
    float acc[2][8];
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st == 0) atn_gtile_load(tv, vc, 128, max_pos, cola, np, true, tid);
        float (&a)[8] = acc[st];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        const int nk4 = (np + 3) / 4;
        if (HP) {
            const __half * ap = ph + hd_a * ATN_SP_LD;
            for (int k4 = 0; k4 < nk4; ++k4) {
                unsigned a0, a1, b0, b1;
                attn_ld4(ap + 4 * k4, a0, a1);
                attn_ld4(atn_kvptr(kv, warp * 16 + bc, 4 * k4), b0, b1);
                attn_mma884(a, a0, a1, b0, b1);
            }
        } else {
            const __half * aph = ph + hd_a * ATN_SP_LD;
            const __half * apl = pl_s + hd_a * ATN_SP_LD;
            const bool live = NH == 16 || (quad >> 1) == 0;
            for (int k4 = 0; k4 < nk4; ++k4) {
                unsigned a0 = 0, a1 = 0, a0l = 0, a1l = 0, b0, b1;
                if (live) {
                    attn_ld4(aph + 4 * k4, a0, a1);
                    attn_ld4(apl + 4 * k4, a0l, a1l);
                }
                attn_ld4(atn_kvptr(kv, warp * 16 + bc, 4 * k4), b0, b1);
                attn_mma884(a, a0, a1, b0, b1);
                attn_mma884(a, a0l, a1l, b0, b1);
            }
        }
        __syncthreads();
        if (st == 0) {
            atn_gtile_store(kv, tv, tid);
            __syncthreads();
        }
    }

    // Output staging over the free kv region; rows are the NH heads (HP combines hi+lo row halves by lane xor 8).
    float * so = reinterpret_cast<float *>(kv);
    const int off[4] = {0, 1, 4, 5};
    if (HP) {
        const int hd0 = r0, dm0 = (quad & 1) * 8 + cb;
        const float inv0 = ((quad >> 1) == 0 && nsplit == 1) ? 1.0f / ls[hd0] : 1.0f;
        const float inv1 = ((quad >> 1) == 0 && nsplit == 1) ? 1.0f / ls[hd0 + 2] : 1.0f;
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            float cv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) cv[j] = acc[st][j] + __shfl_xor_sync(0xffffffffu, acc[st][j], 8);
            if ((quad >> 1) == 0) {
                float * o0 = so + hd0 * (CHONK_ATTN_HDIM + 8) + st * 128 + warp * 16 + dm0;
                float * o1 = so + (hd0 + 2) * (CHONK_ATTN_HDIM + 8) + st * 128 + warp * 16 + dm0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o0[off[j]] = cv[off[j]] * inv0;
                    o1[off[j]] = cv[off[j] + 2] * inv1;
                }
            }
        }
    } else {
        const int hd0 = (quad >> 1) * 8 + r0;
        if (hd0 < NH) {
            const int dm0 = (quad & 1) * 8 + cb;
            const float inv0 = nsplit == 1 ? 1.0f / ls[hd0] : 1.0f;
            const float inv1 = nsplit == 1 ? 1.0f / ls[hd0 + 2] : 1.0f;
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                float * o0 = so + hd0 * (CHONK_ATTN_HDIM + 8) + st * 128 + warp * 16 + dm0;
                float * o1 = so + (hd0 + 2) * (CHONK_ATTN_HDIM + 8) + st * 128 + warp * 16 + dm0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o0[off[j]] = acc[st][off[j]] * inv0;
                    o1[off[j]] = acc[st][off[j] + 2] * inv1;
                }
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < NH * CHONK_ATTN_HDIM / 4; e += ATTN_MMA_THREADS) {
        const int h = e >> 6, d = (e & 63) * 4;
        float * dst = nsplit == 1
                              ? out + (size_t) tok * old + h * CHONK_ATTN_HDIM
                              : part + (((size_t) tok * nsplit + spl) * NH + h) * CHONK_ATTN_HDIM;
        *reinterpret_cast<float4 *>(dst + d) =
                *reinterpret_cast<const float4 *>(so + h * (CHONK_ATTN_HDIM + 8) + d);
    }
}

// Kernel entry points.  Pure dense and pure gather instantiate without the other body; the mixed kernel covers
// a chunk group that straddles CHONK_ATTN_MAXPOS (dense pairs first, then gather tokens).
template <int NH>
__global__ __launch_bounds__(ATTN_MMA_THREADS, 2) void chonk_attn_chunk_dense_kernel(
        const float * __restrict__ q, int qld, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, int n_tok, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out, int old) {
    extern __shared__ __align__(16) char smem_raw[];
    constexpr int NT = 16 / NH;
    atn_dense_body<NH>(q, qld, kc, vc, pos0, n_pos, max_pos, nsplit, n_tok, n_tok, part, pm, pl, out, old,
                       blockIdx.y * NT, *reinterpret_cast<AttnFastSmem *>(smem_raw));
}

template <int NH, bool HP>
__global__ __launch_bounds__(ATTN_MMA_THREADS, 2) void chonk_attn_chunk_gather_kernel(
        const float * __restrict__ q, int qld, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int max_pos, const int * __restrict__ ids, int n_ids, int nsplit, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out, int old) {
    extern __shared__ __align__(16) char smem_raw[];
    atn_gather_body<NH, HP>(q, qld, kc, vc, max_pos, ids, n_ids, nsplit, part, pm, pl, out, old, blockIdx.y,
                            *reinterpret_cast<AttnFastSmem *>(smem_raw));
}

template <int NH, bool HP>
__global__ __launch_bounds__(ATTN_MMA_THREADS, 2) void chonk_attn_chunk_mixed_kernel(
        const float * __restrict__ q, int qld, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, int n_tok, int n_dense, const int * __restrict__ ids,
        int n_ids, float * __restrict__ part, float * __restrict__ pm, float * __restrict__ pl,
        float * __restrict__ out, int old) {
    extern __shared__ __align__(16) char smem_raw[];
    AttnFastSmem & s = *reinterpret_cast<AttnFastSmem *>(smem_raw);
    constexpr int NT = 16 / NH;
    const int dense_blocks = (n_dense + NT - 1) / NT;
    if (blockIdx.y < dense_blocks) {
        atn_dense_body<NH>(q, qld, kc, vc, pos0, n_pos, max_pos, nsplit, n_tok, n_dense, part, pm, pl, out, old,
                           blockIdx.y * NT, s);
    } else {
        atn_gather_body<NH, HP>(q, qld, kc, vc, max_pos, ids, n_ids, nsplit, part, pm, pl, out, old,
                                n_dense + (blockIdx.y - dense_blocks), s);
    }
}

// Fold over NH heads and a compact split workspace: the reference fold's arithmetic, split by split.
template <int NH>
__global__ __launch_bounds__(64, 2) void chonk_attn_chunk_fold_kernel(
        const float * __restrict__ part, const float * __restrict__ pm, const float * __restrict__ pl, int nsplit,
        float * __restrict__ out, int old) {
    const int h = blockIdx.x, tok = blockIdx.y, d0 = threadIdx.x * 4;
    const int last = nsplit - 1;
    float4 ps[ATTN_MMA_MAXSPLIT];
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        ps[sp] = sp < nsplit ? *reinterpret_cast<const float4 *>(
                                       part + (((size_t) tok * nsplit + s) * NH + h) * CHONK_ATTN_HDIM + d0)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float mx = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        mx = sp < nsplit ? fmaxf(mx, pm[((size_t) tok * nsplit + s) * NH + h]) : mx;
    }
    float w[ATTN_MMA_MAXSPLIT], lsum = 0.0f;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        const size_t k = ((size_t) tok * nsplit + s) * NH + h;
        w[sp] = sp < nsplit ? expf(pm[k] - mx) : 0.0f;
        lsum += w[sp] * pl[k];
    }
    const float invl = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const float ww = w[sp] * invl;
        const float4 v = ww == 0.0f ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : ps[sp];
        acc.x += ww * v.x;
        acc.y += ww * v.y;
        acc.z += ww * v.z;
        acc.w += ww * v.w;
    }
    *reinterpret_cast<float4 *>(out + (size_t) tok * old + h * CHONK_ATTN_HDIM + d0) = acc;
}

inline size_t chonk_attn_chunk_heads_workspace(int n_tok, int nsplit, int nhead) {
    return (size_t) n_tok * nsplit * ((size_t) nhead * CHONK_ATTN_HDIM + 2 * (size_t) nhead) * sizeof(float);
}

inline cudaError_t chonk_attn_chunk_heads_init() {
    const int e1 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_dense_kernel<8>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    const int e2 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_dense_kernel<16>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    const int e3 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_gather_kernel<8, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    const int e4 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_gather_kernel<8, true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    const int e5 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_gather_kernel<16, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    const int e6 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_mixed_kernel<8, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    const int e7 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_mixed_kernel<8, true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    const int e8 = cudaFuncSetAttribute((const void *) chonk_attn_chunk_mixed_kernel<16, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATN_FAST_SMEM);
    if (e1 || e2 || e3 || e4 || e5 || e6 || e7 || e8) return (cudaError_t) (e1 ? e1 : e2 ? e2 : e3 ? e3 : e4 ? e4
                                                                             : e5 ? e5 : e6 ? e6 : e7 ? e7 : e8);
    return cudaSuccess;
}

// Internal entry point with the gather hi/lo packing chosen explicitly (tests exercise both modes).
inline void chonk_attn_chunk_heads_mode(
        const float * q, int qld, int head0, const __half * kc, const __half * vc, int pos0, int n_pos,
        int max_pos, int n_tok, int n_dense, const int * ids, int n_ids, int nhead, float * out, int old,
        float * ws, bool hp, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || pos0 < 0 || max_pos <= 0 || n_dense < 0 || n_dense > n_tok || pos0 + n_tok > max_pos) return;
    if (n_dense > 0 && (n_pos <= 0 || n_pos > max_pos || n_pos > CHONK_ATTN_MAXPOS)) return;
    if (n_dense < n_tok && (ids == nullptr || n_ids <= 0 || n_ids > CHONK_ATTN_MAXPOS || n_ids > max_pos)) return;
    if (nhead != 8 && nhead != 16) {
        chonk_attn_chunk(q, kc, vc, pos0, n_pos, max_pos, n_tok, n_dense, ids, n_ids, out, ws, stream);
        return;
    }
    static const cudaError_t init = chonk_attn_chunk_heads_init();
    if (init != cudaSuccess) return;
    const int nsplit = chonk_attn_chunk_splits(pos0, n_pos, n_dense, n_ids);
    const float * qp = q + (size_t) head0 * CHONK_ATTN_HDIM;
    float * outp = out + (size_t) head0 * CHONK_ATTN_HDIM;
    float * part = ws;
    float * pm = ws + (size_t) n_tok * nsplit * nhead * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) n_tok * nsplit * nhead;
    const bool use_hp = hp && nhead == 8;
    if (n_dense == n_tok) {
        if (nhead == 8) {
            const int ny = (n_tok + 1) / 2;
            chonk_attn_chunk_dense_kernel<8><<<dim3(nsplit, ny), ATTN_MMA_THREADS, ATN_FAST_SMEM, stream>>>(
                    qp, qld, kc, vc, pos0, n_pos, max_pos, nsplit, n_tok, part, pm, pl, outp, old);
        } else {
            chonk_attn_chunk_dense_kernel<16><<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATN_FAST_SMEM, stream>>>(
                    qp, qld, kc, vc, pos0, n_pos, max_pos, nsplit, n_tok, part, pm, pl, outp, old);
        }
    } else if (n_dense == 0) {
        if (nhead == 8) {
            if (use_hp)
                chonk_attn_chunk_gather_kernel<8, true><<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATN_FAST_SMEM,
                                                                 stream>>>(qp, qld, kc, vc, max_pos, ids, n_ids,
                                                                           nsplit, part, pm, pl, outp, old);
            else
                chonk_attn_chunk_gather_kernel<8, false><<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATN_FAST_SMEM,
                                                                  stream>>>(qp, qld, kc, vc, max_pos, ids, n_ids,
                                                                            nsplit, part, pm, pl, outp, old);
        } else {
            chonk_attn_chunk_gather_kernel<16, false><<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATN_FAST_SMEM,
                                                               stream>>>(qp, qld, kc, vc, max_pos, ids, n_ids,
                                                                         nsplit, part, pm, pl, outp, old);
        }
    } else {
        const int NT = nhead == 8 ? 2 : 1;
        const int ny = (n_dense + NT - 1) / NT + (n_tok - n_dense);
        if (nhead == 8) {
            if (use_hp)
                chonk_attn_chunk_mixed_kernel<8, true><<<dim3(nsplit, ny), ATTN_MMA_THREADS, ATN_FAST_SMEM, stream>>>(
                        qp, qld, kc, vc, pos0, n_pos, max_pos, nsplit, n_tok, n_dense, ids, n_ids, part, pm, pl,
                        outp, old);
            else
                chonk_attn_chunk_mixed_kernel<8, false><<<dim3(nsplit, ny), ATTN_MMA_THREADS, ATN_FAST_SMEM,
                                                                 stream>>>(qp, qld, kc, vc, pos0, n_pos, max_pos,
                                                                           nsplit, n_tok, n_dense, ids, n_ids, part, pm,
                                                                           pl, outp, old);
        } else {
            chonk_attn_chunk_mixed_kernel<16, false><<<dim3(nsplit, ny), ATTN_MMA_THREADS, ATN_FAST_SMEM, stream>>>(
                    qp, qld, kc, vc, pos0, n_pos, max_pos, nsplit, n_tok, n_dense, ids, n_ids, part, pm, pl, outp,
                    old);
        }
    }
    if (nsplit > 1) {
        if (nhead == 8)
            chonk_attn_chunk_fold_kernel<8><<<dim3(8, n_tok), 64, 0, stream>>>(part, pm, pl, nsplit, outp, old);
        else
            chonk_attn_chunk_fold_kernel<16><<<dim3(16, n_tok), 64, 0, stream>>>(part, pm, pl, nsplit, outp, old);
    }
}

// Default production entry point: head0/nhead slice of a 16-head query/output row layout.  The 8-head gather
// hi/lo packing is the same non-bit-identical fast-attention gate as decode's (CHONK_ATTN_MMA_FAST, default on;
// 0 selects the exact 8-head gather kernel, which the strict --check recipe turns off along with decode's).
inline void chonk_attn_chunk_heads(const float * q, int qld, int head0, const __half * kc, const __half * vc,
                                   int pos0, int n_pos, int max_pos, int n_tok, int n_dense, const int * ids,
                                   int n_ids, int nhead, float * out, int old, float * ws,
                                   cudaStream_t stream = nullptr) {
    chonk_attn_chunk_heads_mode(q, qld, head0, kc, vc, pos0, n_pos, max_pos, n_tok, n_dense, ids, n_ids, nhead, out,
                                old, ws, chonk_attn_mma_fast_on(), stream);
}

}  // namespace fnx
