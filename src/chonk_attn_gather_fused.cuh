// NemoChonk's DSA attention with the kept K/V rows read straight out of the paged f16 cache: the
// tensor-core attention of chonk_attn_mma.cuh with no gathered compact copy in front of it.
//
// The DSA path otherwise runs two kernels per attention layer.  chonk_attn_gather copies the n kept
// columns of K and V into a compact [dim][n] cache -- one block per kept id, 256 threads on 256 dim rows
// -- so every 2-byte element it needs costs a 32-byte sector of its own (the ids are spread over up to
// 8192 positions, so a sector serves at most 16 of them and usually a handful); chonk_attn_mma_compact
// then reads that copy back and attends over it.  The compact cache exists only to give the dense
// attention contiguous columns, so this variant drops it: the same tile staging fills shared memory with
// the cache columns the ids name, and every step downstream -- the fragment layout, the hi + lo split of
// q and of the softmax probabilities, the per-split softmax, the split fold and the one normalisation --
// is chonk_attn_mma.cuh's own code on the same shared-memory tile, so the answer is bit-identical to
// gather + chonk_attn_mma_compact, not merely close.
//
// The tile is the split's own ATTN_MMA_CH kept columns -- the same 128-column slice, warps and dim
// stages the dense path multiplies -- because that is what makes the folds identical; only where the
// halves come from changed.  So the staging is one round of the dense path's, reading the cache by the
// split's ids instead of a contiguous range of the compact cache.
//
// What that does not remove is the sector granularity of the first touch: a kept column still arrives as
// a 32-byte sector while this kernel uses 2 bytes of it, and a sector holds 16 consecutive cache
// positions, i.e. 16 different columns of the compact cache.  Each selected element is read exactly once
// here, though, and the row walk over ascending ids lets one sector serve every kept id in it, where
// chonk_attn_gather's one-block-per-id layout cannot share at all.  Measured with 2048 kept positions out
// of 2050 and out of 8192 (tools/chonk_attn_gather_test.cu): the layer's first touch is 2.0 MB and
// 8.0 MB against the gather's 32 MB, and the compact cache's write and re-read are gone.

#pragma once

#include <cstddef>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_attn_mma.cuh"

namespace fnx {

// The block's shared memory: the dense path's tile plus the kept positions it is about to stage.
struct AttnGatherSmem {
    AttnMmaSmem mma;
    int ids[ATTN_MMA_CH];
};
constexpr size_t ATTN_GATHER_SMEM = sizeof(AttnGatherSmem);

static_assert(ATTN_MMA_THREADS % ATTN_MMA_OCT == 0, "a thread keeps one 8-column group for all its rows");

// Stage a tile's rows from the cache by id: dims [dchunk, dchunk + ATTN_MMA_DK) x the block's np kept
// columns, s.kv[d][col], where tile column po + k is the cache column cols[k].
//
// cols is a thread's own eight columns: it stages ATTN_MMA_NPT rows of 8 halves, and because
// ATTN_MMA_THREADS is a multiple of ATTN_MMA_OCT the column group (tid & (ATTN_MMA_OCT - 1)) is the same
// for every one of them, so those ids are staged once per block (in AttnGatherSmem::ids) and kept in
// registers here.  Sixteen threads a row walk the split's ascending ids, so a 32-byte sector is picked up
// by every kept column inside it and the row costs that many sectors, not one per column.
//
// zero_pad clears the columns past np (the V tile: their probability is 0 and 0 * garbage is not 0).
__device__ __forceinline__ void attn_gather_tile_load(AttnTile & t, const __half * __restrict__ src, int dchunk,
                                                      int max_pos, const int (&cols)[8], int np, bool zero_pad,
                                                      int tid) {
#pragma unroll
    for (int i = 0; i < ATTN_MMA_NPT; ++i) {
        const int e = tid + i * ATTN_MMA_THREADS;
        const int d = e / ATTN_MMA_OCT;
        const __half * row = src + (size_t) (dchunk + d) * max_pos;
        unsigned pair[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = (tid & (ATTN_MMA_OCT - 1)) * 8 + 2 * k;   // column inside the tile
            const __half lo = zero_pad && p >= np ? __ushort_as_half(0) : row[cols[2 * k]];
            const __half hi = zero_pad && p + 1 >= np ? __ushort_as_half(0) : row[cols[2 * k + 1]];
            pair[k] = attn_pack2(lo, hi);
        }
        t.v[i] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
    }
}

// Commit a loaded tile: one 16-byte shared-memory row per element, exactly where the dense path puts it.
__device__ __forceinline__ void attn_gather_tile_store(AttnMmaSmem & s, const AttnTile & t, int tid) {
#pragma unroll
    for (int i = 0; i < ATTN_MMA_NPT; ++i) {
        const int e = tid + i * ATTN_MMA_THREADS;
        const int d = e / ATTN_MMA_OCT, po = (e % ATTN_MMA_OCT) * 8;
        *reinterpret_cast<uint4 *>(s.kv + d * ATTN_MMA_SV_LD + po) = t.v[i];
    }
}

// The body chonk_attn_mma_body runs, for a block that stages its K/V by id instead of reading a contiguous
// column range of a compact cache.  Kept in lock-step with it: the only edits are the two staging helpers
// (and the kept-column list they read), so the scores, the softmax halves, the PV accumulators, the split
// buffers and the fold are the dense path's arithmetic on the same values.  A token attends every kept
// position -- there is no causal mask left to apply, because the indexer already applied it.
__device__ __forceinline__ void chonk_attn_gather_body(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc, int max_pos,
        const int * __restrict__ ids, int n_pos, int nsplit, float * __restrict__ part, float * __restrict__ pm,
        float * __restrict__ pl, float * __restrict__ out, AttnGatherSmem & gs) {
    AttnMmaSmem & s = gs.mma;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x, tok = blockIdx.y;
    const int p0 = spl * ATTN_MMA_CH;
    const int np = min(ATTN_MMA_CH, n_pos - p0);
    const size_t slot = (size_t) tok * nsplit + spl;

    if (np <= 0) {
        // An empty split contributes nothing: l = 0 keeps the fold from reading its (unwritten) output.
        if (nsplit > 1 && tid < CHONK_ATTN_HEADS) {
            pm[slot * CHONK_ATTN_HEADS + tid] = -INFINITY;
            pl[slot * CHONK_ATTN_HEADS + tid] = 0.0f;
        }
        return;
    }

    // The quadrant and lane roles of the measured fragment layout.
    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = (quad >> 1) * 8 + rl;   // this lane's A row: a query head
    const int bc = (quad & 1) * 8 + rl;      // this lane's B column: a kept position (score) or a dim (PV)
    const int wpos = warp * 16;              // the warp's 16-position tile inside the split

    // q as f16 hi + lo for this token, a float4 of dims per thread.
    {
        const float * qg = q + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        for (int e = tid * 4; e < CHONK_ATTN_HEADS * CHONK_ATTN_HDIM; e += ATTN_MMA_THREADS * 4) {
            const float4 x = *reinterpret_cast<const float4 *>(qg + e);
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half hi = __float2half_rn(xv[j]);
                s.qh[h * ATTN_MMA_SQ_LD + d + j] = hi;
                s.ql[h * ATTN_MMA_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
            }
        }
    }

    // This split's kept positions, staged once (512 B) and then held as each thread's eight columns.  The
    // columns past np are never used arithmetically; they are clamped so the loader cannot read past the
    // list, which is what the dense path's `fast` bound did for it.
    for (int i = tid; i < ATTN_MMA_CH; i += ATTN_MMA_THREADS) {
        const int p = p0 + i;
        gs.ids[i] = ids[p < n_pos ? p : n_pos - 1];
    }
    __syncthreads();
    int cols[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        cols[k] = gs.ids[(tid & (ATTN_MMA_OCT - 1)) * 8 + k];
    }

    // Score pass: this warp's 16 positions x all 16 heads, over two dim stages.  A is q (head x 4 dims),
    // B is the cache (4 dims x 16 positions) -- native [dim][pos], so a lane's 4 k halves are 4 separate
    // halves of the tile, one per dim.
    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < np;
    constexpr int NST = CHONK_ATTN_HDIM / ATTN_MMA_DK;
    AttnTile tl;
    // The first tile is staged before the loop; inside it, the next tile's loads are issued ahead of the
    // multiplies and only committed to shared memory once every warp is done with the current one, so the
    // cache latency of a tile hides behind the HMMAs of its predecessor.
    attn_gather_tile_load(tl, kc, 0, max_pos, cols, np, false, tid);
    attn_gather_tile_store(s, tl, tid);
    __syncthreads();
    for (int i = 0; i < NST; ++i) {
        const int dchunk = i * ATTN_MMA_DK;
        if (i + 1 < NST) attn_gather_tile_load(tl, kc, dchunk + ATTN_MMA_DK, max_pos, cols, np, false, tid);
        if (active) {
            const __half * bp = s.kv + (wpos + bc);
            for (int k4 = 0; k4 < ATTN_MMA_DK / 4; ++k4) {
                const int kl = 4 * k4;
                unsigned a0, a1, a0l, a1l;
                attn_ld4(s.qh + hd_a * ATTN_MMA_SQ_LD + dchunk + kl, a0, a1);
                attn_ld4(s.ql + hd_a * ATTN_MMA_SQ_LD + dchunk + kl, a0l, a1l);
                const unsigned b0 = attn_pack2(bp[kl * ATTN_MMA_SV_LD], bp[(kl + 1) * ATTN_MMA_SV_LD]);
                const unsigned b1 = attn_pack2(bp[(kl + 2) * ATTN_MMA_SV_LD], bp[(kl + 3) * ATTN_MMA_SV_LD]);
                attn_mma884(sc, a0, a1, b0, b1);
                attn_mma884(sc, a0l, a1l, b0, b1);
            }
        }
        __syncthreads();
        if (i + 1 < NST) {
            attn_gather_tile_store(s, tl, tid);
            __syncthreads();
        }
    }

    // Scatter the scores (1/16 scale); positions past np are -inf so the softmax below drops them.
    __syncthreads();
    if (active) {
        const int hd0 = (quad >> 1) * 8 + r0;
        const int po0 = wpos + (quad & 1) * 8 + cb;
        float * s0 = s.score + hd0 * ATTN_MMA_SS_LD;
        float * s1 = s.score + (hd0 + 2) * ATTN_MMA_SS_LD;
        const int off[4] = {0, 1, 4, 5};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
            const float v0 = po < np ? sc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
            const float v1 = po < np ? sc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
            s0[po] = v0;
            s1[po] = v1;
        }
    }

    // Softmax per head over the split's positions: 16 threads (a half warp) per head, 8 positions each.
    // The probabilities are kept unnormalised (exp of score - max) and split into hi + lo halves there;
    // the sum travels with them so the fold divides once at the end.
    __syncthreads();
    {
        const int h = tid >> 4, slot16 = tid & 15;
        float mx = -INFINITY;
        for (int i = slot16; i < np; i += 16) mx = fmaxf(mx, s.score[h * ATTN_MMA_SS_LD + i]);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
        float sum = 0.0f;
        for (int i = slot16; i < np; i += 16) {
            const float e = expf(s.score[h * ATTN_MMA_SS_LD + i] - mx);
            s.score[h * ATTN_MMA_SS_LD + i] = e;
            sum += e;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
        for (int i = slot16; i < np; i += 16) {
            const float e = s.score[h * ATTN_MMA_SS_LD + i];
            const __half hi = __float2half_rn(e);
            s.ph[h * ATTN_MMA_SP_LD + i] = hi;
            s.pl[h * ATTN_MMA_SP_LD + i] = __float2half_rn(e - __half2float(hi));
        }
        // Positions past np get p = 0 so the PV pass can run whole 4-position groups (their v is 0 too).
        for (int i = np + slot16; i < ATTN_MMA_CH; i += 16) {
            s.ph[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
            s.pl[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
        }
        if (slot16 == 0) {
            s.m[h] = mx;
            s.l[h] = sum;
        }
    }

    // PV pass: warp w owns dim groups w (stage 0) and 8 + w (stage 1) of all 16 heads.  A is p
    // (head x 4 positions), B is v (4 positions x 16 dims), so both fragments are 4 adjacent halves.
    float acc[2][8];
    attn_gather_tile_load(tl, vc, 0, max_pos, cols, np, true, tid);
    attn_gather_tile_store(s, tl, tid);
    __syncthreads();
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st + 1 < 2) attn_gather_tile_load(tl, vc, (st + 1) * ATTN_MMA_DK, max_pos, cols, np, true, tid);
        float (&a)[8] = acc[st];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        const __half * aph = s.ph + hd_a * ATTN_MMA_SP_LD;
        const __half * apl = s.pl + hd_a * ATTN_MMA_SP_LD;
        const __half * bv = s.kv + (warp * 16 + bc) * ATTN_MMA_SV_LD;
        for (int k4 = 0; k4 < (np + 3) / 4; ++k4) {
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn_ld4(aph + 4 * k4, a0, a1);
            attn_ld4(apl + 4 * k4, a0l, a1l);
            attn_ld4(bv + 4 * k4, b0, b1);
            attn_mma884(a, a0, a1, b0, b1);
            attn_mma884(a, a0l, a1l, b0, b1);
        }
        __syncthreads();
        if (st + 1 < 2) {
            attn_gather_tile_store(s, tl, tid);
            __syncthreads();
        }
    }

    // The 16 x 256 output through the [head][dim] staging over the (now free) tile, so the global write is
    // contiguous; one split divides by its own sum right here.
    __syncthreads();
    {
        // The staging rows are padded by 8 floats: with a 256-float stride every head lands on the same
        // banks, and the lane's eight scattered writes would serialise.
        constexpr int SLD = CHONK_ATTN_HDIM + 8;
        float * so = reinterpret_cast<float *>(s.kv);
        const int hd0 = (quad >> 1) * 8 + r0;
        const int dm0 = (quad & 1) * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        const float inv0 = nsplit == 1 ? 1.0f / s.l[hd0] : 1.0f;
        const float inv1 = nsplit == 1 ? 1.0f / s.l[hd0 + 2] : 1.0f;
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            float * o0 = so + hd0 * SLD + st * ATTN_MMA_DK + warp * 16 + dm0;
            float * o1 = so + (hd0 + 2) * SLD + st * ATTN_MMA_DK + warp * 16 + dm0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[off[j]] = acc[st][off[j]] * inv0;
                o1[off[j]] = acc[st][off[j] + 2] * inv1;
            }
        }
        __syncthreads();
        float * dst = nsplit == 1 ? out + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM
                                 : part + slot * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        for (int e = tid; e < CHONK_ATTN_HEADS * CHONK_ATTN_HDIM / 4; e += ATTN_MMA_THREADS) {
            const int h = e >> 6, d = (e & 63) * 4;
            *reinterpret_cast<float4 *>(dst + h * CHONK_ATTN_HDIM + d) =
                    *reinterpret_cast<const float4 *>(so + h * SLD + d);
        }
        if (nsplit > 1 && tid < CHONK_ATTN_HEADS) {
            pm[slot * CHONK_ATTN_HEADS + tid] = s.m[tid];
            pl[slot * CHONK_ATTN_HEADS + tid] = s.l[tid];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Decode fast gather: the 8-head by-id kernel with a smaller position split (64 positions, 32 splits at the 2048
// kept columns), compact 8-head split workspace, the decode fold_f64, and the V tile's loads issued before the
// score pass so they overlap it.  The split width halves the per-CTA tile (128 dims x 72) so 32 splits x 2 dim
// groups run 64 CTAs on 80 SMs instead of 32; the 64-position kernel loads its by-id tiles with eight warps (the
// active warps run the score/PV fragments, the others share the scattered cache reads), which cuts the load
// latency hiding the tile behind the HMMAs; the arithmetic differs from the exact gather only in where the
// softmax split boundaries fall, so it is the decode fast path (CHONK_ATTN_MMA_FAST, default on) and the exact
// gather8 kernel above stays for CHONK_ATTN_MMA_FAST=0.
template <int CH> struct AttnGatherFastSmemT {
    static_assert(CH == 32 || CH == 64, "fast gather split width: 32 or 64 positions");
    static constexpr int SV_LD = CH + 8;
    __half qh[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ql[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ph[ATTN_MMA8_HEADS * SV_LD];
    __half pl[ATTN_MMA8_HEADS * SV_LD];
    float score[ATTN_MMA8_HEADS * SV_LD];
    float m[ATTN_MMA8_HEADS], l[ATTN_MMA8_HEADS];
    union {
        __half kv[ATTN_MMA_DK * SV_LD];          // one 128-dim K stage, then this CTA's 128-dim V half
        float so[ATTN_MMA8_HEADS * ATTN_MMA8_SLD];
    };
};

template <int CH, int THREADS = ATTN_MMA8_THREADS> struct AttnGatherTileFT {
    static constexpr int OCT = CH / 8;
    static constexpr int NPT = ATTN_MMA_DK * OCT / THREADS;
    static_assert(NPT * THREADS == ATTN_MMA_DK * OCT, "tile loader grid");
    uint4 v[NPT];
};

template <int CH, int THREADS = ATTN_MMA8_THREADS>
__device__ __forceinline__ void attn_gather_tilef_load(AttnGatherTileFT<CH, THREADS> & t,
                                                       const __half * __restrict__ src, int dchunk, int max_pos,
                                                       const int (&cols)[8], int np, bool zero_pad, int tid,
                                                       const float * __restrict__ nsrc, int append_pos,
                                                       bool any_new) {
    constexpr int OCT = CH / 8, NPT = ATTN_MMA_DK * OCT / THREADS;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int e = tid + i * THREADS;
        const int d = e / OCT;
        const __half * row = src + (size_t) (dchunk + d) * max_pos;
        const __half nh = any_new ? __float2half_rn(nsrc[dchunk + d]) : __ushort_as_half(0);
        unsigned pair[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = (tid & (OCT - 1)) * 8 + 2 * k;
            const int c0 = cols[2 * k], c1 = cols[2 * k + 1];
            const __half lo = zero_pad && p >= np ? __ushort_as_half(0)
                                                  : (any_new && c0 == append_pos ? nh : row[c0]);
            const __half hi = zero_pad && p + 1 >= np ? __ushort_as_half(0)
                                                      : (any_new && c1 == append_pos ? nh : row[c1]);
            pair[k] = attn_pack2(lo, hi);
        }
        t.v[i] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
    }
}

template <int CH, int THREADS = ATTN_MMA8_THREADS>
__device__ __forceinline__ void attn_gather_tilef_store(AttnGatherFastSmemT<CH> & s,
                                                        const AttnGatherTileFT<CH, THREADS> & t, int tid) {
    constexpr int OCT = CH / 8, NPT = ATTN_MMA_DK * OCT / THREADS, SV_LD = CH + 8;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int e = tid + i * THREADS;
        const int d = e / OCT, po = (e % OCT) * 8;
        *reinterpret_cast<uint4 *>(s.kv + d * SV_LD + po) = t.v[i];
    }
}

template <int CH, int THREADS = ATTN_MMA8_THREADS>
__device__ __forceinline__ void chonk_attn_gather_fast_body(
        const float * __restrict__ q, __half * kc, __half * vc, int max_pos,
        const int * __restrict__ ids, int n_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out, AttnGatherFastSmemT<CH> & s,
        const float * __restrict__ k_new, const float * __restrict__ v_new, int append_pos) {
    constexpr int SV_LD = CH + 8;
    constexpr int OCT = CH / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x, tok = blockIdx.y, dg = blockIdx.z;
    const int p0 = spl * CH;
    const int np = min(CH, n_pos - p0);
    const size_t slot = (size_t) tok * nsplit + spl;

    if (np <= 0) {
        if (nsplit > 1 && dg == 0 && tid < hvalid) {
            pm[slot * ATTN_MMA8_HEADS + tid] = -INFINITY;
            pl[slot * ATTN_MMA8_HEADS + tid] = 0.0f;
        }
        return;
    }

    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = rl;
    const int bc = quad * 8 + rl;
    const int wpos = warp * 32;

    // The decode call's KV append: the cache is written once (block 0,0,0) for the next token, and any kept
    // column naming this position is read from k_new/v_new directly here, so no block waits on another's write.
    if (k_new != nullptr && spl == 0 && tok == 0 && dg == 0) {
#pragma unroll
        for (int j = 0; j < (CHONK_ATTN_HDIM + THREADS - 1) / THREADS; ++j) {
            const int d = tid + j * THREADS;
            if (d < CHONK_ATTN_HDIM) {
                kc[(size_t) d * max_pos + append_pos] = __float2half_rn(k_new[d]);
                vc[(size_t) d * max_pos + append_pos] = __float2half_rn(v_new[d]);
            }
        }
    }
    // This thread's eight kept columns, read straight from ids (no shared staging or barrier in front of K).
    int cols[8];
    bool any_new = false;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int p = p0 + (tid & (OCT - 1)) * 8 + k;
        cols[k] = ids[p < n_pos ? p : n_pos - 1];
        any_new = any_new || (cols[k] == append_pos);
    }
    any_new = any_new && k_new != nullptr;

    // K stage 0's global reads issue first; q staging runs inside their latency.
    AttnGatherTileFT<CH, THREADS> tk;
    attn_gather_tilef_load<CH, THREADS>(tk, kc, 0, max_pos, cols, np, false, tid, k_new, append_pos, any_new);
    {
        const float * qg = q + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        constexpr int QV = ATTN_MMA8_HEADS * CHONK_ATTN_HDIM / (THREADS * 4);
        float4 qv[QV];
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            qv[i] = h < hvalid ? *reinterpret_cast<const float4 *>(
                                         qg + (size_t) (head0 + h) * CHONK_ATTN_HDIM + d)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const float xv[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half hi = __float2half_rn(xv[j]);
                s.qh[h * ATTN_MMA_SQ_LD + d + j] = hi;
                s.ql[h * ATTN_MMA_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
            }
        }
    }
    attn_gather_tilef_store<CH, THREADS>(s, tk, tid);
    __syncthreads();

    // Stage 1 and this CTA's V half both issue into registers before the score multiplies, so their reads overlap
    // the score pass and the softmax; their stores wait for the K tile to be done with shared memory.
    AttnGatherTileFT<CH, THREADS> tv;
    attn_gather_tilef_load<CH, THREADS>(tk, kc, ATTN_MMA_DK, max_pos, cols, np, false, tid, k_new, append_pos, any_new);
    attn_gather_tilef_load<CH, THREADS>(tv, vc, dg * ATTN_MMA_DK, max_pos, cols, np, true, tid, v_new, append_pos, any_new);

    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < np;
    if (active) {
        const __half * qh = s.qh + hd_a * ATTN_MMA_SQ_LD;
        const __half * ql = s.ql + hd_a * ATTN_MMA_SQ_LD;
        const __half * bp = s.kv + (wpos + bc);
        for (int k4 = 0; k4 < ATTN_MMA_DK / 4; ++k4) {
            const int kl = 4 * k4;
            unsigned a0, a1, a0l, a1l;
            attn_ld4(qh + kl, a0, a1);
            attn_ld4(ql + kl, a0l, a1l);
            const unsigned b0 = attn_pack2(bp[kl * SV_LD], bp[(kl + 1) * SV_LD]);
            const unsigned b1 = attn_pack2(bp[(kl + 2) * SV_LD], bp[(kl + 3) * SV_LD]);
            attn_mma884(sc, a0, a1, b0, b1);
            attn_mma884(sc, a0l, a1l, b0, b1);
        }
    }
    __syncthreads();
    attn_gather_tilef_store<CH, THREADS>(s, tk, tid);
    __syncthreads();
    if (active) {
        const __half * qh = s.qh + hd_a * ATTN_MMA_SQ_LD + ATTN_MMA_DK;
        const __half * ql = s.ql + hd_a * ATTN_MMA_SQ_LD + ATTN_MMA_DK;
        const __half * bp = s.kv + (wpos + bc);
        for (int k4 = 0; k4 < ATTN_MMA_DK / 4; ++k4) {
            const int kl = 4 * k4;
            unsigned a0, a1, a0l, a1l;
            attn_ld4(qh + kl, a0, a1);
            attn_ld4(ql + kl, a0l, a1l);
            const unsigned b0 = attn_pack2(bp[kl * SV_LD], bp[(kl + 1) * SV_LD]);
            const unsigned b1 = attn_pack2(bp[(kl + 2) * SV_LD], bp[(kl + 3) * SV_LD]);
            attn_mma884(sc, a0, a1, b0, b1);
            attn_mma884(sc, a0l, a1l, b0, b1);
        }
    }
    __syncthreads();
    // The K tile is no longer read: V's store shares it and overlaps the score scatter's barrier.
    attn_gather_tilef_store<CH, THREADS>(s, tv, tid);

    if (active) {
        const int hd0 = r0;
        const int po0 = wpos + quad * 8 + cb;
        float * s0 = s.score + hd0 * SV_LD;
        float * s1 = s.score + (hd0 + 2) * SV_LD;
        const int off[4] = {0, 1, 4, 5};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
            const float v0 = po < np ? sc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
            const float v1 = po < np ? sc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
            s0[po] = v0;
            s1[po] = v1;
        }
    }
    __syncthreads();

    // Softmax: 16 threads a head, CH/16 positions each (the first 128 threads own the 8 heads).
    if (tid < ATTN_MMA8_THREADS) {
        const int h = tid >> 4, slot16 = tid & 15;
        if (np == CH) {
            constexpr int NP = CH / 16;
            float sv[NP];
#pragma unroll
            for (int j = 0; j < NP; ++j) sv[j] = s.score[h * SV_LD + slot16 + j * 16];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < NP; ++j) mx = fmaxf(mx, sv[j]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            float ev[NP];
#pragma unroll
            for (int j = 0; j < NP; ++j) ev[j] = expf(sv[j] - mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < NP; ++j) sum += ev[j];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
#pragma unroll
            for (int j = 0; j < NP; ++j) {
                const __half hi = __float2half_rn(ev[j]);
                s.ph[h * SV_LD + slot16 + j * 16] = hi;
                s.pl[h * SV_LD + slot16 + j * 16] = __float2half_rn(ev[j] - __half2float(hi));
            }
            if (slot16 == 0) {
                s.m[h] = mx;
                s.l[h] = sum;
            }
        } else {
            float mx = -INFINITY;
            for (int i = slot16; i < np; i += 16) mx = fmaxf(mx, s.score[h * SV_LD + i]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            float sum = 0.0f;
            for (int i = slot16; i < np; i += 16) {
                const float e = expf(s.score[h * SV_LD + i] - mx);
                s.score[h * SV_LD + i] = e;
                sum += e;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            for (int i = slot16; i < np; i += 16) {
                const float e = s.score[h * SV_LD + i];
                const __half hi = __float2half_rn(e);
                s.ph[h * SV_LD + i] = hi;
                s.pl[h * SV_LD + i] = __float2half_rn(e - __half2float(hi));
            }
            const int npad = (np + 3) & ~3;
            for (int i = np + slot16; i < npad; i += 16) {
                s.ph[h * SV_LD + i] = __ushort_as_half(0);
                s.pl[h * SV_LD + i] = __ushort_as_half(0);
            }
            if (slot16 == 0) {
                s.m[h] = mx;
                s.l[h] = sum;
            }
        }
    }
    __syncthreads();

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < ATTN_MMA8_WARPS) {
        const __half * aph = s.ph + hd_a * SV_LD;
        const __half * apl = s.pl + hd_a * SV_LD;
        const __half * bv = s.kv + (warp * 32 + bc) * SV_LD;
        for (int k4 = 0; k4 < (np + 3) / 4; ++k4) {
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn_ld4(aph + 4 * k4, a0, a1);
            attn_ld4(apl + 4 * k4, a0l, a1l);
            attn_ld4(bv + 4 * k4, b0, b1);
            attn_mma884(acc, a0, a1, b0, b1);
            attn_mma884(acc, a0l, a1l, b0, b1);
        }
    }
    __syncthreads();

    {
        float * so = s.so;
        const int hd0 = r0;
        const int dm0 = warp * 32 + quad * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        const float inv0 = nsplit == 1 ? 1.0f / s.l[hd0] : 1.0f;
        const float inv1 = nsplit == 1 ? 1.0f / s.l[hd0 + 2] : 1.0f;
        if (warp < ATTN_MMA8_WARPS) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                so[hd0 * ATTN_MMA8_SLD + dm0 + off[j]] = acc[off[j]] * inv0;
                so[(hd0 + 2) * ATTN_MMA8_SLD + dm0 + off[j]] = acc[off[j] + 2] * inv1;
            }
        }
        __syncthreads();
        const int dim0 = dg * ATTN_MMA_DK;
        float * dst = nsplit == 1 ? out + ((size_t) tok * CHONK_ATTN_HEADS + head0) * CHONK_ATTN_HDIM + dim0
                                 : part + ((slot * ATTN_MMA8_HEADS + 0) * CHONK_ATTN_HDIM) + dim0;
        for (int e = tid; e < hvalid * ATTN_MMA_DK / 4; e += THREADS) {
            const int h = e >> 5, d = (e & 31) * 4;
            *reinterpret_cast<float4 *>(dst + (size_t) h * CHONK_ATTN_HDIM + d) =
                    *reinterpret_cast<const float4 *>(so + h * ATTN_MMA8_SLD + d);
        }
        if (nsplit > 1 && dg == 0 && tid < hvalid) {
            pm[slot * ATTN_MMA8_HEADS + tid] = s.m[tid];
            pl[slot * ATTN_MMA8_HEADS + tid] = s.l[tid];
        }
    }
}

template <int CH, int THREADS = ATTN_MMA8_THREADS>
__global__ void __launch_bounds__(THREADS) chonk_attn_gather_fast_kernel(
        const float * __restrict__ q, __half * kc, __half * vc, int max_pos,
        const int * __restrict__ ids, int n_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out,
        const float * __restrict__ k_new, const float * __restrict__ v_new, int append_pos) {
    extern __shared__ __align__(16) char smem_raw[];
    chonk_attn_gather_fast_body<CH, THREADS>(q, kc, vc, max_pos, ids, n_pos, nsplit, head0, hvalid, part, pm, pl,
                                             out, *reinterpret_cast<AttnGatherFastSmemT<CH> *>(smem_raw), k_new, v_new,
                                             append_pos);
}

// ---------------------------------------------------------------------------------------------------------------
// Head-range variant for the decode card split (8 heads each: b.head0/b.nhead).  The 16-head kernel above stays
// untouched for the chunk/MTP callers.  chonk_attn_gather8_kernel is the same 8-head tile layout, softmax and fold
// as the dense exact range kernel (chonk_attn_mma8_kernel), with this file's by-id staging, 128-position splits and
// two dim-group CTAs; its outputs for the owned heads are bit-identical to the 16-head gather kernel's.
struct AttnGather8Smem {
    __half qh[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ql[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ph[ATTN_MMA8_HEADS * ATTN_MMA_SP_LD];
    __half pl[ATTN_MMA8_HEADS * ATTN_MMA_SP_LD];
    float score[ATTN_MMA8_HEADS * ATTN_MMA_SS_LD];
    float m[ATTN_MMA8_HEADS], l[ATTN_MMA8_HEADS];
    int ids[ATTN_MMA_CH];
    union {
        __half kv[ATTN_MMA_DK * ATTN_MMA_SV_LD];          // one 128-dim K stage, then this CTA's V half
        float so[ATTN_MMA8_HEADS * ATTN_MMA8_SLD];
    };
};
constexpr size_t ATTN_GATHER8_SMEM = sizeof(AttnGather8Smem);
static_assert(ATTN_MMA8_THREADS % ATTN_MMA8_OCT == 0, "a thread keeps one 8-column group for all its rows");
static_assert(ATTN_MMA8_DG * ATTN_MMA_DK == CHONK_ATTN_HDIM, "the dim groups cover the head dim");

struct AttnGatherTile8 {
    uint4 v[ATTN_MMA8_NPT];
};

__device__ __forceinline__ void attn_gather8_tile_load(AttnGatherTile8 & t, const __half * __restrict__ src,
                                                       int dchunk, int max_pos, const int (&cols)[8], int np,
                                                       bool zero_pad, int tid) {
#pragma unroll
    for (int i = 0; i < ATTN_MMA8_NPT; ++i) {
        const int e = tid + i * ATTN_MMA8_THREADS;
        const int d = e / ATTN_MMA8_OCT;
        const __half * row = src + (size_t) (dchunk + d) * max_pos;
        unsigned pair[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = (tid & (ATTN_MMA8_OCT - 1)) * 8 + 2 * k;
            const __half lo = zero_pad && p >= np ? __ushort_as_half(0) : row[cols[2 * k]];
            const __half hi = zero_pad && p + 1 >= np ? __ushort_as_half(0) : row[cols[2 * k + 1]];
            pair[k] = attn_pack2(lo, hi);
        }
        t.v[i] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
    }
}

__device__ __forceinline__ void attn_gather8_tile_store(AttnGather8Smem & s, const AttnGatherTile8 & t, int tid) {
#pragma unroll
    for (int i = 0; i < ATTN_MMA8_NPT; ++i) {
        const int e = tid + i * ATTN_MMA8_THREADS;
        const int d = e / ATTN_MMA8_OCT, po = (e % ATTN_MMA8_OCT) * 8;
        *reinterpret_cast<uint4 *>(s.kv + d * ATTN_MMA_SV_LD + po) = t.v[i];
    }
}

__device__ __forceinline__ void chonk_attn_gather8_body(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc, int max_pos,
        const int * __restrict__ ids, int n_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out, AttnGather8Smem & s) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x, tok = blockIdx.y, dg = blockIdx.z;
    const int p0 = spl * ATTN_MMA_CH;
    const int np = min(ATTN_MMA_CH, n_pos - p0);
    const size_t slot = (size_t) tok * nsplit + spl;

    if (np <= 0) {
        if (nsplit > 1 && dg == 0 && tid < hvalid) {
            const size_t k = slot * CHONK_ATTN_HEADS + head0 + tid;
            pm[k] = -INFINITY;
            pl[k] = 0.0f;
        }
        return;
    }

    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = rl;
    const int bc = quad * 8 + rl;
    const int wpos = warp * 32;

    // q (this card's heads) as f16 hi + lo, and this split's kept ids.
    {
        const float * qg = q + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        constexpr int QV = ATTN_MMA8_HEADS * CHONK_ATTN_HDIM / (ATTN_MMA8_THREADS * 4);
        float4 qv[QV];
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * ATTN_MMA8_THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            qv[i] = h < hvalid ? *reinterpret_cast<const float4 *>(
                                         qg + (size_t) (head0 + h) * CHONK_ATTN_HDIM + d)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * ATTN_MMA8_THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const float xv[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half hi = __float2half_rn(xv[j]);
                s.qh[h * ATTN_MMA_SQ_LD + d + j] = hi;
                s.ql[h * ATTN_MMA_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
            }
        }
    }
    for (int i = tid; i < ATTN_MMA_CH; i += ATTN_MMA8_THREADS) {
        const int p = p0 + i;
        s.ids[i] = ids[p < n_pos ? p : n_pos - 1];
    }
    __syncthreads();
    int cols[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) cols[k] = s.ids[(tid & (ATTN_MMA8_OCT - 1)) * 8 + k];

    // Score pass over the two dim stages.
    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < np;
    constexpr int NST = CHONK_ATTN_HDIM / ATTN_MMA_DK;
    AttnGatherTile8 tl;
    attn_gather8_tile_load(tl, kc, 0, max_pos, cols, np, false, tid);
    attn_gather8_tile_store(s, tl, tid);
    __syncthreads();
    for (int i = 0; i < NST; ++i) {
        const int dchunk = i * ATTN_MMA_DK;
        if (i + 1 < NST) attn_gather8_tile_load(tl, kc, dchunk + ATTN_MMA_DK, max_pos, cols, np, false, tid);
        if (active) {
            const __half * qh = s.qh + hd_a * ATTN_MMA_SQ_LD + dchunk;
            const __half * ql = s.ql + hd_a * ATTN_MMA_SQ_LD + dchunk;
            const __half * bp = s.kv + (wpos + bc);
            for (int k4 = 0; k4 < ATTN_MMA_DK / 4; ++k4) {
                const int kl = 4 * k4;
                unsigned a0, a1, a0l, a1l;
                attn_ld4(qh + kl, a0, a1);
                attn_ld4(ql + kl, a0l, a1l);
                const unsigned b0 = attn_pack2(bp[kl * ATTN_MMA_SV_LD], bp[(kl + 1) * ATTN_MMA_SV_LD]);
                const unsigned b1 = attn_pack2(bp[(kl + 2) * ATTN_MMA_SV_LD], bp[(kl + 3) * ATTN_MMA_SV_LD]);
                attn_mma884(sc, a0, a1, b0, b1);
                attn_mma884(sc, a0l, a1l, b0, b1);
            }
        }
        __syncthreads();
        if (i + 1 < NST) {
            attn_gather8_tile_store(s, tl, tid);
            __syncthreads();
        }
    }
    __syncthreads();

    // Scatter the scores (1/16 scale); positions past np are -inf.
    if (active) {
        const int hd0 = r0;
        const int po0 = wpos + quad * 8 + cb;
        float * s0 = s.score + hd0 * ATTN_MMA_SS_LD;
        float * s1 = s.score + (hd0 + 2) * ATTN_MMA_SS_LD;
        const int off[4] = {0, 1, 4, 5};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
            const float v0 = po < np ? sc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
            const float v1 = po < np ? sc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
            s0[po] = v0;
            s1[po] = v1;
        }
    }
    __syncthreads();

    // Softmax per head over the split's positions (16 threads a head, same thread split and tree as the 16-head
    // kernel, so each owned head's max, sum and hi+lo probabilities are bit-identical).
    {
        const int h = tid >> 4, slot16 = tid & 15;
        if (np == ATTN_MMA_CH) {
            float sv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) sv[j] = s.score[h * ATTN_MMA_SS_LD + slot16 + j * 16];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, sv[j]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            float ev[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ev[j] = expf(sv[j] - mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += ev[j];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half hi = __float2half_rn(ev[j]);
                s.ph[h * ATTN_MMA_SP_LD + slot16 + j * 16] = hi;
                s.pl[h * ATTN_MMA_SP_LD + slot16 + j * 16] = __float2half_rn(ev[j] - __half2float(hi));
            }
            if (slot16 == 0) {
                s.m[h] = mx;
                s.l[h] = sum;
            }
        } else {
            float mx = -INFINITY;
            for (int i = slot16; i < np; i += 16) mx = fmaxf(mx, s.score[h * ATTN_MMA_SS_LD + i]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            float sum = 0.0f;
            for (int i = slot16; i < np; i += 16) {
                const float e = expf(s.score[h * ATTN_MMA_SS_LD + i] - mx);
                s.score[h * ATTN_MMA_SS_LD + i] = e;
                sum += e;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            for (int i = slot16; i < np; i += 16) {
                const float e = s.score[h * ATTN_MMA_SS_LD + i];
                const __half hi = __float2half_rn(e);
                s.ph[h * ATTN_MMA_SP_LD + i] = hi;
                s.pl[h * ATTN_MMA_SP_LD + i] = __float2half_rn(e - __half2float(hi));
            }
            const int npad = (np + 3) & ~3;
            for (int i = np + slot16; i < npad; i += 16) {
                s.ph[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
                s.pl[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
            }
            if (slot16 == 0) {
                s.m[h] = mx;
                s.l[h] = sum;
            }
        }
    }

    // PV pass: this CTA's 128-dim half of V, staged by id, over the split's 128 positions.
    attn_gather8_tile_load(tl, vc, dg * ATTN_MMA_DK, max_pos, cols, np, true, tid);
    attn_gather8_tile_store(s, tl, tid);
    __syncthreads();
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    {
        const __half * aph = s.ph + hd_a * ATTN_MMA_SP_LD;
        const __half * apl = s.pl + hd_a * ATTN_MMA_SP_LD;
        const __half * bv = s.kv + (warp * 32 + bc) * ATTN_MMA_SV_LD;
        for (int k4 = 0; k4 < (np + 3) / 4; ++k4) {
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn_ld4(aph + 4 * k4, a0, a1);
            attn_ld4(apl + 4 * k4, a0l, a1l);
            attn_ld4(bv + 4 * k4, b0, b1);
            attn_mma884(acc, a0, a1, b0, b1);
            attn_mma884(acc, a0l, a1l, b0, b1);
        }
    }
    __syncthreads();

    {
        float * so = s.so;
        const int hd0 = r0;
        const int dm0 = warp * 32 + quad * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        const float inv0 = nsplit == 1 ? 1.0f / s.l[hd0] : 1.0f;
        const float inv1 = nsplit == 1 ? 1.0f / s.l[hd0 + 2] : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            so[hd0 * ATTN_MMA8_SLD + dm0 + off[j]] = acc[off[j]] * inv0;
            so[(hd0 + 2) * ATTN_MMA8_SLD + dm0 + off[j]] = acc[off[j] + 2] * inv1;
        }
        __syncthreads();
        const int dim0 = dg * ATTN_MMA_DK;
        float * dst = nsplit == 1 ? out + ((size_t) tok * CHONK_ATTN_HEADS + head0) * CHONK_ATTN_HDIM + dim0
                                 : part + ((slot * CHONK_ATTN_HEADS + head0) * CHONK_ATTN_HDIM) + dim0;
        for (int e = tid; e < hvalid * ATTN_MMA_DK / 4; e += ATTN_MMA8_THREADS) {
            const int h = e >> 5, d = (e & 31) * 4;
            *reinterpret_cast<float4 *>(dst + (size_t) h * CHONK_ATTN_HDIM + d) =
                    *reinterpret_cast<const float4 *>(so + h * ATTN_MMA8_SLD + d);
        }
        if (nsplit > 1 && dg == 0 && tid < hvalid) {
            const size_t k = slot * CHONK_ATTN_HEADS + head0 + tid;
            pm[k] = s.m[tid];
            pl[k] = s.l[tid];
        }
    }
}

__global__ void __launch_bounds__(ATTN_MMA8_THREADS) chonk_attn_gather8_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc, int max_pos,
        const int * __restrict__ ids, int n_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    chonk_attn_gather8_body(q, kc, vc, max_pos, ids, n_pos, nsplit, head0, hvalid, part, pm, pl, out,
                            *reinterpret_cast<AttnGather8Smem *>(smem_raw));
}

// blockIdx.x = split, blockIdx.y = token.  Every token attends all n_pos kept positions, so there is no
// causal range to pass: the ids are device-resident and n_pos is the constant the DSA top-k keeps, which
// makes the launch identical at every decode step (a graph can hold it).
__global__ void __launch_bounds__(ATTN_MMA_THREADS) chonk_attn_gather_mma_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc, int max_pos,
        const int * __restrict__ ids, int n_pos, int nsplit, float * __restrict__ part, float * __restrict__ pm,
        float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    chonk_attn_gather_body(q, kc, vc, max_pos, ids, n_pos, nsplit, part, pm, pl, out,
                           *reinterpret_cast<AttnGatherSmem *>(smem_raw));
}

// Splits the kept list needs: one per ATTN_MMA_CH positions, i.e. the dense path's own count for a compact
// cache of n_pos rows (chonk_attn_mma_splits(n_pos - 1, n_pos, 1)).
inline int chonk_attn_gather_mma_splits(int n_pos) {
    return max(1, (n_pos + ATTN_MMA_CH - 1) / ATTN_MMA_CH);
}

// Floats the split buffers need, the same layout chonk_attn_mma_workspace gives.
inline size_t chonk_attn_gather_mma_workspace(int n_tok, int nsplit) {
    return chonk_attn_mma_workspace(n_tok, nsplit);
}

// One-time opt-in to the shared memory the kernel wants (the 48 KiB default is not enough).
inline cudaError_t chonk_attn_gather_mma_init() {
    cudaError_t e = cudaFuncSetAttribute((const void *) chonk_attn_gather_mma_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_GATHER_SMEM);
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute((const void *) chonk_attn_gather8_kernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_GATHER8_SMEM);
}

inline void chonk_attn_gather_mma(const float * q, const __half * kc, const __half * vc, int max_pos,
                                  const int * ids, int n_pos, float * out, float * ws, cudaStream_t stream);

// Causal (all-kept) attention for only the query heads a card owns.  Same one-pass gather semantics, split
// boundaries and full [16][256] q/out rows as chonk_attn_gather_mma; only heads [head0, head0 + n_heads) are read
// and written.  The 8-head kernel is bit-identical to the 16-head kernel's own heads.
inline void chonk_attn_gather_mma_heads(const float * q, const __half * kc, const __half * vc, int max_pos,
                                        const int * ids, int n_pos, int head0, int n_heads, float * out, float * ws,
                                        cudaStream_t stream = nullptr, bool fast = false) {
    if (n_pos <= 0 || n_pos > CHONK_ATTN_MAXPOS || max_pos <= 0 || n_pos > max_pos || ids == nullptr || head0 < 0 ||
            n_heads <= 0 || head0 + n_heads > CHONK_ATTN_HEADS) {
        return;
    }
    if (head0 == 0 && n_heads == CHONK_ATTN_HEADS) {
        chonk_attn_gather_mma(q, kc, vc, max_pos, ids, n_pos, out, ws, stream);
        return;
    }
    static const cudaError_t init = chonk_attn_gather_mma_init();
    if (init != cudaSuccess) {
        return;
    }
    if (fast && n_heads <= ATTN_MMA8_HEADS) {
        const int ch = (n_pos <= 32 || (n_pos > 64 && n_pos <= 1024)) ? 32 : 64;
        const int nsplit = max(1, (n_pos + ch - 1) / ch);
        if (nsplit > ATTN_MMA_F_MAXSPLIT) return;
        float * part = ws;
        float * pm = ws + (size_t) nsplit * ATTN_MMA8_HEADS * CHONK_ATTN_HDIM;
        float * pl = pm + (size_t) nsplit * ATTN_MMA8_HEADS;
        for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
            const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
            if (ch == 32) {
                chonk_attn_gather_fast_kernel<32><<<dim3(nsplit, 1, ATTN_MMA8_DG), ATTN_MMA8_THREADS,
                                                     sizeof(AttnGatherFastSmemT<32>), stream>>>(
                        q, const_cast<__half *>(kc), const_cast<__half *>(vc), max_pos, ids, n_pos, nsplit, h0, hv,
                        part, pm, pl, out, nullptr, nullptr, -1);
            } else {
                chonk_attn_gather_fast_kernel<64, 256><<<dim3(nsplit, 1, ATTN_MMA8_DG), 256,
                                                         sizeof(AttnGatherFastSmemT<64>), stream>>>(
                        q, const_cast<__half *>(kc), const_cast<__half *>(vc), max_pos, ids, n_pos, nsplit, h0, hv,
                        part, pm, pl, out, nullptr, nullptr, -1);
            }
            if (nsplit > 1) {
                chonk_attn_mma_fold_f64_kernel<<<dim3(hv, 1, ATTN_MMA_FF_DB), ATTN_MMA_FF_TB, 0, stream>>>(
                        part, pm, pl, nsplit, h0, out);
            }
        }
        return;
    }
    const int nsplit = chonk_attn_gather_mma_splits(n_pos);
    float * part = ws;
    float * pm = ws + (size_t) nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) nsplit * CHONK_ATTN_HEADS;
    for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
        const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
        chonk_attn_gather8_kernel<<<dim3(nsplit, 1, ATTN_MMA8_DG), ATTN_MMA8_THREADS, ATTN_GATHER8_SMEM, stream>>>(
                q, kc, vc, max_pos, ids, n_pos, nsplit, h0, hv, part, pm, pl, out);
        if (nsplit > 1) {
            chonk_attn_mma_fold_heads_kernel<<<dim3(hv, 1, ATTN_MMA_FOLD8_DB), ATTN_MMA_FOLD8_TB, 0, stream>>>(
                    part, pm, pl, nsplit, h0, out);
        }
    }
}

// Decode call: the KV append and the 8-head attention in one launch. The fast gather kernel writes the new cache
// column from block (0, 0, 0) and reads k_new/v_new directly for any kept column naming pos in every block, so
// no block waits on another's write; the exact fallback (CHONK_ATTN_MMA_FAST=0 or a wider head range) issues
// chonk_attn_append before the exact kernel, unchanged.
inline void chonk_attn_gather_mma_heads_append(const float * q, __half * kc, __half * vc, const float * k_new,
                                               const float * v_new, int pos, int max_pos, const int * ids, int n_pos,
                                               int head0, int n_heads, float * out, float * ws,
                                               cudaStream_t stream = nullptr, bool fast = false) {
    if (k_new == nullptr || v_new == nullptr) {
        chonk_attn_gather_mma_heads(q, kc, vc, max_pos, ids, n_pos, head0, n_heads, out, ws, stream, fast);
        return;
    }
    if (pos < 0 || pos >= max_pos) return;
    const bool fuse = fast && n_heads > 0 && n_heads <= ATTN_MMA8_HEADS &&
                      !(head0 == 0 && n_heads == CHONK_ATTN_HEADS);
    if (!fuse) {
        chonk_attn_append(kc, vc, k_new, v_new, pos, max_pos, stream);
        chonk_attn_gather_mma_heads(q, kc, vc, max_pos, ids, n_pos, head0, n_heads, out, ws, stream, fast);
        return;
    }
    if (n_pos <= 0 || n_pos > CHONK_ATTN_MAXPOS || n_pos > max_pos || ids == nullptr || head0 < 0 ||
            head0 + n_heads > CHONK_ATTN_HEADS) {
        return;
    }
    const int ch = (n_pos <= 32 || (n_pos > 64 && n_pos <= 1024)) ? 32 : 64;
    const int nsplit = max(1, (n_pos + ch - 1) / ch);
    if (nsplit > ATTN_MMA_F_MAXSPLIT) return;
    float * part = ws;
    float * pm = ws + (size_t) nsplit * ATTN_MMA8_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) nsplit * ATTN_MMA8_HEADS;
    for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
        const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
        if (ch == 32) {
            chonk_attn_gather_fast_kernel<32><<<dim3(nsplit, 1, ATTN_MMA8_DG), ATTN_MMA8_THREADS,
                                                 sizeof(AttnGatherFastSmemT<32>), stream>>>(
                    q, kc, vc, max_pos, ids, n_pos, nsplit, h0, hv, part, pm, pl, out, k_new, v_new, pos);
        } else {
            chonk_attn_gather_fast_kernel<64, 256><<<dim3(nsplit, 1, ATTN_MMA8_DG), 256,
                                                     sizeof(AttnGatherFastSmemT<64>), stream>>>(
                    q, kc, vc, max_pos, ids, n_pos, nsplit, h0, hv, part, pm, pl, out, k_new, v_new, pos);
        }
        if (nsplit > 1) {
            chonk_attn_mma_fold_f64_kernel<<<dim3(hv, 1, ATTN_MMA_FF_DB), ATTN_MMA_FF_TB, 0, stream>>>(part, pm, pl,
                                                                                                    nsplit, h0, out);
        }
    }
}

// The DSA path's attention in one call: n_pos kept positions of the [dim][max_pos] cache, named by ids in
// ascending order, attended from one query token -- chonk_attn_gather followed by chonk_attn_mma_compact,
// with the compact cache never materialised.  ws must hold chonk_attn_gather_mma_workspace(1,
// chonk_attn_gather_mma_splits(n_pos)) bytes.
inline void chonk_attn_gather_mma(const float * q, const __half * kc, const __half * vc, int max_pos,
                                  const int * ids, int n_pos, float * out, float * ws,
                                  cudaStream_t stream = nullptr) {
    if (n_pos <= 0 || n_pos > CHONK_ATTN_MAXPOS || max_pos <= 0 || n_pos > max_pos || ids == nullptr) {
        return;
    }
    static const cudaError_t init = chonk_attn_gather_mma_init();
    if (init != cudaSuccess) {
        return;
    }
    const int nsplit = chonk_attn_gather_mma_splits(n_pos);
    float * part = ws;
    float * pm = ws + (size_t) nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) nsplit * CHONK_ATTN_HEADS;
    chonk_attn_gather_mma_kernel<<<dim3(nsplit, 1), ATTN_MMA_THREADS, ATTN_GATHER_SMEM, stream>>>(
            q, kc, vc, max_pos, ids, n_pos, nsplit, part, pm, pl, out);
    if (nsplit > 1) {
        chonk_attn_mma_fold_kernel<<<dim3(CHONK_ATTN_HEADS, 1), 64, 0, stream>>>(part, pm, pl, nsplit, out);
    }
}

}  // namespace fnx
