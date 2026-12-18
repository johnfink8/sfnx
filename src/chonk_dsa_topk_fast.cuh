// NemoChonk's DSA top-k, fast path: the exact top-min(n, k) of the indexer scores, ids ascending.
//
// chonk_dsa.cuh's topk_kernel is one block: four 8-bit radix passes plus two write passes over all n
// scores, with a shared-histogram atomicAdd per element that serializes on the keys the indexer's
// scores actually produce (everything in a few exponent buckets). This path splits the same exact
// selection over TF_GRID blocks:
//
//   1. tf_hist1: every block histograms its chunk of score[] on the key's top 8 bits.
//   2. tf_hist2: every block recomputes the level-1 selection from all TF_GRID rows (no cross-block
//      barrier: the rows arrive complete from the previous kernel and the selection is
//      deterministic, so every block gets the same digit), then histograms the 8 bits below it for
//      the elements inside the level-1 bucket.
//   3. tf_final: the same per-block selection on the level-2 rows, then one ballot pass per 32
//      scores: the positions strictly above the level-2 bucket go to a bitmask word and their mask
//      is cleared, and that bucket's elements are gathered as (key, id) pairs.
//   4. tf_resolve: one block resolves the boundary bucket exactly -- the key's last 16 bits by two
//      more radix digits over the gathered pairs, then the k-th key's tie quota by taking the
//      quota-th smallest id among the pairs holding that exact key -- and compacts the bitmask into
//      ids, ascending.
//
// Ranking and ties are the reference's: float keys go through dsa_detail::sort_key (larger float,
// larger key) and every decision is an integer key comparison, so NaN and +-0 order as they do
// there; within the k-th key the first positions in index order are kept, which the bitmask
// compaction reproduces because ids come out of it ascending.
//
// The passes read the scores as float4 and the block-wide selections are scanned in parallel: on
// V100 a single block's serial loop over 256 or 2048 bins costs more than the pass it belongs to,
// and a warp's 128-element step keeps four loads in flight. The gather slot comes from one global
// counter that pass 2 zeroes, so the candidates land in one dense array and the resolve walks them
// with a single strided loop. Nothing in the workspace has to be initialised by the caller.
//
// The one distribution that costs this path more than the reference is one whose scores are all
// equal: the whole array becomes the boundary bucket, so the resolve walks n gathered pairs in one
// block. Everything else narrows to a few hundred or thousand candidates.

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_dsa.cuh"

namespace fnx {

namespace tf_detail {

constexpr int TF_BINS    = 256;  // 8-bit radix digits
constexpr int TF_IDBINS  = 2048; // 11-bit digits for the id-based tie selection
constexpr int TF_GRID    = 32;   // blocks over the full score array
constexpr int TF_THREADS = 512;
constexpr int TF_WARPS   = TF_THREADS / 32;
constexpr int TF_CACHE   = 4096;  // gathered keys the resolve stages in shared memory
constexpr int TF_REPL    = 4;     // shared histogram copies: one per group of TF_WARPS/TF_REPL warps

// Workspace words, then the two histogram row sets, the gathered pairs and the kept bitmask.
enum {
    TF_S_PFX1 = 0,  // level-1 prefix (bits 31..24)
    TF_S_RANK1,     // k minus the number of scores strictly above the level-1 bucket
    TF_S_CNT1,      // level-1 bucket count
    TF_S_PFX2,      // level-2 prefix (bits 31..16)
    TF_S_RANK2,     // k minus the number of scores strictly above the level-2 bucket
    TF_S_CNT2,      // level-2 bucket count, i.e. the gathered candidates
    TF_S_NCAND,     // slots the final pass filled
    TF_S_BASE = 16
};

// A block's chunk of score[]: equal chunks, each a whole number of bitmask words.
__host__ __device__ inline size_t tf_chunk(size_t n) {
    const size_t per = (n + TF_GRID - 1) / TF_GRID;
    return ((per + 31) / 32) * 32;
}

// Warp-aggregated shared-histogram add: sm_70's MATCH.ANY collapses a warp's colliding atomics into
// one atomic per distinct bin, which is what the indexer's concentrated keys need.
__device__ __forceinline__ void tf_hist_add(unsigned * hist, unsigned bin) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned peers = __match_any_sync(0xffffffffu, bin);
    if ((threadIdx.x & 31u) == (unsigned) (__ffs((int) peers) - 1)) {
        atomicAdd(&hist[bin], (unsigned) __popc(peers));
    }
#else
    atomicAdd(&hist[bin], 1u);
#endif
}

// Digit `shift` of the keys in this block's chunk of score[], for the elements matching the prefix
// above it. FILTER false means no prefix test (the top digit). One float4 per lane per step, so a
// warp covers 128 consecutive scores coalesced; the chunk's remainder is done 32 scores at a time.
template <bool FILTER, int SHIFT>
__device__ __forceinline__ void tf_block_hist(const float * __restrict__ score, int lo, int hi,
                                              unsigned pfx_hi, unsigned * hist, int lane, int warp) {
    int base = lo + warp * 128;
    for (; base + 128 <= hi; base += TF_WARPS * 128) {
        const float4 v = *reinterpret_cast<const float4 *>(score + base + 4 * lane);
        const unsigned key[4] = {dsa_detail::sort_key(v.x), dsa_detail::sort_key(v.y),
                                 dsa_detail::sort_key(v.z), dsa_detail::sort_key(v.w)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bool take = true;
            if constexpr (FILTER) {
                take = (key[j] >> (SHIFT + 8)) == pfx_hi;
            }
            tf_hist_add(hist, take ? ((key[j] >> SHIFT) & 0xFFu) : (unsigned) TF_BINS);
        }
    }
    // Everything past the last whole 128-score step, by all warps: the step above left each warp at
    // its own base, so the remainder starts at one block-wide index.
    const int rest = lo + 128 * ((hi - lo) >> 7);
    const int hi_pad = lo + (((hi - lo) + 31) & ~31);
    for (base = rest + warp * 32; base < hi_pad; base += TF_WARPS * 32) {
        const int idx = base + lane;
        const bool valid = idx < hi;
        const unsigned key = valid ? dsa_detail::sort_key(score[idx]) : 0u;
        bool take = valid;
        if constexpr (FILTER) {
            take = take && (key >> (SHIFT + 8)) == pfx_hi;
        }
        tf_hist_add(hist, take ? ((key >> SHIFT) & 0xFFu) : (unsigned) TF_BINS);
    }
}

// Exclusive prefix of v over the block in thread order; the block total lands in s[TF_WARPS].
__device__ __forceinline__ int tf_block_scan(int v, int * s) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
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
    if (wid == 0) {
        const int t = lane < TF_WARPS ? s[lane] : 0;
        int y = t;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int z = __shfl_up_sync(0xffffffffu, y, off);
            if (lane >= off) {
                y += z;
            }
        }
        if (lane < TF_WARPS) {
            s[lane] = y - t;
        }
        if (lane == TF_WARPS - 1) {
            s[TF_WARPS] = y;
        }
    }
    __syncthreads();
    return s[wid] + x - v;
}

// The bin holding the rank-th element of hist[0..nbins), searched from the largest bin down (desc)
// or from the smallest up. out gets the bin and the number of elements before it; the callers zero
// those two so a rank past the total cannot leave them stale. s: TF_WARPS + 1 words of scratch.
__device__ __forceinline__ void tf_prefix_select(const int * hist, int nbins, int rank, bool desc,
                                                 int * s, int * out) {
    const int tid = threadIdx.x;
    const int per = (nbins + TF_THREADS - 1) / TF_THREADS;
    const int lo = tid * per;
    const int hi = lo + per < nbins ? lo + per : nbins;
    int acc = 0;
    for (int i = lo; i < hi; ++i) {
        acc += hist[desc ? (nbins - 1 - i) : i];
    }
    const int base = tf_block_scan(acc, s);
    int run = base, found = -1, before = 0;
    for (int i = lo; i < hi; ++i) {
        const int idx = desc ? (nbins - 1 - i) : i;
        const int c = hist[idx];
        if (run < rank && rank <= run + c) {
            found = idx;
            before = run;
        }
        run += c;
    }
    if (found >= 0) {
        out[0] = found;
        out[1] = before;
    }
    __syncthreads();
}

// Every block recomputes the same selection from all TF_GRID histogram rows, so the passes need no
// cross-block barrier. Leaves the per-bin totals in sh and the result in out: digit, count above
// it, and its own count.
__device__ __forceinline__ void tf_select_rows(const int * __restrict__ rows, int rank,
                                               int * sh, int * out, int * s) {
    const int tid = threadIdx.x;
    int v = 0;
    if (tid < TF_BINS) {
#pragma unroll
        for (int b = 0; b < TF_GRID; ++b) {
            v += rows[b * TF_BINS + tid];
        }
    }
    __syncthreads();
    if (tid < TF_BINS) {
        sh[tid] = v;
    }
    if (tid == 0) {
        out[0] = 0;
        out[1] = 0;
    }
    __syncthreads();
    tf_prefix_select(sh, TF_BINS, rank, true, s, out);
    if (tid == 0) {
        out[2] = sh[out[0]];
    }
    __syncthreads();
}

// Pass 1: the key's top 8 bits over all n scores.
__global__ __launch_bounds__(TF_THREADS) void tf_hist1_kernel(const float * __restrict__ score, int n,
                                                             int * __restrict__ gh) {
    __shared__ unsigned sh[TF_REPL][TF_BINS + 1];
    const int tid = threadIdx.x;
    for (int i = tid; i < TF_REPL * (TF_BINS + 1); i += TF_THREADS) {
        sh[0][i] = 0u;
    }
    __syncthreads();
    const int chunk = (int) tf_chunk((size_t) n);
    const int lo = blockIdx.x * chunk;
    const int hi = lo < n ? (lo + chunk < n ? lo + chunk : n) : lo;
    tf_block_hist<false, 24>(score, lo, hi, 0u, sh[(tid >> 5) % TF_REPL], tid & 31, tid >> 5);
    __syncthreads();
    for (int i = tid; i < TF_BINS; i += TF_THREADS) {
        const int s = (int) (sh[0][i] + sh[1][i] + sh[2][i] + sh[3][i]);
        gh[blockIdx.x * TF_BINS + i] = s;
    }
}

// Pass 2: the next 8 bits, for the elements inside the level-1 bucket. Block 0 records the level-1
// selection for the later passes (every block computed it anyway) and clears the gather counter.
__global__ __launch_bounds__(TF_THREADS) void tf_hist2_kernel(const float * __restrict__ score, int n,
                                                             int k, const int * __restrict__ gh1,
                                                             int * __restrict__ gh2,
                                                             int * __restrict__ ws) {
    __shared__ unsigned sh[TF_REPL][TF_BINS + 1];
    __shared__ int sscan[TF_WARPS + 1];
    __shared__ int out[4];
    const int tid = threadIdx.x;

    tf_select_rows(gh1, k, (int *) sh[0], out, sscan);
    const unsigned pfx1 = (unsigned) out[0] << 24;
    const int rank1 = k - out[1];
    if (blockIdx.x == 0 && tid == 0) {
        ws[TF_S_PFX1] = (int) pfx1;
        ws[TF_S_RANK1] = rank1;
        ws[TF_S_CNT1] = out[2];
        ws[TF_S_NCAND] = 0;
    }

    for (int i = tid; i < TF_REPL * (TF_BINS + 1); i += TF_THREADS) {
        sh[0][i] = 0u;
    }
    __syncthreads();
    const int chunk = (int) tf_chunk((size_t) n);
    const int lo = blockIdx.x * chunk;
    const int hi = lo < n ? (lo + chunk < n ? lo + chunk : n) : lo;
    tf_block_hist<true, 16>(score, lo, hi, pfx1 >> 24, sh[(tid >> 5) % TF_REPL], tid & 31, tid >> 5);
    __syncthreads();
    for (int i = tid; i < TF_BINS; i += TF_THREADS) {
        const int s = (int) (sh[0][i] + sh[1][i] + sh[2][i] + sh[3][i]);
        gh2[blockIdx.x * TF_BINS + i] = s;
    }
}

// Pass 3: mask, bitmask and gather. Everything strictly above the level-2 bucket is kept already;
// that bucket's elements are gathered for the resolve kernel, which decides them. Four 32-score
// steps per warp iteration keep the score loads in flight.
__global__ __launch_bounds__(TF_THREADS) void tf_final_kernel(
        const float * __restrict__ score, int n, const int * __restrict__ gh2,
        int * __restrict__ ws, unsigned * __restrict__ cand_key, int * __restrict__ cand_id,
        unsigned * __restrict__ kept_bits, float * __restrict__ mask) {
    __shared__ int sh[TF_BINS];
    __shared__ int sscan[TF_WARPS + 1];
    __shared__ int out[4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float drop = __int_as_float(0xFF800000u);

    const unsigned pfx1 = (unsigned) ws[TF_S_PFX1];
    const int rank1 = ws[TF_S_RANK1];
    tf_select_rows(gh2, rank1, sh, out, sscan);
    const unsigned pfx2 = pfx1 | ((unsigned) out[0] << 16);
    const int rank2 = rank1 - out[1];
    if (blockIdx.x == 0 && tid == 0) {
        ws[TF_S_PFX2] = (int) pfx2;
        ws[TF_S_RANK2] = rank2;
        ws[TF_S_CNT2] = out[2];
    }
    const unsigned p16 = pfx2 >> 16;

    const int chunk = (int) tf_chunk((size_t) n);
    const int lo = blockIdx.x * chunk;
    const int hi = lo < n ? (lo + chunk < n ? lo + chunk : n) : lo;
    const int hi_pad = lo + (((hi - lo) + 31) & ~31);
    const int step = TF_WARPS * 32;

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
                slot = atomicAdd(&ws[TF_S_NCAND], __popc(bcand));
            }
            slot = __shfl_sync(0xffffffffu, slot, first);
            if (cand) {
                slot += __popc(bcand & ((1u << lane) - 1u));
                cand_key[slot] = key;
                cand_id[slot] = idx;
            }
        }
        if (valid) {
            mask[idx] = keep ? 0.0f : drop;
        }
    };

    int base = lo + warp * 32;
    for (; base + 3 * step + 32 <= hi; base += 4 * step) {
        const int i0 = base + lane;
        const unsigned k0 = dsa_detail::sort_key(score[i0]);
        const unsigned k1 = dsa_detail::sort_key(score[i0 + step]);
        const unsigned k2 = dsa_detail::sort_key(score[i0 + 2 * step]);
        const unsigned k3 = dsa_detail::sort_key(score[i0 + 3 * step]);
        one(base, k0);
        one(base + step, k1);
        one(base + 2 * step, k2);
        one(base + 3 * step, k3);
    }
    for (; base < hi_pad; base += step) {
        const int idx = base + lane;
        one(base, idx < hi ? dsa_detail::sort_key(score[idx]) : 0u);
    }
}

// Pass 4: the boundary bucket exactly, then the ids. One block: the tie rule needs the ids in
// ascending order, and the compaction is a single ordered walk. A bucket that fits is cached in
// shared memory first, so the digit passes and the tie scans do not each round-trip to L2.
__global__ __launch_bounds__(TF_THREADS) void tf_resolve_kernel(
        const unsigned * __restrict__ cand_key, const int * __restrict__ cand_id, int n,
        int * __restrict__ ws, unsigned * __restrict__ kept_bits, float * __restrict__ mask,
        int * __restrict__ ids, int * __restrict__ n_kept) {
    __shared__ int sh[TF_IDBINS];
    __shared__ int sscan[TF_WARPS + 1];
    __shared__ int out[4];
    __shared__ int s_min;
    __shared__ unsigned scache[TF_CACHE];
    const int tid = threadIdx.x;

    unsigned pfx = (unsigned) ws[TF_S_PFX2];
    int rank = ws[TF_S_RANK2];
    const int ncand = ws[TF_S_NCAND];
    const bool cached = ncand <= TF_CACHE;
    if (cached) {
#pragma unroll 4
        for (int i = tid; i < ncand; i += TF_THREADS) {
            scache[i] = cand_key[i];
        }
    }
    __syncthreads();
    const unsigned * keys = cached ? scache : cand_key;

    // The key's remaining 16 bits, over the gathered pairs.
    for (int shift = 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < TF_BINS; i += TF_THREADS) {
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
        for (int i = tid; i < ncand; i += TF_THREADS) {
            const unsigned key = keys[i];
            if ((key >> hi_shift) == pfx_hi) {
                atomicAdd(&sh[(key >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        tf_prefix_select(sh, TF_BINS, rank, true, sscan, out);
        pfx |= (unsigned) out[0] << shift;
        rank -= out[1];
        __syncthreads();
    }
    const unsigned thr = pfx;  // the k-th largest key, exact
    const int quota = rank;    // how many positions holding it are kept, >= 1

    // Ties at thr: keep the quota smallest ids.
    if (tid == 0) {
        out[2] = 0;
    }
    __syncthreads();
    {
        int n_tie = 0;
#pragma unroll 4
        for (int i = tid; i < ncand; i += TF_THREADS) {
            n_tie += keys[i] == thr ? 1 : 0;
        }
        atomicAdd(&out[2], n_tie);
    }
    __syncthreads();
    unsigned id_limit = 0xFFFFFFFFu;  // every tie kept
    if (out[2] > quota) {
        if (quota == 1) {  // the smallest id holding thr
            if (tid == 0) {
                s_min = 0x7FFFFFFF;
            }
            __syncthreads();
            for (int i = tid; i < ncand; i += TF_THREADS) {
                if (keys[i] == thr) {
                    atomicMin(&s_min, cand_id[i]);
                }
            }
            __syncthreads();
            id_limit = (unsigned) s_min;
        } else {  // the quota-th smallest id holding thr, 11 bits per pass
            int bits = 0;
            for (int v = n - 1; v > 0; v >>= 1) {
                ++bits;
            }
            int irank = quota;
            unsigned ipfx = 0;
            for (int shift = ((bits + 10) / 11 - 1) * 11; shift >= 0; shift -= 11) {
                for (int i = tid; i < TF_IDBINS; i += TF_THREADS) {
                    sh[i] = 0;
                }
                if (tid == 0) {
                    out[0] = 0;
                    out[1] = 0;
                }
                __syncthreads();
                const unsigned ipfx_hi = ipfx >> (shift + 11);
                const bool top = shift + 11 >= 32;
                for (int i = tid; i < ncand; i += TF_THREADS) {
                    if (keys[i] != thr) {
                        continue;
                    }
                    const unsigned id = (unsigned) cand_id[i];
                    if (!top && (id >> (shift + 11)) != ipfx_hi) {
                        continue;
                    }
                    atomicAdd(&sh[(id >> shift) & 0x7FFu], 1);
                }
                __syncthreads();
                tf_prefix_select(sh, TF_IDBINS, irank, false, sscan, out);
                ipfx |= (unsigned) out[0] << shift;
                irank -= out[1];
                __syncthreads();
            }
            id_limit = ipfx;
        }
    }

    // Everything the resolve keeps: above thr, or at thr within the quota.
#pragma unroll 4
    for (int i = tid; i < ncand; i += TF_THREADS) {
        const unsigned key = keys[i];
        bool keep = key > thr;
        if (!keep && key == thr) {
            keep = (unsigned) cand_id[i] <= id_limit;
        }
        if (keep) {
            const int id = cand_id[i];
            mask[id] = 0.0f;
            atomicOr(&kept_bits[id >> 5], 1u << (id & 31));
        }
    }
    __syncthreads();

    // Compact the bitmask, ascending: contiguous words per thread keep the block scan in id order.
    const int nwords = (n + 31) / 32;
    const int wpt = (nwords + TF_THREADS - 1) / TF_THREADS;
    const int wlo = tid * wpt;
    const int whi = wlo + wpt < nwords ? wlo + wpt : nwords;
    int cnt = 0;
    int w = wlo;
    for (; w + 3 < whi; w += 4) {  // four reads in flight: one thread's words are far apart
        cnt += __popc(__ldcg(&kept_bits[w])) + __popc(__ldcg(&kept_bits[w + 1])) +
               __popc(__ldcg(&kept_bits[w + 2])) + __popc(__ldcg(&kept_bits[w + 3]));
    }
    for (; w < whi; ++w) {
        cnt += __popc(__ldcg(&kept_bits[w]));
    }
    const int base = tf_block_scan(cnt, sscan);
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
        *n_kept = sscan[TF_WARPS];
    }
}

// k >= n: every position is kept.
__global__ void tf_all_kernel(int n, float * __restrict__ mask, int * __restrict__ ids,
                              int * __restrict__ n_kept) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        mask[i] = 0.0f;
        ids[i] = i;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *n_kept = n;
    }
}

}  // namespace tf_detail

// Scratch words for chonk_dsa_topk_fast with n <= max_pos; uninitialised, reusable across calls.
inline size_t chonk_dsa_topk_fast_workspace_ints(int max_pos) {
    if (max_pos <= 0) {
        return 0;
    }
    const size_t n = (size_t) max_pos;
    return tf_detail::TF_S_BASE + 2 * (size_t) (tf_detail::TF_GRID * tf_detail::TF_BINS) + 2 * n +
           (n + 31) / 32;
}

// Top-k over score[0..n), k clamped to [0, n]: mask (0 kept / -inf dropped) in index order,
// compacted ids ascending, count. ws: chonk_dsa_topk_fast_workspace_ints(n) words. score must be
// 16-byte aligned (the passes read it as float4).
inline void chonk_dsa_topk_fast(const float * score, int n, int k, int * ws, float * mask,
                               int * ids, int * n_kept, cudaStream_t stream = nullptr) {
    if (n <= 0 || k <= 0) {
        return;
    }
    if (k > n) {
        k = n;
    }
    if (k == n) {
        tf_detail::tf_all_kernel<<<(n + 255) / 256, 256, 0, stream>>>(n, mask, ids, n_kept);
        return;
    }

    int * gh1 = ws + tf_detail::TF_S_BASE;
    int * gh2 = gh1 + tf_detail::TF_GRID * tf_detail::TF_BINS;
    unsigned * ck = (unsigned *) (gh2 + tf_detail::TF_GRID * tf_detail::TF_BINS);
    int * cid = (int *) (ck + (size_t) n);
    unsigned * bits = (unsigned *) (cid + (size_t) n);

    tf_detail::tf_hist1_kernel<<<tf_detail::TF_GRID, tf_detail::TF_THREADS, 0, stream>>>(score, n, gh1);
    tf_detail::tf_hist2_kernel<<<tf_detail::TF_GRID, tf_detail::TF_THREADS, 0, stream>>>(
            score, n, k, gh1, gh2, ws);
    tf_detail::tf_final_kernel<<<tf_detail::TF_GRID, tf_detail::TF_THREADS, 0, stream>>>(
            score, n, gh2, ws, ck, cid, bits, mask);
    tf_detail::tf_resolve_kernel<<<1, tf_detail::TF_THREADS, 0, stream>>>(
            ck, cid, n, ws, bits, mask, ids, n_kept);
}

}  // namespace fnx
