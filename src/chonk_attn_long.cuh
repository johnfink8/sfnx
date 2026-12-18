// NemoChonk's long-context multi-query decode attention (sm_70): 16 query heads x 256, one KV head x 256,
// causal by position, scale 1/16, no RoPE, no q/k normalization, no mask beyond causality.
//
// The KV cache is f16 and paged: a page holds one 256-position block of the single KV head as
// [dim 256][pos 256], so element (d, j) of page pg is page[(size_t) d * 256 + j], 65536 f16 = 128 KiB
// per page per tensor. Pages are addressed through a logical -> physical page table (`page_tab`):
// logical page pg lives at kpool + (size_t) page_tab[pg] * 65536. A null table means the identity
// mapping, i.e. pages allocated contiguously in position order. Both pools must be 16-byte aligned
// (cudaMalloc's are). At least CHONK_ATTN_LONG_MAXPOS = 262144 positions are supported (1024 pages,
// 128 MiB per tensor); contexts above 2048 take this path instead of chonk_attn.cuh's small-context
// kernel.
//
//   score[p]  = (1/16) * sum_d q[h][d] * k[d][p]     f32 over the f16 cache
//   out[h][d] = sum_p softmax_p(score) * v[d][p]     online (flash) softmax, f32 accumulators
//
// A step appends one position -- k_new / v_new (f32 projections) rounded once to f16 -- and attends
// from the token at that position over positions 0..p, so the causal mask is the position index.
// q is [token][16][256] f32 and out is [token][16][256] f32.
//
// The attention kernel runs one block per (token, query head), 256 threads. It sweeps the cache in
// tiles of 64 positions, each tile inside a single page (64 divides 256), so a tile touches one page
// row range [j0, j0 + np) of the contiguous [dim][pos] layout. No buffer is proportional to the
// context: the scores of one tile (64 floats) live in shared memory, and the softmax runs online --
// running max, running denominator, and the output accumulators rescaled by exp(m_old - m_new) at each
// tile. Only a tile's K (then V, reusing the same buffer) is staged: 256 rows of 64 f16 with the row
// padded to 66 elements, so consecutive lanes land on different shared-memory banks both when the
// tile is copied in and when a warp reads a position across the 256 dims.
//
// The output accumulates in four f32 accumulators (positions mod 4), summed as (a0 + a1) + (a2 + a3)
// and divided by the running denominator once at the end: a fixed order, independent of unrolling.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fnx {

constexpr int CHONK_ATTN_LONG_HEADS   = 16;      // query heads
constexpr int CHONK_ATTN_LONG_HDIM    = 256;     // head dim, same for q and the single KV head
constexpr int CHONK_ATTN_LONG_PAGE    = 256;     // cached positions per page
constexpr int CHONK_ATTN_LONG_MAXPOS  = 1 << 18; // 262144 positions = 1024 pages
constexpr int CHONK_ATTN_LONG_TILE    = 64;      // cached positions per shared-memory tile
constexpr int CHONK_ATTN_LONG_LD      = CHONK_ATTN_LONG_TILE + 2;  // padded shared row stride
constexpr int CHONK_ATTN_LONG_THREADS = CHONK_ATTN_LONG_HDIM;
constexpr int CHONK_ATTN_LONG_WARPS   = CHONK_ATTN_LONG_THREADS / 32;
constexpr int CHONK_ATTN_LONG_PPW     = CHONK_ATTN_LONG_TILE / CHONK_ATTN_LONG_WARPS;
constexpr float CHONK_ATTN_LONG_SCALE = 1.0f / 16.0f;

constexpr size_t CHONK_ATTN_LONG_PAGE_ELEMS = (size_t) CHONK_ATTN_LONG_HDIM * (size_t) CHONK_ATTN_LONG_PAGE;

static_assert(CHONK_ATTN_LONG_TILE % CHONK_ATTN_LONG_WARPS == 0, "tile must split evenly over warps");
static_assert(CHONK_ATTN_LONG_PAGE % CHONK_ATTN_LONG_TILE == 0, "a tile must stay inside one page");
static_assert((CHONK_ATTN_LONG_TILE & (CHONK_ATTN_LONG_TILE - 1)) == 0, "tile must be a power of two");

// Number of logical pages a cache of max_pos positions occupies.
inline int chonk_attn_long_pages(int max_pos) {
    return (max_pos + CHONK_ATTN_LONG_PAGE - 1) / CHONK_ATTN_LONG_PAGE;
}

// Number of f16 elements (one tensor) of a cache of max_pos positions.
inline size_t chonk_attn_long_cache_elems(int max_pos) {
    return (size_t) chonk_attn_long_pages(max_pos) * CHONK_ATTN_LONG_PAGE_ELEMS;
}

// Append one position: page page_tab[pos / 256][d][pos % 256] = f16(k[d]) (and the same for v).
// 256 threads, one per dim. page_tab may be null for the identity mapping.
__global__ __launch_bounds__(CHONK_ATTN_LONG_HDIM) void chonk_attn_long_append_kernel(
        __half * __restrict__ kpool, __half * __restrict__ vpool, const int * __restrict__ page_tab,
        const float * __restrict__ k, const float * __restrict__ v, int pos) {
    const int d = threadIdx.x;
    const int pg = pos / CHONK_ATTN_LONG_PAGE;
    const int j = pos - pg * CHONK_ATTN_LONG_PAGE;
    const int phys = page_tab ? page_tab[pg] : pg;
    if (phys < 0) {
        return;
    }
    const size_t off = (size_t) phys * CHONK_ATTN_LONG_PAGE_ELEMS +
                       (size_t) d * CHONK_ATTN_LONG_PAGE + (size_t) j;
    kpool[off] = __float2half_rn(k[d]);
    vpool[off] = __float2half_rn(v[d]);
}

// Block-wide max / sum: warp shuffle, then one value per warp in shared memory, read back by every
// thread. Both leave the winner in red[] and the caller must __syncthreads() before the next reduction
// reuses red[] (the result itself is already visible after the internal barrier).
__device__ __forceinline__ float chonk_attn_long_block_max(float v, float * red, int lane, int warp) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (int w = 1; w < CHONK_ATTN_LONG_WARPS; ++w) {
        r = fmaxf(r, red[w]);
    }
    return r;
}

__device__ __forceinline__ float chonk_attn_long_block_sum(float v, float * red, int lane, int warp) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    float r = 0.0f;
#pragma unroll
    for (int w = 0; w < CHONK_ATTN_LONG_WARPS; ++w) {
        r += red[w];
    }
    return r;
}

// Stage one tile of the single KV head (page row range [j0, j0 + np)) into the shared tile. A full
// tile goes in as 16-byte loads (8 f16 per thread) with 4-byte shared stores that land on distinct
// banks; a partial tile -- at most the one tail tile per block -- copies position by position.
__device__ __forceinline__ void chonk_attn_long_stage_tile(__half * s_tile, const __half * page, int j0, int np) {
    if (np == CHONK_ATTN_LONG_TILE) {
        // Chunk c covers row c / 8, positions (c % 8) * 8 .. +7: the row is 64 f16 = 8 chunks.
        for (int c = threadIdx.x; c < CHONK_ATTN_LONG_HDIM * (CHONK_ATTN_LONG_TILE / 8);
                c += CHONK_ATTN_LONG_THREADS) {
            const int d = c / (CHONK_ATTN_LONG_TILE / 8), k = c & (CHONK_ATTN_LONG_TILE / 8 - 1);
            const uint4 v = *((const uint4 *) (page + (size_t) d * CHONK_ATTN_LONG_PAGE + j0) + k);
            uint32_t * dst = (uint32_t *) (s_tile + d * CHONK_ATTN_LONG_LD + k * 8);
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
        return;
    }
    for (int e = threadIdx.x; e < CHONK_ATTN_LONG_HDIM * CHONK_ATTN_LONG_TILE; e += CHONK_ATTN_LONG_THREADS) {
        const int d = e / CHONK_ATTN_LONG_TILE;
        const int j = e & (CHONK_ATTN_LONG_TILE - 1);
        if (j < np) {
            s_tile[d * CHONK_ATTN_LONG_LD + j] = page[(size_t) d * CHONK_ATTN_LONG_PAGE + j0 + j];
        }
    }
}

// blockIdx.x = query head, blockIdx.y = token. Token tok sits at position pos0 + tok and attends
// positions 0..pos0+tok, never beyond the n_pos cached positions. Logical pages 0..(n_pos-1)/256 must
// be mapped in page_tab (null for the identity mapping).
__global__ __launch_bounds__(CHONK_ATTN_LONG_THREADS) void chonk_attn_long_kernel(
        const float * __restrict__ q, const __half * __restrict__ kpool, const __half * __restrict__ vpool,
        const int * __restrict__ page_tab, int pos0, int n_pos, float * __restrict__ out) {
    // One tile buffer serves K and then V; scores of the current tile are exp(score - running max).
    __shared__ __half s_tile[CHONK_ATTN_LONG_HDIM * CHONK_ATTN_LONG_LD];
    __shared__ float s_score[CHONK_ATTN_LONG_TILE];
    __shared__ float s_red[CHONK_ATTN_LONG_WARPS];

    const int head = blockIdx.x, tok = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = pos0 + tok;
    const int nvalid = min(pos + 1, n_pos);

    // q dims lane, lane+32, ..., lane+224 of this head: eight per lane, so a warp covers all 256.
    float qv[CHONK_ATTN_LONG_HDIM / 32];
    const float * qh = q + ((size_t) tok * CHONK_ATTN_LONG_HEADS + head) * CHONK_ATTN_LONG_HDIM;
#pragma unroll
    for (int k = 0; k < CHONK_ATTN_LONG_HDIM / 32; ++k) {
        qv[k] = qh[lane + 32 * k];
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_LONG_TILE) {
        const int np = min(CHONK_ATTN_LONG_TILE, nvalid - p0);
        const int pg = p0 / CHONK_ATTN_LONG_PAGE;
        const int j0 = p0 - pg * CHONK_ATTN_LONG_PAGE;
        const int phys = page_tab ? page_tab[pg] : pg;
        const size_t base = (size_t) phys * CHONK_ATTN_LONG_PAGE_ELEMS;

        // K tile: shared row d holds the tile's np positions, copied coalesced along positions.
        __syncthreads();
        chonk_attn_long_stage_tile(s_tile, kpool + base, j0, np);
        __syncthreads();

        // Scores of the tile: warp w owns positions w*8..w*8+7, each a warp-wide dot product over the
        // 256 dims, reduced to lane 0. The scale is applied when the score is stored.
#pragma unroll
        for (int jj = 0; jj < CHONK_ATTN_LONG_PPW; ++jj) {
            const int j = warp * CHONK_ATTN_LONG_PPW + jj;
            if (j < np) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < CHONK_ATTN_LONG_HDIM / 32; ++k) {
                    s = fmaf(qv[k], __half2float(s_tile[(lane + 32 * k) * CHONK_ATTN_LONG_LD + j]), s);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_down_sync(0xffffffffu, s, off);
                }
                if (lane == 0) {
                    s_score[j] = s * CHONK_ATTN_LONG_SCALE;
                }
            }
        }
        __syncthreads();

        // Online softmax: fold the tile into the running max, rescale the running denominator and the
        // output accumulators, then keep the tile's unnormalised exponentials for the V pass.
        float vmax = -INFINITY;
        for (int j = tid; j < np; j += CHONK_ATTN_LONG_THREADS) {
            vmax = fmaxf(vmax, s_score[j]);
        }
        const float m_new = fmaxf(m_run, chonk_attn_long_block_max(vmax, s_red, lane, warp));
        const float corr = expf(m_run - m_new);
        __syncthreads();  // s_red has been read by every thread; the sum may overwrite it

        float psum = 0.0f;
        for (int j = tid; j < np; j += CHONK_ATTN_LONG_THREADS) {
            const float e = expf(s_score[j] - m_new);
            s_score[j] = e;
            psum += e;
        }
        l_run = l_run * corr + chonk_attn_long_block_sum(psum, s_red, lane, warp);
        m_run = m_new;
        a0 *= corr;
        a1 *= corr;
        a2 *= corr;
        a3 *= corr;
        __syncthreads();  // tile exponentials visible to every thread, s_red free again

        // V tile, reusing the K buffer: thread d owns output dim d for the whole context.
        chonk_attn_long_stage_tile(s_tile, vpool + base, j0, np);
        __syncthreads();
        for (int j = 0; j < np; ++j) {
            const float w = s_score[j];
            const float v = __half2float(s_tile[tid * CHONK_ATTN_LONG_LD + j]);
            switch (j & 3) {
                case 0: a0 = fmaf(w, v, a0); break;
                case 1: a1 = fmaf(w, v, a1); break;
                case 2: a2 = fmaf(w, v, a2); break;
                default: a3 = fmaf(w, v, a3); break;
            }
        }
    }

    out[((size_t) tok * CHONK_ATTN_LONG_HEADS + head) * CHONK_ATTN_LONG_HDIM + tid] =
            ((a0 + a1) + (a2 + a3)) / l_run;
}

// Append one position to both caches (pos in [0, CHONK_ATTN_LONG_MAXPOS)); page_tab may be null.
inline void chonk_attn_long_append(__half * kpool, __half * vpool, const int * page_tab, const float * k,
                                   const float * v, int pos, cudaStream_t stream = nullptr) {
    if (pos < 0 || pos >= CHONK_ATTN_LONG_MAXPOS) {
        return;
    }
    chonk_attn_long_append_kernel<<<1, CHONK_ATTN_LONG_HDIM, 0, stream>>>(kpool, vpool, page_tab, k, v, pos);
}

// Causal attention for n_tok (small batch) query tokens; token tok is at position pos0 + tok and sees
// positions 0..pos0+tok, limited to the n_pos cached ones. Appends must be issued first on the same
// stream. page_tab maps logical pages to physical ones; null means the identity mapping.
inline void chonk_attn_long(const float * q, const __half * kpool, const __half * vpool, const int * page_tab,
                            int pos0, int n_pos, int max_pos, int n_tok, float * out,
                            cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || pos0 < 0 || n_pos <= 0 || n_pos > max_pos || n_pos > CHONK_ATTN_LONG_MAXPOS ||
            pos0 + n_tok > max_pos) {
        return;
    }
    const dim3 grid(CHONK_ATTN_LONG_HEADS, n_tok);
    chonk_attn_long_kernel<<<grid, CHONK_ATTN_LONG_THREADS, 0, stream>>>(q, kpool, vpool, page_tab, pos0, n_pos,
                                                                        out);
}

}  // namespace fnx
