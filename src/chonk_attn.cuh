// NemoChonk's multi-query decode attention (sm_70): 16 query heads x 256, one KV head x 256.
//
// No RoPE and no q/k normalization (this architecture applies neither), and no DSA mask: the sparse
// indexer only kicks in above 2048 positions, which is the range this kernel covers.
//
// The KV cache is f16, laid out [head=1][dim 256][positions]: element (d, p) is kc[d * max_pos + p].
// A step appends one position -- k_new / v_new (f32 projections) rounded once to f16 -- and attends
// from the query token at that position over every cached position 0..p, i.e. the causal mask is the
// position index itself. q is [token][16][256] f32, out is [token][16][256] f32.
//
//   score[p] = (1/16) * sum_d q[h][d] * k[d][p]        f32, f16 K
//   prob[p]  = exp(score[p] - max) / sum               f32 softmax over the attended positions
//   out[h][d]= sum_p prob[p] * v[d][p]                 f32, f16 V
//
// One block per (token, query head), 256 threads. A block reads the cache in tiles of 32 positions
// (coalesced along positions, the contiguous axis) into shared memory: the K tiles feed the scores in
// pass 1, the V tiles the weighted sum in pass 2, and the scores of the whole context -- at most 2048
// floats -- stay in shared memory in between. The 1/16 scale is exact in f32, so the reference's
// multiply by 0.0625 matches bit for bit.
//
// The output accumulation uses four independent f32 accumulators (one per position mod 4), summed as
// (a0 + a1) + (a2 + a3): a fixed order, so the result does not depend on unrolling or scheduling.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fnx {

constexpr int CHONK_ATTN_HEADS = 16;    // query heads
constexpr int CHONK_ATTN_HDIM  = 256;   // head dim, same for q and the single KV head
constexpr int CHONK_ATTN_MAXPOS = 2048; // contexts above this take the DSA path, not this kernel
constexpr int CHONK_ATTN_TILE  = 32;    // cached positions per shared-memory tile
constexpr int CHONK_ATTN_THREADS = CHONK_ATTN_HDIM;
constexpr int CHONK_ATTN_WARPS = CHONK_ATTN_THREADS / 32;
constexpr int CHONK_ATTN_PPW  = CHONK_ATTN_TILE / CHONK_ATTN_WARPS;  // positions per warp per tile
constexpr float CHONK_ATTN_SCALE = 1.0f / 16.0f;

// Number of f16 elements of one cache: [256][max_pos].
inline size_t chonk_attn_cache_elems(int max_pos) {
    return (size_t) CHONK_ATTN_HDIM * (size_t) max_pos;
}

// Append one position: kc[d][pos] = f16(k[d]), vc[d][pos] = f16(v[d]). 256 threads, one per dim.
__global__ __launch_bounds__(CHONK_ATTN_HDIM) void chonk_attn_append_kernel(
        __half * __restrict__ kc, __half * __restrict__ vc, const float * __restrict__ k,
        const float * __restrict__ v, int pos, int max_pos) {
    const int d = threadIdx.x;
    kc[(size_t) d * max_pos + pos] = __float2half_rn(k[d]);
    vc[(size_t) d * max_pos + pos] = __float2half_rn(v[d]);
}

// blockIdx.x = query head, blockIdx.y = token. Token tok sits at position pos0 + tok and attends
// positions 0..pos0+tok (never beyond the n_pos cached positions).
__global__ __launch_bounds__(CHONK_ATTN_THREADS) void chonk_attn_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, float * __restrict__ out) {
    __shared__ float  s_score[CHONK_ATTN_MAXPOS];
    __shared__ __half s_tile[CHONK_ATTN_TILE * CHONK_ATTN_HDIM];
    __shared__ float  s_red[CHONK_ATTN_THREADS];
    __shared__ float  s_max, s_sum;

    const int head = blockIdx.x, tok = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = pos0 + tok;
    const int nvalid = min(pos + 1, n_pos);

    // q dims lane, lane+32, ..., lane+224 of this head: eight per lane, so a warp covers all 256.
    float qv[CHONK_ATTN_HDIM / 32];
    const float * qh = q + ((size_t) tok * CHONK_ATTN_HEADS + head) * CHONK_ATTN_HDIM;
#pragma unroll
    for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) {
        qv[k] = qh[lane + 32 * k];
    }

    // Pass 1: scores of every attended position. Threads read the cache along positions (contiguous in
    // the [dim][pos] layout) and write the tile transposed, so both passes index the tile as [p][d].
    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, nvalid - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int p = e % np, d = e / np;
            s_tile[p * CHONK_ATTN_HDIM + d] = kc[(size_t) d * max_pos + p0 + p];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < CHONK_ATTN_PPW; ++j) {
            const int p = warp * CHONK_ATTN_PPW + j;
            if (p < np) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) {
                    s = fmaf(qv[k], __half2float(s_tile[p * CHONK_ATTN_HDIM + lane + 32 * k]), s);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_down_sync(0xffffffffu, s, off);
                }
                if (lane == 0) {
                    s_score[p0 + p] = s * CHONK_ATTN_SCALE;
                }
            }
        }
    }

    // Softmax over the attended positions: max, then exp and sum, then the normalisation folded into
    // the stored scores so pass 2 only multiplies.
    __syncthreads();
    float m = -INFINITY;
    for (int p = tid; p < nvalid; p += CHONK_ATTN_THREADS) {
        m = fmaxf(m, s_score[p]);
    }
    s_red[tid] = m;
    __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_max = s_red[0];
    }
    __syncthreads();

    const float mx = s_max;
    float sum = 0.0f;
    for (int p = tid; p < nvalid; p += CHONK_ATTN_THREADS) {
        const float e = expf(s_score[p] - mx);
        s_score[p] = e;
        sum += e;
    }
    s_red[tid] = sum;
    __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_sum = s_red[0];
    }
    __syncthreads();

    const float inv = 1.0f / s_sum;
    for (int p = tid; p < nvalid; p += CHONK_ATTN_THREADS) {
        s_score[p] *= inv;
    }

    // Pass 2: out[d] = sum_p prob[p] * v[d][p]; thread d owns one output dim for the whole context.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, nvalid - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int p = e % np, d = e / np;
            s_tile[p * CHONK_ATTN_HDIM + d] = vc[(size_t) d * max_pos + p0 + p];
        }
        __syncthreads();
        // The tile's terms go to their own accumulators and are folded into the running ones once per
        // tile: a two-level (pairwise) sum, so cancelling terms of mixed sign keep their precision.
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int p = 0; p < np; ++p) {
            const float w = s_score[p0 + p];
            const float v = __half2float(s_tile[p * CHONK_ATTN_HDIM + tid]);
            switch (p & 3) {
                case 0: t0 = fmaf(w, v, t0); break;
                case 1: t1 = fmaf(w, v, t1); break;
                case 2: t2 = fmaf(w, v, t2); break;
                default: t3 = fmaf(w, v, t3); break;
            }
        }
        a0 += t0;
        a1 += t1;
        a2 += t2;
        a3 += t3;
    }
    out[((size_t) tok * CHONK_ATTN_HEADS + head) * CHONK_ATTN_HDIM + tid] = (a0 + a1) + (a2 + a3);
}

// A compact cache of n (<= 2048) already-selected positions, layout [dim][n]: one query token attends
// all of them, no mask, no append. The DSA path gathers the kept positions here and calls this.
__global__ __launch_bounds__(CHONK_ATTN_THREADS) void chonk_attn_selected_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int n, float * __restrict__ out) {
    __shared__ float  s_score[CHONK_ATTN_MAXPOS];
    __shared__ __half s_tile[CHONK_ATTN_TILE * CHONK_ATTN_HDIM];
    __shared__ float  s_red[CHONK_ATTN_THREADS];
    __shared__ float  s_max, s_sum;

    const int head = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    float qv[CHONK_ATTN_HDIM / 32];
    const float * qh = q + (size_t) head * CHONK_ATTN_HDIM;
#pragma unroll
    for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) {
        qv[k] = qh[lane + 32 * k];
    }

    for (int p0 = 0; p0 < n; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, n - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int p = e % np, d = e / np;
            s_tile[p * CHONK_ATTN_HDIM + d] = kc[(size_t) d * n + p0 + p];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < CHONK_ATTN_PPW; ++j) {
            const int p = warp * CHONK_ATTN_PPW + j;
            if (p < np) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) {
                    s = fmaf(qv[k], __half2float(s_tile[p * CHONK_ATTN_HDIM + lane + 32 * k]), s);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_down_sync(0xffffffffu, s, off);
                }
                if (lane == 0) {
                    s_score[p0 + p] = s * CHONK_ATTN_SCALE;
                }
            }
        }
    }

    __syncthreads();
    float m = -INFINITY;
    for (int p = tid; p < n; p += CHONK_ATTN_THREADS) {
        m = fmaxf(m, s_score[p]);
    }
    s_red[tid] = m;
    __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_max = s_red[0];
    }
    __syncthreads();

    const float mx = s_max;
    float sum = 0.0f;
    for (int p = tid; p < n; p += CHONK_ATTN_THREADS) {
        const float e = expf(s_score[p] - mx);
        s_score[p] = e;
        sum += e;
    }
    s_red[tid] = sum;
    __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_sum = s_red[0];
    }
    __syncthreads();

    const float inv = 1.0f / s_sum;
    for (int p = tid; p < n; p += CHONK_ATTN_THREADS) {
        s_score[p] *= inv;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p0 = 0; p0 < n; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, n - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int p = e % np, d = e / np;
            s_tile[p * CHONK_ATTN_HDIM + d] = vc[(size_t) d * n + p0 + p];
        }
        __syncthreads();
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int p = 0; p < np; ++p) {
            const float w = s_score[p0 + p];
            const float v = __half2float(s_tile[p * CHONK_ATTN_HDIM + tid]);
            switch (p & 3) {
                case 0: t0 = fmaf(w, v, t0); break;
                case 1: t1 = fmaf(w, v, t1); break;
                case 2: t2 = fmaf(w, v, t2); break;
                default: t3 = fmaf(w, v, t3); break;
            }
        }
        a0 += t0;
        a1 += t1;
        a2 += t2;
        a3 += t3;
    }
    out[(size_t) head * CHONK_ATTN_HDIM + tid] = (a0 + a1) + (a2 + a3);
}

// Gather the kept positions' columns from the big [dim][max_pos] cache into the compact [dim][n] one.
__global__ __launch_bounds__(CHONK_ATTN_HDIM) void chonk_attn_gather_kernel(
        const __half * __restrict__ kc, const __half * __restrict__ vc, int max_pos,
        const int * __restrict__ ids, int n, __half * __restrict__ gk, __half * __restrict__ gv) {
    const int j = blockIdx.x;
    if (j >= n) {
        return;
    }
    const int d = threadIdx.x;
    const int p = ids[j];
    gk[(size_t) d * n + j] = kc[(size_t) d * max_pos + p];
    gv[(size_t) d * n + j] = vc[(size_t) d * max_pos + p];
}

inline void chonk_attn_selected(const float * q, const __half * gk, const __half * gv, int n, float * out,
                                cudaStream_t stream = nullptr) {
    if (n <= 0 || n > CHONK_ATTN_MAXPOS) {
        return;
    }
    chonk_attn_selected_kernel<<<CHONK_ATTN_HEADS, CHONK_ATTN_THREADS, 0, stream>>>(q, gk, gv, n, out);
}

inline void chonk_attn_gather(const __half * kc, const __half * vc, int max_pos, const int * ids, int n,
                              __half * gk, __half * gv, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    chonk_attn_gather_kernel<<<n, CHONK_ATTN_HDIM, 0, stream>>>(kc, vc, max_pos, ids, n, gk, gv);
}

// Append one position to both caches (pos in [0, max_pos)).
inline void chonk_attn_append(__half * kc, __half * vc, const float * k, const float * v, int pos, int max_pos,
                              cudaStream_t stream = nullptr) {
    if (pos < 0 || pos >= max_pos) {
        return;
    }
    chonk_attn_append_kernel<<<1, CHONK_ATTN_HDIM, 0, stream>>>(kc, vc, k, v, pos, max_pos);
}

// Causal attention for n_tok query tokens; token tok is at position pos0 + tok and sees positions
// 0..pos0+tok, limited to the n_pos cached ones. Appends must be issued first on the same stream.
inline void chonk_attn(const float * q, const __half * kc, const __half * vc, int pos0, int n_pos, int max_pos,
                       int n_tok, float * out, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || pos0 < 0 || n_pos <= 0 || n_pos > max_pos || n_pos > CHONK_ATTN_MAXPOS ||
            pos0 + n_tok > max_pos) {
        return;
    }
    const dim3 grid(CHONK_ATTN_HEADS, n_tok);
    chonk_attn_kernel<<<grid, CHONK_ATTN_THREADS, 0, stream>>>(q, kc, vc, pos0, n_pos, max_pos, out);
}

// Graph-friendly decode step: the position lives in device memory, so a captured graph replays at any position.
__global__ void chonk_attn_append_dev_kernel(__half * __restrict__ kc, __half * __restrict__ vc,
                                             const float * __restrict__ k, const float * __restrict__ v,
                                             const int * __restrict__ pos, int max_pos) {
    const int d = threadIdx.x;
    const int p = *pos;
    kc[(size_t) d * max_pos + p] = __float2half_rn(k[d]);
    vc[(size_t) d * max_pos + p] = __float2half_rn(v[d]);
}

// Graph-friendly append: the position comes from device memory (the forward's ctl), so a captured launch replays at
// whatever position the device holds.  Same kernel, same store, as chonk_attn_append.
inline void chonk_attn_append_dev(__half * kc, __half * vc, const float * k, const float * v, const int * pos,
                                  int max_pos, cudaStream_t stream = nullptr) {
    if (pos == nullptr || max_pos <= 0) {
        return;
    }
    chonk_attn_append_dev_kernel<<<1, CHONK_ATTN_HDIM, 0, stream>>>(kc, vc, k, v, pos, max_pos);
}

__global__ __launch_bounds__(CHONK_ATTN_THREADS) void chonk_attn_dev_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        const int * __restrict__ pos, int max_pos, float * __restrict__ out) {
    __shared__ float  s_score[CHONK_ATTN_MAXPOS];
    __shared__ __half s_tile[CHONK_ATTN_TILE * CHONK_ATTN_HDIM];
    __shared__ float  s_red[CHONK_ATTN_THREADS];
    __shared__ float  s_max, s_sum;
    const int head = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = *pos;
    const int nvalid = p + 1;
    float qv[CHONK_ATTN_HDIM / 32];
    const float * qh = q + (size_t) head * CHONK_ATTN_HDIM;
#pragma unroll
    for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) qv[k] = qh[lane + 32 * k];
    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, nvalid - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int pp = e % np, d = e / np;
            s_tile[pp * CHONK_ATTN_HDIM + d] = kc[(size_t) d * max_pos + p0 + pp];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < CHONK_ATTN_PPW; ++j) {
            const int pp = warp * CHONK_ATTN_PPW + j;
            if (pp < np) {
                float sc = 0.0f;
#pragma unroll
                for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k)
                    sc = fmaf(qv[k], __half2float(s_tile[pp * CHONK_ATTN_HDIM + lane + 32 * k]), sc);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sc += __shfl_down_sync(0xffffffffu, sc, off);
                if (lane == 0) s_score[p0 + pp] = sc * CHONK_ATTN_SCALE;
            }
        }
    }
    __syncthreads();
    float m = -INFINITY;
    for (int i = tid; i < nvalid; i += CHONK_ATTN_THREADS) m = fmaxf(m, s_score[i]);
    s_red[tid] = m; __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    if (tid == 0) s_max = s_red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int i = tid; i < nvalid; i += CHONK_ATTN_THREADS) {
        const float e = expf(s_score[i] - s_max);
        s_score[i] = e;
        sum += e;
    }
    s_red[tid] = sum; __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0) s_sum = s_red[0];
    __syncthreads();
    const float inv = 1.0f / s_sum;
    for (int i = tid; i < nvalid; i += CHONK_ATTN_THREADS) s_score[i] *= inv;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, nvalid - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int pp = e % np, d = e / np;
            s_tile[pp * CHONK_ATTN_HDIM + d] = vc[(size_t) d * max_pos + p0 + pp];
        }
        __syncthreads();
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int i = 0; i < np; ++i) {
            const float w = s_score[p0 + i];
            const float v = __half2float(s_tile[i * CHONK_ATTN_HDIM + tid]);
            switch (i & 3) { case 0: t0 = fmaf(w, v, t0); break; case 1: t1 = fmaf(w, v, t1); break;
                             case 2: t2 = fmaf(w, v, t2); break; default: t3 = fmaf(w, v, t3); break; }
        }
        a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    }
    out[(size_t) head * CHONK_ATTN_HDIM + tid] = (a0 + a1) + (a2 + a3);
}

inline void chonk_attn_step_dev(const float * q, const float * k, const float * v, __half * kc, __half * vc,
                                const int * pos, int max_pos, float * out, cudaStream_t stream = nullptr) {
    chonk_attn_append_dev_kernel<<<1, CHONK_ATTN_HDIM, 0, stream>>>(kc, vc, k, v, pos, max_pos);
    chonk_attn_dev_kernel<<<CHONK_ATTN_HEADS, CHONK_ATTN_THREADS, 0, stream>>>(q, kc, vc, pos, max_pos, out);
}

// One decode step: append the position's k/v, then attend from the single query token at it.
inline void chonk_attn_step(const float * q, const float * k, const float * v, __half * kc, __half * vc, int pos,
                            int max_pos, float * out, cudaStream_t stream = nullptr) {
    chonk_attn_append(kc, vc, k, v, pos, max_pos, stream);
    chonk_attn(q, kc, vc, pos, pos + 1, max_pos, 1, out, stream);
}

}  // namespace fnx
