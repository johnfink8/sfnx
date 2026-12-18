// NemoChonk's multi-query decode attention (sm_70) on an int8 KV cache: 16 query heads x 256, one KV
// head x 256. Same mathematics as chonk_attn.cuh -- no RoPE, no q/k normalization, no DSA mask, causal
// by position, scale 1/16 -- but K and V are stored as symmetric int8 with one f32 scale per token per
// dimension group (GROUP = 32 dims by default, i.e. eight scales per 256-dim row; GROUP = 256 gives a
// single scale per token per tensor).
//
//   k[d][p] = (float) kc[d][p] * ks[d / GROUP][p]        symmetric: kc in [-127, 127]
//   v[d][p] = (float) vc[d][p] * vs[d / GROUP][p]
//   score[p]  = (1/16) * sum_d q[h][d] * k[d][p]         f32 accumulation over int8 operands
//   prob[p]   = exp(score[p] - max) / sum                f32 softmax over the attended positions
//   out[h][d] = sum_p prob[p] * v[d][p]                  f32 accumulation, prob folded with vs
//
// Storage: kc / vc are int8 [dim 256][max_pos], ks / vs are f32 [NGROUPS][max_pos] -- positions
// contiguous, exactly the axis the kernel walks, so both arrays are read coalesced along positions.
// One token costs 2 * (256 + 4 * NG) bytes against f16's 1024: 576 bytes at GROUP = 32 (43.75% saved),
// 520 bytes at GROUP = 256 (49.2% saved).
//
// The append kernel computes the row's (or group's) abs-max with one warp per 32 dims (GROUP = 32) or a
// block reduction (GROUP = 256), writes scale = amax / 127, and rounds each element with
// __float2int_rn(x / scale), clamped to [-127, 127] (the symmetric range, so negation is exact and no
// code is wasted). A zero row gets scale 1 and all-zero codes.
//
// The attention kernel keeps chonk_attn.cuh's structure: one block per (token, query head), 256
// threads, the K tiles feed the scores in pass 1, the V tiles the weighted sum in pass 2, and the
// scores of the whole context stay in shared memory in between. Scores use the same per-lane dim set
// (lane, lane+32, ..., lane+224), the same warp shuffle reduction and the same 1/16 scale; the output
// uses the same four f32 accumulators folded as (a0 + a1) + (a2 + a3). GROUP = 32 aligns each lane's
// k-th dim with group k (dims lane+32k lie in group k), so a lane applies eight group scales; GROUP =
// 256 applies the one scale once per position.
//
// The compact (already-selected) cache and gather of the DSA path are here too, in the same [dim][n]
// layout, so a kept set carries its own scales.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_attn.cuh"

namespace fnx {

constexpr int CHONK_ATTN_INT8_GROUP = 32;  // dims per f32 scale; 256 = one scale per row

template <int GROUP = CHONK_ATTN_INT8_GROUP>
constexpr int chonk_attn_int8_groups() {
    static_assert(GROUP == 32 || GROUP == CHONK_ATTN_HDIM, "int8 KV group must be 32 or 256 dims");
    return CHONK_ATTN_HDIM / GROUP;
}

// Bytes of one int8 cache (K or V): codes [256][max_pos] plus f32 scales [NGROUPS][max_pos].
template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline size_t chonk_attn_int8_cache_bytes(int max_pos) {
    return (size_t) CHONK_ATTN_HDIM * (size_t) max_pos +
            sizeof(float) * (size_t) chonk_attn_int8_groups<GROUP>() * (size_t) max_pos;
}

// Bytes of the whole KV cache (K and V) for one token, scales included.
template <int GROUP = CHONK_ATTN_INT8_GROUP>
constexpr float chonk_attn_int8_bytes_per_token() {
    return 2.0f * ((float) CHONK_ATTN_HDIM + 4.0f * (float) (CHONK_ATTN_HDIM / GROUP));
}

// Bytes per token of the f16 cache this replaces, for the same head shape.
constexpr float chonk_attn_f16_bytes_per_token() {
    return 2.0f * 2.0f * (float) CHONK_ATTN_HDIM;
}

// Shared state of one attention block; the caller owns it so the two kernels share one implementation.
template <int GROUP = CHONK_ATTN_INT8_GROUP>
struct chonk_attn_int8_smem {
    float s_score[CHONK_ATTN_MAXPOS];
    int8_t s_tile[CHONK_ATTN_TILE * CHONK_ATTN_HDIM];
    float s_ksc[chonk_attn_int8_groups<GROUP>() * CHONK_ATTN_TILE];
    float s_vsc[chonk_attn_int8_groups<GROUP>() * CHONK_ATTN_TILE];
    float s_red[CHONK_ATTN_THREADS];
    float s_max, s_sum;
};

// Round one f32 to the symmetric int8 range at this row's (or group's) scale.
__device__ __forceinline__ int8_t chonk_attn_int8_code(float x, float scale) {
    int q = __float2int_rn(x / scale);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return (int8_t) q;
}

// Append one position: kc[d][pos] = int8(k[d] / scale), ks[g][pos] = scale. 256 threads, one per dim;
// warp w owns dims 32w..32w+31, which is exactly group w at GROUP = 32.
template <int GROUP>
__device__ __forceinline__ void chonk_attn_int8_append_body(
        int8_t * __restrict__ kc, int8_t * __restrict__ vc, float * __restrict__ ks, float * __restrict__ vs,
        const float * __restrict__ k, const float * __restrict__ v, int pos, int max_pos) {
    const int tid = threadIdx.x;
    __shared__ float s_amax[2 * CHONK_ATTN_WARPS];
    __shared__ float s_scale[2];

    float ak = fabsf(k[tid]), av = fabsf(v[tid]);
    float scale_k, scale_v;
    if constexpr (GROUP == CHONK_ATTN_INT8_GROUP) {
        // One warp per group: lane 0 writes that group's scale.
        const int g = tid >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ak = fmaxf(ak, __shfl_down_sync(0xffffffffu, ak, off));
            av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, off));
        }
        scale_k = (ak > 0.0f ? ak : 127.0f) / 127.0f;
        scale_v = (av > 0.0f ? av : 127.0f) / 127.0f;
        if ((tid & 31) == 0) {
            ks[(size_t) g * max_pos + pos] = scale_k;
            vs[(size_t) g * max_pos + pos] = scale_v;
        }
        scale_k = __shfl_sync(0xffffffffu, scale_k, 0);
        scale_v = __shfl_sync(0xffffffffu, scale_v, 0);
    } else {
        // One scale per row: block-wide max.
        const int warp = tid >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ak = fmaxf(ak, __shfl_down_sync(0xffffffffu, ak, off));
            av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, off));
        }
        if ((tid & 31) == 0) {
            s_amax[warp] = ak;
            s_amax[CHONK_ATTN_WARPS + warp] = av;
        }
        __syncthreads();
        float mk = 0.0f, mv = 0.0f;
        if (tid < CHONK_ATTN_WARPS) mk = s_amax[tid];
        if (tid >= CHONK_ATTN_WARPS && tid < 2 * CHONK_ATTN_WARPS) mv = s_amax[tid];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mk = fmaxf(mk, __shfl_down_sync(0xffffffffu, mk, off));
            mv = fmaxf(mv, __shfl_down_sync(0xffffffffu, mv, off));
        }
        scale_k = (mk > 0.0f ? mk : 127.0f) / 127.0f;
        scale_v = (mv > 0.0f ? mv : 127.0f) / 127.0f;
        if (tid == 0) {
            ks[pos] = scale_k;
            vs[pos] = scale_v;
            s_scale[0] = scale_k;
            s_scale[1] = scale_v;
        }
        __syncthreads();
        scale_k = s_scale[0];
        scale_v = s_scale[1];
    }
    kc[(size_t) tid * max_pos + pos] = chonk_attn_int8_code(k[tid], scale_k);
    vc[(size_t) tid * max_pos + pos] = chonk_attn_int8_code(v[tid], scale_v);
}

template <int GROUP>
__global__ __launch_bounds__(CHONK_ATTN_HDIM) void chonk_attn_int8_append_kernel(
        int8_t * __restrict__ kc, int8_t * __restrict__ vc, float * __restrict__ ks, float * __restrict__ vs,
        const float * __restrict__ k, const float * __restrict__ v, int pos, int max_pos) {
    chonk_attn_int8_append_body<GROUP>(kc, vc, ks, vs, k, v, pos, max_pos);
}

// Shared body of the causal and the compact kernels. nvalid positions (contiguous from 0) are attended;
// the cache is [dim][stride] and qh/out are this block's head. GROUP scales are read into shared per
// tile alongside the int8 codes.
template <int GROUP>
__device__ __forceinline__ void chonk_attn_int8_attn(
        const float * __restrict__ qh, const int8_t * __restrict__ kc, const int8_t * __restrict__ vc,
        const float * __restrict__ ks, const float * __restrict__ vs, int nvalid, int stride,
        chonk_attn_int8_smem<GROUP> & sm, float * __restrict__ out) {
    constexpr int NG = CHONK_ATTN_HDIM / GROUP;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // q dims lane, lane+32, ..., lane+224 of this head: eight per lane, as in chonk_attn.cuh.
    float qv[CHONK_ATTN_HDIM / 32];
#pragma unroll
    for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) qv[k] = qh[lane + 32 * k];

    // Pass 1: scores of every attended position.
    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, nvalid - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int p = e % np, d = e / np;
            sm.s_tile[p * CHONK_ATTN_HDIM + d] = kc[(size_t) d * stride + p0 + p];
        }
        for (int e = tid; e < np * NG; e += CHONK_ATTN_THREADS) {
            const int p = e % np, g = e / np;
            sm.s_ksc[g * CHONK_ATTN_TILE + p] = ks[(size_t) g * stride + p0 + p];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < CHONK_ATTN_PPW; ++j) {
            const int p = warp * CHONK_ATTN_PPW + j;
            if (p < np) {
                float s = 0.0f;
                if constexpr (GROUP == CHONK_ATTN_HDIM) {
                    // One scale per position: the int8 dot is exact in f32, then one scaling.
#pragma unroll
                    for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) {
                        s = fmaf(qv[k], (float) (int) sm.s_tile[p * CHONK_ATTN_HDIM + lane + 32 * k], s);
                    }
                    s *= sm.s_ksc[p];
                } else {
#pragma unroll
                    for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) {
                        const int g = (lane + 32 * k) / GROUP;
                        s = fmaf(qv[k] * sm.s_ksc[g * CHONK_ATTN_TILE + p],
                                 (float) (int) sm.s_tile[p * CHONK_ATTN_HDIM + lane + 32 * k], s);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                if (lane == 0) sm.s_score[p0 + p] = s * CHONK_ATTN_SCALE;
            }
        }
    }

    // Softmax over the attended positions, as in chonk_attn.cuh.
    __syncthreads();
    float m = -INFINITY;
    for (int p = tid; p < nvalid; p += CHONK_ATTN_THREADS) m = fmaxf(m, sm.s_score[p]);
    sm.s_red[tid] = m;
    __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) sm.s_red[tid] = fmaxf(sm.s_red[tid], sm.s_red[tid + off]);
        __syncthreads();
    }
    if (tid == 0) sm.s_max = sm.s_red[0];
    __syncthreads();

    const float mx = sm.s_max;
    float sum = 0.0f;
    for (int p = tid; p < nvalid; p += CHONK_ATTN_THREADS) {
        const float e = expf(sm.s_score[p] - mx);
        sm.s_score[p] = e;
        sum += e;
    }
    sm.s_red[tid] = sum;
    __syncthreads();
    for (int off = CHONK_ATTN_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) sm.s_red[tid] += sm.s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0) sm.s_sum = sm.s_red[0];
    __syncthreads();

    const float inv = 1.0f / sm.s_sum;
    for (int p = tid; p < nvalid; p += CHONK_ATTN_THREADS) sm.s_score[p] *= inv;

    // Pass 2: out[d] = sum_p prob[p] * v[d][p]; thread d owns one output dim and one scale group.
    const int gd = tid / GROUP;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, nvalid - p0);
        __syncthreads();
        for (int e = tid; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
            const int p = e % np, d = e / np;
            sm.s_tile[p * CHONK_ATTN_HDIM + d] = vc[(size_t) d * stride + p0 + p];
        }
        for (int e = tid; e < np * NG; e += CHONK_ATTN_THREADS) {
            const int p = e % np, g = e / np;
            sm.s_vsc[g * CHONK_ATTN_TILE + p] = vs[(size_t) g * stride + p0 + p];
        }
        __syncthreads();
        // Same two-level (pairwise) f32 accumulation as the f16 kernel.
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int p = 0; p < np; ++p) {
            const float w = sm.s_score[p0 + p] * sm.s_vsc[gd * CHONK_ATTN_TILE + p];
            const float v = (float) (int) sm.s_tile[p * CHONK_ATTN_HDIM + tid];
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
    out[tid] = (a0 + a1) + (a2 + a3);
}

// blockIdx.x = query head, blockIdx.y = token. Token tok sits at position pos0 + tok and attends
// positions 0..pos0+tok (never beyond the n_pos cached positions).
template <int GROUP>
__global__ __launch_bounds__(CHONK_ATTN_THREADS) void chonk_attn_int8_kernel(
        const float * __restrict__ q, const int8_t * __restrict__ kc, const int8_t * __restrict__ vc,
        const float * __restrict__ ks, const float * __restrict__ vs, int pos0, int n_pos, int max_pos,
        float * __restrict__ out) {
    __shared__ chonk_attn_int8_smem<GROUP> sm;
    const int head = blockIdx.x, tok = blockIdx.y;
    const int pos = pos0 + tok;
    const int nvalid = min(pos + 1, n_pos);
    chonk_attn_int8_attn<GROUP>(q + ((size_t) tok * CHONK_ATTN_HEADS + head) * CHONK_ATTN_HDIM, kc, vc, ks, vs,
                                nvalid, max_pos, sm,
                                out + ((size_t) tok * CHONK_ATTN_HEADS + head) * CHONK_ATTN_HDIM);
}

// A compact cache of n (<= 2048) already-selected positions, layout [dim][n] and scales [g][n]: one
// query token attends all of them, no mask, no append.
template <int GROUP>
__global__ __launch_bounds__(CHONK_ATTN_THREADS) void chonk_attn_int8_selected_kernel(
        const float * __restrict__ q, const int8_t * __restrict__ kc, const int8_t * __restrict__ vc,
        const float * __restrict__ ks, const float * __restrict__ vs, int n, float * __restrict__ out) {
    __shared__ chonk_attn_int8_smem<GROUP> sm;
    const int head = blockIdx.x;
    chonk_attn_int8_attn<GROUP>(q + (size_t) head * CHONK_ATTN_HDIM, kc, vc, ks, vs, n, n, sm,
                                out + (size_t) head * CHONK_ATTN_HDIM);
}

// Gather the kept positions' columns (codes and scales) into the compact caches.
template <int GROUP>
__global__ __launch_bounds__(CHONK_ATTN_HDIM) void chonk_attn_int8_gather_kernel(
        const int8_t * __restrict__ kc, const int8_t * __restrict__ vc, const float * __restrict__ ks,
        const float * __restrict__ vs, int max_pos, const int * __restrict__ ids, int n, int8_t * __restrict__ gk,
        int8_t * __restrict__ gv, float * __restrict__ gks, float * __restrict__ gvs) {
    constexpr int NG = CHONK_ATTN_HDIM / GROUP;
    const int j = blockIdx.x;
    if (j >= n) {
        return;
    }
    const int p = ids[j];
    if (threadIdx.x < CHONK_ATTN_HDIM) {
        const int d = threadIdx.x;
        gk[(size_t) d * n + j] = kc[(size_t) d * max_pos + p];
        gv[(size_t) d * n + j] = vc[(size_t) d * max_pos + p];
    }
    if (threadIdx.x < NG) {
        const int g = threadIdx.x;
        gks[(size_t) g * n + j] = ks[(size_t) g * max_pos + p];
        gvs[(size_t) g * n + j] = vs[(size_t) g * max_pos + p];
    }
}

// Graph-friendly step: the position lives in device memory.
template <int GROUP>
__global__ __launch_bounds__(CHONK_ATTN_HDIM) void chonk_attn_int8_append_dev_kernel(
        int8_t * __restrict__ kc, int8_t * __restrict__ vc, float * __restrict__ ks, float * __restrict__ vs,
        const float * __restrict__ k, const float * __restrict__ v, const int * __restrict__ pos, int max_pos) {
    chonk_attn_int8_append_body<GROUP>(kc, vc, ks, vs, k, v, *pos, max_pos);
}

template <int GROUP>
__global__ __launch_bounds__(CHONK_ATTN_THREADS) void chonk_attn_int8_dev_kernel(
        const float * __restrict__ q, const int8_t * __restrict__ kc, const int8_t * __restrict__ vc,
        const float * __restrict__ ks, const float * __restrict__ vs, const int * __restrict__ pos, int max_pos,
        float * __restrict__ out) {
    __shared__ chonk_attn_int8_smem<GROUP> sm;
    const int head = blockIdx.x;
    chonk_attn_int8_attn<GROUP>(q + (size_t) head * CHONK_ATTN_HDIM, kc, vc, ks, vs, *pos + 1, max_pos, sm,
                                out + (size_t) head * CHONK_ATTN_HDIM);
}

// Append one position to both int8 caches (pos in [0, max_pos)).
template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline void chonk_attn_int8_append(int8_t * kc, int8_t * vc, float * ks, float * vs, const float * k, const float * v,
                                   int pos, int max_pos, cudaStream_t stream = nullptr) {
    if (pos < 0 || pos >= max_pos) {
        return;
    }
    chonk_attn_int8_append_kernel<GROUP><<<1, CHONK_ATTN_HDIM, 0, stream>>>(kc, vc, ks, vs, k, v, pos, max_pos);
}

template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline void chonk_attn_int8_append_dev(int8_t * kc, int8_t * vc, float * ks, float * vs, const float * k,
                                       const float * v, const int * pos, int max_pos, cudaStream_t stream = nullptr) {
    chonk_attn_int8_append_dev_kernel<GROUP><<<1, CHONK_ATTN_HDIM, 0, stream>>>(kc, vc, ks, vs, k, v, pos, max_pos);
}

// Causal attention for n_tok query tokens; token tok is at position pos0 + tok and sees positions
// 0..pos0+tok, limited to the n_pos cached ones. Appends must be issued first on the same stream.
template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline void chonk_attn_int8(const float * q, const int8_t * kc, const int8_t * vc, const float * ks,
                            const float * vs, int pos0, int n_pos, int max_pos, int n_tok, float * out,
                            cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || pos0 < 0 || n_pos <= 0 || n_pos > max_pos || n_pos > CHONK_ATTN_MAXPOS ||
            pos0 + n_tok > max_pos) {
        return;
    }
    const dim3 grid(CHONK_ATTN_HEADS, n_tok);
    chonk_attn_int8_kernel<GROUP><<<grid, CHONK_ATTN_THREADS, 0, stream>>>(q, kc, vc, ks, vs, pos0, n_pos, max_pos,
                                                                          out);
}

template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline void chonk_attn_int8_selected(const float * q, const int8_t * gk, const int8_t * gv, const float * gks,
                                     const float * gvs, int n, float * out, cudaStream_t stream = nullptr) {
    if (n <= 0 || n > CHONK_ATTN_MAXPOS) {
        return;
    }
    chonk_attn_int8_selected_kernel<GROUP><<<CHONK_ATTN_HEADS, CHONK_ATTN_THREADS, 0, stream>>>(q, gk, gv, gks, gvs,
                                                                                                n, out);
}

template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline void chonk_attn_int8_gather(const int8_t * kc, const int8_t * vc, const float * ks, const float * vs,
                                   int max_pos, const int * ids, int n, int8_t * gk, int8_t * gv, float * gks,
                                   float * gvs, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    chonk_attn_int8_gather_kernel<GROUP><<<n, CHONK_ATTN_HDIM, 0, stream>>>(kc, vc, ks, vs, max_pos, ids, n, gk, gv,
                                                                           gks, gvs);
}

// One decode step on a host position: append the position's k/v, then attend from it.
template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline void chonk_attn_int8_step(const float * q, const float * k, const float * v, int8_t * kc, int8_t * vc,
                                 float * ks, float * vs, int pos, int max_pos, float * out,
                                 cudaStream_t stream = nullptr) {
    chonk_attn_int8_append<GROUP>(kc, vc, ks, vs, k, v, pos, max_pos, stream);
    chonk_attn_int8<GROUP>(q, kc, vc, ks, vs, pos, pos + 1, max_pos, 1, out, stream);
}

// One decode step with the position in device memory, replayable in a captured graph.
template <int GROUP = CHONK_ATTN_INT8_GROUP>
inline void chonk_attn_int8_step_dev(const float * q, const float * k, const float * v, int8_t * kc, int8_t * vc,
                                     float * ks, float * vs, const int * pos, int max_pos, float * out,
                                     cudaStream_t stream = nullptr) {
    chonk_attn_int8_append_dev<GROUP>(kc, vc, ks, vs, k, v, pos, max_pos, stream);
    chonk_attn_int8_dev_kernel<GROUP><<<CHONK_ATTN_HEADS, CHONK_ATTN_THREADS, 0, stream>>>(q, kc, vc, ks, vs, pos,
                                                                                          max_pos, out);
}

}  // namespace fnx
