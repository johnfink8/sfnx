// NemoChonk's multi-query decode attention (sm_70) on an int8 KV cache: 16 query heads x 256, one KV
// head x 256. Same mathematics as chonk_attn.cuh -- no RoPE, no q/k normalization, no DSA mask, causal
// by position, scale 1/16 -- but K and V are stored as symmetric int8 with one f32 scale per token per
// dimension group (GROUP dims, a multiple of 8 dividing 256: 32 by default, i.e. eight scales per
// 256-dim row; GROUP = 256 gives a single scale per token per tensor).
//
//   k[d][p] = (float) kc[d][p] * ks[d / GROUP][p]        symmetric: kc in [-127, 127]
//   v[d][p] = (float) vc[d][p] * vs[d / GROUP][p]
//   score[p]  = (1/16) * sum_d q[h][d] * k[d][p]         f32 accumulation over int8 operands
//   prob[p]   = exp(score[p] - max) / sum                f32 softmax over the attended positions
//   out[h][d] = sum_p prob[p] * v[d][p]                  f32 accumulation, prob folded with vs
//
// Storage: kc / vc are int8 [dim 256][max_pos], ks / vs are f32 [NGROUPS][max_pos] -- positions
// contiguous, exactly the axis the kernel walks, so both arrays are read coalesced along positions.
// kc / vc must be 4-byte aligned (cudaMalloc's and the arena's are): the tile sweep reads four
// positions at a time when the cache stride allows it.
// One token costs 2 * (256 + 4 * NG) bytes against f16's 1024: 576 at GROUP = 32 (43.75% saved), 520 at
// GROUP = 256 (49.2%), 640 at GROUP = 16 (37.5%), 768 at GROUP = 8 (25%). The accuracy each buys is in
// tools/chonk_attn_int8_test.cu; finer groups trade bytes for quantization headroom (8-bit uniform is
// at its error floor around 1e-3 absolute per output at 2048 positions on N(0,1) data).
//
// The append kernel computes each group's abs-max (a segmented warp reduction for GROUP <= 32, warp
// maxima combined across the group's warps above that), writes scale = amax / 127, and rounds each
// element with __float2int_rn(x / scale), clamped to [-127, 127] (the symmetric range, so negation is
// exact and no code is wasted). A group that is all zero gets scale 1 and all-zero codes.
//
// The attention kernel keeps chonk_attn.cuh's structure: one block per (token, query head), 256
// threads, the K tiles feed the scores in pass 1, the V tiles the weighted sum in pass 2, and the
// scores of the whole context stay in shared memory in between. Each lane owns eight *contiguous*
// dims (lane*8 .. lane*8+7), so one 8-byte shared load covers its int8 codes and -- GROUP being a
// multiple of 8 -- they all share one scale. The warp shuffle reduction and the 1/16 scale are
// chonk_attn.cuh's; the output uses the same four f32 accumulators folded as (a0 + a1) + (a2 + a3).
// All attention arithmetic is f32: the int8 dot is exact in f32, V is scaled by prob * scale.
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
// Shared tile strides, all padded by one word: the K tile is [p][d] (256 dims padded) and the V tile is
// [d][p] (32 positions padded), so neither sweep hammers one bank; the scale rows are padded to 36 so
// the pass-2 float4 scale read is 16-byte aligned and rows land on different banks.
constexpr int CHONK_ATTN_INT8_TSTRIDE = CHONK_ATTN_HDIM + 4;
constexpr int CHONK_ATTN_INT8_VSTRIDE = CHONK_ATTN_TILE + 4;
constexpr int CHONK_ATTN_INT8_SSTRIDE = CHONK_ATTN_TILE + 4;

template <int GROUP = CHONK_ATTN_INT8_GROUP>
constexpr int chonk_attn_int8_groups() {
    static_assert(GROUP >= 8 && GROUP <= CHONK_ATTN_HDIM && GROUP % 8 == 0 && CHONK_ATTN_HDIM % GROUP == 0,
                  "int8 KV group must be a multiple of 8 dims dividing 256");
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
    int8_t s_tile[CHONK_ATTN_TILE * CHONK_ATTN_INT8_TSTRIDE];
    int8_t s_vtile[CHONK_ATTN_HDIM * CHONK_ATTN_INT8_VSTRIDE];
    float s_ksc[chonk_attn_int8_groups<GROUP>() * CHONK_ATTN_INT8_SSTRIDE];
    float s_vsc[chonk_attn_int8_groups<GROUP>() * CHONK_ATTN_INT8_SSTRIDE];
    float s_red[CHONK_ATTN_THREADS];
    float s_max, s_sum;
};

// Round one f32 to the symmetric int8 range at this row's (or group's) scale.
__device__ __forceinline__ int8_t chonk_attn_int8_code(float x, float scale) {
    int q = __float2int_rn(x / scale);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return (int8_t) q;
}

// Append one position: kc[d][pos] = int8(k[d] / scale), ks[g][pos] = scale. 256 threads, one per dim.
// A group is 8, 16 or 32 lanes of one warp (segmented warp reduction), or GROUP/32 whole warps
// (warp reduction, then the group's warps combined), so any multiple of 8 dims divides cleanly.
template <int GROUP>
__device__ __forceinline__ void chonk_attn_int8_append_body(
        int8_t * __restrict__ kc, int8_t * __restrict__ vc, float * __restrict__ ks, float * __restrict__ vs,
        const float * __restrict__ k, const float * __restrict__ v, int pos, int max_pos) {
    constexpr int NG = CHONK_ATTN_HDIM / GROUP;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float s_scale[2 * (CHONK_ATTN_HDIM / 8)];  // NG <= 32 for GROUP >= 8
    __shared__ float s_wmax[2 * CHONK_ATTN_WARPS];

    float ak = fabsf(k[tid]), av = fabsf(v[tid]);
    if constexpr (GROUP <= 32) {
#pragma unroll
        for (int off = GROUP / 2; off > 0; off >>= 1) {
            ak = fmaxf(ak, __shfl_down_sync(0xffffffffu, ak, off));
            av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, off));
        }
        if ((lane & (GROUP - 1)) == 0) {
            const int g = tid / GROUP;
            s_scale[g] = (ak > 0.0f ? ak : 127.0f) / 127.0f;
            s_scale[NG + g] = (av > 0.0f ? av : 127.0f) / 127.0f;
        }
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ak = fmaxf(ak, __shfl_down_sync(0xffffffffu, ak, off));
            av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, off));
        }
        if (lane == 0) {
            s_wmax[warp] = ak;
            s_wmax[CHONK_ATTN_WARPS + warp] = av;
        }
        __syncthreads();
        if (tid < 2 * NG) {
            const bool is_v = tid >= NG;
            const int g = tid - (is_v ? NG : 0);
            const float * src = s_wmax + (is_v ? CHONK_ATTN_WARPS : 0);
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < GROUP / 32; ++w) a = fmaxf(a, src[g * (GROUP / 32) + w]);
            s_scale[tid] = (a > 0.0f ? a : 127.0f) / 127.0f;
        }
    }
    __syncthreads();
    if (tid < NG) {
        ks[(size_t) tid * max_pos + pos] = s_scale[tid];
        vs[(size_t) tid * max_pos + pos] = s_scale[NG + tid];
    }
    const float scale_k = s_scale[tid / GROUP];
    const float scale_v = s_scale[NG + tid / GROUP];
    kc[(size_t) tid * max_pos + pos] = chonk_attn_int8_code(k[tid], scale_k);
    vc[(size_t) tid * max_pos + pos] = chonk_attn_int8_code(v[tid], scale_v);
}

template <int GROUP>
__global__ __launch_bounds__(CHONK_ATTN_HDIM) void chonk_attn_int8_append_kernel(
        int8_t * __restrict__ kc, int8_t * __restrict__ vc, float * __restrict__ ks, float * __restrict__ vs,
        const float * __restrict__ k, const float * __restrict__ v, int pos, int max_pos) {
    chonk_attn_int8_append_body<GROUP>(kc, vc, ks, vs, k, v, pos, max_pos);
}

// Cache column block -> shared [p][d] tile. When the cache stride is a multiple of four (always for the
// big cache), each thread reads four consecutive positions of one dim with a single 32-bit load, a
// quarter of the requests of a byte-at-a-time sweep; the tail positions go scalar.
template <bool VEC4>
__device__ __forceinline__ void chonk_attn_int8_tile_load(int8_t * __restrict__ tile,
                                                          const int8_t * __restrict__ src, int stride, int p0,
                                                          int np) {
    if constexpr (VEC4) {
        const int nv = np & ~3;
        if (nv) {
            const int groups = nv / 4;
            for (int e = threadIdx.x; e < groups * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
                const int p4 = e % groups, d = e / groups;
                const int p = p4 * 4;
                const int w = *reinterpret_cast<const int *>(src + (size_t) d * stride + p0 + p);
                tile[(p + 0) * CHONK_ATTN_INT8_TSTRIDE + d] = (int8_t) (w);
                tile[(p + 1) * CHONK_ATTN_INT8_TSTRIDE + d] = (int8_t) (w >> 8);
                tile[(p + 2) * CHONK_ATTN_INT8_TSTRIDE + d] = (int8_t) (w >> 16);
                tile[(p + 3) * CHONK_ATTN_INT8_TSTRIDE + d] = (int8_t) (w >> 24);
            }
            if (np > nv) {
                const int tail = np - nv;
                for (int e = threadIdx.x; e < tail * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
                    const int p = nv + e % tail, d = e / tail;
                    tile[p * CHONK_ATTN_INT8_TSTRIDE + d] = src[(size_t) d * stride + p0 + p];
                }
            }
            return;
        }
    }
    for (int e = threadIdx.x; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
        const int p = e % np, d = e / np;
        tile[p * CHONK_ATTN_INT8_TSTRIDE + d] = src[(size_t) d * stride + p0 + p];
    }
}

// Cache column block -> shared [d][p] tile for the value pass: four consecutive positions of one dim are
// one 32-bit copy (the destination is padded to 4 bytes per row, so the store stays aligned).
template <bool VEC4>
__device__ __forceinline__ void chonk_attn_int8_vtile_load(int8_t * __restrict__ tile,
                                                           const int8_t * __restrict__ src, int stride, int p0,
                                                           int np) {
    if constexpr (VEC4) {
        const int nv = np & ~3;
        if (nv) {
            const int groups = nv / 4;
            for (int e = threadIdx.x; e < groups * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
                const int p4 = e % groups, d = e / groups, p = p4 * 4;
                const int w = *reinterpret_cast<const int *>(src + (size_t) d * stride + p0 + p);
                *reinterpret_cast<int *>(&tile[d * CHONK_ATTN_INT8_VSTRIDE + p]) = w;
            }
            if (np > nv) {
                const int tail = np - nv;
                for (int e = threadIdx.x; e < tail * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
                    const int p = nv + e % tail, d = e / tail;
                    tile[d * CHONK_ATTN_INT8_VSTRIDE + p] = src[(size_t) d * stride + p0 + p];
                }
            }
            return;
        }
    }
    for (int e = threadIdx.x; e < np * CHONK_ATTN_HDIM; e += CHONK_ATTN_THREADS) {
        const int p = e % np, d = e / np;
        tile[d * CHONK_ATTN_INT8_VSTRIDE + p] = src[(size_t) d * stride + p0 + p];
    }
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

    // q dims lane*8 .. lane*8+7 of this head: eight contiguous per lane, so one 8-byte shared load
    // covers a lane's int8 codes and (GROUP being a multiple of 8) one scale group per lane.
    float qv[CHONK_ATTN_HDIM / 32];
#pragma unroll
    for (int k = 0; k < CHONK_ATTN_HDIM / 32; ++k) qv[k] = qh[lane * 8 + k];

    // Pass 1: scores of every attended position.
    for (int p0 = 0; p0 < nvalid; p0 += CHONK_ATTN_TILE) {
        const int np = min(CHONK_ATTN_TILE, nvalid - p0);
        __syncthreads();
        if ((stride & 3) == 0) {
            chonk_attn_int8_tile_load<true>(sm.s_tile, kc, stride, p0, np);
        } else {
            chonk_attn_int8_tile_load<false>(sm.s_tile, kc, stride, p0, np);
        }
        for (int e = tid; e < np * NG; e += CHONK_ATTN_THREADS) {
            const int p = e % np, g = e / np;
            sm.s_ksc[g * CHONK_ATTN_INT8_SSTRIDE + p] = ks[(size_t) g * stride + p0 + p];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < CHONK_ATTN_PPW; ++j) {
            const int p = warp * CHONK_ATTN_PPW + j;
            if (p < np) {
                // The lane's eight contiguous dims lie in one group, so the int8 dot is one f32 sum
                // and one scaling. The int8 values themselves are exact in f32.
                const int * w = reinterpret_cast<const int *>(&sm.s_tile[p * CHONK_ATTN_INT8_TSTRIDE + lane * 8]);
                const int lo = w[0], hi = w[1];
                float s = 0.0f;
                s = fmaf(qv[0], (float) (int8_t) (lo), s);
                s = fmaf(qv[1], (float) (int8_t) (lo >> 8), s);
                s = fmaf(qv[2], (float) (int8_t) (lo >> 16), s);
                s = fmaf(qv[3], (float) (int8_t) (lo >> 24), s);
                s = fmaf(qv[4], (float) (int8_t) (hi), s);
                s = fmaf(qv[5], (float) (int8_t) (hi >> 8), s);
                s = fmaf(qv[6], (float) (int8_t) (hi >> 16), s);
                s = fmaf(qv[7], (float) (int8_t) (hi >> 24), s);
                s *= sm.s_ksc[(lane * 8 / GROUP) * CHONK_ATTN_INT8_SSTRIDE + p];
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
        if ((stride & 3) == 0) {
            chonk_attn_int8_vtile_load<true>(sm.s_vtile, vc, stride, p0, np);
        } else {
            chonk_attn_int8_vtile_load<false>(sm.s_vtile, vc, stride, p0, np);
        }
        for (int e = tid; e < np * NG; e += CHONK_ATTN_THREADS) {
            const int p = e % np, g = e / np;
            sm.s_vsc[g * CHONK_ATTN_INT8_SSTRIDE + p] = vs[(size_t) g * stride + p0 + p];
        }
        __syncthreads();
        // Same two-level (pairwise) f32 accumulation as the f16 kernel, four positions per step: one
        // 32-bit code load, one float4 of probabilities and one of this dim's group scales.
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        const float *score = &sm.s_score[p0];
        const float *vsc = &sm.s_vsc[gd * CHONK_ATTN_INT8_SSTRIDE];
        int p = 0;
        for (; p + 4 <= np; p += 4) {
            const int w = *reinterpret_cast<const int *>(&sm.s_vtile[tid * CHONK_ATTN_INT8_VSTRIDE + p]);
            const float4 sc = *reinterpret_cast<const float4 *>(&score[p]);
            const float4 sv = *reinterpret_cast<const float4 *>(&vsc[p]);
            t0 = fmaf(sc.x * sv.x, (float) (int8_t) (w), t0);
            t1 = fmaf(sc.y * sv.y, (float) (int8_t) (w >> 8), t1);
            t2 = fmaf(sc.z * sv.z, (float) (int8_t) (w >> 16), t2);
            t3 = fmaf(sc.w * sv.w, (float) (int8_t) (w >> 24), t3);
        }
        for (; p < np; ++p) {
            const float w = score[p] * vsc[p];
            const float v = (float) (int) sm.s_vtile[tid * CHONK_ATTN_INT8_VSTRIDE + p];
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
    const int d = threadIdx.x;
    gk[(size_t) d * n + j] = kc[(size_t) d * max_pos + p];
    gv[(size_t) d * n + j] = vc[(size_t) d * max_pos + p];
    if (d < NG) {
        gks[(size_t) d * n + j] = ks[(size_t) d * max_pos + p];
        gvs[(size_t) d * n + j] = vs[(size_t) d * max_pos + p];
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
