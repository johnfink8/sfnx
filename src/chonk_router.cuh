// NemoChonk's latent-MoE router: one f32 matvec per token, sigmoid gating with the expert bias in
// score space, top-10 by the biased score, then the selected experts' unbiased weights normalized
// and scaled. Mirrors llama.cpp 80ca635's build_moe_ffn for this architecture (nemochonk.cpp reads
// expert_gating_func = sigmoid, router_bias_space = score, expert_weights_norm = true,
// expert_weights_scale = 3.16):
//
//   logits[e] = dot(W[e], x)                  W [n_exp][n_embd], row-major
//   prob[e]   = 1 / (1 + expf(-logits[e]))    ggml's sigmoid
//   sel[e]    = prob[e] + bias[e]             the bias is added AFTER the sigmoid, never before
//   ids       = the topk experts by sel, descending
//   sum       = prob[ids[0]] + ... + prob[ids[topk-1]]
//   wts[k]    = prob[ids[k]] / max(sum, 2^-14) * scale
//
// llama.cpp leaves the order of equal scores to whatever sort its backend runs, so ties are fixed
// here instead: equal sel selects the lower expert id first (a total order, hence a unique answer).
// The norm is over the unbiased probabilities; the bias only ever picks experts. The sum is clamped
// to 2^-14 (llama.cpp clamps to the smallest normal f16, 6.103515625e-5) before the division, so
// ten negligible probabilities keep their small weights rather than being renormalized to 3.16.
//
// The dot product's accumulation order is fixed (four fmaf accumulators, k stride 4, then
// (s0 + s1) + (s2 + s3)) so a score is reproduced bit for bit by a CPU reference.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>

#include <cuda_runtime.h>

namespace fnx {

constexpr int MAX_DEVS_R = 16;

constexpr int   CHONK_ROUTER_EXPERTS  = 512;
constexpr int   CHONK_ROUTER_EMBD     = 3072;
constexpr int   CHONK_ROUTER_TOPK     = 10;
constexpr float CHONK_ROUTER_SCALE    = 3.16f;
constexpr float CHONK_ROUTER_SUM_MIN  = 6.103515625e-5f;  // 2^-14: llama.cpp's f16-min clamp
constexpr int   CHONK_ROUTER_MAX      = CHONK_ROUTER_EXPERTS;

__host__ __device__ __forceinline__ float chonk_router_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// w[n] . x[n]. The four accumulators are independent and summed in a fixed tree, so the result does
// not depend on how the compiler schedules the loop; the aligned float4 load is numerically
// identical to the scalar path (same order of fmaf calls).
__host__ __device__ __forceinline__ float chonk_router_dot(const float * w, const float * x, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    if ((((unsigned long long) w | (unsigned long long) x) & 15ULL) == 0ULL) {
        for (; k + 4 <= n; k += 4) {
            const float4 a = *reinterpret_cast<const float4 *>(w + k);
            const float4 b = *reinterpret_cast<const float4 *>(x + k);
            s0 = fmaf(a.x, b.x, s0);
            s1 = fmaf(a.y, b.y, s1);
            s2 = fmaf(a.z, b.z, s2);
            s3 = fmaf(a.w, b.w, s3);
        }
    } else {
        for (; k + 4 <= n; k += 4) {
            s0 = fmaf(w[k + 0], x[k + 0], s0);
            s1 = fmaf(w[k + 1], x[k + 1], s1);
            s2 = fmaf(w[k + 2], x[k + 2], s2);
            s3 = fmaf(w[k + 3], x[k + 3], s3);
        }
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; k < n; ++k) {
        s = fmaf(w[k], x[k], s);
    }
    return s;
}

// Scores: one warp per expert (coalesced over the 3072-wide row; the old thread-per-expert read was strided by
// n_embd, 8x the sectors). Selection: one block over all experts, as before.
__global__ __launch_bounds__(256) void chonk_router_scores_kernel(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias,
        int n_exp, int n_embd, float * __restrict__ prob, float * __restrict__ sel) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.y;
    const int e = warp;
    if (e >= n_exp) {
        return;
    }
    const float * xt = x + (size_t) tok * n_embd;
    const float * wr = w + (size_t) e * n_embd;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = lane * 4;
    for (; k + 3 < n_embd; k += 128) {
        s0 = fmaf(wr[k + 0], xt[k + 0], s0);
        s1 = fmaf(wr[k + 1], xt[k + 1], s1);
        s2 = fmaf(wr[k + 2], xt[k + 2], s2);
        s3 = fmaf(wr[k + 3], xt[k + 3], s3);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (k = lane + (n_embd / 128) * 128; k < n_embd; k += 32) {
        s = fmaf(wr[k], xt[k], s);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
        const float p = chonk_router_sigmoid(s);
        prob[(size_t) tok * n_exp + e] = p;
        sel[(size_t) tok * n_exp + e] = p + bias[e];
    }
}

// Selection: top-k by (sel descending, id ascending), the same total order the old rank rule defined
// (u > v || (u == v && j < i)). Instead of ranking every expert against every other (n_exp^2 global
// loads on one block), pass k takes the greatest still-untaken biased score, lowest id first among
// equals: by induction that is exactly the expert the rank rule put at rank k, so ids[k], the ascending
// sum and every weight are unchanged bit for bit.
//
// Preconditions (the launcher's, unchanged): n_exp <= blockDim.x == CHONK_ROUTER_MAX, topk <= n_exp, no
// NaN in sel -- prob is a sigmoid (0..1) and bias is a loaded f32 weight, so sel is finite; the rank
// rule is undefined on NaN anyway (every NaN ties at rank 0).
__global__ __launch_bounds__(CHONK_ROUTER_MAX) void chonk_router_select_kernel(
        const float * __restrict__ prob, const float * __restrict__ sel, int n_exp, int topk, float scale,
        int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ float    s_sel[CHONK_ROUTER_MAX];        // this token's biased scores, one coalesced load
    __shared__ unsigned s_taken[CHONK_ROUTER_MAX / 32];  // "already selected" mask, one word per warp
    __shared__ float    s_bv[CHONK_ROUTER_MAX / 32];
    __shared__ int      s_bi[CHONK_ROUTER_MAX / 32];
    __shared__ int      s_id[CHONK_ROUTER_MAX];
    const int e = threadIdx.x;
    const int tok = blockIdx.x;
    const float * pr = prob + (size_t) tok * n_exp;
    const float * se = sel + (size_t) tok * n_exp;
    const int nwarp = (int) (blockDim.x >> 5);
    for (int i = e; i < n_exp; i += blockDim.x) {
        s_sel[i] = se[i];
    }
    if (e < CHONK_ROUTER_MAX / 32) {
        s_taken[e] = 0u;
    }
    __syncthreads();
    const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5);
    for (int k = 0; k < topk; ++k) {                     // topk <= n_exp: every pass has a live expert
        const bool alive = e < n_exp && ((s_taken[e >> 5] >> (e & 31)) & 1u) == 0u;
        float v = alive ? s_sel[e] : -INFINITY;           // below every score ...
        int i_at = alive ? e : 0x7fffffff;                // ... and behind every id
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int oi = __shfl_down_sync(0xffffffffu, i_at, off);
            if (ov > v || (ov == v && oi < i_at)) { v = ov; i_at = oi; }
        }
        if (lane == 0) { s_bv[warp] = v; s_bi[warp] = i_at; }
        __syncthreads();
        if (warp == 0) {
            v = lane < nwarp ? s_bv[lane] : -INFINITY;
            i_at = lane < nwarp ? s_bi[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int oi = __shfl_down_sync(0xffffffffu, i_at, off);
                if (ov > v || (ov == v && oi < i_at)) { v = ov; i_at = oi; }
            }
            if (lane == 0) {
                s_id[k] = i_at;
                s_taken[i_at >> 5] |= 1u << (i_at & 31);
            }
        }
        __syncthreads();
    }
    if (e == 0) {                                         // byte-identical to the old tail
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sum += pr[s_id[k]];
        }
        const float den = fmaxf(sum, CHONK_ROUTER_SUM_MIN);
        int * out_id = ids + (size_t) tok * topk;
        float * out_w = wts + (size_t) tok * topk;
        for (int k = 0; k < topk; ++k) {
            out_id[k] = s_id[k];
            out_w[k] = pr[s_id[k]] / den * scale;
        }
    }
}

// The per-device score scratch. Allocated from host order (Forward's ctor), never from inside a token's
// launch sequence: a cudaMalloc there drains the device, and a graph capture refuses it outright
// (chonk_graph.cuh:20-32).
struct RouterScratch {
    float * prob = nullptr;  // [n_tok][n_exp]
    float * sel = nullptr;   // [n_tok][n_exp]
    int64_t n = 0;           // floats per buffer
};

inline RouterScratch * router_scratch_slots() {
    static RouterScratch s[MAX_DEVS_R];
    return s;
}

// Allocates or grows this device's scratch. Idempotent, callable before any launch; chonk_router also
// calls it, so a caller that never reserved still works and a wider call than the reservation grows it.
inline void chonk_router_reserve(int n_tok, int n_exp) {
    if (n_tok <= 0 || n_exp <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return; }
    if (dev < 0 || dev >= MAX_DEVS_R) return;
    RouterScratch & s = router_scratch_slots()[dev];
    const int64_t n = (int64_t) n_tok * n_exp;
    if (s.n >= n) return;
    if (s.prob != nullptr) {
        cudaFree(s.prob);
        cudaFree(s.sel);
        s.prob = s.sel = nullptr;
        s.n = 0;
    }
    if (cudaMalloc((void**) &s.prob, (size_t) n * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &s.sel, (size_t) n * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "chonk_router: cudaMalloc on dev %d: %s\n", dev,
                     cudaGetErrorString(cudaGetLastError()));
        cudaGetLastError();
        return;
    }
    s.n = n;
}

// ids/wts: [n_tok][topk]. w: [n_exp][n_embd], x: [n_tok][n_embd], bias: [n_exp].
inline void chonk_router(const float * w, const float * x, const float * bias, int n_tok,
                         int n_exp, int n_embd, int topk, float scale, int * ids, float * wts,
                         cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || n_exp <= 0 || n_exp > CHONK_ROUTER_MAX || n_embd <= 0 || topk <= 0 ||
            topk > n_exp) {
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return; }
    if (dev < 0 || dev >= MAX_DEVS_R) return;
    chonk_router_reserve(n_tok, n_exp);
    RouterScratch & s = router_scratch_slots()[dev];
    if (s.n < (int64_t) n_tok * n_exp) return;  // the allocation above failed
    const int warps = 8;
    const dim3 grid((n_exp + warps - 1) / warps, n_tok);
    chonk_router_scores_kernel<<<grid, 256, 0, stream>>>(w, x, bias, n_exp, n_embd, s.prob, s.sel);
    chonk_router_select_kernel<<<n_tok, CHONK_ROUTER_MAX, 0, stream>>>(s.prob, s.sel, n_exp, topk, scale,
                                                                      ids, wts);
}

}  // namespace fnx
