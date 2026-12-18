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

__global__ __launch_bounds__(CHONK_ROUTER_MAX) void chonk_router_select_kernel(
        const float * __restrict__ prob, const float * __restrict__ sel, int n_exp, int topk, float scale,
        int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ int s_id[CHONK_ROUTER_MAX];
    const int e = threadIdx.x;
    const int tok = blockIdx.x;
    const float * pr = prob + (size_t) tok * n_exp;
    const float * se = sel + (size_t) tok * n_exp;
    for (int i = e; i < n_exp; i += blockDim.x) {
        const float v = se[i];
        int rank = 0;
        for (int j = 0; j < n_exp; ++j) {
            const float u = se[j];
            if (u > v || (u == v && j < i)) {
                ++rank;
            }
        }
        if (rank < topk) {
            s_id[rank] = i;
        }
    }
    __syncthreads();
    if (e == 0) {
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

// ids/wts: [n_tok][topk]. w: [n_exp][n_embd], x: [n_tok][n_embd], bias: [n_exp].
inline void chonk_router(const float * w, const float * x, const float * bias, int n_tok,
                         int n_exp, int n_embd, int topk, float scale, int * ids, float * wts,
                         cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || n_exp <= 0 || n_exp > CHONK_ROUTER_MAX || n_embd <= 0 || topk <= 0 ||
            topk > n_exp) {
        return;
    }
    static float* scratch[MAX_DEVS_R] = {};
    static float* scratch2[MAX_DEVS_R] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= MAX_DEVS_R) return;
    if (scratch[dev] == nullptr) {
        cudaMalloc((void**) &scratch[dev], (size_t) n_tok * n_exp * sizeof(float));
        cudaMalloc((void**) &scratch2[dev], (size_t) n_tok * n_exp * sizeof(float));
    }
    const int warps = 8;
    const dim3 grid((n_exp + warps - 1) / warps, n_tok);
    chonk_router_scores_kernel<<<grid, 256, 0, stream>>>(w, x, bias, n_exp, n_embd, scratch2[dev], scratch[dev]);
    chonk_router_select_kernel<<<n_tok, CHONK_ROUTER_MAX, 0, stream>>>(scratch2[dev], scratch[dev], n_exp, topk,
                                                                      scale, ids, wts);
}

}  // namespace fnx
