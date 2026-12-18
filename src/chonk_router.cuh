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
// n_embd, 8x the sectors).
//
// The activation is a decode token's 3072 floats (12 KB), and each of the CTA's warps -- one per expert -- used to
// re-read it from global: the same 12 KB 512 times a layer, and a lane's 16-byte block there sits 16 bytes from its
// neighbour's, so the re-read costs a sector of the 128-byte line per 16 useful bytes. Now the CTA stages the
// token's activation in shared once (one coalesced float4 sweep) and every warp reads it from there.
//
// The staged read uses the global read's addresses, so no arithmetic changes: a lane still owns k = lane*4 + 128*i
// for block i, s0..s3 still take that block's x/y/z/w in block order, and the 32-lane shuffle tree is untouched --
// only where the operands come from. Blocks are consumed in groups of chonk_router_pf with that many weight float4s
// in flight, which is the other half of the fix: the score matvec is one warp per expert whatever the tiling, 6.4
// warps an SM at this shape, so its rate is memory-level parallelism per warp, not thread count.
constexpr int chonk_router_warps = 8;
constexpr int chonk_router_pf    = 8;   // weight blocks (128 floats, 512 B) a lane keeps in flight

// Launches chonk_router issues per call (the rate test reads it; nothing else does).
inline long chonk_router_launches = 0;

// One CTA's eight experts' scores. blockIdx.y is the token; a warp is an expert, a lane owns k = lane*4 + 128*i
// and s0..s3 take that block's x/y/z/w in block order. The activation is staged once in sx (see the kernel
// below); when n_embd is wider than the staged array the loop reads it from global instead, with the same
// addresses and the same fmafs.
__device__ __forceinline__ void chonk_router_scores_body(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias,
        int n_exp, int n_embd, float * __restrict__ prob, float * __restrict__ sel, float * __restrict__ sx) {
    const int tid = (int) threadIdx.x;
    const int warp = (int) (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = (int) blockIdx.y;
    const int e = warp;
    const float * xt = x + (size_t) tok * n_embd;
    const bool staged = n_embd <= CHONK_ROUTER_EMBD;
    if (staged) {   // every thread stays for the barrier, so the expert test comes after it
        const int nvec = n_embd & ~3;
        if ((((unsigned long long) xt) & 15ULL) == 0ULL) {
            for (int i = tid * 4; i < nvec; i += 32 * chonk_router_warps * 4) {
                *reinterpret_cast<float4 *>(sx + i) = *reinterpret_cast<const float4 *>(xt + i);
            }
        } else {
            for (int i = tid; i < nvec; i += 32 * chonk_router_warps) {
                sx[i] = xt[i];
            }
        }
        if (tid < n_embd - nvec) {
            sx[nvec + tid] = xt[nvec + tid];
        }
        __syncthreads();
    }
    if (e >= n_exp) {
        return;
    }
    const float * xs = staged ? sx : xt;
    const float * wr = w + (size_t) e * n_embd;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (staged) {
        int nb = 0;   // this lane's whole 128-float blocks: the old head loop's trip count, exactly
        while (lane * 4 + nb * 128 + 3 < n_embd) {
            ++nb;
        }
        float4 a[chonk_router_pf];
        int i = 0;
        if (nb >= chonk_router_pf) {
#pragma unroll
            for (int j = 0; j < chonk_router_pf; ++j) {
                a[j] = *reinterpret_cast<const float4 *>(wr + j * 128 + lane * 4);
            }
        }
        for (; i + chonk_router_pf <= nb; i += chonk_router_pf) {
            float4 xv[chonk_router_pf];
#pragma unroll
            for (int j = 0; j < chonk_router_pf; ++j) {
                xv[j] = *reinterpret_cast<const float4 *>(sx + (i + j) * 128 + lane * 4);
            }
#pragma unroll
            for (int j = 0; j < chonk_router_pf; ++j) {   // block order, x/y/z/w to s0..s3: unchanged
                s0 = fmaf(a[j].x, xv[j].x, s0);
                s1 = fmaf(a[j].y, xv[j].y, s1);
                s2 = fmaf(a[j].z, xv[j].z, s2);
                s3 = fmaf(a[j].w, xv[j].w, s3);
            }
            if (i + 2 * chonk_router_pf <= nb) {
#pragma unroll
                for (int j = 0; j < chonk_router_pf; ++j) {
                    a[j] = *reinterpret_cast<const float4 *>(wr + (i + chonk_router_pf + j) * 128 + lane * 4);
                }
            }
        }
        for (; i < nb; ++i) {
            const float4 wv = *reinterpret_cast<const float4 *>(wr + i * 128 + lane * 4);
            const float4 xv = *reinterpret_cast<const float4 *>(sx + i * 128 + lane * 4);
            s0 = fmaf(wv.x, xv.x, s0);
            s1 = fmaf(wv.y, xv.y, s1);
            s2 = fmaf(wv.z, xv.z, s2);
            s3 = fmaf(wv.w, xv.w, s3);
        }
    } else {
        int k = lane * 4;
        for (; k + 3 < n_embd; k += 128) {
            s0 = fmaf(wr[k + 0], xt[k + 0], s0);
            s1 = fmaf(wr[k + 1], xt[k + 1], s1);
            s2 = fmaf(wr[k + 2], xt[k + 2], s2);
            s3 = fmaf(wr[k + 3], xt[k + 3], s3);
        }
    }
    float s = (s0 + s1) + (s2 + s3);
    for (int k = lane + (n_embd / 128) * 128; k < n_embd; k += 32) {
        s = fmaf(wr[k], xs[k], s);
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

// Scores: one warp per expert (coalesced over the 3072-wide row; the old thread-per-expert read was strided by
// n_embd, 8x the sectors).
//
// The activation is a decode token's 3072 floats (12 KB), and each of the CTA's warps -- one per expert -- used to
// re-read it from global: the same 12 KB 512 times a layer, and a lane's 16-byte block there sits 16 bytes from
// its neighbour's, so the re-read spends a sector of the 128-byte line per 16 useful bytes. Now the CTA stages
// the token's activation in shared once (one coalesced float4 sweep) and every warp reads it from there.
//
// The staged read uses the global read's addresses, so no arithmetic changes: a lane still owns k = lane*4 +
// 128*i for block i, s0..s3 still take that block's x/y/z/w in block order, and the 32-lane shuffle tree is
// untouched -- only where the operands come from. Blocks are consumed in groups of chonk_router_pf with that
// many weight float4s in flight, which is the other half of the fix: the score matvec is one warp per expert
// whatever the tiling, 6.4 warps an SM at this shape, so its rate is memory-level parallelism per warp, not
// thread count.
__global__ __launch_bounds__(32 * chonk_router_warps) void chonk_router_scores_kernel(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias,
        int n_exp, int n_embd, float * __restrict__ prob, float * __restrict__ sel) {
    __shared__ float sx[CHONK_ROUTER_EMBD];
    chonk_router_scores_body(w, x, bias, n_exp, n_embd, prob, sel, sx);
}

// Selection: top-k by (sel descending, id ascending), the same total order the old rank rule defined
// (u > v || (u == v && j < i)). The rank rule is the rule the ids have always obeyed: expert e's rank is the
// number of experts that beat it, and the selected ones are the experts whose rank is below topk, each written
// at its rank.
//
// Ranking every expert against every other is n_exp^2 comparisons, and doing it one thread an expert (512 shared
// reads a thread, each feeding a count) measured 24.5 us at 512 experts. Spread the field over a warp's registers
// instead: lane l holds sel[l], sel[l+32], ..., so an expert's rank is 16 compares a lane and a five-step integer
// sum. One warp then ranks one expert, so on the decode shape a block of eight warps ranks eight experts and the
// grid of 64 blocks (the scores' own grid) ranks all 512 in one round: that is what chonk_router_select_wide
// does, and it is why the selection no longer costs as much as the scores. It is bit-identical because it
// recomputes the rule the shipped ids obey, with the same integer count.
//
// The field is staged in shared first: reading it with __ldcg cost 32 dependent L2 round trips a lane (4.0 us of
// the 10.5 us the old kernel took back to back). Preconditions (the launcher's, unchanged): n_exp <=
// CHONK_ROUTER_MAX, topk <= n_exp, no NaN in sel -- prob is a sigmoid (0..1) and bias is a loaded f32 weight, so
// sel is finite. __ldcg on the stage: the scores come from another kernel or another block, never from L1.
template <int NPER>
__device__ __forceinline__ void chonk_router_rank_slice(float * __restrict__ u, const float * __restrict__ s_sel,
                                                        int n_exp) {
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int i = 0; i < NPER; ++i) {
        const int j = lane + 32 * i;
        u[i] = j < n_exp ? s_sel[j] : -INFINITY;   // below every score, behind every id
    }
}

// The warp's rank of expert e: the lanes count the experts in their slice that beat it, then a five-step sum.
template <int NPER>
__device__ __forceinline__ int chonk_router_rank_one(const float * __restrict__ u, int n_exp, float v, int e) {
    const int lane = (int) (threadIdx.x & 31);
    int rank = 0;
#pragma unroll
    for (int i = 0; i < NPER; ++i) {
        const int j = lane + 32 * i;
        rank += (u[i] > v || (u[i] == v && j < e)) ? 1 : 0;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rank += __shfl_down_sync(0xffffffffu, rank, off);
    }
    return rank;
}

#define CHONK_ROUTER_NPER_DISPATCH(call)                                                        \
    do {                                                                                        \
        if (n_exp <= 32) {                                                                      \
            call(1);                                                                            \
        } else if (n_exp <= 64) {                                                               \
            call(2);                                                                            \
        } else if (n_exp <= 128) {                                                              \
            call(4);                                                                            \
        } else if (n_exp <= 256) {                                                              \
            call(8);                                                                            \
        } else {                                                                                \
            call(16);                                                                           \
        }                                                                                       \
    } while (0)

// The weights of one token from its ids (in rank order) and the probs: the ascending sum, the clamped denominator
// and the scaled weights, exactly the shipped expressions.
__device__ __forceinline__ void chonk_router_weights(const float * __restrict__ prob, int n_exp, int topk,
                                                     float scale, int * __restrict__ ids,
                                                     float * __restrict__ wts, int tok) {
    const int tid = (int) threadIdx.x;
    const float * pr = prob + (size_t) tok * n_exp;
    if (tid != 0) {
        return;
    }
    int * out_id = ids + (size_t) tok * topk;
    float * out_w = wts + (size_t) tok * topk;
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        sum += pr[out_id[k]];
    }
    const float den = fmaxf(sum, CHONK_ROUTER_SUM_MIN);
    for (int k = 0; k < topk; ++k) {
        out_w[k] = pr[out_id[k]] / den * scale;
    }
}

// The selection one block a token, as it shipped: the prefill path (chonk_rows.cu) launches it over a chunk's
// tokens, and the decode path uses chonk_router_select_wide instead. Pass k takes the greatest still-untaken
// biased score, lowest id first among equals: by induction that is exactly the expert the rank rule put at rank
// k, so ids[k], the ascending sum and every weight are unchanged bit for bit from that rule -- which is also what
// the wide kernel computes directly, and the router test holds both to the rank kernel it replaced.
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

// The decode path's selection, over the scores' own grid: a block eight experts, a warp one, so the whole field is
// ranked in one round. The weights need every id, so the block that finishes last writes them (one __threadfence
// and one atomic: CUDA's threadFenceReduction pattern), and it zeroes the counter so the next launch -- a graph
// replay included -- starts from nothing. That makes a device's chonk_router calls serialized, which they are: a
// Forward calls it once a layer, on that card's stream.
__global__ __launch_bounds__(32 * chonk_router_warps) void chonk_router_select_wide_kernel(
        const float * __restrict__ prob, const float * __restrict__ sel, int n_exp, int topk, float scale,
        int * __restrict__ ids, float * __restrict__ wts, int n_tok, int * __restrict__ done) {
    __shared__ float s_sel[CHONK_ROUTER_MAX];
    __shared__ int   s_last;
    const int tid = (int) threadIdx.x;
    const int lane = (int) (tid & 31);
    const int warp = (int) (tid >> 5);
    const int nwarp = (int) (blockDim.x >> 5);
    const int tok = (int) blockIdx.y;
    const int e = (int) blockIdx.x * nwarp + warp;
    const float * se = sel + (size_t) tok * n_exp;
    for (int i = tid; i < n_exp; i += (int) blockDim.x) s_sel[i] = __ldcg(se + i);
    __syncthreads();
    if (e < n_exp) {
        float u[16];
#define CHONK_ROUTER_WIDE_BODY(N)                                                         \
    do {                                                                                  \
        chonk_router_rank_slice<N>(u, s_sel, n_exp);                                      \
        const int rank = chonk_router_rank_one<N>(u, n_exp, s_sel[e], e);                 \
        if (lane == 0 && rank < topk) {                                                   \
            ids[(size_t) tok * topk + rank] = e;                                          \
        }                                                                                 \
    } while (0)
        CHONK_ROUTER_NPER_DISPATCH(CHONK_ROUTER_WIDE_BODY);
#undef CHONK_ROUTER_WIDE_BODY
    }
    __threadfence();
    if (tid == 0) {
        s_last = atomicAdd(done, 1) == (int) (gridDim.x * gridDim.y) - 1 ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) {
        return;
    }
    __threadfence();   // the acquire side: every block's ids are visible before this one reads them
    if (tid == 0) {
        *done = 0;
    }
    for (int t = 0; t < n_tok; ++t) {
        chonk_router_weights(prob, n_exp, topk, scale, ids, wts, t);
    }
}

#undef CHONK_ROUTER_NPER_DISPATCH

// The per-device score scratch. Allocated from host order (Forward's ctor), never from inside a token's
// launch sequence: a cudaMalloc there drains the device, and a graph capture refuses it outright
// (chonk_graph.cuh:20-32).
struct RouterScratch {
    float * prob = nullptr;  // [n_tok][n_exp]
    float * sel = nullptr;   // [n_tok][n_exp]
    int *   done = nullptr;  // the wide select's block counter, zero between launches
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
    if (s.n >= n && s.done != nullptr) return;
    if (s.prob != nullptr) {
        cudaFree(s.prob);
        cudaFree(s.sel);
        s.prob = s.sel = nullptr;
        s.n = 0;
    }
    if (s.done == nullptr) {
        if (cudaMalloc((void**) &s.done, sizeof(int)) != cudaSuccess) {
            std::fprintf(stderr, "chonk_router: cudaMalloc on dev %d: %s\n", dev,
                         cudaGetErrorString(cudaGetLastError()));
            cudaGetLastError();
            return;
        }
        cudaMemset(s.done, 0, sizeof(int));   // host order, so a capture never sees this
    }
    if (s.n >= n) return;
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
    if (s.n < (int64_t) n_tok * n_exp || s.done == nullptr) return;  // the allocation above failed
    const dim3 grid((n_exp + chonk_router_warps - 1) / chonk_router_warps, n_tok);
    chonk_router_scores_kernel<<<grid, 32 * chonk_router_warps, 0, stream>>>(w, x, bias, n_exp, n_embd, s.prob,
                                                                            s.sel);
    chonk_router_select_wide_kernel<<<grid, 32 * chonk_router_warps, 0, stream>>>(
            s.prob, s.sel, n_exp, topk, scale, ids, wts, n_tok, s.done);
    chonk_router_launches += 2;
}

}  // namespace fnx
