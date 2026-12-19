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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include <cuda_runtime.h>

#include <cuda_fp16.h>
#include <cstdlib>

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
template <bool STREAM>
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
    if (staged && n_embd == CHONK_ROUTER_EMBD) {
        // Decode's single row: hold the whole expert row (24 float4 a lane) in registers, so all 24 global loads
        // are in flight before the first fma instead of one chonk_router_pf group at a time. Same blocks, same
        // ascending fmaf chain and same shuffle tree as the loop below; only the load distance changes.
        float4 a[CHONK_ROUTER_EMBD / 128];
#pragma unroll
        for (int i = 0; i < CHONK_ROUTER_EMBD / 128; ++i) {
            if (STREAM) {   // decode's one token reads the matrix once: do not evict the next layer's cache
                a[i] = __ldcs(reinterpret_cast<const float4 *>(wr + i * 128 + lane * 4));
            } else {        // a batch of rows shares the matrix through L2 across its CTAs
                a[i] = *reinterpret_cast<const float4 *>(wr + i * 128 + lane * 4);
            }
        }
#pragma unroll
        for (int i = 0; i < CHONK_ROUTER_EMBD / 128; ++i) {
            const float4 xv = *reinterpret_cast<const float4 *>(sx + i * 128 + lane * 4);
            s0 = fmaf(a[i].x, xv.x, s0);
            s1 = fmaf(a[i].y, xv.y, s1);
            s2 = fmaf(a[i].z, xv.z, s2);
            s3 = fmaf(a[i].w, xv.w, s3);
        }
    } else if (staged) {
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
    chonk_router_scores_body<false>(w, x, bias, n_exp, n_embd, prob, sel, sx);
}

// Decode's one-token scores: the same body with streaming weight loads, since a token reads each layer's matrix
// once and it must not evict the next layer's L2 lines. Bit-identical scores to chonk_router_scores_kernel.
__global__ __launch_bounds__(32 * chonk_router_warps) void chonk_router_scores_stream_kernel(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias,
        int n_exp, int n_embd, float * __restrict__ prob, float * __restrict__ sel) {
    __shared__ float sx[CHONK_ROUTER_EMBD];
    chonk_router_scores_body<true>(w, x, bias, n_exp, n_embd, prob, sel, sx);
}

// Chunk-width scores (prefill): a T-row GEMM over the matrix the row kernel read once per row. At chunk width the
// row kernel's grid was (64 expert blocks x T rows), so the 6.29 MB matrix was streamed T times a layer -- 426 GB
// of L2 traffic for 0.21 GB of HBM, 228.8 ms of a 2059 ms pass. Here a warp is still one expert and a lane still
// owns blocks k = lane*4 + 128*i (the row kernel's mapping), but the warp loads its expert's whole row into
// registers once (24 float4 = 96 registers a lane at 3072) and sweeps the CTA's activation rows, which the CTA
// stages in shared one coalesced sweep each; the matrix is thus read once per chunk (times the row splits, each a
// negligible 6.3 MB). Every logit is the same sequence of fmaf calls in the same order (blocks ascending, x/y/z/w
// to s0..s3) reduced by the same 32-lane shuffle tree, so prob, sel, ids and wts are bit-identical to the row
// kernel; tools/chonk_router_chunk_test holds both to the bit over the model's real fields at chunk width.
//
// grid = (ceil(n_exp / (WARPS * M)), ceil(n_tok / rows_per_cta)): blockIdx.x is a block of WARPS * M experts, whose
// rows stay in registers for the CTA's whole row range (blockIdx.y), and rows_per_cta splits the chunk over the
// cards' SMs at the cost of one weight read per split. Each expert block reads the whole chunk's rows, so the
// activation traffic is n_exp/(WARPS * M) times the chunk's activation.
//
// M experts a lane is what makes the stage's rate: a lane reads one activation float4 from shared per 4 fma per
// expert, and the shared pipe is 128 B a clock against 64 fma a clock, so one expert a lane spends two clocks on
// shared per clock of fma. Two experts a lane (M = 2, 192 registers of weight, 255 registers a thread at 8 warps)
// halves that: the same activation block feeds eight fma. Measured at 2418 rows (tools/chonk_router_chunk_test):
// the row kernel 7.0 ms, M = 1 2.1-3.3 ms depending on blocks, M = 2 1.99 ms; the kernel's own fma is ~1.0 ms of
// that (8.3 TFLOPS of the cards' 15.7) and the chunk's activation re-read 32 times (one per expert block) is the
// rest, so M is what the stage's clocks go to, and n_exp/(WARPS * M) the traffic.
template <int WARPS, int NB, int M>
__global__ __launch_bounds__(32 * WARPS) void chonk_router_scores_chunk_kernel(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias,
        int n_exp, int n_tok, int rows_per_cta, float * __restrict__ prob, float * __restrict__ sel) {
    __shared__ float sx[2][CHONK_ROUTER_EMBD];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int eb = (int) blockIdx.x * (WARPS * M);   // this block's first expert; warp + j * WARPS is the jth row
    const int r0 = (int) blockIdx.y * rows_per_cta;
    const int r1 = min(r0 + rows_per_cta, n_tok);
    int e[M];
    float4 a[M][NB];
#pragma unroll
    for (int j = 0; j < M; ++j) {
        e[j] = eb + j * WARPS + warp;
        if (e[j] < n_exp) {
            const float * wr = w + (size_t) e[j] * CHONK_ROUTER_EMBD;
#pragma unroll
            for (int i = 0; i < NB; ++i) {   // streaming: a row is read once a CTA and must not evict the rows it sweeps
                a[j][i] = __ldcs(reinterpret_cast<const float4 *>(wr + i * 128 + lane * 4));
            }
        }
    }
    auto stage = [&](int buf, int t) {
        const float * xr = x + (size_t) t * CHONK_ROUTER_EMBD;
        float * dst = sx[buf];
        for (int i = tid * 4; i < CHONK_ROUTER_EMBD; i += 32 * WARPS * 4) {
            *reinterpret_cast<float4 *>(dst + i) = *reinterpret_cast<const float4 *>(xr + i);
        }
    };
    auto compute_row = [&](const float * sxp, int t) {
        float s0[M], s1[M], s2[M], s3[M];
#pragma unroll
        for (int j = 0; j < M; ++j) {
            s0[j] = s1[j] = s2[j] = s3[j] = 0.0f;
        }
        // One activation block in flight beyond the fma that consumes it: the shared read's latency is 30 clocks
        // against the eight-fma block's.
        float4 xv[2];
        xv[0] = *reinterpret_cast<const float4 *>(sxp + lane * 4);   // block 0's activation word
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int c = i & 1, al = 1 - c;
            const int nxt = i + 1 < NB ? i + 1 : NB - 1;
            xv[al] = *reinterpret_cast<const float4 *>(sxp + nxt * 128 + lane * 4);   // the next block, early
#pragma unroll
            for (int j = 0; j < M; ++j) {   // block order, x/y/z/w to s0..s3: the row kernel's fmafs
                s0[j] = fmaf(a[j][i].x, xv[c].x, s0[j]);
                s1[j] = fmaf(a[j][i].y, xv[c].y, s1[j]);
                s2[j] = fmaf(a[j][i].z, xv[c].z, s2[j]);
                s3[j] = fmaf(a[j][i].w, xv[c].w, s3[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < M; ++j) {
            const int ej = e[j];   // warp-uniform, so the shuffles below stay warp-wide
            const float be = ej < n_exp ? bias[ej] : 0.0f;
            float s = (s0[j] + s1[j]) + (s2[j] + s3[j]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0 && ej < n_exp) {
                const float p = chonk_router_sigmoid(s);
                const size_t o = (size_t) t * n_exp + ej;
                prob[o] = p;
                sel[o] = p + be;
            }
        }
    };
    // Two rows a round: the second row's 12 KB is staged (and in the DRAM miss's shadow) while the first is in the
    // fma, and the barriers amortise over two rows instead of one. Deeper rounds were tried and do not pay: the
    // stage is 0.4 ms of the 1.9 at 2418 rows, the fma 1.0.
    for (int t = r0; t < r1; t += 2) {
        stage(0, t);
        if (t + 1 < r1) {
            stage(1, t + 1);
        }
        __syncthreads();
        compute_row(sx[0], t);
        if (t + 1 < r1) {
            compute_row(sx[1], t + 1);
        }
        __syncthreads();
    }
}

// The chunk-width scores' launcher: the register-resident form when n_embd is the router's 3072 (the shape that
// ships; anything else takes the row kernel), with the row split chosen to fill the card's SMs. warps/m/nr/ctas are
// the tuning knobs tools/chonk_router_chunk_test sweeps; 0 in any of them means the row kernel.
constexpr int CHONK_ROUTER_CHUNK_WARPS = 8;    // warps a block (256 threads)
constexpr int CHONK_ROUTER_CHUNK_M     = 2;    // experts a lane (see the kernel: this is the rate, not the traffic)
constexpr int CHONK_ROUTER_CHUNK_CTAS  = 160;  // CTAs the row split aims for (2 a V100 SM at 256 threads)

template <int WARPS, int M>
inline void chonk_router_scores_chunk_launch(const float * w, const float * x, const float * bias, int n_tok,
                                             int n_exp, int rows_per_cta, float * prob, float * sel,
                                             cudaStream_t stream) {
    const int per = WARPS * M;
    const dim3 grid((unsigned) ((n_exp + per - 1) / per), (unsigned) ((n_tok + rows_per_cta - 1) / rows_per_cta));
    chonk_router_scores_chunk_kernel<WARPS, CHONK_ROUTER_EMBD / 128, M><<<grid, 32 * WARPS, 0, stream>>>(
            w, x, bias, n_exp, n_tok, rows_per_cta, prob, sel);
}

// Tensor-core chunk scores: the f32 matrix and activation are split into f16 hi+lo halves (power-of-two scaled so
// the lo half stays out of f16 subnormals), and the three leading hi*hi + hi*lo + lo*hi products accumulate in f32
// through HMMA.884. One CTA is an RW x TW grid of 32 x 32 warp corners (64 x 64 with 4 warps, 128 x 64 with 8, or
// 64 x 64 with eight 16 x 32 corners for narrow chunks), k staged 32 values a step (hi and lo for both operands,
// 20-30 KB shared). Every output runs the same k order, so all tile shapes are bit-identical
// (tools/chonk_router_chunk_test sweeps them); the rounding class is ~2^-22 of the row's L1, and the exact f32 row
// kernel remains the fallback. The continuation gate holds the token identity.
constexpr int kRouterMmaKC = 32;
constexpr int kRouterMmaLD = kRouterMmaKC + 8;   // halves a row, 80 B: 16-byte aligned and 4 banks a row
constexpr int kRouterMmaWScale = 256;
constexpr int kRouterMmaXScale = 256;
constexpr float kRouterMmaInvScale = 1.0f / ((float) kRouterMmaWScale * (float) kRouterMmaXScale);
constexpr int kRouterMmaMinT = 512;

template <int RW, int TW>
struct RouterMmaSmem {
    static constexpr int NR = RW * 32;
    static constexpr int NT = TW * 32;
    __half wh[NR * kRouterMmaLD];
    __half wl[NR * kRouterMmaLD];
    __half xh[NT * kRouterMmaLD];
    __half xl[NT * kRouterMmaLD];
};
// One HMMA.884: d (a lane's eight values of a 16 x 16 tile) += a (16 rows x 4 k) * b (4 k x 16 cols), f16 products
// into f32 accumulators.
__device__ __forceinline__ void chonk_router_hmma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0,
                                                   uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void chonk_router_split4(float4 v, uint2 &hi, uint2 &lo) {
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    const float2 b0 = __half22float2(h0);
    const float2 b1 = __half22float2(h1);
    const __half2 l0 = __floats2half2_rn(v.x - b0.x, v.y - b0.y);
    const __half2 l1 = __floats2half2_rn(v.z - b1.x, v.w - b1.y);
    hi = make_uint2(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
    lo = make_uint2(*reinterpret_cast<const uint32_t *>(&l0), *reinterpret_cast<const uint32_t *>(&l1));
}

// RW warp rows (32 experts each) by TW warp columns (32 tokens each). Every output belongs to one warp's 32 x 32
// corner and runs the same kb0 / i / kh / product order, so the score of any output is bit-identical whichever
// (RW, TW) tile computes it.
template <int RW, int TW>
__global__ __launch_bounds__(32 * RW * TW) void chonk_router_scores_chunk_mma_kernel(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias, int n_exp,
        int n_tok, float * __restrict__ prob, float * __restrict__ sel) {
    static_assert(RW * TW <= 16, "at most 16 warps a CTA");
    static_assert(sizeof(RouterMmaSmem<RW, TW>) <= 48u * 1024u, "router mma tile fits static shared");
    __shared__ RouterMmaSmem<RW, TW> sm;
    constexpr int NR = RW * 32, NT = TW * 32, NW = RW * TW;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = (int) blockIdx.x * NR;
    const int t0 = (int) blockIdx.y * NT;
    const int rg = warp / TW, tg = warp % TW;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int arow_row = warp_row0 + (q >> 1) * 16 + rl;
    const int bcol_row = warp_tok0 + (q & 1) * 16 + (rl ^ sw4);
    float acc[2][2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][t][j] = 0.0f;

    for (int kb0 = 0; kb0 < CHONK_ROUTER_EMBD; kb0 += kRouterMmaKC) {
        __syncthreads();
        for (int idx = tid; idx < NR * (kRouterMmaKC / 4); idx += 32 * NW) {
            const int r = idx / (kRouterMmaKC / 4), piece = idx % (kRouterMmaKC / 4);
            const int gr = row0 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < n_exp) {
                const float * src = w + (size_t) gr * CHONK_ROUTER_EMBD + (size_t) kb0 + piece * 4;
                v = *reinterpret_cast<const float4 *>(src);
                v.x *= (float) kRouterMmaWScale;
                v.y *= (float) kRouterMmaWScale;
                v.z *= (float) kRouterMmaWScale;
                v.w *= (float) kRouterMmaWScale;
            }
            uint2 hi, lo;
            chonk_router_split4(v, hi, lo);
            const size_t off = (size_t) r * kRouterMmaLD + piece * 4;
            *reinterpret_cast<uint2 *>(sm.wh + off) = hi;
            *reinterpret_cast<uint2 *>(sm.wl + off) = lo;
        }
        for (int idx = tid; idx < NT * (kRouterMmaKC / 4); idx += 32 * NW) {
            const int t = idx / (kRouterMmaKC / 4), piece = idx % (kRouterMmaKC / 4);
            const int gt = t0 + t;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gt < n_tok) {
                const float * src = x + (size_t) gt * CHONK_ROUTER_EMBD + (size_t) kb0 + piece * 4;
                v = *reinterpret_cast<const float4 *>(src);
                v.x *= (float) kRouterMmaXScale;
                v.y *= (float) kRouterMmaXScale;
                v.z *= (float) kRouterMmaXScale;
                v.w *= (float) kRouterMmaXScale;
            }
            uint2 hi, lo;
            chonk_router_split4(v, hi, lo);
            const size_t off = (size_t) t * kRouterMmaLD + piece * 4;
            *reinterpret_cast<uint2 *>(sm.xh + off) = hi;
            *reinterpret_cast<uint2 *>(sm.xl + off) = lo;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kk = i * 8;
            uint4 ah[2], al[2], bh[2], bl[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                ah[r] = *reinterpret_cast<const uint4 *>(sm.wh + (size_t) (arow_row + r * 8) * kRouterMmaLD + kk);
                al[r] = *reinterpret_cast<const uint4 *>(sm.wl + (size_t) (arow_row + r * 8) * kRouterMmaLD + kk);
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                bh[t] = *reinterpret_cast<const uint4 *>(sm.xh + (size_t) (bcol_row + t * 8) * kRouterMmaLD + kk);
                bl[t] = *reinterpret_cast<const uint4 *>(sm.xl + (size_t) (bcol_row + t * 8) * kRouterMmaLD + kk);
            }
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t ah0[2], ah1[2], al0[2], al1[2], bh0[2], bh1[2], bl0[2], bl1[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    ah0[r] = kh ? ah[r].z : ah[r].x;
                    ah1[r] = kh ? ah[r].w : ah[r].y;
                    al0[r] = kh ? al[r].z : al[r].x;
                    al1[r] = kh ? al[r].w : al[r].y;
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    bh0[t] = kh ? bh[t].z : bh[t].x;
                    bh1[t] = kh ? bh[t].w : bh[t].y;
                    bl0[t] = kh ? bl[t].z : bl[t].x;
                    bl1[t] = kh ? bl[t].w : bl[t].y;
                }
                // One product across the four independent accumulators before the next: the same three products
                // into each acc[r][t] in the same hi*hi, hi*lo, lo*hi order, with the WARPS's other accs hiding the
                // previous HMMA's latency instead of three dependent ones back to back.
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int t = 0; t < 2; ++t)
                        chonk_router_hmma(acc[r][t], ah0[r], ah1[r], bh0[t], bh1[t]);
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int t = 0; t < 2; ++t)
                        chonk_router_hmma(acc[r][t], ah0[r], ah1[r], bl0[t], bl1[t]);
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int t = 0; t < 2; ++t)
                        chonk_router_hmma(acc[r][t], al0[r], al1[r], bh0[t], bh1[t]);
            }
        }
    }
    const int yrow = row0 + warp_row0 + (q >> 1) * 16 + r0;
    const int ycol = t0 + warp_tok0 + (q & 1) * 16 + cb;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = yrow + r * 8 + ((j >> 1) & 1) * 2;
                const int col = ycol + t * 8 + (((j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                if (row < n_exp && col < n_tok) {
                    const float p = chonk_router_sigmoid(acc[r][t][j] * kRouterMmaInvScale);
                    const size_t o = (size_t) col * n_exp + row;
                    prob[o] = p;
                    sel[o] = p + bias[row];
                }
            }
        }
    }
}

// A 16 x 32 warp corner, 8 warps a CTA (4 warp rows x 2 warp columns = 64 x 64 experts x tokens), so a thread's
// accumulator halves to 16 floats and four CTAs hold 32 warps an SM instead of 16. The row map is the 32 x 32
// corner's with the two 16-row bands packed into one 16-row band (q>>1 * 8 instead of *16, no r*8); the k order is
// the same, so every output is the 32 x 32 kernel's bit for bit.
template <int MINB>
__global__ __launch_bounds__(256, MINB) void chonk_router_scores_chunk_mma16_kernel(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias, int n_exp,
        int n_tok, float * __restrict__ prob, float * __restrict__ sel) {
    __shared__ RouterMmaSmem<2, 2> sm;
    constexpr int NR = 64, NT = 64, NW = 8;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = (int) blockIdx.x * NR;
    const int t0 = (int) blockIdx.y * NT;
    const int rg = warp >> 1, tg = warp & 1;
    const int warp_row0 = rg * 16, warp_tok0 = tg * 32;
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int arow_row = warp_row0 + (q >> 1) * 8 + rl;
    const int bcol_row = warp_tok0 + (q & 1) * 16 + (rl ^ sw4);
    float acc[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;

    for (int kb0 = 0; kb0 < CHONK_ROUTER_EMBD; kb0 += kRouterMmaKC) {
        __syncthreads();
        for (int idx = tid; idx < NR * (kRouterMmaKC / 4); idx += 32 * NW) {
            const int r = idx / (kRouterMmaKC / 4), piece = idx % (kRouterMmaKC / 4);
            const int gr = row0 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < n_exp) {
                const float * src = w + (size_t) gr * CHONK_ROUTER_EMBD + (size_t) kb0 + piece * 4;
                v = *reinterpret_cast<const float4 *>(src);
                v.x *= (float) kRouterMmaWScale;
                v.y *= (float) kRouterMmaWScale;
                v.z *= (float) kRouterMmaWScale;
                v.w *= (float) kRouterMmaWScale;
            }
            uint2 hi, lo;
            chonk_router_split4(v, hi, lo);
            const size_t off = (size_t) r * kRouterMmaLD + piece * 4;
            *reinterpret_cast<uint2 *>(sm.wh + off) = hi;
            *reinterpret_cast<uint2 *>(sm.wl + off) = lo;
        }
        for (int idx = tid; idx < NT * (kRouterMmaKC / 4); idx += 32 * NW) {
            const int t = idx / (kRouterMmaKC / 4), piece = idx % (kRouterMmaKC / 4);
            const int gt = t0 + t;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gt < n_tok) {
                const float * src = x + (size_t) gt * CHONK_ROUTER_EMBD + (size_t) kb0 + piece * 4;
                v = *reinterpret_cast<const float4 *>(src);
                v.x *= (float) kRouterMmaXScale;
                v.y *= (float) kRouterMmaXScale;
                v.z *= (float) kRouterMmaXScale;
                v.w *= (float) kRouterMmaXScale;
            }
            uint2 hi, lo;
            chonk_router_split4(v, hi, lo);
            const size_t off = (size_t) t * kRouterMmaLD + piece * 4;
            *reinterpret_cast<uint2 *>(sm.xh + off) = hi;
            *reinterpret_cast<uint2 *>(sm.xl + off) = lo;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kk = i * 8;
            const uint4 ah = *reinterpret_cast<const uint4 *>(sm.wh + (size_t) arow_row * kRouterMmaLD + kk);
            const uint4 al = *reinterpret_cast<const uint4 *>(sm.wl + (size_t) arow_row * kRouterMmaLD + kk);
            uint4 bh[2], bl[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                bh[t] = *reinterpret_cast<const uint4 *>(sm.xh + (size_t) (bcol_row + t * 8) * kRouterMmaLD + kk);
                bl[t] = *reinterpret_cast<const uint4 *>(sm.xl + (size_t) (bcol_row + t * 8) * kRouterMmaLD + kk);
            }
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const uint32_t ah0 = kh ? ah.z : ah.x, ah1 = kh ? ah.w : ah.y;
                const uint32_t al0 = kh ? al.z : al.x, al1 = kh ? al.w : al.y;
                uint32_t bh0[2], bh1[2], bl0[2], bl1[2];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    bh0[t] = kh ? bh[t].z : bh[t].x;
                    bh1[t] = kh ? bh[t].w : bh[t].y;
                    bl0[t] = kh ? bl[t].z : bl[t].x;
                    bl1[t] = kh ? bl[t].w : bl[t].y;
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) chonk_router_hmma(acc[t], ah0, ah1, bh0[t], bh1[t]);
#pragma unroll
                for (int t = 0; t < 2; ++t) chonk_router_hmma(acc[t], ah0, ah1, bl0[t], bl1[t]);
#pragma unroll
                for (int t = 0; t < 2; ++t) chonk_router_hmma(acc[t], al0, al1, bh0[t], bh1[t]);
            }
        }
    }
    const int yrow = row0 + warp_row0 + (q >> 1) * 8 + r0;
    const int ycol = t0 + warp_tok0 + (q & 1) * 16 + cb;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = yrow + ((j >> 1) & 1) * 2;
            const int col = ycol + t * 8 + (((j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
            if (row < n_exp && col < n_tok) {
                const float p = chonk_router_sigmoid(acc[t][j] * kRouterMmaInvScale);
                const size_t o = (size_t) col * n_exp + row;
                prob[o] = p;
                sel[o] = p + bias[row];
            }
        }
    }
}

template <int MINB>
inline void chonk_router_scores_chunk_mma16_launch(const float * w, const float * x, const float * bias, int n_tok,
                                                   int n_exp, float * prob, float * sel, cudaStream_t stream) {
    const dim3 grid((unsigned) ((n_exp + 63) / 64), (unsigned) ((n_tok + 63) / 64));
    chonk_router_scores_chunk_mma16_kernel<MINB><<<grid, 256, 0, stream>>>(w, x, bias, n_exp, n_tok, prob, sel);
    chonk_router_launches += 1;
}

template <int RW, int TW>
inline void chonk_router_scores_chunk_mma_launch_t(const float * w, const float * x, const float * bias, int n_tok,
                                                   int n_exp, float * prob, float * sel, cudaStream_t stream) {
    constexpr int NR = RW * 32, NT = TW * 32;
    const dim3 grid((unsigned) ((n_exp + NR - 1) / NR), (unsigned) ((n_tok + NT - 1) / NT));
    chonk_router_scores_chunk_mma_kernel<RW, TW><<<grid, 32 * RW * TW, 0, stream>>>(w, x, bias, n_exp, n_tok, prob,
                                                                                     sel);
    chonk_router_launches += 1;
}

inline void chonk_router_scores_chunk_mma_launch(const float * w, const float * x, const float * bias, int n_tok,
                                                 int n_exp, float * prob, float * sel, cudaStream_t stream) {
    // The 16 x 32 warp corner (eight warps a CTA, four CTAs an SM) wins while the chunk's token tiles are few enough
    // that the wider tile's 1.5x shared reads do not saturate the card (T <= 1280: 14-21% faster at 512-1024); the
    // 128-expert x 64-token tile halves the activation conversion at wide chunks (3-4% at 2418+); above 3072 rows
    // the 64 x 64 tile's four CTAs an SM are the fastest.
    if (n_tok <= 1280)
        chonk_router_scores_chunk_mma16_launch<3>(w, x, bias, n_tok, n_exp, prob, sel, stream);
    else if (n_tok <= 3072)
        chonk_router_scores_chunk_mma_launch_t<4, 2>(w, x, bias, n_tok, n_exp, prob, sel, stream);
    else
        chonk_router_scores_chunk_mma_launch_t<2, 2>(w, x, bias, n_tok, n_exp, prob, sel, stream);
}

inline bool chonk_router_mma_on() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_ROUTER_MMA");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

inline void chonk_router_scores_chunk_exact(const float * w, const float * x, const float * bias, int n_tok,
                                            int n_exp, int n_embd, int warps, int m, int ctas, float * prob,
                                            float * sel, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || n_exp <= 0) {
        return;
    }
    if (n_embd != CHONK_ROUTER_EMBD || warps == 0 || m == 0 || ctas == 0) {
        const dim3 grid((n_exp + chonk_router_warps - 1) / chonk_router_warps, n_tok);
        chonk_router_scores_kernel<<<grid, 32 * chonk_router_warps, 0, stream>>>(w, x, bias, n_exp, n_embd, prob,
                                                                                sel);
        chonk_router_launches += 1;
        return;
    }
    const int ex_blocks = (n_exp + warps * m - 1) / (warps * m);
    const int splits = std::max(1, (ctas + ex_blocks - 1) / ex_blocks);
    const int rows_per_cta = std::max(1, (n_tok + splits - 1) / splits);
    chonk_router_launches += 1;
#define CHONK_ROUTER_CHUNK_CASE(W, MM)                                                              \
    if (warps == (W) && m == (MM)) {                                                                \
        chonk_router_scores_chunk_launch<W, MM>(w, x, bias, n_tok, n_exp, rows_per_cta, prob, sel,  \
                                                stream);                                            \
        return;                                                                                     \
    }
    CHONK_ROUTER_CHUNK_CASE(8, 1)
    CHONK_ROUTER_CHUNK_CASE(8, 2)
    CHONK_ROUTER_CHUNK_CASE(16, 1)
#undef CHONK_ROUTER_CHUNK_CASE
    chonk_router_scores_chunk_launch<CHONK_ROUTER_CHUNK_WARPS, CHONK_ROUTER_CHUNK_M>(
            w, x, bias, n_tok, n_exp, rows_per_cta, prob, sel, stream);
}

inline void chonk_router_scores_chunk(const float * w, const float * x, const float * bias, int n_tok,
                                      int n_exp, int n_embd, int warps, int m, int ctas, float * prob,
                                      float * sel, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || n_exp <= 0) {
        return;
    }
    if (n_embd == CHONK_ROUTER_EMBD && n_tok >= kRouterMmaMinT && warps == CHONK_ROUTER_CHUNK_WARPS &&
            m == CHONK_ROUTER_CHUNK_M && ctas == CHONK_ROUTER_CHUNK_CTAS && chonk_router_mma_on() &&
            ((((uintptr_t) w) | ((uintptr_t) x)) & 15u) == 0) {
        chonk_router_scores_chunk_mma_launch(w, x, bias, n_tok, n_exp, prob, sel, stream);
        return;
    }
    chonk_router_scores_chunk_exact(w, x, bias, n_tok, n_exp, n_embd, warps, m, ctas, prob, sel, stream);
}

inline void chonk_router_scores_chunk(const float * w, const float * x, const float * bias, int n_tok,
                                      int n_exp, int n_embd, float * prob, float * sel,
                                      cudaStream_t stream = nullptr) {
    chonk_router_scores_chunk(w, x, bias, n_tok, n_exp, n_embd, CHONK_ROUTER_CHUNK_WARPS, CHONK_ROUTER_CHUNK_M,
                              CHONK_ROUTER_CHUNK_CTAS, prob, sel, stream);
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

// Prefill's selection, one warp a token: the field is 16 experts a lane in registers (NPER = ceil(n_exp / 32)), so a
// top-k pass is a local max over those plus the same five-step warp max, and a token needs no shared memory and no
// block barrier. The winner's owner lane (win & 31) clears its slot; the rank rule is the masked max's, so ids and
// weights are bit-identical to chonk_router_select_kernel. 4 warps a block (a token a warp) keeps the blocks wide
// enough to schedule while filling the card at chunk width.
template <int NPER>
__device__ __forceinline__ void chonk_router_select_warp_body(const float * __restrict__ prob,
                                                              const float * __restrict__ sel, int n_exp, int topk,
                                                              float scale, int * __restrict__ ids,
                                                              float * __restrict__ wts, int tok) {
    const int lane = (int) (threadIdx.x & 31);
    const float * se = sel + (size_t) tok * n_exp;
    float v[NPER];
#pragma unroll
    for (int i = 0; i < NPER; ++i) {
        const int j = lane + 32 * i;
        v[i] = j < n_exp ? se[j] : -INFINITY;
    }
    unsigned taken = 0u;
    int * out_id = ids + (size_t) tok * topk;
    float * out_w = wts + (size_t) tok * topk;
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            const int j = lane + 32 * i;
            if (j < n_exp && ((taken >> i) & 1u) == 0u) {
                const float x = v[i];
                if (x > bv || (x == bv && j < bi)) {
                    bv = x;
                    bi = j;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        const int g = __shfl_sync(0xffffffffu, bi, 0);
        if (lane == 0) out_id[k] = g;
        if (lane == (g & 31)) taken |= 1u << (g >> 5);
    }
    if (lane == 0) {
        const float * pr = prob + (size_t) tok * n_exp;
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sum += pr[out_id[k]];
        }
        const float den = fmaxf(sum, CHONK_ROUTER_SUM_MIN);
        for (int k = 0; k < topk; ++k) {
            out_w[k] = pr[out_id[k]] / den * scale;
        }
    }
}

template <int NPER, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void chonk_router_select_fast_kernel(
        const float * __restrict__ prob, const float * __restrict__ sel, int n_exp, int topk, float scale,
        int * __restrict__ ids, float * __restrict__ wts, int n_tok) {
    const int tok = (int) blockIdx.x * WARPS + (int) (threadIdx.x >> 5);
    if (tok >= n_tok) return;
    chonk_router_select_warp_body<NPER>(prob, sel, n_exp, topk, scale, ids, wts, tok);
}

// The fast select's launcher: a warp a token, 4 warps a block, the lane's expert count dispatched as the wide
// kernel's.
constexpr int CHONK_ROUTER_SELECT_WARPS = 4;

inline void chonk_router_select(const float * prob, const float * sel, int n_exp, int topk, float scale, int * ids,
                                float * wts, int n_tok, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || n_exp <= 0) return;
    const dim3 grid((unsigned) ((n_tok + CHONK_ROUTER_SELECT_WARPS - 1) / CHONK_ROUTER_SELECT_WARPS));
#define CHONK_ROUTER_SELECT_CASE(N)                                                                        \
    chonk_router_select_fast_kernel<(N), CHONK_ROUTER_SELECT_WARPS>                                        \
            <<<grid, 32 * CHONK_ROUTER_SELECT_WARPS, 0, stream>>>(prob, sel, n_exp, topk, scale, ids, wts, \
                                                                  n_tok);                              \
    return
    if (n_exp <= 32) {
        CHONK_ROUTER_SELECT_CASE(1);
    } else if (n_exp <= 64) {
        CHONK_ROUTER_SELECT_CASE(2);
    } else if (n_exp <= 128) {
        CHONK_ROUTER_SELECT_CASE(4);
    } else if (n_exp <= 256) {
        CHONK_ROUTER_SELECT_CASE(8);
    } else {
        CHONK_ROUTER_SELECT_CASE(16);
    }
#undef CHONK_ROUTER_SELECT_CASE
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
__global__ __launch_bounds__(CHONK_ROUTER_MAX) void chonk_router_select_wide_kernel(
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
    const int sel_warps = n_tok == 1 ? 16 : chonk_router_warps;
    const dim3 grid((n_exp + chonk_router_warps - 1) / chonk_router_warps, n_tok);
    if (n_tok == 1) {
        chonk_router_scores_stream_kernel<<<grid, 32 * chonk_router_warps, 0, stream>>>(
                w, x, bias, n_exp, n_embd, s.prob, s.sel);
    } else {
        chonk_router_scores_kernel<<<grid, 32 * chonk_router_warps, 0, stream>>>(w, x, bias, n_exp, n_embd,
                                                                                s.prob, s.sel);
    }
    const dim3 sgrid((n_exp + sel_warps - 1) / sel_warps, n_tok);
    chonk_router_select_wide_kernel<<<sgrid, 32 * sel_warps, 0, stream>>>(
            s.prob, s.sel, n_exp, topk, scale, ids, wts, n_tok, s.done);
    chonk_router_launches += 2;
}

}  // namespace fnx
