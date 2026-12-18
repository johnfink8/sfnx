// The MTP draft layer's compute path: the block llama.cpp 80ca635 builds for NemoChonk (src/models/nemochonk.cpp:258-330,
// build_mtp), run one token at a time on the cards the shard is loaded on.
//
//   x  = eh_proj([ rms_norm(e, enorm) | rms_norm(h, hnorm) ])     e: the token's embedding row, h: the trunk's read
//   c  = rms_norm(x, attn_norm)
//   a  = attention(c) x wo, on the layer's own f16 KV cache (16 query heads, one 256-wide KV head, no RoPE)
//   r  = x + a
//   m  = rms_norm(r, ffn_norm)                                    the FFN's input
//   q  = rms_norm(x, ffn_pre_exp_norm)                            the router's and the latent's input: the layer's start
//   lat = latent_down(q)
//   lat = sum_k wts[k] * down_exps[ids[k]]( sqrelu(up_exps[ids[k]](lat)) )
//   lat = latent_up(rms_norm(lat, routed_norm))
//   sh  = down_shexp( sqrelu(up_shexp(m)) )
//   out = rms_norm(r + lat + sh, shared_head_norm)                the layer's output: the trunk's head turns it into logits
//
// h here is the trunk's *post-output-norm* read -- llama.cpp's t_h_nextn is the graph's returned x, i.e.
// read(hc_head_read, output_norm) (nemochonk.cpp:202 returns that tensor), and hnorm is applied to it. The draft's input
// e is the *trunk's* token_embd row (Mtp::embed), the Q8_0 one, so the layer sees the same embedding the trunk did.
//
// What the layer's own state is: its f16 KV cache, one entry a position, and nothing else -- so a continuation needs the
// KV of every position below the one it is at. mtp_prime() builds it from a batch of the trunk's reads: a prompt
// position only needs K and V, and both come from `c` = rms_norm(eh_proj(...), attn_norm) alone (the MoE never feeds
// them), so priming is batchable even though a step is not.
//
// The chain: llama.cpp's draft-mtp (common/speculative.cpp:2302-2465) feeds step i the previous step's *output* as the
// next h, and the drafted token's embedding as the next e. That is what mtp_chain() does: k steps, each one
// embed(out[i-1]) + step(out[i-1], pos + i), so out[i] is the candidate for the token at pos + i.
//
// Weights, buffers and the cache are MtpLoad's (chonk_mtp.cuh): this file reads MtpWeights/MtpCard and owns only its own
// scratch and the launches. The matvecs are f16 here (the shard's projections are F16, not the trunk's Q8_0), the routed
// pair is MXFP4 in either of the loader's two layouts (ggml's 17-byte blocks, or the code/scale planes of
// chonk_moe_pack.hpp when the loader packs), and the head is the trunk's (the integration's Forward::head_argmax), so
// the draft's token is the token the trunk's own head would pick from the draft's hidden.
//
// The pairing, which is DeepSeek's MTP and llama.cpp's draft-mtp: the layer's input at a position p is [ h(p - 1) ;
// e(t_p) ] -- the trunk's read one position *below* the token -- and its output is the hidden for p + 1, whose token is
// the greedy one through the trunk's head.  So the chain's first step is fed the *pending* token (the one the trunk has
// produced but not fed) with the read at the last fed position, and its first token is the candidate for the window's
// first draft row, not for the pending token itself (speculative.cpp's "pair (h_p, x_{p+1}) at MTP pos p+1").
//
// Above CHONK_ATTN_MAXPOS positions the draft attends over a sliding window of the last 2048: this architecture has no
// RoPE, so a cache slot carries no position and "the last 2048 positions in slots 0..2047" is exactly the window the
// dense kernel's causal range describes. (llama.cpp's draft instead runs its own DSA indexer to choose 2048 of all of
// them; the sliding window is the cheap approximation, and the random-access measured its acceptance, not this note.)
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_attn.cuh"
#include "chonk_attn_gather_fused.cuh"
#include "chonk_elem.cuh"
#include "chonk_moe_pack.hpp"
#include "chonk_mtp.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_q8.cuh"
#include "chonk_router.cuh"

namespace fnx::chonk {

constexpr int MTP_WIN = CHONK_ATTN_MAXPOS;   // the draft's attention window past this range
constexpr int MTP_PRIME = 16;                // positions per mtp_prime() call (one f16 matvec read of the projections)
constexpr int MTP_MAXDEVS = 16;

inline void mtp_ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("chonk_mtp_draft: ") + what + ": " + cudaGetErrorString(e));
}

// ---- scratch -------------------------------------------------------------------------------------------------------
// One draft at a time per device (the same rule chonk_router.cuh's scratch follows). Everything here is a stage's buffer
// for one prime or one step; the layer's own state (the KV cache) is the loader's.
struct MtpScratch {
    float* cat;       // [MTP_PRIME][2*N]  the joined input
    float* e;         // [MTP_PRIME][N]
    float* h;         // [MTP_PRIME][N]
    float* x;         // [MTP_PRIME][N]    eh_proj's output
    float* cur;       // [MTP_PRIME][N]    attn_norm(x)
    float* k;         // [MTP_PRIME][256]
    float* v;         // [MTP_PRIME][256]
    float* exgu;      // [MTP_TOPK][MTP_FF] the 10 experts' up activations
    float* ex;        // [MTP_TOPK][MTP_LAT] their down projections
    float* sh;        // [MTP_FF]          the shared expert's up activation
    float* hdv;       // [N]               the shared expert's down projection
    float* attws;     // the sliding-window attention's split buffers
    int* win;         // [MTP_WIN]         the sliding window's positions
    float* hpin;      // pinned staging for the cross-card latent sum
    int64_t n = 0;    // bytes held

    void* alloc(size_t bytes) {
        void* p = nullptr;
        mtp_ck(cudaMalloc(&p, bytes), "cudaMalloc scratch");
        n += (int64_t) bytes;
        return p;
    }
};

inline MtpScratch* mtp_scratch_slots() {
    static MtpScratch s[MTP_MAXDEVS];
    return s;
}

inline MtpScratch* mtp_scratch(int dev) {
    if (dev < 0 || dev >= MTP_MAXDEVS) throw std::runtime_error("chonk_mtp_draft: device " + std::to_string(dev));
    MtpScratch& s = mtp_scratch_slots()[dev];
    if (s.cat != nullptr) return &s;
    int saved = 0;
    mtp_ck(cudaGetDevice(&saved), "cudaGetDevice");
    mtp_ck(cudaSetDevice(dev), "cudaSetDevice");
    s.cat = (float*) s.alloc((size_t) MTP_PRIME * 2 * MTP_N * sizeof(float));
    s.e = (float*) s.alloc((size_t) MTP_PRIME * MTP_N * sizeof(float));
    s.h = (float*) s.alloc((size_t) MTP_PRIME * MTP_N * sizeof(float));
    s.x = (float*) s.alloc((size_t) MTP_PRIME * MTP_N * sizeof(float));
    s.cur = (float*) s.alloc((size_t) MTP_PRIME * MTP_N * sizeof(float));
    s.k = (float*) s.alloc((size_t) MTP_PRIME * MTP_HDIM * sizeof(float));
    s.v = (float*) s.alloc((size_t) MTP_PRIME * MTP_HDIM * sizeof(float));
    s.exgu = (float*) s.alloc((size_t) MTP_TOPK * MTP_FF * sizeof(float));
    s.ex = (float*) s.alloc((size_t) MTP_TOPK * MTP_LAT * sizeof(float));
    s.sh = (float*) s.alloc((size_t) MTP_FF * sizeof(float));
    s.hdv = (float*) s.alloc((size_t) MTP_N * sizeof(float));
    const size_t att = chonk_attn_gather_mma_workspace(1, chonk_attn_gather_mma_splits(MTP_WIN));
    s.attws = (float*) s.alloc(att < 1 ? 1 : att);
    s.win = (int*) s.alloc((size_t) MTP_WIN * sizeof(int));
    void* pin = nullptr;
    mtp_ck(cudaHostAlloc(&pin, (size_t) 8 * MTP_LAT * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
    s.hpin = (float*) pin;
    mtp_ck(cudaSetDevice(saved), "cudaSetDevice");
    return &s;
}

// ---- kernels -------------------------------------------------------------------------------------------------------
// y[t][n_out] = W[n_out][n_in] (f16, row major) . X[t][n_in] (f32, rows xs apart). One warp an output row, eight halves
// a lane a trip, so the row's bytes are read once for all T activation rows (the prime's whole point: a chunk of
// positions costs one read of the projections).
constexpr int MTP_GEMV_WARPS = 8;

template <int T>
__global__ __launch_bounds__(32 * MTP_GEMV_WARPS) void mtp_gemv_f16_kernel(const uint4* __restrict__ w,
                                                                          const float* __restrict__ x,
                                                                          float* __restrict__ y, int n_out, int n_in,
                                                                          int xs) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * MTP_GEMV_WARPS + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint4* wr = w + (size_t) row * (size_t) (n_in / 8);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int k = lane * 8; k < n_in; k += 32 * 8) {
        const uint4 hw = wr[k / 8];
        const __half2* hp = (const __half2*) &hw;
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(hp[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* xr = x + (size_t) t * xs + k;
            float s = acc[t];
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(v[j], xr[j], s);
            acc[t] = s;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) y[(size_t) t * n_out + row] = a;
    }
}

// One expert's row dot: the trunk's mxfp4_matvec block walk exactly (lane kb, kb + 32, ...; the 32 products of a block
// summed, then the block scale folded in), so a draft expert's arithmetic is the trunk's own.
template <bool PACKED>
__device__ __forceinline__ float mtp_mxfp4_dot(const uint8_t* __restrict__ base, int nb, int rows,
                                               const float* __restrict__ x, int lane) {
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        uint8_t qs[MXFP4_QK / 2];
        uint8_t e8;
        if (PACKED) {
            const uint4 codes = *(const uint4*) (base + (size_t) kb * MOE_PACK_CODE_BYTES);
            memcpy(qs, &codes, sizeof qs);
            e8 = base[(size_t) rows * nb * MOE_PACK_CODE_BYTES + kb];
        } else {
            const mxfp4_block blk = *(const mxfp4_block*) (base + (size_t) kb * sizeof(mxfp4_block));
            memcpy(qs, blk.qs, sizeof qs);
            e8 = blk.e;
        }
        const float* xb = x + (size_t) kb * MXFP4_QK;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < MXFP4_QK / 2; ++j) {
            s = fmaf((float) mxfp4_e2m1_doubled(qs[j] & 0xF), xb[j], s);
            s = fmaf((float) mxfp4_e2m1_doubled(qs[j] >> 4), xb[j + MXFP4_QK / 2], s);
        }
        acc = fmaf(s, mxfp4_scale(e8), acc);
    }
    return acc;
}

// The selected experts' up projections, all ten in one launch: block -> (expert k, 8 rows of its up matrix). The
// activation is square-relu-clamped on write, exactly where the trunk's moe_fused2 puts elem_sqrelu_clamp.
template <bool PACKED>
__global__ __launch_bounds__(32 * MTP_GEMV_WARPS) void mtp_exp_up_kernel(const uint8_t* __restrict__ w, int64_t stride,
                                                                        const int* __restrict__ ids,
                                                                        const float* __restrict__ lat,
                                                                        float* __restrict__ gu, int n_ff, int n_in,
                                                                        int rows) {
    const int nb = n_in / MXFP4_QK;
    const int per = (n_ff + MTP_GEMV_WARPS - 1) / MTP_GEMV_WARPS;
    const int k = blockIdx.x / per;
    const int row = (blockIdx.x % per) * MTP_GEMV_WARPS + (threadIdx.x >> 5);
    if (k >= MTP_TOPK || row >= n_ff) return;
    const uint8_t* base = w + (size_t) ids[k] * (size_t) stride +
                          (size_t) row * (size_t) nb * (PACKED ? MOE_PACK_CODE_BYTES : MOE_PACK_BLOCK_BYTES);
    const float s = mtp_mxfp4_dot<PACKED>(base, nb, rows, lat, (int) (threadIdx.x & 31));
    float a = s;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if ((threadIdx.x & 31) == 0) gu[(size_t) k * n_ff + row] = elem_sqrelu_clamp(a);
}

// Their down projections: block -> (expert k, 8 rows of the 768-wide output), each over the card's n_ff columns.
template <bool PACKED>
__global__ __launch_bounds__(32 * MTP_GEMV_WARPS) void mtp_exp_down_kernel(const uint8_t* __restrict__ w, int64_t stride,
                                                                          const int* __restrict__ ids,
                                                                          const float* __restrict__ gu,
                                                                          float* __restrict__ ex, int n_in, int rows,
                                                                          int n_out) {
    const int nb = n_in / MXFP4_QK;
    const int per = (n_out + MTP_GEMV_WARPS - 1) / MTP_GEMV_WARPS;
    const int k = blockIdx.x / per;
    const int row = (blockIdx.x % per) * MTP_GEMV_WARPS + (threadIdx.x >> 5);
    if (k >= MTP_TOPK || row >= n_out) return;
    const uint8_t* base = w + (size_t) ids[k] * (size_t) stride +
                          (size_t) row * (size_t) nb * (PACKED ? MOE_PACK_CODE_BYTES : MOE_PACK_BLOCK_BYTES);
    const float s = mtp_mxfp4_dot<PACKED>(base, nb, rows, gu + (size_t) k * n_in, (int) (threadIdx.x & 31));
    float a = s;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if ((threadIdx.x & 31) == 0) ex[(size_t) k * n_out + row] = a;
}

// accum = sum_k wts[k] * ex[k] in ascending k, the order moe_fused2_down's fma chain uses.
__global__ void mtp_combine_kernel(const float* __restrict__ ex, const float* __restrict__ wts, float* __restrict__ y,
                                   int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.0f;
    for (int k = 0; k < MTP_TOPK; ++k) a = fmaf(ex[(size_t) k * n + i], wts[k], a);
    y[i] = a;
}

__global__ void mtp_join_kernel(const float* __restrict__ en, const float* __restrict__ hn, float* __restrict__ cat,
                                int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cat[i] = en[i];
    cat[n + i] = hn[i];
}

// as many joined rows as the prime holds: cat[t][0..n) = en[t], cat[t][n..2n) = hn[t]
__global__ void mtp_join_rows_kernel(const float* __restrict__ en, const float* __restrict__ hn,
                                     float* __restrict__ cat, int n, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n) return;
    cat[(size_t) t * 2 * n + i] = en[(size_t) t * n + i];
    cat[(size_t) t * 2 * n + n + i] = hn[(size_t) t * n + i];
}

__global__ void mtp_add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

__global__ void mtp_sqrelu_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = elem_sqrelu_clamp(x[i]);
}

// the sliding window's ids: the last min(pos + 1, MTP_WIN) positions, ascending in the cache's slot order
__global__ void mtp_window_kernel(int* __restrict__ ids, int pos) {
    const int n = pos + 1 < MTP_WIN ? pos + 1 : MTP_WIN;
    const int base = pos + 1 - n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < MTP_WIN; i += gridDim.x * blockDim.x)
        ids[i] = i < n ? base + i : base + n - 1;
}

// ---- the launchers -------------------------------------------------------------------------------------------------
inline void mtp_gemv_f16_t(const void* w, const float* x, float* y, int n_out, int n_in, int t, int xs,
                           cudaStream_t st) {
    if (n_out <= 0 || n_in <= 0 || (n_in % 8) != 0 || (n_in % 256) != 0)
        throw std::runtime_error("chonk_mtp_draft: matvec " + std::to_string(n_out) + "x" + std::to_string(n_in));
    if (((uintptr_t) w & 15) != 0) throw std::runtime_error("chonk_mtp_draft: f16 weights are not 16-byte aligned");
    const int grid = (n_out + MTP_GEMV_WARPS - 1) / MTP_GEMV_WARPS;
    const uint4* wp = (const uint4*) w;
    switch (t) {
        case 1: mtp_gemv_f16_kernel<1><<<grid, 32 * MTP_GEMV_WARPS, 0, st>>>(wp, x, y, n_out, n_in, xs); break;
        case 2: mtp_gemv_f16_kernel<2><<<grid, 32 * MTP_GEMV_WARPS, 0, st>>>(wp, x, y, n_out, n_in, xs); break;
        case 4: mtp_gemv_f16_kernel<4><<<grid, 32 * MTP_GEMV_WARPS, 0, st>>>(wp, x, y, n_out, n_in, xs); break;
        case 8: mtp_gemv_f16_kernel<8><<<grid, 32 * MTP_GEMV_WARPS, 0, st>>>(wp, x, y, n_out, n_in, xs); break;
        case 16: mtp_gemv_f16_kernel<16><<<grid, 32 * MTP_GEMV_WARPS, 0, st>>>(wp, x, y, n_out, n_in, xs); break;
        default: throw std::runtime_error("chonk_mtp_draft: " + std::to_string(t) + " rows in one matvec");
    }
}

inline void mtp_gemv_f16(const MtpLin& w, const float* x, float* y, int n_out, int n_in, int t, int xs,
                         cudaStream_t st) {
    if (w.type != T_F16) throw std::runtime_error("chonk_mtp_draft: a projection is not F16 (type " +
                                                  std::to_string(w.type) + ")");
    mtp_gemv_f16_t(w.w, x, y, n_out, n_in, t, xs, st);
}

// ---- the layer's state, in the loader's hands ---------------------------------------------------------------

// The loader's cards as this path takes them: chonk_mtp.cuh's MtpCard is a plain POD (buffers, weights, one stream),
// so a copy of the vector is a view of the same device memory and nothing here needs the Mtp class's private parts.
struct MtpCards {
    std::vector<MtpCard> c;
    int max_pos = 0;
};

inline MtpCards mtp_cards(Mtp& m) {
    MtpCards mc;
    for (int i = 0; i < m.ncard(); ++i) mc.c.push_back(m.card(i));
    mc.max_pos = m.max_pos();
    return mc;
}

// The draft's own KV for [pos0, pos0 + T) positions. x[t] is the trunk's read at position pos0 + t - 1, i.e. the one the
// token at pos0 + t pairs with: the MTP layer's input at a position p is [ h(p - 1) ; e(t_p) ] (DeepSeek's MTP, and what
// llama.cpp's draft-mtp feeds -- speculative.cpp's "pair (h_p, x_{p+1}) at MTP pos p+1"), so a slot's K/V comes from the
// token at that position and the read one position below it. Only eh_proj, attn_norm and the two 256-wide projections
// are read: the MoE never feeds K or V.
inline void mtp_prime(MtpCards& mc, const Gguf* trunk, const int* toks, const float* x, int T, int pos0) {
    if (T <= 0) return;
    if (T > MTP_PRIME) throw std::runtime_error("chonk_mtp_draft: prime of " + std::to_string(T) + " positions");
    if (trunk == nullptr) throw std::runtime_error("chonk_mtp_draft: no trunk GGUF (the embedding rows come from it)");
    const Tensor& te = trunk->t("token_embd.weight");
    if (te.type != T_Q8_0) throw std::runtime_error("chonk_mtp_draft: token_embd is not Q8_0");
    // The matvec reads the chunk's whole MTP_PRIME rows whatever T is (the padding's rows are zeros), so every call is
    // one weight read.
    static std::vector<float> he;
    he.assign((size_t) MTP_PRIME * MTP_N, 0.f);
    for (int t = 0; t < T; ++t) {
        if (toks[t] < 0 || toks[t] >= (int) te.ne[1])
            throw std::runtime_error("chonk_mtp_draft: token " + std::to_string(toks[t]) + " outside the vocabulary");
        q8_0_dequant_row((const q8_0_block*) (te.data + (size_t) toks[t] * te.row_bytes()), he.data() + (size_t) t * MTP_N,
                         MTP_N);
    }
    const int nc = (int) mc.c.size();
    for (int c = 0; c < nc; ++c) {
        MtpCard& b = mc.c[(size_t) c];
        cudaSetDevice(b.dev);
        MtpScratch* s = mtp_scratch(b.dev);
        mtp_ck(cudaMemcpyAsync(s->e, he.data(), he.size() * sizeof(float), cudaMemcpyHostToDevice, b.stream), "prime e");
        mtp_ck(cudaMemcpyAsync(s->h, x, (size_t) T * MTP_N * sizeof(float), cudaMemcpyHostToDevice, b.stream), "prime x");
        elem_rms_norm(s->e, b.w.enorm, s->e, MTP_PRIME, MTP_N, MTP_EPS, b.stream);
        elem_rms_norm(s->h, b.w.hnorm, s->h, MTP_PRIME, MTP_N, MTP_EPS, b.stream);
        mtp_join_rows_kernel<<<dim3(MTP_N / 256, MTP_PRIME), 256, 0, b.stream>>>(s->e, s->h, s->cat, MTP_N, MTP_PRIME);
        mtp_gemv_f16(b.w.eh_proj, s->cat, s->x, MTP_N, 2 * MTP_N, MTP_PRIME, 2 * MTP_N, b.stream);
        elem_rms_norm(s->x, b.w.attn_norm, s->cur, MTP_PRIME, MTP_N, MTP_EPS, b.stream);
        mtp_gemv_f16(b.w.wk, s->cur, s->k, MTP_HDIM, MTP_N, MTP_PRIME, MTP_N, b.stream);
        mtp_gemv_f16(b.w.wv, s->cur, s->v, MTP_HDIM, MTP_N, MTP_PRIME, MTP_N, b.stream);
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            if (pos < 0 || pos >= mc.max_pos) continue;
            chonk_attn_append(b.kc, b.vc, s->k + (size_t) t * MTP_HDIM, s->v + (size_t) t * MTP_HDIM, pos, mc.max_pos,
                              b.stream);
        }
    }
    for (int c = 0; c < nc; ++c) {
        cudaSetDevice(mc.c[(size_t) c].dev);
        mtp_ck(cudaStreamSynchronize(mc.c[(size_t) c].stream), "prime sync");
    }
}

// One step: the layer for the token Mtp::embed() put in e[], at `pos`, with `xh` the trunk's read (host, [N]) for the
// first step of a chain or the previous step's output for the rest. Leaves the layer's output in card(c)->out.
inline void mtp_step(MtpCards& mc, const float* xh, int pos, int* out_draft_token) {
    if (out_draft_token != nullptr) *out_draft_token = -1;   // the head is the integration's
    const int nc = (int) mc.c.size();
    const int ns = nc;
    for (int c = 0; c < nc; ++c) {
        MtpCard& b = mc.c[(size_t) c];
        cudaSetDevice(b.dev);
        MtpScratch* s = mtp_scratch(b.dev);
        mtp_ck(cudaMemcpyAsync(b.rt, xh, (size_t) MTP_N * sizeof(float), cudaMemcpyHostToDevice, b.stream), "step x");
        elem_rms_norm(b.e, b.w.enorm, b.en, 1, MTP_N, MTP_EPS, b.stream);
        elem_rms_norm(b.rt, b.w.hnorm, b.hn, 1, MTP_N, MTP_EPS, b.stream);
        mtp_join_kernel<<<MTP_N / 256, 256, 0, b.stream>>>(b.en, b.hn, s->cat, MTP_N);
        mtp_gemv_f16(b.w.eh_proj, s->cat, b.x, MTP_N, 2 * MTP_N, 1, 2 * MTP_N, b.stream);
        elem_rms_norm(b.x, b.w.attn_norm, b.cur, 1, MTP_N, MTP_EPS, b.stream);
        mtp_gemv_f16(b.w.wq, b.cur, b.q, MTP_HEADS * MTP_HDIM, MTP_N, 1, MTP_N, b.stream);
        mtp_gemv_f16(b.w.wk, b.cur, b.k, MTP_HDIM, MTP_N, 1, MTP_N, b.stream);
        mtp_gemv_f16(b.w.wv, b.cur, b.v, MTP_HDIM, MTP_N, 1, MTP_N, b.stream);
        // Past the cache's end (a context longer than the draft's max_pos) nothing is appended: the window stays the
        // last MTP_WIN positions the cache holds, which is the same sliding window one position behind.
        const int cur = pos < mc.max_pos ? pos : mc.max_pos - 1;
        if (pos < mc.max_pos && pos < CHONK_ATTN_MAXPOS) {
            chonk_attn_step(b.q, b.k, b.v, b.kc, b.vc, pos, mc.max_pos, b.att, b.stream);
        } else {
            if (pos < mc.max_pos) chonk_attn_append(b.kc, b.vc, b.k, b.v, pos, mc.max_pos, b.stream);
            mtp_window_kernel<<<1, 256, 0, b.stream>>>(s->win, cur);
            chonk_attn_gather_mma(b.q, b.kc, b.vc, mc.max_pos, s->win, MTP_WIN, b.att, s->attws, b.stream);
        }
        mtp_gemv_f16(b.w.wo, b.att, b.wo, MTP_N, MTP_HEADS * MTP_HDIM, 1, MTP_HEADS * MTP_HDIM, b.stream);
        mtp_add_kernel<<<MTP_N / 256, 256, 0, b.stream>>>(b.x, b.wo, b.res, MTP_N);
        elem_rms_norm(b.res, b.w.ffn_norm, b.cur, 1, MTP_N, MTP_EPS, b.stream);
        elem_rms_norm(b.x, b.w.ffn_pre_exp_norm, b.rt, 1, MTP_N, MTP_EPS, b.stream);
        chonk_router((const float*) b.w.router.w, b.rt, b.w.router_bias, 1, MTP_EXPERTS, MTP_N, MTP_TOPK, MTP_SCALE,
                     b.ids, b.wts, b.stream);
        mtp_gemv_f16(b.w.latent_down, b.rt, b.latent, MTP_LAT, MTP_N, 1, MTP_N, b.stream);
        {
            const int n_ff = b.w.n_ff;
            const int per = (n_ff + MTP_GEMV_WARPS - 1) / MTP_GEMV_WARPS;
            const int per_d = (MTP_LAT + MTP_GEMV_WARPS - 1) / MTP_GEMV_WARPS;
            const bool packed = b.w.up_exps.type == T_MXFP4_PACK;
            if (b.w.up_exps.type != T_MXFP4 && !packed)
                throw std::runtime_error("chonk_mtp_draft: the expert pair is type " + std::to_string(b.w.up_exps.type));
            if (!packed && b.w.down_exps.type != T_MXFP4)
                throw std::runtime_error("chonk_mtp_draft: the down pair is type " + std::to_string(b.w.down_exps.type));
            if (packed) {
                mtp_exp_up_kernel<true><<<MTP_TOPK * per, 32 * MTP_GEMV_WARPS, 0, b.stream>>>(
                        (const uint8_t*) b.w.up_exps.w, b.w.up_exps.stride, b.ids, b.latent, s->exgu, n_ff, MTP_LAT,
                        (int) b.w.up_exps.n_out);
                mtp_exp_down_kernel<true><<<MTP_TOPK * per_d, 32 * MTP_GEMV_WARPS, 0, b.stream>>>(
                        (const uint8_t*) b.w.down_exps.w, b.w.down_exps.stride, b.ids, s->exgu, s->ex, n_ff,
                        (int) b.w.down_exps.n_out, MTP_LAT);
            } else {
                mtp_exp_up_kernel<false><<<MTP_TOPK * per, 32 * MTP_GEMV_WARPS, 0, b.stream>>>(
                        (const uint8_t*) b.w.up_exps.w, b.w.up_exps.stride, b.ids, b.latent, s->exgu, n_ff, MTP_LAT,
                        (int) b.w.up_exps.n_out);
                mtp_exp_down_kernel<false><<<MTP_TOPK * per_d, 32 * MTP_GEMV_WARPS, 0, b.stream>>>(
                        (const uint8_t*) b.w.down_exps.w, b.w.down_exps.stride, b.ids, s->exgu, s->ex, n_ff,
                        (int) b.w.down_exps.n_out, MTP_LAT);
            }
        }
        mtp_combine_kernel<<<MTP_LAT / 256, 256, 0, b.stream>>>(s->ex, b.wts, b.accum, MTP_LAT);
    }
    // the latent is the one value the loader splits (the experts' FF columns): add the cards' partials
    if (ns > 1) {
        for (int c = 0; c < nc; ++c) {
            MtpCard& b = mc.c[(size_t) c];
            cudaSetDevice(b.dev);
            mtp_ck(cudaMemcpyAsync(mtp_scratch(b.dev)->hpin + (size_t) c * MTP_LAT, b.accum,
                                   (size_t) MTP_LAT * sizeof(float), cudaMemcpyDeviceToHost, b.stream), "latent d2h");
        }
        for (int c = 0; c < nc; ++c) {
            cudaSetDevice(mc.c[(size_t) c].dev);
            mtp_ck(cudaStreamSynchronize(mc.c[(size_t) c].stream), "latent sync");
        }
        std::vector<float> sum((size_t) MTP_LAT, 0.f);
        for (int c = 0; c < nc; ++c)
            for (int i = 0; i < MTP_LAT; ++i)
                sum[(size_t) i] += mtp_scratch(mc.c[(size_t) c].dev)->hpin[(size_t) c * MTP_LAT + i];
        for (int c = 0; c < nc; ++c) {
            MtpCard& b = mc.c[(size_t) c];
            cudaSetDevice(b.dev);
            mtp_ck(cudaMemcpyAsync(b.accum, sum.data(), (size_t) MTP_LAT * sizeof(float), cudaMemcpyHostToDevice,
                                   b.stream), "latent h2d");
        }
    }
    for (int c = 0; c < nc; ++c) {
        MtpCard& b = mc.c[(size_t) c];
        cudaSetDevice(b.dev);
        MtpScratch* s = mtp_scratch(b.dev);
        elem_rms_norm(b.accum, b.w.routed_norm, b.ln, 1, MTP_LAT, MTP_EPS, b.stream);
        mtp_gemv_f16(b.w.latent_up, b.ln, b.upd, MTP_N, MTP_LAT, 1, MTP_LAT, b.stream);
        mtp_gemv_f16(b.w.up_shexp, b.cur, s->sh, MTP_FF, MTP_N, 1, MTP_N, b.stream);
        mtp_sqrelu_kernel<<<MTP_FF / 256, 256, 0, b.stream>>>(s->sh, s->sh, MTP_FF);
        mtp_gemv_f16(b.w.down_shexp, s->sh, s->hdv, MTP_N, MTP_FF, 1, MTP_FF, b.stream);
        mtp_add_kernel<<<MTP_N / 256, 256, 0, b.stream>>>(b.upd, s->hdv, b.upd, MTP_N);
        mtp_add_kernel<<<MTP_N / 256, 256, 0, b.stream>>>(b.res, b.upd, b.out, MTP_N);
        elem_rms_norm(b.out, b.w.shared_head_norm, b.out, 1, MTP_N, MTP_EPS, b.stream);
        mtp_ck(cudaStreamSynchronize(b.stream), "step sync");
    }
}

// A chain of k steps from (embed(tok), xh) at cache position pos: out[i] is the candidate for the token at pos + 1 + i
// (the layer's output at pos + i is the token at pos + i + 1's logits), the head is the caller's (the trunk's own, over
// the draft's hidden). One host copy of the hidden a step and one head pass a step: the head is 262144 rows of the
// trunk's output.weight, i.e. two cards' worth, and the draft's hidden has to reach them anyway. embed() is the
// loader's (the trunk's Q8_0 token_embd row). Callers pass the pending token and the read at the last fed position, so
// out[0] is the window's first draft row.
using MtpHeadFn = int (*)(void* ctx, const float* hidden);
using MtpEmbedFn = void (*)(void* ctx, int tok);

inline void mtp_chain(MtpCards& mc, MtpEmbedFn embed, void* ec, MtpHeadFn head, void* hc, int tok, const float* xh,
                      int pos, int k, int* out) {
    std::vector<float> x((size_t) MTP_N);
    std::vector<float> o((size_t) MTP_N);
    std::memcpy(x.data(), xh, (size_t) MTP_N * sizeof(float));
    for (int i = 0; i < k; ++i) {
        embed(ec, tok);
        mtp_step(mc, x.data(), pos + i, nullptr);
        MtpCard& b = mc.c[0];
        cudaSetDevice(b.dev);
        mtp_ck(cudaMemcpyAsync(o.data(), b.out, (size_t) MTP_N * sizeof(float), cudaMemcpyDeviceToHost, b.stream),
               "chain out");
        mtp_ck(cudaStreamSynchronize(b.stream), "chain out sync");
        out[i] = head(hc, o.data());
        std::memcpy(x.data(), o.data(), (size_t) MTP_N * sizeof(float));
        tok = out[i];
    }
}

}  // namespace fnx::chonk
