// The indexer's projections over a chunk's rows: chonk_dsa_key and chonk_dsa_index issued once for T rows instead of
// once per row.
//
// src/chonk_dsa.cuh is the one-token path: for a token at a cache position, a Wk matvec (128 x 3072) and a
// LayerNorm_128 for its key, and -- from CHONK_ATTN_MAXPOS up -- Wq_b (512 x 3072), Wproj (4 x 3072) and a
// LayerNorm_3072 for its query. Those are the only launches left in the chunk that run a dense weight read per row:
// Forward::rows calls them 2T (below the boundary, where only the key is needed) or 4T times a layer, and the T rows
// share one activation slab, so the same weights are read T times over.
//
// Nothing about the arithmetic changes here. Each output element is still dsa_detail::matvec_row's -- the lane-strided
// fmaf chain at a stride of 32, the warp shuffle tree, the single multiply by post_scale -- on the same row of the same
// weight against the same activation row, and every norm is still dsa_detail::ln_f32's double sums, once-rounded mean
// and variance, and per-element rounding. A T-row call now computes a tile of (rows x tokens) per block from shared
// tiles of the weights and the activations, with each warp holding R rows x T tokens of accumulators, so the weights
// and the activations are read once per tile instead of once per output element; every lane still runs the same i
// sequence and the same warp reduction for its own (row, token). The query prep computes LayerNorm_3072 once per token
// into the caller's qn scratch (the Wq_b projection reads it from there) instead of once per Wq_b block (64 blocks
// per token), and the key norm and Wproj stay in that same per-token launch. So a row of a T-row call is the
// one-token call's row, bit for bit, which is what tools/chonk_dsa_rows_test.cu measures on the model's own
// indexer weights and embedding rows.
//
// The kraw scratch the key projection writes is the caller's: [T][CHONK_DSA_KEYDIM] floats, one row per token, because
// the norm that follows needs the whole projection of a row before it can start (the one-token path keeps the same row
// in its workspace). qn is the caller's too: [T][qn_stride] floats (at least CHONK_DSA_NEMBD wide).

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_dsa.cuh"

namespace fnx {
namespace chonk {

// A block computes BR output rows x BT tokens; its 16 warps split that tile into 4 row groups of R=8 rows and 4 token
// groups of T=4 tokens (32 accumulators a thread). Each thread still consumes i = lane, lane+32, ... in order and each
// (row, token) still reduces through the same 16..1 shuffle tree of matvec_row, so the arithmetic is matvec_row's.
constexpr int kRowsDsaMvBR = 32;
constexpr int kRowsDsaMvBT = 16;
constexpr int kRowsDsaMvKch = 256;
constexpr int kRowsDsaMvWarps = 16;
constexpr int kRowsDsaMvThreads = 32 * kRowsDsaMvWarps;
constexpr int kRowsDsaMvR = 8;
constexpr int kRowsDsaMvT = 4;
static_assert(kRowsDsaMvBR == 4 * kRowsDsaMvR && kRowsDsaMvBT == 4 * kRowsDsaMvT, "warp tile covers the block tile");

// y[t * ystride + row] = post_scale * sum_i w[row][i] * x[t * xstride + i].
__global__ __launch_bounds__(kRowsDsaMvThreads) void rows_dsa_matvec_kernel(
        const float * __restrict__ w, const float * __restrict__ x, int xstride, float * __restrict__ y,
        int ystride, int n_out, int n_in, float post_scale, int T) {
    __shared__ float sw[kRowsDsaMvBR][kRowsDsaMvKch];
    __shared__ float sx[kRowsDsaMvBT][kRowsDsaMvKch];
    const int tid = (int) threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int row0 = (int) blockIdx.x * kRowsDsaMvBR;
    const int tok0 = (int) blockIdx.y * kRowsDsaMvBT;
    const int rg = (wid >> 2) * kRowsDsaMvR, tg = (wid & 3) * kRowsDsaMvT;
    float acc[kRowsDsaMvR][kRowsDsaMvT];
#pragma unroll
    for (int r = 0; r < kRowsDsaMvR; ++r)
#pragma unroll
        for (int t = 0; t < kRowsDsaMvT; ++t) acc[r][t] = 0.0f;

    for (int k0 = 0; k0 < n_in; k0 += kRowsDsaMvKch) {
        for (int e = tid; e < kRowsDsaMvBR * kRowsDsaMvKch; e += kRowsDsaMvThreads) {
            const int r = e / kRowsDsaMvKch, k = e % kRowsDsaMvKch;
            const int gr = row0 + r, gk = k0 + k;
            sw[r][k] = gr < n_out && gk < n_in ? w[(size_t) gr * n_in + gk] : 0.0f;
        }
        for (int e = tid; e < kRowsDsaMvBT * kRowsDsaMvKch; e += kRowsDsaMvThreads) {
            const int t = e / kRowsDsaMvKch, k = e % kRowsDsaMvKch;
            const int gt = tok0 + t, gk = k0 + k;
            sx[t][k] = gt < T && gk < n_in ? x[(size_t) gt * xstride + gk] : 0.0f;
        }
        __syncthreads();
        const int nk = n_in - k0 < kRowsDsaMvKch ? n_in - k0 : kRowsDsaMvKch;
#pragma unroll
        for (int kk = 0; kk < kRowsDsaMvKch / 32; ++kk) {
            const int sk = kk * 32 + lane;
            if (sk < nk) {
                float wv[kRowsDsaMvR], xv[kRowsDsaMvT];
#pragma unroll
                for (int r = 0; r < kRowsDsaMvR; ++r) wv[r] = sw[rg + r][sk];
#pragma unroll
                for (int t = 0; t < kRowsDsaMvT; ++t) xv[t] = sx[tg + t][sk];
#pragma unroll
                for (int r = 0; r < kRowsDsaMvR; ++r)
#pragma unroll
                    for (int t = 0; t < kRowsDsaMvT; ++t) acc[r][t] = fmaf(wv[r], xv[t], acc[r][t]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRowsDsaMvR; ++r) {
        const int row = row0 + rg + r;
#pragma unroll
        for (int t = 0; t < kRowsDsaMvT; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            const int tok = tok0 + tg + t;
            if (lane == 0 && row < n_out && tok < T) y[(size_t) tok * ystride + row] = v * post_scale;
        }
    }
}

// One block per token: ln_f32 on that token's row, `xstride` floats from the next in x and `ystride` in y.
__global__ __launch_bounds__(CHONK_DSA_LN_THREADS) void rows_dsa_ln_kernel(const float * __restrict__ x, int xstride,
                                                                          const float * __restrict__ gamma,
                                                                          const float * __restrict__ beta,
                                                                          float * __restrict__ y, int ystride, int n,
                                                                          float eps) {
    __shared__ double red[dsa_detail::LN_NWARPS];
    const size_t t = blockIdx.y;
    dsa_detail::ln_f32(x + t * xstride, gamma, beta, y + t * ystride, n, eps, red);
}


inline void rows_dsa_matvec(const float * w, const float * x, int xstride, float * y, int ystride, int n_out, int n_in,
                            float post_scale, int n_rows, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const dim3 grid((unsigned) ((n_out + kRowsDsaMvBR - 1) / kRowsDsaMvBR),
                    (unsigned) ((n_rows + kRowsDsaMvBT - 1) / kRowsDsaMvBT));
    rows_dsa_matvec_kernel<<<grid, kRowsDsaMvThreads, 0, stream>>>(w, x, xstride, y, ystride, n_out, n_in, post_scale,
                                                                 n_rows);
}

// The chunk's indexer keys: chonk_dsa_key on each of `n_rows` activation rows (rows `xstride` floats apart) written at
// `kc`, `kstride` floats apart. Two launches for any row count; kraw is [n_rows][CHONK_DSA_KEYDIM] floats of scratch.
inline void rows_dsa_key(const float * x, int xstride, const chonk_dsa_weights & wt, float * kc, int kstride,
                         int n_rows, float * kraw, cudaStream_t stream = nullptr) {
    if (n_rows <= 0) return;
    rows_dsa_matvec(wt.wk, x, xstride, kraw, CHONK_DSA_KEYDIM, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f, n_rows,
                    stream);
    rows_dsa_ln_kernel<<<dim3(1, n_rows), CHONK_DSA_LN_THREADS, 0, stream>>>(kraw, CHONK_DSA_KEYDIM, wt.gk, wt.bk,
                                                                           kc, kstride, CHONK_DSA_KEYDIM,
                                                                           CHONK_DSA_EPS);
}

// One block per token: LayerNorm_128(kraw) -> k_idx, LayerNorm_3072(x) -> qn (the caller's [n_rows][qnstride]
// scratch), and Wproj * x -> w with matvec_row's arithmetic; same ln_f32 calls and matvec_row as post_kernel, but
// the query norm runs once per token instead of once per Wq_b block.
__global__ __launch_bounds__(CHONK_DSA_LN_THREADS) void rows_dsa_prep_kernel(
        const float * __restrict__ x, int xstride, const float * __restrict__ kraw, int kraw_stride,
        chonk_dsa_weights wt, float * __restrict__ kc, int kstride, float * __restrict__ qn, int qnstride,
        float * __restrict__ w, int wstride) {
    __shared__ double red[dsa_detail::LN_NWARPS];
    const int tid = (int) threadIdx.x;
    const size_t t = blockIdx.y;
    const float * xr = x + t * xstride;
    dsa_detail::ln_f32(kraw + t * kraw_stride, wt.gk, wt.bk, kc + t * kstride, CHONK_DSA_KEYDIM, CHONK_DSA_EPS, red);
    dsa_detail::ln_f32(xr, wt.gq, wt.bq, qn + t * qnstride, CHONK_DSA_NEMBD, CHONK_DSA_EPS, red);
    if (tid < CHONK_DSA_QHEADS * 32) {
        const int row = tid >> 5;
        dsa_detail::matvec_row(wt.wproj, xr, w + t * wstride, row, CHONK_DSA_NEMBD, CHONK_DSA_SCALE);
    }
}

// chonk_dsa_index on each of `n_rows` rows: its key into kc, its query into q ([n_rows][CHONK_DSA_QDIM]) and its four
// Wproj weights into w ([n_rows][CHONK_DSA_QHEADS]). Three launches for any row count: the tiled Wk matvec, the
// per-token prep (key norm, query norm into qn, Wproj) and the tiled Wq_b matvec over qn. kraw and qn as above.
inline void rows_dsa_index(const float * x, int xstride, const chonk_dsa_weights & wt, float * kc, int kstride,
                           float * q, float * w, int n_rows, float * kraw, float * qn, int qn_stride,
                           cudaStream_t stream = nullptr) {
    if (n_rows <= 0) return;
    rows_dsa_matvec(wt.wk, x, xstride, kraw, CHONK_DSA_KEYDIM, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f, n_rows,
                    stream);
    rows_dsa_prep_kernel<<<dim3(1, n_rows), CHONK_DSA_LN_THREADS, 0, stream>>>(
            x, xstride, kraw, CHONK_DSA_KEYDIM, wt, kc, kstride, qn, qn_stride, w, CHONK_DSA_QHEADS);
    rows_dsa_matvec(wt.wq_b, qn, qn_stride, q, CHONK_DSA_QDIM, CHONK_DSA_QDIM, CHONK_DSA_NEMBD, 1.0f, n_rows, stream);
}

}  // namespace chonk
}  // namespace fnx
