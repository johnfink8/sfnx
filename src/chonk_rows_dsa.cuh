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
// and variance, and per-element rounding. Only the launch's shape changed: a warp is (row, token) instead of (row), and
// a block of the post launch is (block of Wq_b rows, token) instead of (block of Wq_b rows). So a row of a T-row call
// is the one-token call's row, bit for bit, which is what tools/chonk_dsa_rows_test.cu measures on the model's own
// indexer weights and embedding rows.
//
// The kraw scratch the key projection writes is the caller's: [T][CHONK_DSA_KEYDIM] floats, one row per token, because
// the norm that follows needs the whole projection of a row before it can start (the one-token path keeps the same row
// in its workspace).

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_dsa.cuh"

namespace fnx {
namespace chonk {

// A warp per (output row, token), eight to a block: matvec_kernel's shape with the token as the second index.
constexpr int kRowsDsaWarps = 8;

// y[t * ystride + row] = post_scale * sum_i w[row][i] * x[t * xstride + i].
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void rows_dsa_matvec_kernel(const float * __restrict__ w,
                                                                    const float * __restrict__ x, int xstride,
                                                                    float * __restrict__ y, int ystride, int n_out,
                                                                    int n_in, float post_scale, int T) {
    const int wid = (int) (threadIdx.x >> 5);
    const int i = blockIdx.x * WARPS + wid;
    if (i >= n_out * T) {
        return;
    }
    // consecutive warps walk consecutive rows of one token's output, as matvec_kernel's warps do
    const int row = i % n_out, t = i / n_out;
    dsa_detail::matvec_row(w, x + (size_t) t * xstride, y + (size_t) t * ystride, row, n_in, post_scale);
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

// dsa_detail::post_kernel with the token as blockIdx.y: the key's norm from kraw[t] into k_idx[t], the query's norm of
// x[t] replicated in shared, Wq_b * qn into q[t] and (Wproj * x[t]) * 1/sqrt(512) into w[t]. Same blocks, same rows per
// block, so a (row, token) element is post_kernel's element for that token.
__global__ __launch_bounds__(CHONK_DSA_MATVEC_THREADS) void rows_dsa_post_kernel(
        const float * __restrict__ x, int xstride, const float * __restrict__ kraw, int kraw_stride,
        chonk_dsa_weights wt, float * __restrict__ k_idx, int kstride, float * __restrict__ q, int qstride,
        float * __restrict__ w, int wstride) {
    __shared__ double red[dsa_detail::LN_NWARPS];
    __shared__ float qn[CHONK_DSA_NEMBD];
    const int tid = threadIdx.x;
    const size_t t = blockIdx.y;

    const float * xr = x + t * xstride;
    float * qr = q + t * qstride;
    float * wr = w + t * wstride;
    if (blockIdx.x == 0) {
        dsa_detail::ln_f32(kraw + t * kraw_stride, wt.gk, wt.bk, k_idx + t * kstride, CHONK_DSA_KEYDIM,
                           CHONK_DSA_EPS, red);
    }
    dsa_detail::ln_f32(xr, wt.gq, wt.bq, qn, CHONK_DSA_NEMBD, CHONK_DSA_EPS, red);
    __syncthreads();
    const int row = blockIdx.x * dsa_detail::POST_ROWS_PER_BLOCK + (tid >> 5);
    if (row < CHONK_DSA_QDIM) {
        dsa_detail::matvec_row(wt.wq_b, qn, qr, row, CHONK_DSA_NEMBD, 1.0f);
    }
    if (blockIdx.x == 0 && (tid >> 5) < CHONK_DSA_QHEADS) {
        dsa_detail::matvec_row(wt.wproj, xr, wr, tid >> 5, CHONK_DSA_NEMBD, CHONK_DSA_SCALE);
    }
}

inline void rows_dsa_matvec(const float * w, const float * x, int xstride, float * y, int ystride, int n_out, int n_in,
                            float post_scale, int n_rows, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const int grid = (n_out * n_rows + kRowsDsaWarps - 1) / kRowsDsaWarps;
    rows_dsa_matvec_kernel<kRowsDsaWarps><<<grid, 32 * kRowsDsaWarps, 0, stream>>>(w, x, xstride, y, ystride, n_out,
                                                                                   n_in, post_scale, n_rows);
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

// chonk_dsa_index on each of `n_rows` rows: its key into kc, its query into q ([n_rows][CHONK_DSA_QDIM]) and its four
// Wproj weights into w ([n_rows][CHONK_DSA_QHEADS]). Two launches for any row count; kraw as above.
inline void rows_dsa_index(const float * x, int xstride, const chonk_dsa_weights & wt, float * kc, int kstride,
                           float * q, float * w, int n_rows, float * kraw, cudaStream_t stream = nullptr) {
    if (n_rows <= 0) return;
    rows_dsa_matvec(wt.wk, x, xstride, kraw, CHONK_DSA_KEYDIM, CHONK_DSA_KEYDIM, CHONK_DSA_NEMBD, 1.0f, n_rows,
                    stream);
    rows_dsa_post_kernel<<<dim3(dsa_detail::POST_BLOCKS, n_rows), CHONK_DSA_MATVEC_THREADS, 0, stream>>>(
            x, xstride, kraw, CHONK_DSA_KEYDIM, wt, kc, kstride, q, CHONK_DSA_QDIM, w, CHONK_DSA_QHEADS);
}

}  // namespace chonk
}  // namespace fnx
