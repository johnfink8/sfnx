// The batched prompt pass's row kernels: one weight read for a chunk of T activation rows.
//
// These are the strided, multi-row twins of the one-row kernels the decode path uses (chonk_q8.cuh's
// q8_1_quantize_kernel and q8_0_matvec_dp4a_kernel, chonk_elem.cuh's hc read/write and rms norm). Each row's
// arithmetic is copied verbatim -- a lane's blocks, the dp4a order inside a block, the fma of the block scale into
// the lane's sum, the warp reduction tree, the double square sums and their reduction order -- so a row of a T-row
// call is bit-identical to the one-row call on the same quantized activation. That is what lets the batched prefill
// reproduce the one-token path's greedy choices token for token instead of merely closely.
//
// What is new is only the strides: a batch's input rows are `xstride` floats apart and its output rows `ystride`
// apart, because a stage's rows are not always contiguous. The GDN step's compact conv row interleaves q, three k
// segments and three v segments at fixed offsets (one matmul per segment, all writing into the same row at different
// offsets), and the attention buffers hold all 16 heads per token while a card owns half of them (a matmul writes
// its heads at head0 * HD inside the row).

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"

namespace fnx {
namespace chonk {

// A warp per output row, four rows per CTA: a card runs at most 32 CTAs on an SM, so a one-warp CTA tops out at half
// its warps (the same lever chonk_q8_pack.cuh's Q8P_MATVEC_WARPS is). A warp's row work is unchanged, so the result
// is still one row's own arithmetic.
constexpr int kRowsWarps = 4;

// T rows of q8_1 blocks: the arithmetic and the layout of q8_1_quantize_kernel (block b of row t at
// xq[t * (n / 32) + b]), with the rows `xstride` floats apart in x.
__global__ __launch_bounds__(32) void rows_q8_quant_kernel(const float * __restrict__ x, q8_1_block * __restrict__ xq,
                                                           int n, int xstride) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const int t = blockIdx.y;
    const float v = x[(size_t) t * xstride + b * Q8_0_QK + lane];
    float m = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    const float d = m / 127.0f;
    q8_1_block & o = xq[(size_t) t * (n / Q8_0_QK) + b];
    if (lane == 0) {
        o.d = d == 0.0f ? 1.0f : d;
    }
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    int q = (int) rintf(v * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    o.qs[lane] = (int8_t) q;
}

inline void rows_q8_quant(const float * x, int xstride, q8_1_block * xq, int n, int n_rows,
                          cudaStream_t stream = nullptr) {
    const int nb = n / Q8_0_QK;
    if (nb <= 0 || n_rows <= 0) return;
    rows_q8_quant_kernel<<<dim3(nb, n_rows), 32, 0, stream>>>(x, xq, n, xstride);
}

// y[t * ystride + row] = w[row] . dequantize(xq[t]), one warp per row, T rows per launch: the one weight block feeds
// all T rows' dp4a chains, so the matrix is read once instead of T times. q8_0_matmul_dp4a_kernel's row loop,
// unchanged, with the output stride made explicit.
template <int T>
__global__ __launch_bounds__(32 * kRowsWarps) void rows_q8_mm_kernel(const q8_0_block * __restrict__ w,
                                                                     const q8_1_block * __restrict__ xq,
                                                                     float * __restrict__ y, int n_out, int n_in,
                                                                     int ystride) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsWarps + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8_0_QK;
    const uint8_t * row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const uint16_t * wh = (const uint16_t *) (const void *) (row_w + (size_t) kb * sizeof(q8_0_block) + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
        }
        const float dw = q8_0_scale_kb(row_w, kb);
        const q8_1_block * xb = xq + kb;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint32_t * xw = (const uint32_t *) (const void *) xb->qs;
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                isum = __dp4a((int) wq[k], (int) __ldg(xw + k), isum);
            }
            acc[t] = fmaf((float) isum, dw * xb->d, acc[t]);
            xb += nb;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            y[(size_t) t * ystride + row] = a;
        }
    }
}

// n_rows rows against w[n_out][n_in]; n_rows is split into the kernel's T templates with q8_0_matmul_dp4a's rule.
inline void rows_q8_mm(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                       int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % Q8_0_QK) != 0) return;
    const size_t nb = (size_t) (n_in / Q8_0_QK);
    const int grid = (n_out + kRowsWarps - 1) / kRowsWarps;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = left >= 16 ? 16 : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        const q8_1_block * xr = xq + (size_t) t0 * nb;
        float * yr = y + (size_t) t0 * ystride;
        switch (rows) {
            case 16: rows_q8_mm_kernel<16><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 8: rows_q8_mm_kernel<8><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 4: rows_q8_mm_kernel<4><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 2: rows_q8_mm_kernel<2><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            default: rows_q8_mm_kernel<1><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
        }
        t0 += rows;
    }
}

// The same T-row matmul over a packed Q8_0 slice (chonk_q8_pack.cuh's 32+4 planes): per row the 128-bit weight loads,
// q8p_dp4a8's ascending dp4a chain, the block scale product and the warp reduction of q8_pack_matvec_dp4a_kernel, with
// each weight block read once for all T rows.
template <int T>
__global__ __launch_bounds__(32 * kRowsWarps) void rows_q8p_mm_kernel(const int8_t * __restrict__ wq,
                                                                      const float * __restrict__ wd,
                                                                      const q8_1_block * __restrict__ xq,
                                                                      float * __restrict__ y, int n_out, int n_in,
                                                                      int ystride) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsWarps + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8P_QK;
    const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK + 16);
        const float dw = rd[kb];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const q8_1_block * xb = xq + (size_t) t * nb + kb;
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xb->qs);
            const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
            const uint4 xc = make_uint4(xw[4], xw[5], xw[6], xw[7]);
            const int isum = q8p_dp4a8(wa, wb, xa, xc);
            acc[t] = fmaf((float) isum, dw * xb->d, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            y[(size_t) t * ystride + row] = a;
        }
    }
}

inline void rows_q8p_mm(const q8_pack_view & w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                        int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % Q8P_QK) != 0) return;
    const size_t nb = (size_t) (n_in / Q8P_QK);
    const int grid = (n_out + kRowsWarps - 1) / kRowsWarps;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = left >= 16 ? 16 : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        const q8_1_block * xr = xq + (size_t) t0 * nb;
        float * yr = y + (size_t) t0 * ystride;
        switch (rows) {
            case 16: rows_q8p_mm_kernel<16><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 8: rows_q8p_mm_kernel<8><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 4: rows_q8p_mm_kernel<4><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 2: rows_q8p_mm_kernel<2><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            default: rows_q8p_mm_kernel<1><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
        }
        t0 += rows;
    }
}

// The same over an f32 activation (the slices too wide for a q8_1 scratch, e.g. the dense FFN's down projection):
// per row q8_pack_matvec_f32_kernel's 32-value ascending fmaf chain and its fmaf(s, scale) -- one weight block read
// once for all T rows. Input rows are `xstride` floats apart.
template <int T>
__global__ __launch_bounds__(32 * kRowsWarps) void rows_q8p_f32_mm_kernel(const int8_t * __restrict__ wq,
                                                                          const float * __restrict__ wd,
                                                                          const float * __restrict__ x, int xstride,
                                                                          float * __restrict__ y, int n_out,
                                                                          int n_in, int ystride) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsWarps + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8P_QK;
    const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK + 16);
        const int8_t * qa = reinterpret_cast<const int8_t *>(&wa);
        const int8_t * qb = reinterpret_cast<const int8_t *>(&wb);
        // the block's 32 values as f32 once, in the f32 kernel's order: the int8->f32 conversions do not depend on
        // the row, so hoisting them out of the row loop halves the f32 path's instructions (this projection is
        // instruction bound, not weight bound: 16 rows of it cost what one did, so this is the only lever there is)
        float wf[32];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            wf[j] = (float) qa[j];
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            wf[16 + j] = (float) qb[j];
        }
        const float dw = rd[kb];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xb = x + (size_t) t * xstride + (size_t) kb * Q8P_QK;
            // the block's 32 activations as eight 16-byte reads (a row is whole blocks from a 16-byte-aligned
            // base), fmaf'd in the same ascending order, so the sum is the byte-load version's
            const float4 * v4 = reinterpret_cast<const float4 *>(xb);
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 q = __ldg(v4 + c);
                const float * qf = reinterpret_cast<const float *>(&q);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s = fmaf(wf[4 * c + j], qf[j], s);
                }
            }
            acc[t] = fmaf(s, dw, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            y[(size_t) t * ystride + row] = a;
        }
    }
}

inline void rows_q8p_f32_mm(const q8_pack_view & w, const float * x, int xstride, float * y, int n_out, int n_in,
                            int n_rows, int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % Q8P_QK) != 0) return;
    const int grid = (n_out + kRowsWarps - 1) / kRowsWarps;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = left >= 16 ? 16 : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        const float * xr = x + (size_t) t0 * xstride;
        float * yr = y + (size_t) t0 * ystride;
        switch (rows) {
            case 16:
                rows_q8p_f32_mm_kernel<16><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride);
                break;
            case 8:
                rows_q8p_f32_mm_kernel<8><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride);
                break;
            case 4:
                rows_q8p_f32_mm_kernel<4><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride);
                break;
            case 2:
                rows_q8p_f32_mm_kernel<2><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride);
                break;
            default:
                rows_q8p_f32_mm_kernel<1><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride);
                break;
        }
        t0 += rows;
    }
}

// m[t][i] = sum_s r[s] * x[s][t][i]: elem_hc_read_kernel's double-weighted sum, rows `xstride` (= 3 * n) apart.
__global__ void rows_hc_read_kernel(const float * __restrict__ x, int xstride, const float * __restrict__ r,
                                    float * __restrict__ m, int n) {
    const float * xr = x + (size_t) blockIdx.y * xstride;
    float * mr = m + (size_t) blockIdx.y * n;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double acc = (double) r[0] * xr[i] + (double) r[1] * xr[n + i] + (double) r[2] * xr[2 * (int64_t) n + i];
        mr[i] = (float) acc;
    }
}

inline void rows_hc_read(const float * x, const float * r, float * m, int n_rows, int n,
                         cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    rows_hc_read_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, 3 * n, r, m, n);
}

// elem_hc_write_kernel's per-element double mix, rows `xstride` (= 3 * n) apart in x and y, u rows n apart.
__global__ void rows_hc_write_kernel(const float * __restrict__ x, int xstride, const float * __restrict__ mix,
                                     const float * __restrict__ wr, const float * __restrict__ u,
                                     float * __restrict__ y, int n) {
    const int t = blockIdx.y;
    const float * xr = x + (size_t) t * xstride;
    float * yr = y + (size_t) t * xstride;
    const float * ur = u + (size_t) t * n;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float x0 = xr[i], x1 = xr[n + i], x2 = xr[2 * (int64_t) n + i];
        const float ui = ur[i];
#pragma unroll
        for (int s = 0; s < ELEM_HC; ++s) {
            const double acc = (double) mix[s * ELEM_HC + 0] * x0 + (double) mix[s * ELEM_HC + 1] * x1 +
                               (double) mix[s * ELEM_HC + 2] * x2 + (double) wr[s] * ui;
            yr[(int64_t) s * n + i] = (float) acc;
        }
    }
}

inline void rows_hc_write(const float * x, const float * mix, const float * wr, const float * u, float * y,
                          int n_rows, int n, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    rows_hc_write_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, 3 * n, mix, wr, u, y, n);
}

// elem_rms_norm_kernel with the input rows `xstride` and the output rows `ystride` apart (one block per row, the
// same double square sum and reduction order).
__global__ void rows_rms_norm_kernel(const float * __restrict__ x, int xstride, const float * __restrict__ w,
                                     float * __restrict__ y, int ystride, int n, float eps) {
    const float * xr = x + (size_t) blockIdx.y * xstride;
    float * yr = y + (size_t) blockIdx.y * ystride;

    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double) xr[i];
        s += v * v;
    }

    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
        red[wid] = s;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nwarp = (blockDim.x + 31) >> 5;
        double v = threadIdx.x < (unsigned) nwarp ? red[threadIdx.x] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) {
            red[0] = v;
        }
    }
    __syncthreads();

    const float mean = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = (xr[i] * scale) * w[i];
    }
}

inline void rows_rms_norm(const float * x, int xstride, const float * w, float * y, int ystride, int n_rows, int n,
                          float eps, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    rows_rms_norm_kernel<<<dim3(1, n_rows), 256, 0, stream>>>(x, xstride, w, y, ystride, n, eps);
}

// sqrelu(clamp(x)) in place at each row's first n values (a row may be wider: the FF up rows live in a 6144-wide
// buffer).
__global__ void rows_sqrelu_kernel(float * __restrict__ x, int n, int stride) {
    const int64_t base = (int64_t) blockIdx.y * stride;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        x[base + i] = elem_sqrelu_clamp(x[base + i]);
    }
}

inline void rows_sqrelu(float * x, int stride, int n, int n_rows, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    rows_sqrelu_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, n, stride);
}

// a[i] += b[i] over n_rows * n contiguous floats (rows already laid out the same way in both).
__global__ void rows_add_kernel(float * __restrict__ a, const float * __restrict__ b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

inline void rows_add(float * a, const float * b, int64_t n, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    rows_add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(a, b, n);
}

// The cross-card sum for a chunk: k_ring_sum's publish/signal/spin/add over n_rows rows of n floats (the second
// card's slot is peer-visible), one launch per card and no host blocking. A row sits `stride` floats from the next in
// upd (the MoE's 768-wide latent partials live in the first 768 floats of N-wide rows) and n floats from the next in
// the packed send/receive slots.
__global__ __launch_bounds__(1024) void rows_ring_sum_kernel(float * __restrict__ upd, float * __restrict__ send,
                                                             const float * __restrict__ recv, unsigned * my_flag,
                                                             const volatile unsigned * peer_flag, int n_rows, int n,
                                                             int stride, unsigned tag) {
    // Every pointer here is a cudaMalloc'd buffer and n, stride are whole float4s (N = 3072, the latent 768), so the
    // exchange runs in 16-byte transactions: the peer side of it is PCIe, where the width pays.
    const int n4 = n / 4;
    for (int t = 0; t < n_rows; ++t) {
        const float4 * src = reinterpret_cast<const float4 *>(upd + (size_t) t * stride);
        float4 * dst = reinterpret_cast<float4 *>(send + (size_t) t * n);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *my_flag = tag;
        __threadfence_system();
        while (*peer_flag != tag) {
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int t = 0; t < n_rows; ++t) {
        float4 * dst = reinterpret_cast<float4 *>(upd + (size_t) t * stride);
        const float4 * src = reinterpret_cast<const float4 *>(recv + (size_t) t * n);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 a = dst[i], b = src[i];
            dst[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    }
}

}  // namespace chonk
}  // namespace fnx
