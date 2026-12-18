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
#include "chonk_rows_mm.cuh"   // the tiled matmul families (its own fnx::chonk block)

namespace fnx {
namespace chonk {


// Kernel launches issued by this file's launchers (a profiling run reports them; nothing else reads it).
extern long rows_launches;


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
    ++rows_launches;
    rows_q8_quant_kernel<<<dim3(nb, n_rows), 32, 0, stream>>>(x, xq, n, xstride);
}

// The three matmul families (Q8_0 34-byte blocks, the packed 32+4 planes, and the wider f32 activation fallback) are
// tiled kernels that stage a weight tile's activation slice once in shared memory: see chonk_rows_mm.cuh.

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
    ++rows_launches;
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
    ++rows_launches;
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
    ++rows_launches;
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
    ++rows_launches;
    rows_sqrelu_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, n, stride);
}

// The three residual streams of each row start from the token's embedding: the row's first n values were filled by the
// host's dequantized copy, and this is the two copies the one-token path's three memcpys make (an exact copy, so a
// row's streams are token()'s bit for bit).
__global__ void rows_emb_streams_kernel(float * __restrict__ x, int n, int stride) {
    const int64_t base = (int64_t) blockIdx.y * stride;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const float v = x[base + i];
        x[base + n + i] = v;
        x[base + 2 * (int64_t) n + i] = v;
    }
}

inline void rows_emb_streams(float * x, int stride, int n, int n_rows, cudaStream_t stream = nullptr) {
    if (n <= 0 || n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    ++rows_launches;
    rows_emb_streams_kernel<<<dim3(blocks, n_rows), 256, 0, stream>>>(x, n, stride);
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
    ++rows_launches;
    rows_add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(a, b, n);
}

// The cross-card sum for a chunk lives in chonk_rows.cu next to its launcher: it needs chonk_ring.cuh's release/acquire
// handshake, which only that translation unit includes.

}  // namespace chonk
}  // namespace fnx
