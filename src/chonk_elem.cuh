// NemoChonk's elementwise ops for sm_70, bit-compatible with the reference llama.cpp build (80ca635):
//
//   RMSNorm      y[i] = (x[i] * 1/sqrt(mean(x^2) + eps)) * w[i], eps = 1e-5, over one row of ELEM_N = 3072.
//                ggml_compute_forward_rms_norm_f32 sums the squares in double, mean is a float, scale is
//                1.0f/sqrtf(mean + eps); llm_graph_context::build_norm then multiplies by the weight as a
//                separate ggml_mul, i.e. ((x * scale) * w). The sum here is accumulated in double for the
//                same result (V100's fp64 rate makes this free next to the matvecs it feeds).
//
//   activation   LLM_FFN_RELU_SQR = build_relu_clamp(limit=16) then ggml_sqr:
//                    t = 16 * tanh(x * (1/16));   out = max(t, 0)^2
//                (src/llama-graph.cpp:2214-2219 and 2332-2339). The clamp is the smooth tanh clamp followed
//                by relu, then the square -- not min(x, 16). x/16 is an exact power-of-two scale, and tanh
//                plus the final square run in double so the float result is the correctly rounded one.
//
//   hyper-connection (dsv4_hc_mult = 3), from llama_model_nemochonk::graph::build_trunk:
//     read  (build_lora_mm(hc_*_read, streams)):  m[i]     = sum_s r[s] * x[s][i]
//     write (build_lora_mm(mix, streams) + build_lora_mm(w, u)):
//                                                 y[s][i]  = sum_j mix[s][j] * x[j][i] + wr[s] * u[i]
//   with x/y laid out stream-major, x[s * N + i]. build_norm follows read; it is a separate RMSNorm of m.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace fnx {

constexpr int   ELEM_N          = 3072;   // n_embd, RMSNorm row length
constexpr float ELEM_EPS        = 1e-5f;  // hparams.f_norm_rms_eps
constexpr float ELEM_RELU_CLAMP = 16.0f;  // hparams.relu_clamp
constexpr int   ELEM_HC         = 3;      // hparams.dsv4_hc_mult

// 16 * tanh(x/16), relu, square. Double internally: a float tanhf is up to 2 ulp off, which the final
// square turns into ~1e-4 absolute error near x = 16.
__device__ __forceinline__ float elem_sqrelu_clamp(float x) {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    const double t = (double) ELEM_RELU_CLAMP * tanh((double) x * (1.0 / (double) ELEM_RELU_CLAMP));
    const float y = (float) t;
    return y * y;
}

// One block per row; the block's square sum is a double warp/block tree, so it matches the CPU reference's
// double sum to rounding.
__global__ void elem_rms_norm_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                     float * __restrict__ y, int n, float eps) {
    const int row = blockIdx.x;
    const float * xr = x + (size_t) row * n;
    float * yr = y + (size_t) row * n;

    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double) xr[i];
        s += v * v;
    }

    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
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

    const float mean  = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = (xr[i] * scale) * w[i];
    }
}

inline void elem_rms_norm(const float * x, const float * w, float * y, int rows,
                          int n = ELEM_N, float eps = ELEM_EPS, cudaStream_t stream = nullptr) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    elem_rms_norm_kernel<<<rows, 256, 0, stream>>>(x, w, y, n, eps);
}

__global__ void elem_sqrelu_clamp_kernel(const float * __restrict__ x, float * __restrict__ y, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        y[i] = elem_sqrelu_clamp(x[i]);
    }
}

inline void elem_sqrelu_clamp(const float * x, float * y, int64_t n, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    elem_sqrelu_clamp_kernel<<<blocks, 256, 0, stream>>>(x, y, n);
}

// m[i] = sum_s r[s] * x[s * n + i]
__global__ void elem_hc_read_kernel(const float * __restrict__ x, const float * __restrict__ r,
                                    float * __restrict__ m, int n) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        const double acc = (double) r[0] * x[i] + (double) r[1] * x[n + i] +
                           (double) r[2] * x[2 * (int64_t) n + i];
        m[i] = (float) acc;
    }
}

inline void elem_hc_read(const float * x, const float * r, float * m, int n = ELEM_N,
                         cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    elem_hc_read_kernel<<<blocks, 256, 0, stream>>>(x, r, m, n);
}

// y[s * n + i] = sum_j mix[s * 3 + j] * x[j * n + i] + wr[s] * u[i]
__global__ void elem_hc_write_kernel(const float * __restrict__ x, const float * __restrict__ mix,
                                     const float * __restrict__ wr, const float * __restrict__ u,
                                     float * __restrict__ y, int n) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        const float x0 = x[i], x1 = x[n + i], x2 = x[2 * (int64_t) n + i];
        const float ui = u[i];
#pragma unroll
        for (int s = 0; s < ELEM_HC; ++s) {
            const double acc = (double) mix[s * ELEM_HC + 0] * x0 +
                               (double) mix[s * ELEM_HC + 1] * x1 +
                               (double) mix[s * ELEM_HC + 2] * x2 + (double) wr[s] * ui;
            y[(int64_t) s * n + i] = (float) acc;
        }
    }
}

inline void elem_hc_write(const float * x, const float * mix, const float * wr, const float * u,
                          float * y, int n = ELEM_N, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    elem_hc_write_kernel<<<blocks, 256, 0, stream>>>(x, mix, wr, u, y, n);
}

// ---- float4 variants: the same two formulas, bit for bit, over 16-byte loads and stores ------------
//
// The arithmetic is the scalar kernels' expression element for element -- the same double weighted sum, the
// same order, the same float rounding -- only the thread layout changes: one float4 a lane, one warp to a
// 128-element tile, two warps a block.  A 3072 row is 768 float4, i.e. 24 tiles in 12 blocks: a lane does
// three LDG.128, one from each 12 KB stream, and the write leaves as three coalesced store streams.
//
// A warp per 256 elements (two float4 a lane, in one 384-thread block or one warp a tile) measures 0.17-0.31 us
// slower on the read and 0.47-1.7 us on the write.  Even one float4 a lane only draws level with the scalar
// kernels at 3072 -- read 2.33 vs 2.37 us, write 2.62 vs 2.52 us (min of 20 interleaved rounds of 300 iters x
// 10) -- because those launches are already one element a thread over 12 blocks: they are latency and dispatch
// bound, not instruction bound, so nothing here is wired at the call sites.  The fused read+norm below
// (chonk_elem_fused.cuh) is where the vector read pays.
//
// Both wrappers fall back to the scalar kernel unless n % 4 == 0 and every pointer is 16-byte aligned, which
// every device allocation here and every n-float row offset in them is.
constexpr int HC_F4_TILE = 128;  // elements one warp covers: 32 float4, one warp a block

// The write's per-element mix, with the weights already converted to double: the scalar kernel's
// (double) mix[s * 3 + j] * xj + (double) wr[s] * ui, left to right, is this.
__device__ __forceinline__ float elem_hc_mix_d(double m0, double m1, double m2, double w,
                                               float x0, float x1, float x2, float ui) {
    return (float) (m0 * x0 + m1 * x1 + m2 * x2 + w * ui);
}

__device__ __forceinline__ float4 elem_hc_mix4_d(double m0, double m1, double m2, double w,
                                                 float4 x0, float4 x1, float4 x2, float4 ui) {
    float4 o;
    o.x = elem_hc_mix_d(m0, m1, m2, w, x0.x, x1.x, x2.x, ui.x);
    o.y = elem_hc_mix_d(m0, m1, m2, w, x0.y, x1.y, x2.y, ui.y);
    o.z = elem_hc_mix_d(m0, m1, m2, w, x0.z, x1.z, x2.z, ui.z);
    o.w = elem_hc_mix_d(m0, m1, m2, w, x0.w, x1.w, x2.w, ui.w);
    return o;
}

// nv = n / 4 float4 a stream
__global__ void elem_hc_read_f4_kernel(const float4 * __restrict__ x, const float * __restrict__ r,
                                       float4 * __restrict__ m, int nv) {
    const int lane  = threadIdx.x & 31;
    const int warp  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * blockDim.x) >> 5;
    const int tiles = (nv + 31) >> 5;
    const double r0 = r[0], r1 = r[1], r2 = r[2];
    for (int t = warp; t < tiles; t += nwarp) {
        const int p = (t << 5) + lane;
        if (p >= nv) {
            continue;
        }
        const float4 x0 = x[p], x1 = x[nv + p], x2 = x[2 * nv + p];
        float4 o;
        o.x = (float) (r0 * x0.x + r1 * x1.x + r2 * x2.x);
        o.y = (float) (r0 * x0.y + r1 * x1.y + r2 * x2.y);
        o.z = (float) (r0 * x0.z + r1 * x1.z + r2 * x2.z);
        o.w = (float) (r0 * x0.w + r1 * x1.w + r2 * x2.w);
        m[p] = o;
    }
}

inline void elem_hc_read_f4(const float * x, const float * r, float * m, int n = ELEM_N,
                            cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    if ((n & 3) != 0 || (((uintptr_t) x | (uintptr_t) m) & 15u) != 0) {
        elem_hc_read(x, r, m, n, stream);
        return;
    }
    const int nv = n >> 2;
    const unsigned tiles = (unsigned) ((nv + 31) >> 5);
    elem_hc_read_f4_kernel<<<(tiles < 4096 ? tiles : 4096), 32, 0, stream>>>(
            (const float4 *) x, r, (float4 *) m, nv);
}

// x, u and y are not __restrict__-qualified: y is x at the in-place call sites, and one lane's three stores
// only ever touch the float4 it read, so the loop is safe as written (as in the scalar kernel).
__global__ void elem_hc_write_f4_kernel(const float4 * x, const float * __restrict__ mix,
                                        const float * __restrict__ wr, const float4 * u, float4 * y,
                                        int nv) {
    const int lane  = threadIdx.x & 31;
    const int warp  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * blockDim.x) >> 5;
    const int tiles = (nv + 31) >> 5;
    const double m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const double m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const double m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const double w0 = wr[0], w1 = wr[1], w2 = wr[2];
    for (int t = warp; t < tiles; t += nwarp) {
        const int p = (t << 5) + lane;
        if (p >= nv) {
            continue;
        }
        const float4 x0 = x[p], x1 = x[nv + p], x2 = x[2 * nv + p], ui = u[p];
        y[p]          = elem_hc_mix4_d(m00, m01, m02, w0, x0, x1, x2, ui);
        y[nv + p]     = elem_hc_mix4_d(m10, m11, m12, w1, x0, x1, x2, ui);
        y[2 * nv + p] = elem_hc_mix4_d(m20, m21, m22, w2, x0, x1, x2, ui);
    }
}

inline void elem_hc_write_f4(const float * x, const float * mix, const float * wr, const float * u,
                             float * y, int n = ELEM_N, cudaStream_t stream = nullptr) {
    if (n <= 0) {
        return;
    }
    if ((n & 3) != 0 ||
        (((uintptr_t) x | (uintptr_t) u | (uintptr_t) y | (uintptr_t) mix | (uintptr_t) wr) & 15u) != 0) {
        elem_hc_write(x, mix, wr, u, y, n, stream);
        return;
    }
    const int nv = n >> 2;
    const unsigned tiles = (unsigned) ((nv + 31) >> 5);
    elem_hc_write_f4_kernel<<<(tiles < 4096 ? tiles : 4096), 32, 0, stream>>>(
            (const float4 *) x, mix, wr, (const float4 *) u, (float4 *) y, nv);
}

}  // namespace fnx
