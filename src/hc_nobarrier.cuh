// The hyper-connection mix of the NemoChonk engine (3 streams, 3072 wide) as ordinary, independent kernels: no
// grid barrier, no "every block of the grid resident at once", no tag handshake, nothing that stops another
// kernel sharing the card.
//
// What the mix is here (the reference, bit for bit):
//   read + norm   elem_hc_read_norm_f4_kernel (src/chonk_elem_fused.cuh):  m[i] = (float) (r0*x0[i] + r1*x1[i] +
//                 r2*x2[i]) in double, left to right, then scale = 1/sqrtf((float)(sum/n) + eps) over the double
//                 square sum of the rounded m in 256-thread order, y[i] = (m[i]*scale)*w[i];
//   write         elem_hc_write_kernel (src/chonk_elem.cuh) / rows_hc_write_kernel:  y[s][i] = (float)
//                 (mix[s][0]*x0[i] + .. + mix[s][2]*x2[i] + wr[s]*u[i]) in double, left to right.
//
// Why no split-K partials and no combine pass: the row's square sum is only 3072 double adds, and the reference's
// one-CTA form is latency-bound (36 KB from a single CTA measures 6 GB/s), not bandwidth-bound. The cheap
// barrier-free shape is therefore the one hc.cuh's ONE mode already uses for its reduction: every block of the
// row's block set recomputes the row's whole sum itself, in the reference's order, and writes only its own slice of
// the output. The redundant reads of a row's 36 KB hit L2 (12 blocks x 36 KB = 432 KB a row), so the row still
// moves 36 KB from DRAM; the sum is identical in every block because it is the same expression in the same order,
// which is what makes the result bit-identical without a partition buffer, an atomic or a second launch.
//
// Blocks a row: a single row is latency-bound, so read_norm takes `bpr` blocks a row (12 here; measured on a V100,
// tools/chc_nobarrier_test.cu, 101 real reads a token: 5.77 us a read as the one-block reference, 4.87 at 12 blocks,
// 4.90 across 73 launches when a MoE layer's two reads share one). For a chunk of rows one block a row is the right
// shape (each block streams its row's 36 KB), which is also one launch where the batched path spends two
// (rows_hc_read + rows_rms_norm): 1.25 -> 0.80 ms a chunk at 16 rows, 1.82 -> 1.12 ms at 64.
//
// Licensing: the structure -- a barrier-free mix whose blocks redo the row reduction rather than meet at a grid
// barrier, with one block a row at chunk widths -- follows drcain1/ninfer-volta, Apache-2.0, commit 9ef68b8,
// src/ops/gated_residual/mix/fp8/v100/h2048.cu:36-42 (dispatch by row count), :1942-1954 (the multi-kernel
// sequence: combine/norm, split-K down, up+combine, no device-wide barrier), :373 (kSplitK), and
// src/ops/gated_residual/kernel/combine.cuh. The arithmetic stays this repository's (chonk_elem.cuh): ninfer's
// FP8/BF16 forms are not chonk's Q8_0/f32 ones. See NOTICE.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace fnx {
namespace hcn {

// The reference norm's thread count. Part of the bit-identity contract: thread t adds sm[t], sm[t + 256], ... and
// the warp tree is the reference's 8-warp one.
constexpr int HCN_THREADS = 256;

// A block's output slice of one row, a multiple of the thread count so an element's owning thread is threadIdx.x
// (mod 256) exactly as in the reference's output loop.
__host__ __device__ __forceinline__ int hcn_chunk(int n, int bpr) {
    int c = (n + bpr - 1) / bpr;
    return (c + HCN_THREADS - 1) / HCN_THREADS * HCN_THREADS;
}

// m[i] of one row: elem_hc_read_kernel's double weighted sum, left to right, rounded to f32 once.
template <int HC>
__device__ __forceinline__ float hcn_read(const float * __restrict__ xr, int n, int i, const double * rd) {
    double acc = 0.0;
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        acc += rd[j] * (double) xr[(size_t) j * n + i];
    }
    return (float) acc;
}

// y[s][i] of one row: elem_hc_write_kernel's per-stream double mix, left to right. md is HC x HC row-major, wd HC.
template <int HC>
__device__ __forceinline__ float hcn_mix(const float * __restrict__ xv, float ui, const double * md,
                                         const double * wd, int s) {
    double acc = md[s * HC] * (double) xv[0];
#pragma unroll
    for (int j = 1; j < HC; ++j) {
        acc += md[s * HC + j] * (double) xv[j];
    }
    return (float) (acc + wd[s] * (double) ui);
}

// ---- read + RMSNorm: `bpr` blocks a row ------------------------------------------------------------
//
// Every block of a row reads the row's HC streams and rebuilds m and the row's square sum in the reference's order;
// only block bx of the row writes elements [chunk*bx, chunk*(bx+1)). The vectorised form loads float4 (the
// reference's own f4 read) and keeps the sum scalar over sm[] so its order is untouched.
template <int HC, bool VEC>
__device__ __forceinline__ void hcn_read_norm_body(const float * __restrict__ xr, const float * __restrict__ r,
                                                   const float * __restrict__ w, float * __restrict__ yr, float * sm,
                                                   int n, float eps, int chunk, int bx) {
    double rd[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        rd[j] = r[j];
    }

    if constexpr (VEC) {
        const int nv = n >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        float4 * sm4 = reinterpret_cast<float4 *>(sm);
        for (int p = threadIdx.x; p < nv; p += HCN_THREADS) {
            // the four lanes of the float4 are four independent read sums, each in the reference's order
            double a[4] = {0.0, 0.0, 0.0, 0.0};
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const float4 v = x4[(size_t) j * nv + p];
                a[0] += rd[j] * (double) v.x;
                a[1] += rd[j] * (double) v.y;
                a[2] += rd[j] * (double) v.z;
                a[3] += rd[j] * (double) v.w;
            }
            sm4[p] = make_float4((float) a[0], (float) a[1], (float) a[2], (float) a[3]);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += HCN_THREADS) {
            sm[i] = hcn_read<HC>(xr, n, i, rd);
        }
    }
    __syncthreads();

    // the reference's double square sum over the rounded floats, thread t adding sm[t], sm[t + 256], ...
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += HCN_THREADS) {
        const double v = (double) sm[i];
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
        constexpr int NW = HCN_THREADS / 32;
        double v = threadIdx.x < NW ? red[threadIdx.x] : 0.0;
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
    const int b0 = bx * chunk, b1 = b0 + chunk < n ? b0 + chunk : n;
    for (int i = b0 + threadIdx.x; i < b1; i += HCN_THREADS) {
        yr[i] = (sm[i] * scale) * w[i];
    }
}

// one row a blockIdx.y, one read site for the whole grid
template <int HC, bool VEC>
__global__ __launch_bounds__(HCN_THREADS) void k_read_norm(const float * __restrict__ x, int xstride,
                                                           const float * __restrict__ r, const float * __restrict__ w,
                                                           float * __restrict__ y, int n, float eps, int chunk) {
    extern __shared__ float sm[];  // [n] the rounded weighted stream sums
    const size_t row = blockIdx.y;
    hcn_read_norm_body<HC, VEC>(x + row * xstride, r, w, y + row * n, sm, n, eps, chunk, (int) blockIdx.x);
}

// two read sites of the same rows in one launch: a layer's MoE shortcut and its attention read see the same
// streams, so one grid of blockIdx.y = 2*row serves both (site = blockIdx.y & 1).
template <int HC, bool VEC>
__global__ __launch_bounds__(HCN_THREADS) void k_read_norm2(const float * __restrict__ x, int xstride,
                                                            const float * __restrict__ r0, const float * __restrict__ w0,
                                                            float * __restrict__ y0, const float * __restrict__ r1,
                                                            const float * __restrict__ w1, float * __restrict__ y1,
                                                            int n, float eps, int chunk) {
    extern __shared__ float sm[];
    const int site = (int) (blockIdx.y & 1u);
    const size_t row = blockIdx.y >> 1;
    hcn_read_norm_body<HC, VEC>(x + row * xstride, site ? r1 : r0, site ? w1 : w0, (site ? y1 : y0) + row * n, sm, n,
                                eps, chunk, (int) blockIdx.x);
}

// y[t][i] = ((m * scale) * w)[i] for rows `xstride` (= HC * n) floats apart in x. rows = 1 takes bpr blocks a row
// (the latency-bound single row: 12 at 3072); a chunk of rows takes one block a row.
template <int HC>
inline void read_norm(const float * x, int xstride, const float * r, const float * w, float * y, int rows, int n,
                      float eps, int bpr, cudaStream_t stream = nullptr) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    if (bpr < 1) bpr = 1;
    const bool vec = (n & 3) == 0 && (((uintptr_t) x | (uintptr_t) w | (uintptr_t) y) & 15u) == 0;
    const int chunk = hcn_chunk(n, bpr);
    const size_t sh = (size_t) n * sizeof(float);
    const dim3 g((unsigned) bpr, (unsigned) rows);
    if (vec) {
        k_read_norm<HC, true><<<g, HCN_THREADS, sh, stream>>>(x, xstride, r, w, y, n, eps, chunk);
    } else {
        k_read_norm<HC, false><<<g, HCN_THREADS, sh, stream>>>(x, xstride, r, w, y, n, eps, chunk);
    }
}

template <int HC>
inline void read_norm2(const float * x, int xstride, const float * r0, const float * w0, float * y0, const float * r1,
                       const float * w1, float * y1, int rows, int n, float eps, int bpr,
                       cudaStream_t stream = nullptr) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    if (bpr < 1) bpr = 1;
    const bool vec = (n & 3) == 0 && (((uintptr_t) x | (uintptr_t) w0 | (uintptr_t) w1 | (uintptr_t) y0 |
                                       (uintptr_t) y1) & 15u) == 0;
    const int chunk = hcn_chunk(n, bpr);
    const size_t sh = (size_t) n * sizeof(float);
    const dim3 g((unsigned) bpr, (unsigned) (2 * rows));
    if (vec) {
        k_read_norm2<HC, true><<<g, HCN_THREADS, sh, stream>>>(x, xstride, r0, w0, y0, r1, w1, y1, n, eps, chunk);
    } else {
        k_read_norm2<HC, false><<<g, HCN_THREADS, sh, stream>>>(x, xstride, r0, w0, y0, r1, w1, y1, n, eps, chunk);
    }
}

// ---- write: y[s][i] = sum_j mix[s][j] * x[j][i] + wr[s] * u[i], one thread an element ------------------
template <int HC>
__global__ __launch_bounds__(HCN_THREADS) void k_write(const float * __restrict__ x, int xstride,
                                                       const float * __restrict__ mix, const float * __restrict__ wr,
                                                       const float * __restrict__ u, float * __restrict__ y, int n) {
    const float * xr = x + (size_t) blockIdx.y * xstride;
    float * yr = y + (size_t) blockIdx.y * xstride;
    const float * ur = u + (size_t) blockIdx.y * n;
    double md[HC * HC], wd[HC];
#pragma unroll
    for (int j = 0; j < HC * HC; ++j) {
        md[j] = mix[j];
    }
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        wd[j] = wr[j];
    }
    const int64_t step = (int64_t) gridDim.x * HCN_THREADS;
    for (int64_t i = (int64_t) blockIdx.x * HCN_THREADS + threadIdx.x; i < n; i += step) {
        float xv[HC];
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            xv[j] = xr[(size_t) j * n + i];
        }
        const float ui = ur[i];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            yr[(size_t) s * n + i] = hcn_mix<HC>(xv, ui, md, wd, s);
        }
    }
}

template <int HC>
inline void write(const float * x, const float * mix, const float * wr, const float * u, float * y, int rows, int n,
                  cudaStream_t stream = nullptr) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((n + HCN_THREADS - 1) / HCN_THREADS < 4096
                                            ? (n + HCN_THREADS - 1) / HCN_THREADS
                                            : 4096);
    k_write<HC><<<dim3(blocks, (unsigned) rows), HCN_THREADS, 0, stream>>>(x, HC * n, mix, wr, u, y, n);
}

}  // namespace hcn
}  // namespace fnx
