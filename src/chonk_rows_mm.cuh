// The batched prompt pass's matmul kernels, tiled so a weight tile's activation slice is staged once.
//
// The first form of these kernels (the decode path's shape: one warp per output row, a lane taking every 32nd block
// of the row) has every warp read the whole activation slice for its one row: a lane's 36-byte activation block sits
// 36 bytes from its neighbour's, so a warp's load reaches 32 different 128-byte lines and the L1 processes 32 sectors
// for 128 useful bytes. At T=64 the GDN projections re-read ~3.9 GB of activation a layer that way, and run at 35
// GB/s of the 880 GB/s roofline -- activation-issue bound, not weight bound. The f32 down projection has the same
// defect on four times the bytes.
//
// Here a CTA stages the activation tile for `T` rows and one 32-block group in shared memory once, and
// kTileWarps * kTileRows output rows read it from there. The staged layout is the global one (36-byte blocks), so a
// lane's block is 36 bytes from its neighbour's and the 32 lanes hit 32 distinct banks (36/4 = 9 and 32 are
// coprime). Each warp keeps kTileRows rows' weights in registers and reuses one staged activation block across them:
//
//   per lane, per staged block group: T * (8 smem words + kTileRows * 8 dp4a)
//
// so the activation bytes are read once per kTileOut output rows instead of once per row, and the activation loads
// are smem (one cycle) instead of 32-sector global.
//
// Bit-identical by construction: a lane still owns blocks lane, lane+32, ..., the dp4a chain inside a block is the
// one-row kernel's, fmaf(isum, dw * xd, acc) is the same expression in the same per-block order, and the final
// 32-lane shuffle tree is unchanged. kTileRows accumulators per lane are independent rows, so no row's summation
// order is touched; the staging changes only where the activation bytes come from.
//
// The t dimension is blocked too (kTileT rows a pass), because a lane holds kTileRows * kTileT accumulators. A
// chunk's T rows are covered by one launch whose grid.x is the t group, so an output tile's t groups are co-resident
// and read the same weight tile through L2 -- otherwise each t group would re-read the slice's weights from DRAM.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"

namespace fnx {
namespace chonk {

// Output rows a CTA covers: kTileWarps warps of kTileRows rows each. The t block (kTileT rows) fixes a lane's
// accumulators to kTileRows * kTileT.
constexpr int kTileWarps = 8;
constexpr int kTileRows = 4;
constexpr int kTileBlocks = 32;   // activation blocks staged per pass: one per lane
constexpr int kTileT = 16;
constexpr int kTileOut = kTileWarps * kTileRows;

// The f32 path reads 4 bytes a value, so its staged tile is four times as wide: 2 rows a warp and 8 t rows keep the
// tile inside the 48 KB static smem limit (32 * (8 * 32 + 1) floats = 32.9 KB).
constexpr int kF32Rows = 2;
constexpr int kF32T = 8;
constexpr int kF32Out = kTileWarps * kF32Rows;

// A lane's staged slot is padded by one float a block, so lane L's value j lands in bank (L + j) % 32 instead of j.
__host__ __device__ constexpr int kF32Slot(int t) { return t * Q8P_QK + 1; }

// Kernel launches issued by this file's launchers (a profiling run reports them; nothing else reads it).
extern long rows_launches;

// The t rows a pass covers: kTileT for a wide chunk, smaller templates for a short one.
constexpr int rows_tile_step(int left) {
    return left >= kTileT ? kTileT : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
}

// ---- staged activation -------------------------------------------------------------------------

// T rows of q8_1 blocks from xq[(t0 + t) * nb + kb0 ... +nblk) into sm[t * kTileBlocks + b], a straight copy of the
// blocks' own bytes (a row's group is contiguous on both sides, so consecutive lanes copy consecutive words: one
// sector a warp load, and 32 consecutive banks a store). A block group shorter than kTileBlocks is zero-filled with
// d = 1, which makes its dp4a sum 0 and its fmaf an exact no-op.
template <int T>
__device__ __forceinline__ void rows_stage_q8(q8_1_block * __restrict__ sm, const q8_1_block * __restrict__ xq,
                                             int nb, int t0, int kb0, int nblk) {
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int words = nblk * 9;   // 4-byte words of a row's block group (36 bytes a block)
    for (int t = warp; t < T; t += kTileWarps) {
        const uint8_t * s = (const uint8_t *) (xq + (size_t) (t0 + t) * nb + kb0);
        uint8_t * d = (uint8_t *) &sm[t * kTileBlocks];
        for (int i = lane; i < words; i += 32) {
            // the staged tile is read once (by every warp of this CTA), so its loads are streaming ones: the L2
            // stays free for the weight tile, which the other t groups of this output tile read again
            const uint32_t v = __ldcs((const uint32_t *) (s + (size_t) i * 4));
            memcpy(d + (size_t) i * 4, &v, 4);
        }
        if (nblk < kTileBlocks) {
            const int b = nblk + lane;
            if (b < kTileBlocks) {
                q8_1_block & o = sm[t * kTileBlocks + b];
                uint32_t * w = (uint32_t *) (void *) &o;
#pragma unroll
                for (int k = 0; k < 9; ++k) {
                    w[k] = 0u;
                }
                o.d = 1.0f;
            }
        }
    }
}

// T rows of f32 blocks from x[t0 + t][(kb0 + b) * 32 ... +32) into the padded slot sm[b * kF32Slot(T) + t * 32].
// The source is contiguous across b, so consecutive lanes read consecutive floats (one sector a warp load); the pad
// keeps consecutive lanes in distinct banks on the store.
template <int T>
__device__ __forceinline__ void rows_stage_f32(float * __restrict__ sm, const float * __restrict__ x, int xstride,
                                              int t0, int kb0, int nblk) {
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int nval = nblk * Q8P_QK;
    const int all = kTileBlocks * Q8P_QK;
    for (int t = warp; t < T; t += kTileWarps) {
        const float * s = x + (size_t) (t0 + t) * xstride + (size_t) kb0 * Q8P_QK;
        for (int i = lane; i < nval; i += 32) {
            sm[(size_t) (i >> 5) * kF32Slot(T) + (size_t) t * Q8P_QK + (i & 31)] = s[i];
        }
        for (int i = nval + lane; i < all; i += 32) {
            sm[(size_t) (i >> 5) * kF32Slot(T) + (size_t) t * Q8P_QK + (i & 31)] = 0.0f;
        }
    }
}

// ---- 34-byte Q8_0 weights (the GDN projections) ----------------------------------------------

template <int T>
__global__ __launch_bounds__(32 * kTileWarps) void rows_q8_mm_kernel(const q8_0_block * __restrict__ w,
                                                                    const q8_1_block * __restrict__ xq,
                                                                    float * __restrict__ y, int n_out, int n_in,
                                                                    int ystride) {
    __shared__ q8_1_block sm[T * kTileBlocks];
    const int lane = threadIdx.x & 31;
    const int nb = n_in / Q8_0_QK;
    const int row0 = (int) blockIdx.y * kTileOut + (int) (threadIdx.x >> 5) * kTileRows;
    const int t0 = (int) blockIdx.x * T;

    const uint8_t * rw[kTileRows];
#pragma unroll
    for (int r = 0; r < kTileRows; ++r) {
        const int g = row0 + r;
        const int row = g < n_out ? g : n_out - 1;   // rows past the slice compute values nobody reads
        rw[r] = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
    }

    float acc[kTileRows][T];
#pragma unroll
    for (int r = 0; r < kTileRows; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kb0 = 0; kb0 < nb; kb0 += kTileBlocks) {
        __syncthreads();
        rows_stage_q8<T>(sm, xq, nb, t0, kb0, min(kTileBlocks, nb - kb0));
        __syncthreads();
        const int kw = min(kb0 + lane, nb - 1);
        uint32_t wq[kTileRows][8];
        float dw[kTileRows];
#pragma unroll
        for (int r = 0; r < kTileRows; ++r) {
            const uint16_t * wh = (const uint16_t *) (const void *) (rw[r] + (size_t) kw * sizeof(q8_0_block) + 2);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wq[r][k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
            }
            dw[r] = q8_0_scale_kb(rw[r], kw);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const q8_1_block & xb = sm[t * kTileBlocks + lane];
            const uint32_t * xw = (const uint32_t *) (const void *) xb.qs;
            uint32_t xw8[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                xw8[k] = xw[k];
            }
            const float xd = xb.d;
#pragma unroll
            for (int r = 0; r < kTileRows; ++r) {
                int isum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    isum = __dp4a((int) wq[r][k], (int) xw8[k], isum);
                }
                acc[r][t] = fmaf((float) isum, dw[r] * xd, acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kTileRows; ++r) {
        const bool live = row0 + r < n_out;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, off);
            }
            if (live && lane == 0) {
                y[(size_t) (t0 + t) * ystride + row0 + r] = a;
            }
        }
    }
}

inline void rows_q8_mm(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                       int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % Q8_0_QK) != 0) return;
    const size_t nb = (size_t) (n_in / Q8_0_QK);
    const int tiles = (n_out + kTileOut - 1) / kTileOut;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = rows_tile_step(left);
        const int ng = left / rows;
        const q8_1_block * xr = xq + (size_t) t0 * nb;
        float * yr = y + (size_t) t0 * ystride;
        const dim3 grid((unsigned) ng, (unsigned) tiles);
        ++rows_launches;
        switch (rows) {
            case 16: rows_q8_mm_kernel<16><<<grid, 32 * kTileWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 8: rows_q8_mm_kernel<8><<<grid, 32 * kTileWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 4: rows_q8_mm_kernel<4><<<grid, 32 * kTileWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 2: rows_q8_mm_kernel<2><<<grid, 32 * kTileWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            default: rows_q8_mm_kernel<1><<<grid, 32 * kTileWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
        }
        t0 += rows * ng;
    }
}

// ---- packed Q8_0 weights (32+4 planes) ---------------------------------------------------------

template <int T>
__global__ __launch_bounds__(32 * kTileWarps) void rows_q8p_mm_kernel(const int8_t * __restrict__ wq,
                                                                     const float * __restrict__ wd,
                                                                     const q8_1_block * __restrict__ xq,
                                                                     float * __restrict__ y, int n_out, int n_in,
                                                                     int ystride) {
    __shared__ q8_1_block sm[T * kTileBlocks];
    const int lane = threadIdx.x & 31;
    const int nb = n_in / Q8P_QK;
    const int row0 = (int) blockIdx.y * kTileOut + (int) (threadIdx.x >> 5) * kTileRows;
    const int t0 = (int) blockIdx.x * T;

    const int8_t * rq[kTileRows];
    const float * rd[kTileRows];
#pragma unroll
    for (int r = 0; r < kTileRows; ++r) {
        const int g = row0 + r;
        const int row = g < n_out ? g : n_out - 1;
        rq[r] = wq + (size_t) row * nb * Q8P_QK;
        rd[r] = wd + (size_t) row * nb;
    }

    float acc[kTileRows][T];
#pragma unroll
    for (int r = 0; r < kTileRows; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kb0 = 0; kb0 < nb; kb0 += kTileBlocks) {
        __syncthreads();
        rows_stage_q8<T>(sm, xq, nb, t0, kb0, min(kTileBlocks, nb - kb0));
        __syncthreads();
        const int kw = min(kb0 + lane, nb - 1);
        uint4 wa[kTileRows], wb[kTileRows];
        float dw[kTileRows];
#pragma unroll
        for (int r = 0; r < kTileRows; ++r) {
            wa[r] = *reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * Q8P_QK);
            wb[r] = *reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * Q8P_QK + 16);
            dw[r] = rd[r][kw];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const q8_1_block & xb = sm[t * kTileBlocks + lane];
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xb.qs);
            const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
            const uint4 xc = make_uint4(xw[4], xw[5], xw[6], xw[7]);
            const float xd = xb.d;
#pragma unroll
            for (int r = 0; r < kTileRows; ++r) {
                const int isum = q8p_dp4a8(wa[r], wb[r], xa, xc);
                acc[r][t] = fmaf((float) isum, dw[r] * xd, acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kTileRows; ++r) {
        const bool live = row0 + r < n_out;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, off);
            }
            if (live && lane == 0) {
                y[(size_t) (t0 + t) * ystride + row0 + r] = a;
            }
        }
    }
}

inline void rows_q8p_mm(const q8_pack_view & w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                        int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % Q8P_QK) != 0) return;
    const size_t nb = (size_t) (n_in / Q8P_QK);
    const int tiles = (n_out + kTileOut - 1) / kTileOut;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = rows_tile_step(left);
        const int ng = left / rows;
        const q8_1_block * xr = xq + (size_t) t0 * nb;
        float * yr = y + (size_t) t0 * ystride;
        const dim3 grid((unsigned) ng, (unsigned) tiles);
        ++rows_launches;
        switch (rows) {
            case 16:
                rows_q8p_mm_kernel<16><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride);
                break;
            case 8:
                rows_q8p_mm_kernel<8><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride);
                break;
            case 4:
                rows_q8p_mm_kernel<4><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride);
                break;
            case 2:
                rows_q8p_mm_kernel<2><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride);
                break;
            default:
                rows_q8p_mm_kernel<1><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride);
                break;
        }
        t0 += rows * ng;
    }
}

// ---- packed Q8_0 weights, f32 activation (the down projections too wide for a q8 scratch) -------
//
// The f32 kernels' arithmetic is a 32-term fmaf chain per block in ascending order, so a block's values cannot be
// spread over lanes: a lane keeps owning blocks lane, lane+32, ... and sums its own 32 terms. The staged tile is the
// same idea with one float of pad a block (distinct banks a lane), and kF32Rows rows of f32 weights stay in
// registers across the staged rows, so one staged block feeds kF32Rows chains instead of one.

template <int T>
__global__ __launch_bounds__(32 * kTileWarps) void rows_q8p_f32_mm_kernel(const int8_t * __restrict__ wq,
                                                                         const float * __restrict__ wd,
                                                                         const float * __restrict__ x, int xstride,
                                                                         float * __restrict__ y, int n_out,
                                                                         int n_in, int ystride) {
    __shared__ float sm[kTileBlocks * kF32Slot(T)];
    const int lane = threadIdx.x & 31;
    const int nb = n_in / Q8P_QK;
    const int row0 = (int) blockIdx.y * kF32Out + (int) (threadIdx.x >> 5) * kF32Rows;
    const int t0 = (int) blockIdx.x * T;

    const int8_t * rq[kF32Rows];
    const float * rd[kF32Rows];
#pragma unroll
    for (int r = 0; r < kF32Rows; ++r) {
        const int g = row0 + r;
        const int row = g < n_out ? g : n_out - 1;
        rq[r] = wq + (size_t) row * nb * Q8P_QK;
        rd[r] = wd + (size_t) row * nb;
    }

    float acc[kF32Rows][T];
#pragma unroll
    for (int r = 0; r < kF32Rows; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kb0 = 0; kb0 < nb; kb0 += kTileBlocks) {
        __syncthreads();
        rows_stage_f32<T>(sm, x, xstride, t0, kb0, min(kTileBlocks, nb - kb0));
        __syncthreads();
        const int kw = min(kb0 + lane, nb - 1);
        float wf[kF32Rows][Q8P_QK];
        float dw[kF32Rows];
#pragma unroll
        for (int r = 0; r < kF32Rows; ++r) {
            const uint4 wa = *reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * Q8P_QK);
            const uint4 wb = *reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * Q8P_QK + 16);
            const int8_t * qa = reinterpret_cast<const int8_t *>(&wa);
            const int8_t * qb = reinterpret_cast<const int8_t *>(&wb);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf[r][j] = (float) qa[j];
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf[r][16 + j] = (float) qb[j];
            }
            dw[r] = rd[r][kw];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xs = sm + (size_t) lane * kF32Slot(T) + (size_t) t * Q8P_QK;
            float xv[Q8P_QK];
#pragma unroll
            for (int j = 0; j < Q8P_QK; ++j) {
                xv[j] = xs[j];
            }
#pragma unroll
            for (int r = 0; r < kF32Rows; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8P_QK; ++j) {
                    s = fmaf(wf[r][j], xv[j], s);
                }
                acc[r][t] = fmaf(s, dw[r], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kF32Rows; ++r) {
        const bool live = row0 + r < n_out;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, off);
            }
            if (live && lane == 0) {
                y[(size_t) (t0 + t) * ystride + row0 + r] = a;
            }
        }
    }
}

inline void rows_q8p_f32_mm(const q8_pack_view & w, const float * x, int xstride, float * y, int n_out, int n_in,
                            int n_rows, int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % Q8P_QK) != 0) return;
    const int tiles = (n_out + kF32Out - 1) / kF32Out;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = left >= kF32T ? kF32T : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        const int ng = left / rows;
        const float * xr = x + (size_t) t0 * xstride;
        float * yr = y + (size_t) t0 * ystride;
        const dim3 grid((unsigned) ng, (unsigned) tiles);
        ++rows_launches;
        switch (rows) {
            case 8:
                rows_q8p_f32_mm_kernel<8><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in,
                                                                              ystride);
                break;
            case 4:
                rows_q8p_f32_mm_kernel<4><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in,
                                                                              ystride);
                break;
            case 2:
                rows_q8p_f32_mm_kernel<2><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in,
                                                                              ystride);
                break;
            default:
                rows_q8p_f32_mm_kernel<1><<<grid, 32 * kTileWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in,
                                                                              ystride);
                break;
        }
        t0 += rows * ng;
    }
}

}  // namespace chonk
}  // namespace fnx
