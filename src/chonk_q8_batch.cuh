// Batched Q8_0 int8 matvec: several activation rows against one q8_0 matrix in one launch, for the
// prompt path's chunks. One warp per output row; each lane takes every 32nd block of the row and
// keeps one int sum per activation row with dp4a, so the row's weights are read once for all rows
// (T times less weight traffic than T q8_0_matvec_dp4a calls) and one warp writes T outputs.
//
// Layouts are the engine's: q8_1 activation rows at xq[t * nb + kb] (nb = n_in / 32), output
// token-major at y[t * n_out + row] (dense.cuh's out[t * stride + row]).
// Given the same quantized rows, y is bit-identical to n_rows q8_0_matvec_dp4a calls: a lane's
// blocks, the dp4a order within a block, the fma of the block scale into the lane's sum and the
// warp reduction tree are the same.

#pragma once

#include <cstddef>

#include "chonk_q8.cuh"

namespace fnx {

constexpr int Q8_BATCH_ROWS = 16;  // rows per launch; more rows go in further launches

// The word loads below ride on this: 36-byte blocks put qs at offset 4, so its 32 bytes are 4-byte
// aligned whatever the block index is.
static_assert(sizeof(q8_1_block) == 4 + Q8_0_QK && offsetof(q8_1_block, qs) == 4,
              "q8_1 blocks are 36 bytes with qs at offset 4");

// n_rows rows of q8_1 blocks in one pass (one warp per block of a row): the arithmetic of
// q8_1_quantize_kernel, indexed by blockIdx.y for the row.
__global__ __launch_bounds__(32) void q8_1_quantize_rows_kernel(const float * __restrict__ x,
                                                               q8_1_block * __restrict__ xq, int n) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const int t = blockIdx.y;
    const float v = x[(size_t) t * n + b * Q8_0_QK + lane];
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

// T rows per launch: one int sum per row, all T rows' dp4a chains fed from the one weight block.
template <int T>
__global__ __launch_bounds__(32) void q8_0_matmul_dp4a_kernel(
        const q8_0_block * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    const int nb = n_in / Q8_0_QK;
    const uint8_t * row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
    float acc[T] = {};
    for (int kb = lane; kb < nb; kb += 32) {
        // A block's qs starts at offset 2 of a 34-byte block, so only 2-byte loads are aligned: 16 of
        // those joined by __byte_perm take 8% (T=16) to 20% (T=4) off the kernel, where the 32
        // single-byte loads a memcpy from int8_t becomes are on the critical path.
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
            // qs sits at offset 4 of a 36-byte block, so its 32 bytes are 4-byte aligned: read them
            // as eight words (a memcpy from int8_t has the compiler emit 32 single-byte loads).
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
            y[(size_t) t * n_out + row] = a;
        }
    }
}

template <int T>
inline void q8_0_matmul_launch(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                               cudaStream_t stream) {
    q8_0_matmul_dp4a_kernel<T><<<n_out, 32, 0, stream>>>(w, xq, y, n_out, n_in);
}

// y[n_rows][n_out] = w[n_out][n_in] * dequantize(xq[n_rows][n_in]); xq rows from q8_1_quantize_rows.
// n_in a multiple of 32, as for q8_0_matvec_dp4a.
inline void q8_0_matmul_dp4a(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                             int n_rows, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0) return;
    const size_t nb = (size_t) (n_in / Q8_0_QK);
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int rows = left >= Q8_BATCH_ROWS ? Q8_BATCH_ROWS
                         : left >= 8            ? 8
                         : left >= 4            ? 4
                         : left >= 2            ? 2
                                                : 1;
        const q8_1_block * xr = xq + (size_t) t0 * nb;
        float * yr = y + (size_t) t0 * n_out;
        switch (rows) {
            case Q8_BATCH_ROWS: q8_0_matmul_launch<Q8_BATCH_ROWS>(w, xr, yr, n_out, n_in, stream); break;
            case 8: q8_0_matmul_launch<8>(w, xr, yr, n_out, n_in, stream); break;
            case 4: q8_0_matmul_launch<4>(w, xr, yr, n_out, n_in, stream); break;
            case 2: q8_0_matmul_launch<2>(w, xr, yr, n_out, n_in, stream); break;
            default: q8_0_matmul_launch<1>(w, xr, yr, n_out, n_in, stream); break;
        }
        t0 += rows;
    }
}

// n_rows rows of n values (n a multiple of 32) into q8_1 rows: xq[t * (n / 32) + b].
inline void q8_1_quantize_rows(const float * x, q8_1_block * xq, int n, int n_rows,
                               cudaStream_t stream = nullptr) {
    const int nb = n / Q8_0_QK;
    if (nb <= 0 || n_rows <= 0) return;
    q8_1_quantize_rows_kernel<<<dim3(nb, n_rows), 32, 0, stream>>>(x, xq, n);
}

}  // namespace fnx
