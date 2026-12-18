// Split-K Q8_0 int8 matvec for wide outputs: one warp per output row can leave the k loop
// latency-bound when n_out is small, and cannot spend more warps on a row. Here one of `split`
// blocks per row owns the block range [nb * s / split, nb * (s + 1) / split) of the row -- the same
// lane striping, dp4a chain and warp reduction as q8_0_matvec_dp4a_kernel -- and writes one partial
// per row; a second kernel adds the split partials in a fixed order (s ascending), one thread per
// row.
//
// Grid order: block b is (s = b % split, row = b / split), so the split blocks of a row are
// consecutive in launch order and their pieces of the row are adjacent in memory. In
// tools/chonk_q8_splitk_test on the real head and dense FF (both n_in 3072, nb 96) the row-major
// order (row fastest) was 4% behind this at split 2, where each s pass would stream the whole
// matrix at 1/split density. Splitting the k range past 2 loses anyway: at split 1 both shapes
// already run at 92% of the card's memory bandwidth (826 GB/s on SXM2, 768 GB/s on PCIe), and a
// split block has fewer than 32 of the row's 96 blocks to stripe over its lanes.
//
// partial is row-major, partial[row * split + s], so the reduce kernel reads a row's partials
// contiguously; it must hold n_out * split floats and may not alias y. For split == 1 the partial
// write and the reduce are pass-throughs: y is bit-identical to q8_0_matvec_dp4a. For split > 1
// the summation order changes, so y differs from the non-split kernel by rounding.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

__global__ __launch_bounds__(32) void q8_0_matvec_dp4a_splitk_kernel(
        const q8_0_block * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ partial,
        int n_out, int n_in, int split) {
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.x % split;
    const int row = blockIdx.x / split;
    const int nb = n_in / Q8_0_QK;
    // 64-bit products: n_out * nb can exceed 32 bits for a 262144-row head.
    const int kb0 = (int) ((int64_t) nb * s / split);
    const int kb1 = (int) ((int64_t) nb * (s + 1) / split);
    const uint8_t * row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);

    float acc = 0.0f;
    for (int kb = kb0 + lane; kb < kb1; kb += 32) {
        // 34-byte blocks put qs at offset 2: 2-byte loads joined by __byte_perm, as in
        // chonk_q8_batch.cuh (16 single-byte loads are the compiler's only alternative).
        const uint16_t * wh = (const uint16_t *) (const void *) (row_w + (size_t) kb * sizeof(q8_0_block) + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
        }
        // q8_1 blocks are 36 bytes with qs at offset 4: its 32 bytes are 4-byte aligned.
        const uint32_t * xw = (const uint32_t *) (const void *) xq[kb].qs;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) __ldg(xw + k), isum);
        }
        const float d = q8_0_scale_kb(row_w, kb) * xq[kb].d;
        acc = fmaf((float) isum, d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        partial[(size_t) row * split + s] = acc;
    }
}

// y[row] = sum over s of partial[row * split + s], in ascending s (fixed, whatever the launcher's
// grid order).
__global__ void q8_0_splitk_reduce_kernel(const float * __restrict__ partial, float * __restrict__ y,
                                          int n_out, int split) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_out) {
        return;
    }
    const float * p = partial + (size_t) row * split;
    float acc = p[0];
    for (int s = 1; s < split; ++s) {
        acc += p[s];
    }
    y[row] = acc;
}

// y[n_out] = w[n_out][n_in] * dequantize(xq[n_in]), n_in a multiple of 32, k split `split` ways.
// partial: n_out * split floats of device scratch, not aliasing y.
inline void q8_0_matvec_dp4a_splitk(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                                    int split, float * partial, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || split <= 0 || partial == nullptr) return;
    // grid.x: one block per (row, s); n_out * split must fit the 2^31-1 limit.
    q8_0_matvec_dp4a_splitk_kernel<<<(unsigned) ((size_t) n_out * (size_t) split), 32, 0, stream>>>(
            w, xq, partial, n_out, n_in, split);
    const int threads = 256;
    q8_0_splitk_reduce_kernel<<<(unsigned) ((n_out + threads - 1) / threads), threads, 0, stream>>>(partial, y, n_out,
                                                                                                   split);
}

}  // namespace fnx
