// One-launch MXFP4 matvec over a layer's selected routed experts: y[k][n_out] = W[experts[k]] x, with the
// activation quantized to Q8_1 once and read by every expert's rows from the same 36-byte blocks.
//
// The per-row arithmetic is the single-expert integer path (mxfp4_matvec_dp4a_kernel in chonk_mxfp4.cuh): a block's
// nibbles are the doubled E2M1 integers, so 4 products fit one __dp4a and a block's 32 products are 8 of them; the
// block scale (2^(e-128)) times the activation's per-block scale multiplies the integer sum once. The row's blocks
// are taken by lane (kb = lane, lane + 32, ...) and the warp reduces by shuffles, so a row's accumulation order is
// the single-expert kernel's and the outputs are bit-identical to it.
//
// The decode is mxfp4_batch_value: the doubled magnitudes 0,1,2,3,4,6,8,12 as one hex digit each in a 64-bit
// constant, shifted by the nibble, rather than MXFP4_VALUES' constant array. A __constant__ load indexed by each
// lane's own nibble serializes the warp's lookups (measured on ten experts of blk.10.ffn_up_exps, 16.7 MB of
// weights: 309 us per step with the array against 50 us with the shift).
//
// blockIdx.z is the expert's position in `experts` (a device list: the router's ids stay on the device), and the
// launch is the one place the ten experts' rows meet: one grid instead of ten, and one reading of the activation
// instead of ten.
//
// mxfp4_matvec_batch_f32 is the same grid without the quantization, for callers that need the product exact: it
// reproduces mxfp4_matvec_kernel's rows bit for bit, but moves 16.7 MB of weights in 309 us where the Q8_1 kernel
// above takes 52 us (both against 361 us for ten single-expert launches).

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

#include "chonk_mxfp4.cuh"
#include "chonk_q8.cuh"

namespace fnx {

// One warp per output row; WARPS rows per block. 4 measured fastest by 1-3% on the ten experts below (2, 4 and 8
// within 4% of each other; the row work is a warp either way), so the block stays small and the grid wide.
constexpr int MXFP4_BATCH_WARPS = 4;

// The doubled E2M1 magnitude for a nibble's low three bits, 0,1,2,3,4,6,8,12, one hex digit each in a 64-bit
// constant; nibble bit 3 is the sign (ggml's kvalues_mxfp4, whose negative zero is +0).
__host__ __device__ __forceinline__ int mxfp4_batch_value(unsigned nibble) {
    const int mag = (int) ((0x0000C8643210ull >> (4 * (nibble & 7u))) & 0xFull);
    return (nibble & 8u) ? -mag : mag;
}

// The block's 32 products with the activation's block as one integer sum: wq[0..3] are the low nibbles' doubled
// values (x[0..15]), wq[4..7] the high nibbles' (x[16..31]). Integer sums are exact (|isum| <= 32 * 127 * 12), so
// the order of the eight __dp4a does not matter.
__device__ __forceinline__ int mxfp4_q8_dots(const uint8_t * __restrict__ blk,
                                             const q8_1_block * __restrict__ xb) {
    uint32_t wq[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t v;
        memcpy(&v, blk + 1 + 4 * k, 4);
        const int v0 = mxfp4_batch_value(v & 0xF), v1 = mxfp4_batch_value((v >> 8) & 0xF);
        const int v2 = mxfp4_batch_value((v >> 16) & 0xF), v3 = mxfp4_batch_value((v >> 24) & 0xF);
        const int h0 = mxfp4_batch_value((v >> 4) & 0xF), h1 = mxfp4_batch_value((v >> 12) & 0xF);
        const int h2 = mxfp4_batch_value((v >> 20) & 0xF), h3 = mxfp4_batch_value((v >> 28) & 0xF);
        wq[k] = (uint32_t) (uint8_t) v0 | ((uint32_t) (uint8_t) v1 << 8) |
                ((uint32_t) (uint8_t) v2 << 16) | ((uint32_t) (uint8_t) v3 << 24);
        wq[k + 4] = (uint32_t) (uint8_t) h0 | ((uint32_t) (uint8_t) h1 << 8) |
                    ((uint32_t) (uint8_t) h2 << 16) | ((uint32_t) (uint8_t) h3 << 24);
    }
    const uint32_t * qs = (const uint32_t *) xb->qs;
    int isum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        isum = __dp4a((int) wq[k], (int) qs[k], isum);
    }
    return isum;
}

// w: the stacked-expert tensor's base, `stride` bytes between experts; experts: device ids, gridDim.z of them;
// y: n_out floats per selected expert, in the order of `experts`.
template <int WARPS = MXFP4_BATCH_WARPS>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_matvec_batch_kernel(
        const uint8_t * __restrict__ w, int64_t stride, const int * __restrict__ experts,
        const q8_1_block * __restrict__ xq, float * __restrict__ y, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.z;
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const uint8_t * row_w = w + (size_t) experts[k] * (size_t) stride + (size_t) row * nb * sizeof(mxfp4_block);

    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint8_t * blk = row_w + (size_t) kb * sizeof(mxfp4_block);
        const int isum = mxfp4_q8_dots(blk, xq + kb);
        acc = fmaf((float) isum, mxfp4_scale(blk[0]) * xq[kb].d, acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[(size_t) k * n_out + row] = acc;
    }
}

// y[n_exp][n_out] = W[experts[0..n_exp)] x, the activation once quantized by q8_1_quantize. n_in a multiple of 32.
// The mean relative error of a Q8_1 activation on real MoE weights is ~5.4e-3 (measured; the single-expert integer
// path has exactly the same outputs), so where an exact product is required the f32 variant below is the one to run:
// it is mxfp4_matvec_kernel's row arithmetic on the same grid, bit-identical to n_exp of those launches, and reads
// the f32 activation once per expert instead of once per launch pair (measured: 309 us against 361 us for the ten
// launches, against 52 us for the Q8_1 kernel here, on ten experts of blk.10.ffn_up_exps).
template <int WARPS = MXFP4_BATCH_WARPS>
inline void mxfp4_matvec_batch(const void * w, int64_t stride, const int * experts, const void * xq, float * y,
                               int n_out, int n_in, int n_exp, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0 || n_exp <= 0 || w == nullptr || experts == nullptr) {
        return;
    }
    const int blocks = (n_out + WARPS - 1) / WARPS;
    mxfp4_matvec_batch_kernel<WARPS><<<dim3(blocks, 1, n_exp), 32 * WARPS, 0, stream>>>(
            (const uint8_t *) w, stride, experts, (const q8_1_block *) xq, y, n_out, n_in);
}

// The same grid on the f32 activation: one warp per output row, a lane takes every 32nd block, the block's 32
// products as 32 fmaf and the block scale applied once, exactly as mxfp4_matvec_kernel does it.
template <int WARPS = MXFP4_BATCH_WARPS>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_matvec_batch_f32_kernel(
        const uint8_t * __restrict__ w, int64_t stride, const int * __restrict__ experts,
        const float * __restrict__ x, float * __restrict__ y, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.z;
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / MXFP4_QK;
    const mxfp4_block * row_w = (const mxfp4_block *) (w + (size_t) experts[k] * (size_t) stride) + (size_t) row * nb;

    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const mxfp4_block b = row_w[kb];
        const float * xb = x + (size_t) kb * MXFP4_QK;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < MXFP4_QK / 2; ++j) {
            s = fmaf((float) mxfp4_e2m1_doubled(b.qs[j] & 0xF), xb[j], s);
            s = fmaf((float) mxfp4_e2m1_doubled(b.qs[j] >> 4), xb[j + MXFP4_QK / 2], s);
        }
        acc = fmaf(s, mxfp4_scale(b.e), acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[(size_t) k * n_out + row] = acc;
    }
}

template <int WARPS = MXFP4_BATCH_WARPS>
inline void mxfp4_matvec_batch_f32(const void * w, int64_t stride, const int * experts, const float * x, float * y,
                                   int n_out, int n_in, int n_exp, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0 || n_exp <= 0 || w == nullptr || experts == nullptr) {
        return;
    }
    const int blocks = (n_out + WARPS - 1) / WARPS;
    mxfp4_matvec_batch_f32_kernel<WARPS><<<dim3(blocks, 1, n_exp), 32 * WARPS, 0, stream>>>(
            (const uint8_t *) w, stride, experts, x, y, n_out, n_in);
}

}  // namespace fnx
