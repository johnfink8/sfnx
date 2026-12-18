// One-launch MXFP4 down projection for the MoE's routed experts, where every selected expert has its
// own activation: eout[k][n_out] = W[experts[k]] gu[k], with W a stacked-expert MXFP4 tensor
// (n_out rows of n_in values per expert) and gu[k] a separate n_in-float vector.
//
// The per-row arithmetic is mxfp4_matvec_half2's staged path (src/chonk_mxfp4.cuh) verbatim: one warp
// per output row, a lane takes every 32nd block of the row, a block's 32 values become 16 half2
// weights against 16 staged half2 activations in four half2 accumulators, the block's half sum is
// scaled by 2^(e-128) into an f32 row accumulator, and the warp reduces by shuffles. The batched
// kernel therefore reproduces n_exp mxfp4_matvec_half2 launches bit for bit; it only saves the launches
// and lets all experts run in one grid.
//
// Grid dim3(ceil(n_out / WARPS), 1, n_exp): blockIdx.z is the expert's position in `experts`, blockIdx.x
// its row tile, blockIdx.y unused. Each block stages its own expert's activation once in shared memory,
// transposed as half2 p -> xs[p * nb + kb] (the odd stride keeps lanes on distinct banks). Every block
// of one expert re-reads the same n_in floats from L2 -- a 16 KB activation for n_in = 4096 against the
// expert's 1.6 MB of weights, which stream from HBM -- and that shared copy is what made the staged
// path about twice the direct one for the single-expert kernel.
//
// The weights are indexed as in chonk_mxfp4_batch.cuh: `w` is the stacked tensor's base, `w_stride` the
// bytes between consecutive experts, and `experts` a device array holding the selected expert slots
// (the router keeps its ids on the device). The activations sit `x_stride` floats apart (x_stride at
// least n_in; a contiguous [n_exp][n_in] buffer is the natural layout) and must be 16-byte aligned for
// the float4 staging reads, as every device allocation is.
//
// mxfp4_down_weighted_add forms the layer's latent update out[i] = sum_k wts[k] * eout[k][i] in one
// small launch, in k order, which is the forward's k_axpy accumulation order. mxfp4_down_moe launches
// the matvec and then the weighted add.

#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_mxfp4.cuh"

namespace fnx {

// 8 warps per block matches the measured best for the single-expert staged kernel; the test also benches 4 and 16.
constexpr int MXFP4_DOWN_WARPS = 8;

// w: stacked-expert tensor base; w_stride: bytes between experts; experts: device array of gridDim.z selected slots;
// x: n_exp activations n_in floats apart; y: n_out floats per expert, in `experts` order.
template <int WARPS = MXFP4_DOWN_WARPS>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_down_batch_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ experts,
        const float * __restrict__ x, int64_t x_stride, float * __restrict__ y, int n_out, int n_in) {
    const int k = blockIdx.z;
    const int nb = n_in / MXFP4_QK;
    const int sstride = nb + 1;
    extern __shared__ __half2 xs[];  // [MXFP4_QK/2][sstride]
    const int tid = threadIdx.x;

    const float4 * x4 = (const float4 *) (x + (size_t) k * (size_t) x_stride);
    const int n4 = n_in / 4;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        const int kb = i >> 3;      // 8 float4 per 32-value block
        const int p = 2 * (i & 7);  // half2 p holds elements 2p, 2p+1
        xs[p * sstride + kb] = __floats2half2_rn(v.x, v.y);
        xs[(p + 1) * sstride + kb] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS + (tid >> 5);
    if (row >= n_out) {
        return;
    }
    const mxfp4_block * row_w =
            (const mxfp4_block *) (w + (size_t) experts[k] * (size_t) w_stride) + (size_t) row * nb;

    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const mxfp4_block b = row_w[kb];
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
        for (int i = 0; i < MXFP4_QK / 4; ++i) {
            const int q = i & 3;
            const int sh = (i & 4) ? 4 : 0;
            const unsigned n0 = b.qs[4 * q + 0] >> sh, n1 = b.qs[4 * q + 1] >> sh;
            const unsigned n2 = b.qs[4 * q + 2] >> sh, n3 = b.qs[4 * q + 3] >> sh;
            const __half2 w0 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n0)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n1)));
            const __half2 w1 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n2)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n3)));
            const __half2 xa = xs[(2 * i) * sstride + kb];
            const __half2 xv = xs[(2 * i + 1) * sstride + kb];
            if ((i & 1) == 0) {  // two accumulator pairs, so the four f16 chains stay independent
                h0 = __hfma2(w0, xa, h0);
                h1 = __hfma2(w1, xv, h1);
            } else {
                h2 = __hfma2(w0, xa, h2);
                h3 = __hfma2(w1, xv, h3);
            }
        }
        const float s = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                        ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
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

// eout[k][n_out] = W[experts[k]] gu[k], one launch over all n_exp experts. n_in a multiple of 32; the staged
// activation needs mxfp4_half2_smem(n_in) bytes of dynamic shared memory (8.1 KB at n_in = 4096).
template <int WARPS = MXFP4_DOWN_WARPS>
inline void mxfp4_down_batch(const void * w, int64_t w_stride, const int * experts, const float * x,
                             int64_t x_stride, float * eout, int n_out, int n_in, int n_exp,
                             cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0 || n_exp <= 0 || w == nullptr ||
        experts == nullptr || x == nullptr || eout == nullptr) {
        return;
    }
    const int blocks = (n_out + WARPS - 1) / WARPS;
    const size_t smem = mxfp4_half2_smem(n_in);
    mxfp4_down_batch_kernel<WARPS><<<dim3(blocks, 1, n_exp), 32 * WARPS, smem, stream>>>(
            (const uint8_t *) w, w_stride, experts, x, x_stride, eout, n_out, n_in);
}

// out[i] = sum_{k < n_exp} wts[k] * eout[k][i], in k order (the forward's k_axpy accumulation order).
__global__ __launch_bounds__(256) void mxfp4_down_weighted_add_kernel(
        const float * __restrict__ eout, const float * __restrict__ wts, float * __restrict__ out, int n_out,
        int n_exp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) {
        return;
    }
    float a = 0.0f;
    for (int k = 0; k < n_exp; ++k) {
        a = fmaf(wts[k], eout[(size_t) k * n_out + i], a);
    }
    out[i] = a;
}

inline void mxfp4_down_weighted_add(const float * eout, const float * wts, float * out, int n_out, int n_exp,
                                    cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_exp <= 0 || eout == nullptr || wts == nullptr || out == nullptr) {
        return;
    }
    mxfp4_down_weighted_add_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(eout, wts, out, n_out, n_exp);
}

// The layer's down projection end to end: eout gets n_out floats per expert and out the weighted sum.
template <int WARPS = MXFP4_DOWN_WARPS>
inline void mxfp4_down_moe(const void * w, int64_t w_stride, const int * experts, const float * x, int64_t x_stride,
                           const float * wts, float * eout, float * out, int n_out, int n_in, int n_exp,
                           cudaStream_t stream = nullptr) {
    mxfp4_down_batch<WARPS>(w, w_stride, experts, x, x_stride, eout, n_out, n_in, n_exp, stream);
    mxfp4_down_weighted_add(eout, wts, out, n_out, n_exp, stream);
}

}  // namespace fnx
