// Streaming-load (non-caching) variant of the MXFP4 half2 matvec, for sm_70.
//
// Same kernel as mxfp4_matvec_half2_kernel (src/chonk_mxfp4.cuh) with the *weight* block bytes --
// the 1-byte E8M0 scale and the 16 nibble bytes, 17 bytes per block, read exactly once per token --
// loaded through `ld.global.cs` (evict-first) when STREAM. The activations and the staged shared
// copy keep the default policy: every output row re-reads them.
//
// The block is 17 bytes with 1-byte alignment, so nvcc already lowers the block load to 17
// `LDG.E.U8`; the streaming build keeps that exact instruction count and order and only changes the
// cache operator, so tools/chonk_stream_test.cu's delta is the cache policy alone.

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_mxfp4.cuh"

namespace fnx {

template <bool STREAM>
__device__ __forceinline__ uint8_t mxfp4_ld_w8(const uint8_t * p) {
    return STREAM ? __ldcs(p) : *p;
}

// STAGE: read the activations from the transposed shared copy (mxfp4_half2_smem(n_in) bytes);
// otherwise convert them straight from global.
template <bool STAGE, bool STREAM>
__global__ __launch_bounds__(32 * MXFP4_HALF2_WARPS) void mxfp4_matvec_half2_stream_kernel(
        const mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
    const int nb = n_in / MXFP4_QK;
    const int stride = nb + 1;
    extern __shared__ __half2 xs[];  // [MXFP4_QK/2][stride]
    const int tid = threadIdx.x;
    if (STAGE) {
        const int n4 = n_in / 4;
        const float4 * x4 = (const float4 *) x;
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const int kb = i >> 3;      // 8 float4 per 32-value block
            const int p = 2 * (i & 7);  // half2 p holds elements 2p, 2p+1
            xs[p * stride + kb] = __floats2half2_rn(v.x, v.y);
            xs[(p + 1) * stride + kb] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
    }

    const int lane = tid & 31;
    const int row = blockIdx.x * MXFP4_HALF2_WARPS + (tid >> 5);
    if (row >= n_out) {
        return;
    }
    const uint8_t * row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(mxfp4_block);

    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint8_t * bp = row_w + (size_t) kb * sizeof(mxfp4_block);
        const uint8_t e = mxfp4_ld_w8<STREAM>(bp);
        uint8_t qs[MXFP4_QK / 2];
#pragma unroll
        for (int i = 0; i < MXFP4_QK / 2; ++i) {
            qs[i] = mxfp4_ld_w8<STREAM>(bp + 1 + i);
        }
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
        for (int i = 0; i < MXFP4_QK / 4; ++i) {
            const int q = i & 3;
            const int sh = (i & 4) ? 4 : 0;
            const unsigned n0 = qs[4 * q + 0] >> sh, n1 = qs[4 * q + 1] >> sh;
            const unsigned n2 = qs[4 * q + 2] >> sh, n3 = qs[4 * q + 3] >> sh;
            const __half2 w0 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n0)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n1)));
            const __half2 w1 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n2)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n3)));
            __half2 xa, xv;
            if (STAGE) {
                xa = xs[(2 * i) * stride + kb];
                xv = xs[(2 * i + 1) * stride + kb];
            } else {
                const float4 v = ((const float4 *) (x + (size_t) kb * MXFP4_QK))[i];
                xa = __floats2half2_rn(v.x, v.y);
                xv = __floats2half2_rn(v.z, v.w);
            }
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
        acc = fmaf(s, mxfp4_scale(e), acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// y[n_out] = w[n_out][n_in] * x[n_in] with half2 products and evict-first weight reads.
inline void mxfp4_matvec_half2_stream(const mxfp4_block * w, const float * x, float * y, int n_out,
                                      int n_in, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) {
        return;
    }
    const int threads = 32 * MXFP4_HALF2_WARPS;
    const int blocks = (n_out + MXFP4_HALF2_WARPS - 1) / MXFP4_HALF2_WARPS;
    const size_t smem = mxfp4_half2_smem(n_in);
    if (smem <= 48 * 1024) {
        mxfp4_matvec_half2_stream_kernel<true, true><<<blocks, threads, smem, stream>>>(w, x, y, n_out, n_in);
    } else {
        mxfp4_matvec_half2_stream_kernel<false, true><<<blocks, threads, 0, stream>>>(w, x, y, n_out, n_in);
    }
}

// Same kernel with the default cache policy (identical byte loads and order without .cs).
inline void mxfp4_matvec_half2_cached(const mxfp4_block * w, const float * x, float * y, int n_out,
                                      int n_in, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) {
        return;
    }
    const int threads = 32 * MXFP4_HALF2_WARPS;
    const int blocks = (n_out + MXFP4_HALF2_WARPS - 1) / MXFP4_HALF2_WARPS;
    const size_t smem = mxfp4_half2_smem(n_in);
    if (smem <= 48 * 1024) {
        mxfp4_matvec_half2_stream_kernel<true, false><<<blocks, threads, smem, stream>>>(w, x, y, n_out, n_in);
    } else {
        mxfp4_matvec_half2_stream_kernel<false, false><<<blocks, threads, 0, stream>>>(w, x, y, n_out, n_in);
    }
}

}  // namespace fnx
