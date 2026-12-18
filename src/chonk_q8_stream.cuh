// Streaming-load (non-caching) variants of the Q8_0 integer matvec, for sm_70.
//
// Decode reads every weight byte of a row exactly once and never again during the token, so those
// lines are useless after their one use. `ld.global.cs` marks them evict-first instead of
// polluting L1/L2 with data no later access wants. This file holds the same kernel as
// q8_0_matvec_dp4a_kernel (src/chonk_q8.cuh) with a policy switch on the *weight* loads only; the
// activation (xq) loads keep the default policy, since every output row re-reads them.
//
// BOX: the sibling test tools/chonk_stream_test.cu compares both against the original kernel on the
// same data; the loads are the same bytes in the same order, so the two results are bit-identical
// and any timing delta is the cache policy alone.
//
// One deliberate difference from the original: the original writes the block's 32 int8 weights as
// two 16-bit loads per word, which nvcc lowers to 64 `LDG.E.U8` (it cannot prove the 34-byte block
// stride leaves them 2-byte aligned... it does, but the byte-wise lowering is what ships). Here the
// pair is one `uint16_t` load per half-word -- 16 loads -- which is legal because every weight
// address used below is even: 34 * kb + 2, and 34 * kb + 2 + 4k. The bench reports both deltas
// (policy, and this narrowing) separately.

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

// Weight-load policy. Both the original kernel's `memcpy` pairs and a plain 2-byte dereference are
// correctly aligned here (34 * kb + 2 is always even), but only the typed load makes nvcc emit
// LDG.E.U16; the memcpy form degrades to byte loads, so the widths differ between variants and the
// bench reports them separately.
//   CACHED_2B: two 2-byte loads, default policy      (17 LDG.E.U16)
//   STREAM_2B: two 2-byte loads, evict-first          (17 LDG.E.EF.U16)
//   STREAM_1B: four 1-byte loads, evict-first         (34 LDG.E.EF.U8, the original's mix)
enum { Q8_CACHED_2B = 0, Q8_STREAM_2B = 1, Q8_STREAM_1B = 2 };

template <int POLICY>
__device__ __forceinline__ uint16_t q8_ld_w16(const uint8_t * p) {
    if (POLICY == Q8_STREAM_2B) {
        return __ldcs((const unsigned short *) p);
    }
    if (POLICY == Q8_STREAM_1B) {
        return (uint16_t) ((uint16_t) __ldcs(p) | ((uint16_t) __ldcs(p + 1) << 8));
    }
    return *(const unsigned short *) p;
}

// Four weight bytes: two 2-byte loads, or four 1-byte ones for POLICY == Q8_STREAM_1B.
template <int POLICY>
__device__ __forceinline__ uint32_t q8_ld_w32(const uint8_t * p) {
    if (POLICY == Q8_STREAM_1B) {
        return (uint32_t) __ldcs(p) | ((uint32_t) __ldcs(p + 1) << 8) |
               ((uint32_t) __ldcs(p + 2) << 16) | ((uint32_t) __ldcs(p + 3) << 24);
    }
    return (uint32_t) q8_ld_w16<POLICY>(p) | ((uint32_t) q8_ld_w16<POLICY>(p + 2) << 16);
}

// One warp per output row, integer dots, weight loads through `ld.global.cs` when STREAM.
template <int POLICY>
__global__ __launch_bounds__(32) void q8_0_matvec_dp4a_stream_kernel(
        const q8_0_block * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8_0_QK;
    const uint8_t *row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint8_t * wp = row_w + (size_t) kb * sizeof(q8_0_block) + 2;
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = q8_ld_w32<POLICY>(wp + 4 * k);
        }
        uint32_t xq4[8];
        memcpy(xq4, xq[kb].qs, sizeof xq4);
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) xq4[k], isum);
        }
        const float d = q8_0_f16_to_f32(q8_ld_w16<POLICY>(row_w + (size_t) kb * sizeof(q8_0_block))) *
                        xq[kb].d;
        acc = fmaf((float) isum, d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// y[n_out] = w[n_out][n_in] * xq (already quantized), 2-byte weight loads, evict-first.
inline void q8_0_matvec_dp4a_stream(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out,
                                    int n_in, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    q8_0_matvec_dp4a_stream_kernel<Q8_STREAM_2B><<<n_out, 32, 0, stream>>>(w, xq, y, n_out, n_in);
}

// Same kernel with 2-byte loads and the default cache policy: the control that separates the load
// narrowing from the streaming effect.
inline void q8_0_matvec_dp4a_wide(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out,
                                  int n_in, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    q8_0_matvec_dp4a_stream_kernel<Q8_CACHED_2B><<<n_out, 32, 0, stream>>>(w, xq, y, n_out, n_in);
}

// The original kernel's byte-at-a-time weight loads with a streaming hint: the policy-only pair.
inline void q8_0_matvec_dp4a_stream_bytes(const q8_0_block * w, const q8_1_block * xq, float * y,
                                          int n_out, int n_in, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    q8_0_matvec_dp4a_stream_kernel<Q8_STREAM_1B><<<n_out, 32, 0, stream>>>(w, xq, y, n_out, n_in);
}

}  // namespace fnx
