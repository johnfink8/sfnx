// MXFP4 (ggml type 39) dequantization and f32-activation matvec for sm_70.
//
// Block layout, byte-identical to ggml's block_mxfp4 (17 bytes, 32 values):
//   uint8_t e;        // E8M0 scale; the halved scale is exactly 2^(e-128) for every e (see below)
//   uint8_t qs[16];   // two E2M1 nibbles per byte: value j = qs[j] & 0xF, value j+16 = qs[j] >> 4
//
// ggml's dequantize_row_mxfp4 and ggml-cuda's dequantize_mxfp4 agree on:
//   value = kvalues_mxfp4[nibble] * 2^(e-128)
// where kvalues_mxfp4 holds the *doubled* E2M1 magnitudes 0,1,2,3,4,6,8,12 and their negatives
// (ggml-common.h: "e2m1 values (doubled), shared by MXFP4 and NVFP4"). Nibble order is low nibble to
// element j, high nibble to element j+16 for j in 0..15.
//
// Scale: ggml_e8m0_to_fp32_half(e) is 2^(e-128) for all e in 0..255 (e == 0 is the denormal
// 0x00200000 = 2^-128, e >= 2 is the normal (e-1) << 23). e == 255 therefore decodes to 2^127, a
// finite power of two, not NaN; products with |nibble| >= 2 then overflow to +-inf exactly as in
// ggml's CPU reference.
//
// E2M1 has a negative zero (nibble 8). ggml's int8 table stores 0 for it, so nibble 8 decodes to
// +0.0 -- the sign is not preserved. The decode below reproduces that.

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

namespace fnx {

constexpr int MXFP4_QK = 32;  // values per block

struct mxfp4_block {
    uint8_t e;
    uint8_t qs[MXFP4_QK / 2];
};
static_assert(sizeof(mxfp4_block) == 1 + MXFP4_QK / 2, "mxfp4 block must be 17 bytes");

// ggml_e8m0_to_fp32_half: the halved E8M0 scale, exactly 2^(e-128), as a bit pattern.
__host__ __device__ __forceinline__ float mxfp4_scale(uint8_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// kvalues_mxfp4: the doubled E2M1 magnitude with its sign (bit 3) applied.
// exp field 0 is subnormal (magnitude 0 or 1), exp 1..3 give (2 + man) << (exp - 1).
// nibble 8 (sign 1, magnitude 0) yields the integer 0, not -0.0, matching ggml's int8 table.
__host__ __device__ __forceinline__ int mxfp4_e2m1_doubled(unsigned nibble) {
    const int sign = (nibble >> 3) & 1;
    const int ex = (nibble >> 1) & 3;
    const int man = nibble & 1;
    const int mag = ex == 0 ? man : (2 + man) << (ex - 1);
    return sign ? -mag : mag;
}

// Dequantize one block into out[0..31]: low nibbles fill [0,16), high nibbles [16,32).
__host__ __device__ __forceinline__ void mxfp4_dequant_block(const mxfp4_block & b, float * out) {
    const float d = mxfp4_scale(b.e);
#pragma unroll
    for (int j = 0; j < MXFP4_QK / 2; ++j) {
        out[j] = (float) mxfp4_e2m1_doubled(b.qs[j] & 0xF) * d;
        out[j + MXFP4_QK / 2] = (float) mxfp4_e2m1_doubled(b.qs[j] >> 4) * d;
    }
}

// One warp per output row; a lane takes every 32nd block of the row and sums its 32 products
// (low nibble j with x[kb*32 + j], high nibble j with x[kb*32 + j + 16]), then a shuffle tree
// reduces the warp. Matrix rows are n_in / 32 contiguous blocks.
constexpr int MXFP4_MATVEC_WARPS = 8;

__global__ __launch_bounds__(32 * MXFP4_MATVEC_WARPS) void mxfp4_matvec_kernel(
        const mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * MXFP4_MATVEC_WARPS + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / MXFP4_QK;
    const mxfp4_block * row_w = w + (size_t) row * nb;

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
        y[row] = acc;
    }
}

// The doubled E2M1 values as int8, indexed by nibble (ggml's kvalues_mxfp4 / 2, signed; nibble 8 is +0).
__device__ __constant__ int8_t MXFP4_VALUES[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Integer path: the activation is Q8_1 (q8_1_block from chonk_q8.cuh), the weights' nibbles are the
// doubled E2M1 integers, so 4 products fit one __dp4a. Values 0..15 (low nibbles) pair with x[0..15],
// values 16..31 (high nibbles) with x[16..31].
__global__ __launch_bounds__(32) void mxfp4_matvec_dp4a_kernel(
        const uint8_t * __restrict__ w, const void * __restrict__ xq_v, float * __restrict__ y,
        int n_out, int n_in) {
    struct q8_1 { float d; int8_t qs[32]; };
    const q8_1 * xq = (const q8_1 *) xq_v;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / 32;
    const uint8_t * row_w = w + (size_t) row * nb * 17;
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint8_t * blk = row_w + (size_t) kb * 17;
        const uint8_t e = blk[0];
        uint32_t wlo[4], whi[4];
        for (int k = 0; k < 4; ++k) {
            uint32_t v;
            memcpy(&v, blk + 1 + 4 * k, 4);
            const int v0 = MXFP4_VALUES[v & 0xF], v1 = MXFP4_VALUES[(v >> 8) & 0xF];
            const int v2 = MXFP4_VALUES[(v >> 16) & 0xF], v3 = MXFP4_VALUES[(v >> 24) & 0xF];
            const int h0 = MXFP4_VALUES[(v >> 4) & 0xF], h1 = MXFP4_VALUES[(v >> 12) & 0xF];
            const int h2 = MXFP4_VALUES[(v >> 20) & 0xF], h3 = MXFP4_VALUES[(v >> 28) & 0xF];
            wlo[k] = (uint32_t) (uint8_t) v0 | ((uint32_t) (uint8_t) v1 << 8) |
                     ((uint32_t) (uint8_t) v2 << 16) | ((uint32_t) (uint8_t) v3 << 24);
            whi[k] = (uint32_t) (uint8_t) h0 | ((uint32_t) (uint8_t) h1 << 8) |
                     ((uint32_t) (uint8_t) h2 << 16) | ((uint32_t) (uint8_t) h3 << 24);
        }
        const uint32_t * qs = (const uint32_t *) xq[kb].qs;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            isum = __dp4a((int) wlo[k], (int) qs[k], isum);
            isum = __dp4a((int) whi[k], (int) qs[k + 4], isum);
        }
        acc = fmaf((float) isum, mxfp4_scale(e) * xq[kb].d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

inline void mxfp4_matvec_dp4a(const void * w, const void * xq, float * y, int n_out, int n_in,
                              cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % 32) != 0) return;
    mxfp4_matvec_dp4a_kernel<<<n_out, 32, 0, stream>>>((const uint8_t *) w, xq, y, n_out, n_in);
}

// y[n_out] = w[n_out][n_in] * x[n_in], n_in a multiple of 32.
inline void mxfp4_matvec(const mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                         cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) {
        return;
    }
    const int threads = 32 * MXFP4_MATVEC_WARPS;
    const int blocks = (n_out + MXFP4_MATVEC_WARPS - 1) / MXFP4_MATVEC_WARPS;
    mxfp4_matvec_kernel<<<blocks, threads, 0, stream>>>(w, x, y, n_out, n_in);
}

// Dequantize nblocks contiguous blocks into y[nblocks * 32] (exact, one thread per block).
__global__ void mxfp4_dequant_kernel(const mxfp4_block * __restrict__ w, float * __restrict__ y,
                                     int64_t nblocks) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nblocks) {
        mxfp4_dequant_block(w[i], y + (i << 5));
    }
}

inline void mxfp4_dequant(const mxfp4_block * w, float * y, int64_t nblocks,
                          cudaStream_t stream = nullptr) {
    if (nblocks <= 0) {
        return;
    }
    const int threads = 256;
    const int64_t blocks = (nblocks + threads - 1) / threads;
    mxfp4_dequant_kernel<<<(unsigned) blocks, threads, 0, stream>>>(w, y, nblocks);
}

}  // namespace fnx
