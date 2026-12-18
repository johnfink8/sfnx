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

#include <cuda_fp16.h>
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

// -- half2 path --------------------------------------------------------------
//
// Same shape of work as mxfp4_matvec (one warp per output row, a lane takes every 32nd block), but
// each 17-byte block is applied with half2 math: the doubled-E2M1 values are exactly representable
// in FP16 (0, +-1, +-2, +-3, +-4, +-6, +-8, +-12), so a block's 16 nibble bytes become 16 half2
// weights, its 32 activations become 16 half2, and the products accumulate in four half2 registers.
// The nibble table is rebuilt arithmetically (no table lookups: divergent constant reads are slow).
// Per block the four accumulators are summed in f32 and scaled by mxfp4_scale(e); the sum over a
// row's blocks stays in f32, so only a block's 32 products see FP16 rounding (four accumulators
// rather than two keep that rounding down: L2 relative error 3.8e-4 instead of 4.8e-4 here).
//
// Activations are staged once per thread block as transposed half2 in shared memory, so a lane reads
// its block's 16 half2 with no bank conflict and every warp of the block shares the conversion (a
// warp reading x from global instead pays 32-way divergent loads: ~2x slower). The staged layout is
// xs[p * (nb + 1) + kb] for half2 p of block kb; the odd stride keeps lanes on distinct banks.
//
// Cost per block of 32 values: 16 __hfma2, 16 half2 reads from shared, 17 block bytes. The staged
// path's 32 cvt per block are paid once per thread block, not once per block. Requires x to be
// 16-byte aligned (every device allocation is) and a block's partial sums to fit FP16
// (|sum of 32 products| < 65504).
__host__ __device__ __forceinline__ unsigned short mxfp4_e2m1_half_bits(unsigned nibble) {
    const unsigned v = nibble & 7u;  // doubled E2M1 magnitude code
    // v >= 2: 0x3C00 + v * 0x200 is exactly 2, 3, 4, 6, 8, 12 in FP16; v < 2: 0 or 1.
    const unsigned bits = v >= 2u ? 0x3C00u + (v << 9) : v * 0x3C00u;
    return (unsigned short) (bits | ((nibble & 8u) << 12));  // sign into bit 15
}

constexpr int MXFP4_HALF2_WARPS = 8;

// Bytes of shared memory the staged kernel needs for n_in values.
constexpr size_t mxfp4_half2_smem(int n_in) {
    return (size_t) (MXFP4_QK / 2) * ((size_t) n_in / MXFP4_QK + 1) * sizeof(__half2);
}

// STAGE: read the activations from the transposed shared copy (needs mxfp4_half2_smem(n_in) bytes);
// otherwise convert them straight from global, which is ~2x slower but needs no shared memory.
template <bool STAGE>
__global__ __launch_bounds__(32 * MXFP4_HALF2_WARPS) void mxfp4_matvec_half2_kernel(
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
    const mxfp4_block * row_w = w + (size_t) row * nb;

    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const mxfp4_block b = row_w[kb];
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
        for (int i = 0; i < MXFP4_QK / 4; ++i) {
            // 4 nibble bytes per step: bytes 4q..4q+3 hold values 4q..4q+3 in their low nibbles
            // for i < 4 and values 16+4q..16+4q+3 in their high nibbles for i >= 4, which lines up
            // with the float4's x[4i..4i+3] and with the staged half2 pair (2i, 2i + 1).
            const int q = i & 3;
            const int sh = (i & 4) ? 4 : 0;
            const unsigned n0 = b.qs[4 * q + 0] >> sh, n1 = b.qs[4 * q + 1] >> sh;
            const unsigned n2 = b.qs[4 * q + 2] >> sh, n3 = b.qs[4 * q + 3] >> sh;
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

// y[n_out] = w[n_out][n_in] * x[n_in] with half2 products; see above for the error and the 16-byte
// alignment x needs. n_in a multiple of 32.
inline void mxfp4_matvec_half2(const mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                               cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % MXFP4_QK) != 0) {
        return;
    }
    const int threads = 32 * MXFP4_HALF2_WARPS;
    const int blocks = (n_out + MXFP4_HALF2_WARPS - 1) / MXFP4_HALF2_WARPS;
    const size_t smem = mxfp4_half2_smem(n_in);
    if (smem <= 48 * 1024) {  // the default dynamic-shared limit per block
        mxfp4_matvec_half2_kernel<true><<<blocks, threads, smem, stream>>>(w, x, y, n_out, n_in);
    } else {
        mxfp4_matvec_half2_kernel<false><<<blocks, threads, 0, stream>>>(w, x, y, n_out, n_in);
    }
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
