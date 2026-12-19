// Q8_0 (ggml type 8) dequantization and f32-activation matvec for sm_70.
//
// Block layout, byte-identical to ggml's block_q8_0 (34 bytes, 32 values):
//   uint16_t d;       // f16 scale, IEEE half bit pattern
//   int8_t   qs[32];  // one int8 per value
//
// ggml's dequantize_row_q8_0 and ggml-cuda's dequantize_block_q8_0 agree on:
//   value = (float) qs[j] * fp16_to_fp32(d)
// Rows are n_in / 32 contiguous blocks (row-major, no padding).

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

namespace fnx {

constexpr int Q8_0_QK = 32;  // values per block

struct q8_0_block {
    uint16_t d;
    int8_t qs[Q8_0_QK];
};
static_assert(sizeof(q8_0_block) == 2 + Q8_0_QK, "q8_0 block must be 34 bytes");

// IEEE half -> float, exact for all 65536 bit patterns (subnormals, +-0, inf, NaN), with the
// same NaN handling as ggml's GGML_COMPUTE_FP16_TO_FP32: sign and payload preserved, quiet bit
// set (matching x86 _cvtsh_ss and the device's cvt.f32.f16).
__host__ __device__ __forceinline__ float q8_0_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;  // +-0
        } else {
            // Subnormal: value = man * 2^-24. Normalize mantissa to bit 10, then
            // value = mantissa * 2^(10 - 24 - shift) = 1.f * 2^(-14 - shift).
            uint32_t m = man;
            int shift = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++shift;
            }
            bits = sign | ((uint32_t) (113 - shift) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 0x1Fu) {
        // inf, or NaN quieted exactly like ggml's conversion.
        bits = sign | 0x7F800000u | (man ? (0x400000u | (man << 13)) : 0u);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// The block scale as f32.
__host__ __device__ __forceinline__ float q8_0_scale(const q8_0_block & b) {
    return q8_0_f16_to_f32(b.d);
}

// Dequantize one block into out[0..31].
__host__ __device__ __forceinline__ void q8_0_dequant_block(const q8_0_block & b, float * out) {
    const float d = q8_0_scale(b);
#pragma unroll
    for (int j = 0; j < Q8_0_QK; ++j) {
        out[j] = (float) b.qs[j] * d;
    }
}

// Dequantize one row of n_in values (n_in a multiple of 32), e.g. an embedding or norm row.
__host__ __device__ __forceinline__ void q8_0_dequant_row(const q8_0_block * row, float * out,
                                                          int n_in) {
    // A row is 34 bytes, so neither it nor its blocks are 2-byte aligned: load the bytes, not the
    // struct. (The GPU faults on a misaligned uint16_t; a 34-byte struct copy may become one.)
    const uint8_t *p = (const uint8_t *) row;
    const int nb = n_in / Q8_0_QK;
    for (int kb = 0; kb < nb; ++kb) {
        q8_0_block b;
        memcpy(&b, p + (size_t) kb * sizeof(q8_0_block), sizeof b);
        q8_0_dequant_block(b, out + (size_t) kb * Q8_0_QK);
    }
}

// Q8_1 activations for the integer path (llama.cpp's CUDA Q8_0 vec_dot): one f32 scale and 32 int8 values.
struct q8_1_block {
    float d;
    int8_t qs[Q8_0_QK];
};

__global__ __launch_bounds__(32) void q8_1_quantize_kernel(const float * __restrict__ x, q8_1_block * __restrict__ y,
                                                           int n) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const int i = b * Q8_0_QK + lane;
    const float v = x[i];
    float m = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    const float d = m / 127.0f;
    if (lane == 0) {
        y[b].d = d == 0.0f ? 1.0f : d;
    }
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    int q = (int) rintf(v * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    y[b].qs[lane] = (int8_t) q;
}

// The row's kb-th block scale without a struct load (the blocks are 34 bytes, unaligned).
__device__ __forceinline__ float q8_0_scale_kb(const uint8_t * row, int kb) {
    uint16_t d;
    memcpy(&d, row + (size_t) kb * sizeof(q8_0_block), sizeof d);
    return q8_0_f16_to_f32(d);
}

// One warp per output row, integer dots: 32 int8 products per dp4a, the block scales applied once.
__global__ __launch_bounds__(32) void q8_0_matvec_dp4a_kernel(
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
        // 34-byte blocks: qs sits at offset 2, so 2-byte loads joined by __byte_perm are the 16-bit path
        // (nvcc turns a memcpy here into 34 LDG.U8; this loads 17 LDG.U16 and is 1.9x faster, bit-identical)
        const uint16_t * wh = (const uint16_t *) (const void *) (row_w + (size_t) kb * sizeof(q8_0_block) + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
        }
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
        y[row] = acc;
    }
}

// One warp per output row; a lane takes every 32nd block of the row and sums its 32 products,
// then a shuffle tree reduces the warp. Matrix rows are n_in / 32 contiguous blocks.
constexpr int Q8_0_MATVEC_WARPS = 2;   // measured best: 2 warps/CTA, one row each (1.09x the 8-warp version)

__global__ __launch_bounds__(32 * Q8_0_MATVEC_WARPS) void q8_0_matvec_kernel(
        const q8_0_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q8_0_MATVEC_WARPS + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8_0_QK;
    const uint8_t *row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);

    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        q8_0_block b;
        memcpy(&b, row_w + (size_t) kb * sizeof(q8_0_block), sizeof b);
        const float * xb = x + (size_t) kb * Q8_0_QK;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_0_QK; ++j) {
            s = fmaf((float) b.qs[j], xb[j], s);
        }
        acc = fmaf(s, q8_0_scale(b), acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// y[n_out] = w[n_out][n_in] * x[n_in], n_in a multiple of 32.
// llama.cpp's integer path: quantize the activation once, then int8 dots.
inline void q8_0_matvec_dp4a(const q8_0_block * w, q8_1_block * xq, float * y, int n_out, int n_in,
                             cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    q8_0_matvec_dp4a_kernel<<<n_out, 32, 0, stream>>>(w, xq, y, n_out, n_in);
}

inline void q8_1_quantize(const float * x, q8_1_block * y, int n, cudaStream_t stream = nullptr) {
    const int nb = n / Q8_0_QK;
    if (nb > 0) q8_1_quantize_kernel<<<nb, 32, 0, stream>>>(x, y, n);
}

inline void q8_0_matvec(const q8_0_block * w, const float * x, float * y, int n_out, int n_in,
                        cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) {
        return;
    }
    const int threads = 32 * Q8_0_MATVEC_WARPS;
    const int blocks = (n_out + Q8_0_MATVEC_WARPS - 1) / Q8_0_MATVEC_WARPS;
    q8_0_matvec_kernel<<<blocks, threads, 0, stream>>>(w, x, y, n_out, n_in);
}

// Dequantize nblocks contiguous blocks into y[nblocks * 32] (one thread per block).
__global__ void q8_0_dequant_kernel(const q8_0_block * __restrict__ w, float * __restrict__ y,
                                    int64_t nblocks) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nblocks) {
        q8_0_block b;
        memcpy(&b, (const uint8_t *) w + (size_t) i * sizeof(q8_0_block), sizeof b);
        q8_0_dequant_block(b, y + (i << 5));
    }
}

inline void q8_0_dequant(const q8_0_block * w, float * y, int64_t nblocks,
                         cudaStream_t stream = nullptr) {
    if (nblocks <= 0) {
        return;
    }
    const int threads = 256;
    const int64_t blocks = (nblocks + threads - 1) / threads;
    q8_0_dequant_kernel<<<(unsigned) blocks, threads, 0, stream>>>(w, y, nblocks);
}

// The SM count of the current device, cached per ordinal: the decode persistent matvec launches two CTAs a SM.
// Falls back to 80 if the query is unavailable.
inline int q8_device_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return 80;
    }
    static int sms[16] = {};
    if (sms[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            cudaGetLastError();
            n = 80;
        }
        sms[dev] = n;
    }
    return sms[dev];
}

}  // namespace fnx
