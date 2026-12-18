// Aligned (SoA) MXFP4 expert weights: 16 code bytes per 32-value block, E8M0 scales in a
// separate array, and a half2 matvec that decodes the nibbles with PRMT.
//
// Why: ggml's block_mxfp4 is 17 bytes with 1-byte alignment, so half of the blocks start at an
// odd address. The kernel in chonk_mxfp4.cuh loads such a block as 17 `LDG.E.U8` (nvcc cannot
// vectorize a 17-byte, 1-aligned struct copy), i.e. 17 memory instructions for 17 bytes, and each
// of them spreads over the warp's 544-byte block span. The packed layout below keeps the same 17
// bytes per block but splits them into
//
//   codes  : uint8_t codes[(row * nb + kb) * 16]   -- 16 nibble bytes, 16-byte aligned per block
//   scales : uint8_t scales[row * scale_stride + kb] -- 1 E8M0 byte per block, rows 32-byte aligned
//
// so a block costs one `LDG.E.128` plus one `LDG.E.U8`: 2 memory instructions for the same bytes,
// every load aligned and fully coalesced (a warp reads 512 contiguous code bytes + 32 scale
// bytes). The nibble bytes themselves are untouched: codes[b*16 + j] == raw[b].qs[j], and the
// scale row stride is nb rounded up to 32 so a warp's 32 scale bytes stay inside one 32-byte
// sector. Packing is a pure byte copy (mxfp4_pack), one pass over the weights at load time.
//
// Decode: the doubled E2M1 magnitudes 0,1,2,3,4,6,8,12 and their negations fit entirely in the
// high byte of their FP16 pattern (low byte zero): {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A},
// with bit 7 of that byte holding the sign. mxfp4p_decode8 is the IQ4_NL `PRMT` trick from
// src/third_party/1cat (kernels/gemm/gguf_codebooks.cuh) specialised to that 8-entry byte table:
// 10 PRMT + 5 integer ops turn 4 packed nibble bytes into the 4 __half2 pairs of their 8 values,
// with no LUT in memory and no divergent indexed load. Products then run as 16 __hfma2 per block
// against half2-staged activations, exactly like mxfp4_matvec_half2.
//
// Nibble order is unchanged: low nibble of qs[j] is element j, high nibble is element j + 16, so
// the packed kernel's f16 rounding is the same per-product rounding as the existing half2 kernel
// (the four f16 accumulator chains are fed in a different order, hence a different last bit).

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_mxfp4.cuh"

namespace fnx {

constexpr int MXFP4P_QK = 32;         // values per block
constexpr int MXFP4P_CODE_BYTES = 16; // nibble bytes per block (scale lives in the scale array)
constexpr int MXFP4P_SCALE_ALIGN = 32;  // scale row stride granularity, bytes
constexpr int MXFP4P_WARPS = 8;       // warps per block, one output row per warp

// Element counts and byte sizes of one packed matrix.
struct mxfp4_pack_dims {
    int n_out = 0;
    int n_in = 0;
    int nb = 0;            // blocks per row, n_in / 32
    int scale_stride = 0;  // bytes per scale row, nb rounded up to MXFP4P_SCALE_ALIGN
};

inline mxfp4_pack_dims mxfp4_pack_dims_of(int n_out, int n_in) {
    mxfp4_pack_dims d;
    d.n_out = n_out;
    d.n_in = n_in;
    d.nb = n_in / MXFP4P_QK;
    d.scale_stride = (d.nb + MXFP4P_SCALE_ALIGN - 1) / MXFP4P_SCALE_ALIGN * MXFP4P_SCALE_ALIGN;
    return d;
}

inline size_t mxfp4_pack_codes_bytes(const mxfp4_pack_dims & d) {
    return (size_t) d.n_out * (size_t) d.nb * MXFP4P_CODE_BYTES;
}

inline size_t mxfp4_pack_scales_bytes(const mxfp4_pack_dims & d) {
    return (size_t) d.n_out * (size_t) d.scale_stride;
}

// -- decode -----------------------------------------------------------------
//
// Doubled E2M1 magnitudes as the high byte of their FP16 bits, sign in bit 7.
//   magnitude m: 0, 1, 2, 3, 4, 6, 8, 12  ->  0x00, 0x3C, 0x40, 0x42, 0x44, 0x46, 0x48, 0x4A
constexpr uint32_t MXFP4P_HALF_HI_POS_0 = 0x42403C00u;  // m = 0..3
constexpr uint32_t MXFP4P_HALF_HI_POS_1 = 0x4A484644u;  // m = 4..7
constexpr uint32_t MXFP4P_HALF_HI_NEG_0 = MXFP4P_HALF_HI_POS_0 | 0x80808080u;
constexpr uint32_t MXFP4P_HALF_HI_NEG_1 = MXFP4P_HALF_HI_POS_1 | 0x80808080u;

__device__ __forceinline__ __half2 mxfp4p_half2_bits(uint32_t bits) {
    return *reinterpret_cast<const __half2 *>(&bits);
}

__device__ __forceinline__ uint32_t mxfp4p_half2_u32(__half2 v) {
    return *reinterpret_cast<const uint32_t *>(&v);
}

// 4 packed nibble bytes -> the 8 values they hold as 4 __half2 pairs:
//   v01 = elements 0,1   v23 = elements 2,3   (low nibbles, in byte order)
//   v16 = elements 16,17 v18 = elements 18,19 (high nibbles, in byte order)
__device__ __forceinline__ void mxfp4p_decode8(uint32_t q, __half2 & v01, __half2 & v23,
                                               __half2 & v16, __half2 & v18) {
    const uint32_t s0 = q & 0x7777u;              // low-nibble magnitude selectors for bytes 0,1
    const uint32_t s1 = (q >> 16) & 0x7777u;      // ... for bytes 2,3
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);  // sign bit -> operand select
    const uint32_t p0 = __byte_perm(__byte_perm(MXFP4P_HALF_HI_POS_0, MXFP4P_HALF_HI_POS_1, s0),
                                    __byte_perm(MXFP4P_HALF_HI_NEG_0, MXFP4P_HALF_HI_NEG_1, s0), sel);
    const uint32_t p1 = __byte_perm(__byte_perm(MXFP4P_HALF_HI_POS_0, MXFP4P_HALF_HI_POS_1, s1),
                                    __byte_perm(MXFP4P_HALF_HI_NEG_0, MXFP4P_HALF_HI_NEG_1, s1),
                                    sel >> 16);
    // p0 bytes: [lo(b0), hi(b0), lo(b1), hi(b1)]; p1 the same for bytes 2,3. Spread each high
    // byte into the high byte of one half with a zero low byte.
    v01 = mxfp4p_half2_bits(__byte_perm(0u, p0, 0x6040u));  // (p0.b0, p0.b2)
    v23 = mxfp4p_half2_bits(__byte_perm(0u, p1, 0x6040u));  // (p1.b0, p1.b2)
    v16 = mxfp4p_half2_bits(__byte_perm(0u, p0, 0x7050u));  // (p0.b1, p0.b3)
    v18 = mxfp4p_half2_bits(__byte_perm(0u, p1, 0x7050u));  // (p1.b1, p1.b3)
}

// -- pack -------------------------------------------------------------------

// 4 consecutive blocks (68 source bytes, 4-byte aligned) -> 64 code bytes + 4 scale bytes,
// entirely with aligned 32-bit loads and PRMT byte moves. Used for rows whose block count is a
// multiple of 4 (every n_in multiple of 128).
__device__ __forceinline__ void mxfp4_pack_group4(const uint8_t * __restrict__ raw,
                                                 uint8_t * __restrict__ codes, uint8_t * __restrict__ scales,
                                                 int row, int g, int nb, int scale_stride) {
    const uint8_t * p = raw + ((size_t) row * nb + (size_t) g * 4) * sizeof(mxfp4_block);
    const uint32_t * w = (const uint32_t *) p;  // 68 bytes from a 4-byte-aligned address
    const uint32_t w0 = __ldg(w + 0), w1 = __ldg(w + 1), w2 = __ldg(w + 2), w3 = __ldg(w + 3);
    const uint32_t w4 = __ldg(w + 4), w5 = __ldg(w + 5), w6 = __ldg(w + 6), w7 = __ldg(w + 7);
    const uint32_t w8 = __ldg(w + 8), w9 = __ldg(w + 9), w10 = __ldg(w + 10), w11 = __ldg(w + 11);
    const uint32_t w12 = __ldg(w + 12), w13 = __ldg(w + 13), w14 = __ldg(w + 14), w15 = __ldg(w + 15);
    const uint32_t w16 = __ldg(w + 16);

    // Block 0: code bytes 1..16 (r = 1 in word w0).
    const uint4 c0 = make_uint4(__byte_perm(w0, w1, 0x4321u), __byte_perm(w1, w2, 0x4321u),
                                __byte_perm(w2, w3, 0x4321u), __byte_perm(w3, w4, 0x4321u));
    // Block 1: code bytes 18..33 (r = 2 in w4).
    const uint4 c1 = make_uint4(__byte_perm(w4, w5, 0x5432u), __byte_perm(w5, w6, 0x5432u),
                                __byte_perm(w6, w7, 0x5432u), __byte_perm(w7, w8, 0x5432u));
    // Block 2: code bytes 35..50 (r = 3 in w8).
    const uint4 c2 = make_uint4(__byte_perm(w8, w9, 0x6543u), __byte_perm(w9, w10, 0x6543u),
                                __byte_perm(w10, w11, 0x6543u), __byte_perm(w11, w12, 0x6543u));
    // Block 3: code bytes 52..67 (r = 0: whole words w13..w16).
    const uint4 c3 = make_uint4(w13, w14, w15, w16);

    // Scales at bytes 0, 17, 34, 51 = w0.b0, w4.b1, w8.b2, w12.b3.
    const uint32_t sa = __byte_perm(w0, w4, 0x0050u);   // [w0.b0, w4.b1, -, -]
    const uint32_t sb = __byte_perm(w8, w12, 0x7200u);  // [-, -, w8.b2, w12.b3]
    const uint32_t sc = __byte_perm(sa, sb, 0x7610u);

    const size_t b = (size_t) row * nb + (size_t) g * 4;
    uint4 * out = (uint4 *) (codes + b * MXFP4P_CODE_BYTES);
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
    *(uint32_t *) (scales + (size_t) row * scale_stride + (size_t) g * 4) = sc;
}

// One row per block (rows go on grid.x: grid.y is capped at 65535 and a card's experts have far
// more rows than that), the row's groups over grid.y. 32 threads per block for the row sizes the
// experts use: wider blocks were 1.4x slower here, their warps reading more rows at once.
__global__ void mxfp4_pack_group_kernel(const uint8_t * __restrict__ raw, uint8_t * __restrict__ codes,
                                        uint8_t * __restrict__ scales, int nb, int scale_stride) {
    const int row = blockIdx.x;
    const int g = blockIdx.y * blockDim.x + threadIdx.x;
    if (g >= nb / 4) {
        return;
    }
    mxfp4_pack_group4(raw, codes, scales, row, g, nb, scale_stride);
}

// Any nb: one block per thread. Slower (17 byte loads) and only used when nb % 4 != 0.
__global__ void mxfp4_pack_block_kernel(const uint8_t * __restrict__ raw, uint8_t * __restrict__ codes,
                                        uint8_t * __restrict__ scales, int nb, int scale_stride) {
    const int row = blockIdx.x;
    const int kb = blockIdx.y * blockDim.x + threadIdx.x;
    if (kb >= nb) {
        return;
    }
    const size_t b = (size_t) row * nb + kb;
    const uint8_t * p = raw + b * sizeof(mxfp4_block);
    const uint4 c = make_uint4((uint32_t) p[1] | ((uint32_t) p[2] << 8) | ((uint32_t) p[3] << 16) |
                                       ((uint32_t) p[4] << 24),
                               (uint32_t) p[5] | ((uint32_t) p[6] << 8) | ((uint32_t) p[7] << 16) |
                                       ((uint32_t) p[8] << 24),
                               (uint32_t) p[9] | ((uint32_t) p[10] << 8) | ((uint32_t) p[11] << 16) |
                                       ((uint32_t) p[12] << 24),
                               (uint32_t) p[13] | ((uint32_t) p[14] << 8) | ((uint32_t) p[15] << 16) |
                                       ((uint32_t) p[16] << 24));
    *(uint4 *) (codes + b * MXFP4P_CODE_BYTES) = c;
    scales[(size_t) row * scale_stride + kb] = p[0];
}

// raw holds n_out rows of n_in / 32 17-byte blocks; codes and scales are sized by
// mxfp4_pack_codes_bytes / mxfp4_pack_scales_bytes. raw must be 4-byte aligned (every CUDA
// allocation is) and codes 16-byte aligned, for the uint4 stores below.
inline void mxfp4_pack(const mxfp4_block * raw, uint8_t * codes, uint8_t * scales,
                       const mxfp4_pack_dims & d, cudaStream_t stream = nullptr) {
    if (d.n_out <= 0 || d.nb <= 0 || (d.n_in % MXFP4P_QK) != 0) {
        return;
    }
    const uint8_t * src = (const uint8_t *) raw;
    // Rows go on grid.x (up to 2^31 blocks); the row is one launch unit so no division by nb is
    // needed, and the thread count covers the row's blocks without wasting lanes.
    if ((d.nb % 4) == 0) {
        const int groups = d.nb / 4;
        const int threads = groups < 128 ? ((groups + 31) / 32) * 32 : 128;
        const dim3 grid((unsigned) d.n_out, (unsigned) ((groups + threads - 1) / threads));
        mxfp4_pack_group_kernel<<<grid, threads, 0, stream>>>(src, codes, scales, d.nb, d.scale_stride);
    } else {
        const int threads = d.nb < 128 ? ((d.nb + 31) / 32) * 32 : 128;
        const dim3 grid((unsigned) d.n_out, (unsigned) ((d.nb + threads - 1) / threads));
        mxfp4_pack_block_kernel<<<grid, threads, 0, stream>>>(src, codes, scales, d.nb, d.scale_stride);
    }
}

// -- matvec -----------------------------------------------------------------

// Bytes of shared memory the staged activation copy needs (same layout as mxfp4_half2_smem).
constexpr size_t mxfp4_packed_smem(int n_in) {
    return mxfp4_half2_smem(n_in);
}

// One warp per output row, a lane takes every 32nd block: same work split as
// mxfp4_matvec_half2_kernel. Per block: one 16-byte code load, one scale byte, 40 PRMT + 20
// integer ops to decode, 16 __hfma2, and 16 half2 reads of the staged activations.
// STAGE reads activations from the transposed shared copy; STREAM loads the weights with
// ld.global.cs (each block is read once per token, nothing to keep in L2).
template <bool STAGE, bool STREAM>
__global__ __launch_bounds__(32 * MXFP4P_WARPS) void mxfp4_matvec_packed_kernel(
        const uint8_t * __restrict__ codes, const uint8_t * __restrict__ scales,
        const float * __restrict__ x, float * __restrict__ y, int n_out, int n_in,
        int scale_stride) {
    const int nb = n_in / MXFP4P_QK;
    const int stride = nb + 1;
    extern __shared__ __half2 xs[];  // [MXFP4P_QK/4][stride] of uint2, 4 activations each
    uint2 * const xp = (uint2 *) xs;
    const int tid = threadIdx.x;
    if (STAGE) {
        const int n4 = n_in / 4;
        const float4 * x4 = (const float4 *) x;
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const int kb = i >> 3;      // 8 float4 per 32-value block
            const uint2 h = make_uint2(mxfp4p_half2_u32(__floats2half2_rn(v.x, v.y)),
                                       mxfp4p_half2_u32(__floats2half2_rn(v.z, v.w)));
            xp[(size_t) (i & 7) * stride + kb] = h;  // pair (4q, 4q+1) low, (4q+2, 4q+3) high
        }
        __syncthreads();
    }

    const int lane = tid & 31;
    const int row = blockIdx.x * MXFP4P_WARPS + (tid >> 5);
    if (row >= n_out) {
        return;
    }
    const uint4 * row_codes = (const uint4 *) (codes + (size_t) row * nb * MXFP4P_CODE_BYTES);
    const uint8_t * row_scales = scales + (size_t) row * scale_stride;

    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 c = STREAM ? __ldcs(row_codes + kb) : __ldg(row_codes + kb);
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? c.x : j == 1 ? c.y : j == 2 ? c.z : c.w;
            __half2 w0, w1, w2, w3;
            mxfp4p_decode8(q, w0, w1, w2, w3);
            __half2 xa, xb, xc, xd;
            if (STAGE) {
                const uint2 lo = xp[(size_t) j * stride + kb];
                const uint2 hi = xp[(size_t) (4 + j) * stride + kb];
                xa = mxfp4p_half2_bits(lo.x);
                xb = mxfp4p_half2_bits(lo.y);
                xc = mxfp4p_half2_bits(hi.x);
                xd = mxfp4p_half2_bits(hi.y);
            } else {
                const float4 v0 = ((const float4 *) (x + (size_t) kb * MXFP4P_QK))[j];
                const float4 v1 = ((const float4 *) (x + (size_t) kb * MXFP4P_QK))[4 + j];
                xa = __floats2half2_rn(v0.x, v0.y);
                xb = __floats2half2_rn(v0.z, v0.w);
                xc = __floats2half2_rn(v1.x, v1.y);
                xd = __floats2half2_rn(v1.z, v1.w);
            }
            h0 = __hfma2(w0, xa, h0);
            h1 = __hfma2(w1, xb, h1);
            h2 = __hfma2(w2, xc, h2);
            h3 = __hfma2(w3, xd, h3);
        }
        const float s = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                        ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
        acc = fmaf(s, mxfp4_scale(__ldg(row_scales + kb)), acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// y[n_out] = packed w[n_out][n_in] * x[n_in], half2 products, n_in a multiple of 32 and x 16-byte
// aligned. STREAM selects the evict-first weight load.
inline void mxfp4_matvec_packed(const uint8_t * codes, const uint8_t * scales, const float * x,
                                float * y, const mxfp4_pack_dims & d, bool stream = false,
                                cudaStream_t cs = nullptr) {
    if (d.n_out <= 0 || d.nb <= 0 || (d.n_in % MXFP4P_QK) != 0) {
        return;
    }
    const int threads = 32 * MXFP4P_WARPS;
    const int blocks = (d.n_out + MXFP4P_WARPS - 1) / MXFP4P_WARPS;
    const size_t smem = mxfp4_packed_smem(d.n_in);
    const bool stage = smem <= 48 * 1024;
    if (stream) {
        if (stage) {
            mxfp4_matvec_packed_kernel<true, true><<<blocks, threads, smem, cs>>>(
                    codes, scales, x, y, d.n_out, d.n_in, d.scale_stride);
        } else {
            mxfp4_matvec_packed_kernel<false, true><<<blocks, threads, 0, cs>>>(
                    codes, scales, x, y, d.n_out, d.n_in, d.scale_stride);
        }
    } else {
        if (stage) {
            mxfp4_matvec_packed_kernel<true, false><<<blocks, threads, smem, cs>>>(
                    codes, scales, x, y, d.n_out, d.n_in, d.scale_stride);
        } else {
            mxfp4_matvec_packed_kernel<false, false><<<blocks, threads, 0, cs>>>(
                    codes, scales, x, y, d.n_out, d.n_in, d.scale_stride);
        }
    }
}

}  // namespace fnx
