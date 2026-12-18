// SPDX-License-Identifier: Apache-2.0
// MXFP4 (ggml type 39) block decoder for 1CatRT's GgufFormat template.
//
// sfnx-chonk extension to the vendored 1CatRT tree (see ../../../README.md):
// this file is not part of 1CatRT. It was written for the SM70 comparison
// benchmark and is now a first-class format: ONECAT_GGML_MXFP4 / id 39.
//
// Block layout (ggml block_mxfp4, 17 bytes, 32 values):
//   uint8_t e;        E8M0 scale, value = doubled_E2M1 * 2^(e-128)
//   uint8_t qs[16];   low nibble -> element j, high nibble -> element j + 16
//
// The 16-entry LUT holds the doubled E2M1 magnitudes {0,1,2,3,4,6,8,12} with
// the sign bit applied, i.e. exactly sfnx-chonk's mxfp4_e2m1_doubled table, so
// the dp4a here is the same integer dot product as chonk's MXFP4 int8 path.
//
// The code bytes start at offset 1 of a 17-byte block, so they are only
// byte-aligned (odd for half the blocks). mxfp4_load_codes16 reads them
// through aligned 32-bit windows and funnel-shifts: it may read up to 4 bytes
// past the last block of a weight buffer, so the caller must keep those bytes
// mapped (a 16-byte pad on every weight allocation is enough).
#pragma once

#include "gguf_codebooks.cuh"

namespace onecat {
namespace sm70 {
namespace gguf {

// Pure-register 4-bit MXFP4 lookup: low nibbles -> elements 0..3 in .x,
// high nibbles -> elements 16..19 in .y, exactly like iq4nl_lookup_8.
static __device__ __forceinline__ int2 mxfp4_lookup_8(uint32_t q4) {
  // doubled E2M1, index 0..15: {0,1,2,3}, {4,6,8,12}, {0,-1,-2,-3}, {-4,-6,-8,-12}
  constexpr uint32_t kT0 = 0x03020100u;
  constexpr uint32_t kT1 = 0x0C080604u;
  constexpr uint32_t kT2 = 0xFDFEFF00u;
  constexpr uint32_t kT3 = 0xF4F8FAFCu;
  const uint32_t s0 = q4 & 0x7777u;
  const uint32_t s1 = (q4 >> 16) & 0x7777u;
  const uint32_t sel_hi = 0x32103210u | ((q4 & 0x88888888u) >> 1);
  const uint32_t lo0 = __byte_perm(kT0, kT1, s0);
  const uint32_t hi0 = __byte_perm(kT2, kT3, s0);
  const uint32_t m0 = __byte_perm(lo0, hi0, sel_hi);
  const uint32_t lo1 = __byte_perm(kT0, kT1, s1);
  const uint32_t hi1 = __byte_perm(kT2, kT3, s1);
  const uint32_t m1 = __byte_perm(lo1, hi1, sel_hi >> 16);
  return make_int2(static_cast<int>(__byte_perm(m0, m1, 0x6420u)),
                   static_cast<int>(__byte_perm(m0, m1, 0x7531u)));
}

// Read the 16 code bytes of a block as 4 aligned 32-bit words (see the
// over-read warning in the file header).
static __device__ __forceinline__ void mxfp4_load_codes16(
    const uint8_t* __restrict__ p, uint32_t& c0, uint32_t& c1, uint32_t& c2,
    uint32_t& c3) {
  const uintptr_t base = reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)3u;
  const uint32_t* q = reinterpret_cast<const uint32_t*>(base);
  const uint32_t w0 = __ldg(q + 0), w1 = __ldg(q + 1), w2 = __ldg(q + 2),
                 w3 = __ldg(q + 3), w4 = __ldg(q + 4);
  const uint32_t sh =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) - base) * 8u;
  c0 = __funnelshift_r(w0, w1, sh);
  c1 = __funnelshift_r(w1, w2, sh);
  c2 = __funnelshift_r(w2, w3, sh);
  c3 = __funnelshift_r(w3, w4, sh);
}

// The halved E8M0 scale, exactly 2^(e-128) (same as ggml_e8m0_to_fp32_half).
static __device__ __forceinline__ float mxfp4_e8m0_halved(uint32_t e) {
  return __uint_as_float(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
}

template <>
struct GgufFormat<ONECAT_GGML_MXFP4> {
  static constexpr int kBlockElems = 32;
  static constexpr int kBlockBytes = 17;
  static constexpr int kGroupsPerBlock = 1;
  static constexpr int kSmemBookWords = 0;

  static __device__ __forceinline__ void init_smem_book(uint32_t*) {}

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__, float& acc0, float& acc1, float& acc2,
      float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group) * kBlockBytes;
    uint32_t c[4];
    mxfp4_load_codes16(b + 1, c[0], c[1], c[2], c[3]);
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int2 v = mxfp4_lookup_8(c[i]);
      s0 = __dp4a(v.x, load_q8_word(x0, i), s0);
      s0 = __dp4a(v.y, load_q8_word(x0, i + 4), s0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) {
          s1 = __dp4a(v.x, load_q8_word(x1, i), s1);
          s1 = __dp4a(v.y, load_q8_word(x1, i + 4), s1);
        }
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) {
          s2 = __dp4a(v.x, load_q8_word(x2, i), s2);
          s2 = __dp4a(v.y, load_q8_word(x2, i + 4), s2);
        }
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) {
          s3 = __dp4a(v.x, load_q8_word(x3, i), s3);
          s3 = __dp4a(v.y, load_q8_word(x3, i + 4), s3);
        }
      }
    }
    const float d = mxfp4_e8m0_halved(__ldg(b));
    acc0 += d * __low2float(__ldg(&x0->ds)) * static_cast<float>(s0);
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr)
        acc1 += d * __low2float(__ldg(&x1->ds)) * static_cast<float>(s1);
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr)
        acc2 += d * __low2float(__ldg(&x2->ds)) * static_cast<float>(s2);
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr)
        acc3 += d * __low2float(__ldg(&x3->ds)) * static_cast<float>(s3);
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int8_t kDoubled[16] = {0, 1, 2,  3,  4,  6,  8,  12,
                                        0, -1, -2, -3, -4, -6, -8, -12};
    const float d = mxfp4_e8m0_halved(__ldg(blk));
    const uint8_t qb = __ldg(blk + 1 + (lane & 15));
    const uint32_t nib = (lane < 16) ? (qb & 0x0Fu) : (qb >> 4);
    out_fp16[lane] = __float2half_rn(d * static_cast<float>(kDoubled[nib]));
  }
};

}  // namespace gguf
}  // namespace sm70
}  // namespace onecat
