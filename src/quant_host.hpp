// Host-side value conversions shared by the loader and its checks (tools/ks_check.cpp): f16 / bf16, the K-quant
// repack into 32-column blocks (gguf.hpp RepackType, kernels in moe_w.cuh), whole-tensor dequantization and Q8_0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace fnx {

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {   // subnormal or zero in f16
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u && ((m & ((1u << (shift - 1)) - 1)) || (h & 1u))) ++h;
        return (uint16_t) (s | h);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u && ((m & 0xfffu) || (h & 1u))) ++h;   // nearest, ties to even
    return (uint16_t) (s | h);
}

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The 32 values of sub-block `sub` (0..7) of a Q5_K or Q6_K superblock as one T_Q5_KS / T_Q6_KS block (layouts in
// moe_w.cuh). Q5_K: value = d sc q - dmin m, stored as the f32 products D = d sc, M = dmin m (exact: an f16 times a
// 6-bit integer). Q6_K: value = d sc (q - 32), d kept f16 with the two 16-value scales.
inline void ks_block(uint32_t type, const uint8_t* sb, int sub, uint8_t* dst) {
    uint8_t q[32];
    if (type == T_Q5_K) {
        uint16_t dh, mh;
        std::memcpy(&dh, sb, 2);
        std::memcpy(&mh, sb + 2, 2);
        const uint8_t* sc = sb + 4;
        const uint8_t* qh = sb + 16;
        const uint8_t* ql = sb + 48 + 32 * (sub / 2);
        int s, m;
        if (sub < 4) s = sc[sub] & 63, m = sc[sub + 4] & 63;
        else s = (sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4), m = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4);
        for (int l = 0; l < 32; ++l) q[l] = (uint8_t) (((sub & 1) ? ql[l] >> 4 : ql[l] & 0xF) | (((qh[l] >> sub) & 1) << 4));
        const float D = f16_to_f32(dh) * (float) s, M = f16_to_f32(mh) * (float) m;
        uint32_t hb = 0;
        for (int l = 0; l < 32; ++l) hb |= (uint32_t) (q[l] >> 4) << l;
        std::memcpy(dst, &D, 4);
        std::memcpy(dst + 4, &M, 4);
        std::memcpy(dst + 8, &hb, 4);
        for (int l = 0; l < 16; ++l) dst[12 + l] = (uint8_t) ((q[l] & 0xF) | ((q[l + 16] & 0xF) << 4));
    } else if (type == T_Q6_K) {
        const int n = sub / 4, k = sub % 4;
        const uint8_t* ql = sb + 64 * n + 32 * (k & 1);
        const uint8_t* qh = sb + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (sb + 192) + 8 * n + 2 * k;
        for (int l = 0; l < 32; ++l) q[l] = (uint8_t) ((k >= 2 ? ql[l] >> 4 : ql[l] & 0xF) | (((qh[l] >> (2 * k)) & 3) << 4));
        std::memcpy(dst, sb + 208, 2);
        std::memcpy(dst + 2, sc, 2);
        for (int l = 0; l < 16; ++l) dst[4 + l] = (uint8_t) ((q[l] & 0xF) | ((q[l + 16] & 0xF) << 4));
        uint32_t hw[2] = {0, 0};   // word h, byte b, bits 2w..2w+1: the high bits of value 16 h + 4 w + b
        for (int v = 0; v < 32; ++v) hw[v / 16] |= (uint32_t) (q[v] >> 4) << (8 * (v % 4) + 2 * ((v % 16) / 4));
        std::memcpy(dst + 20, hw, 8);
    } else {
        throw std::runtime_error("ks_block: type " + std::to_string(type) + " is not Q5_K or Q6_K");
    }
}
inline uint32_t ks_type(uint32_t type) { return type == T_Q5_K ? T_Q5_KS : type == T_Q6_K ? T_Q6_KS : 0; }

// every value of a tensor as f32 (the draft layer's matrices, which the loader requantizes)
inline std::vector<float> dequant(const Tensor& t) {
    const int64_t n = t.ne[0] * t.nrows();
    const TypeInfo ti = type_info(t.type);
    if (t.ne[0] % ti.block || t.nbytes != (size_t) (n / ti.block) * ti.bytes)
        throw std::runtime_error("fnx: " + t.name + " is not whole blocks of its type (" + std::to_string(t.ne[0]) + " wide, " +
                                 std::to_string(t.nbytes) + " bytes)");
    std::vector<float> y((size_t) n);
    switch (t.type) {
        case T_F32: std::memcpy(y.data(), t.data, (size_t) n * 4); break;
        case T_F16:
        case T_BF16:
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, t.data + 2 * i, 2);
                if (t.type == T_F16) y[(size_t) i] = f16_to_f32(h);
                else { const uint32_t u = (uint32_t) h << 16; std::memcpy(&y[(size_t) i], &u, 4); }
            }
            break;
        case T_Q8_0:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t* p = t.data + b * 34;
                uint16_t dh;
                std::memcpy(&dh, p, 2);
                const float d = f16_to_f32(dh);
                for (int l = 0; l < 32; ++l) y[(size_t) (b * 32 + l)] = d * (float) (int8_t) p[2 + l];
            }
            break;
        case T_Q5_K:
        case T_Q6_K: {
            const int bytes = type_info(t.type).bytes;
            uint8_t blk[KS_BLOCK_BYTES];
            for (int64_t s = 0; s < n / 256; ++s)
                for (int sub = 0; sub < 8; ++sub) {
                    ks_block(t.type, t.data + s * bytes, sub, blk);
                    float* o = &y[(size_t) (s * 256 + sub * 32)];
                    uint8_t q[32];
                    for (int l = 0; l < 16; ++l) q[l] = blk[(t.type == T_Q5_K ? 12 : 4) + l] & 0xF, q[l + 16] = blk[(t.type == T_Q5_K ? 12 : 4) + l] >> 4;
                    if (t.type == T_Q5_K) {
                        float D, M;
                        uint32_t hb;
                        std::memcpy(&D, blk, 4);
                        std::memcpy(&M, blk + 4, 4);
                        std::memcpy(&hb, blk + 8, 4);
                        for (int l = 0; l < 32; ++l) o[l] = D * (float) (q[l] | (((hb >> l) & 1) << 4)) - M;
                    } else {
                        uint16_t dh;
                        uint32_t hw[2];
                        std::memcpy(&dh, blk, 2);
                        std::memcpy(hw, blk + 20, 8);
                        const float d = f16_to_f32(dh);
                        for (int v = 0; v < 32; ++v) {
                            const int hi = (hw[v / 16] >> (8 * (v % 4) + 2 * ((v % 16) / 4))) & 3;
                            o[v] = d * (float) (int8_t) blk[2 + v / 16] * (float) ((q[v] | (hi << 4)) - 32);
                        }
                    }
                }
            break;
        }
        default: throw std::runtime_error(t.name + ": type " + std::to_string(t.type) + " is not dequantized here");
    }
    return y;
}
// n values (a multiple of 32) as Q8_0 blocks, as ggml's quantize_row_q8_0
inline void quant_q8_0(const float* x, int64_t n, uint8_t* o) {
    for (int64_t k = 0; k < n / 32; ++k, x += 32, o += 34) {
        float amax = 0.f;
        for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(x[l]));
        const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        const uint16_t dh = f32_to_f16(d);
        std::memcpy(o, &dh, 2);
        for (int l = 0; l < 32; ++l) o[2 + l] = (uint8_t) (int8_t) std::lround(x[l] * id);
    }
}

}  // namespace fnx
