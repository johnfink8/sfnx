// The prompt path's routed experts on the tensor cores, as llama.cpp's CUDA backend runs a mul_mat_id of more than
// MMQ_DP4A_MAX_BATCH_SIZE rows on a V100: each expert's weights dequantized to f16 (the f32 product d * q - m rounded
// once), the activations as f16, the products f16 x f16 with fp32 accumulation (llama.cpp's cuBLAS call accumulates
// in f16). A block of 4 warps takes one BigJob (one expert, up to PF_JOB rows) and MM_BM of the expert's rows: per
// MM_KC columns the weight tile is dequantized into shared memory next to the job's activation rows, and each warp runs
// a 32-row x 32-token corner of the output on HMMA.884 (mma_884: each quad-pair 2 x 2 tiles of 8 x 8, its operands
// 16-byte loads laid out without bank conflicts; shared-memory bandwidth is what limits these kernels on a V100). The
// next step's raw weights and
// activations are fetched into registers while the tensor cores run the current one. On random experts of the real
// shapes (tools/moe_mma_bench, 4,096 tokens) this takes gate|up 3.4 ms and down 2.2 ms per layer and card, against
// 4.8 and 4.0 ms for 8 warps of 16-row tiles at 128 columns.
#include <mma.h>

namespace {

// a k-step of MM_KC columns; a K-quant row takes MM_TPR threads (16 quant bytes, 32 weights each), so one pass of the
// block's threads fills a row count of Threads / MM_TPR; tile rows are padded to MM_LD halves (8: the fewest bank conflicts)
constexpr int MM_BM = 64, MM_KC = 64, MM_TPR = MM_KC / 32, MM_THREADS = 128, MM_LD = MM_KC + 8;
// a K-quant tile's thread: its row and which half of the step's 64 columns (MM_TPR = 2). Eight threads in a row take 8
// rows at the same columns, so a quarter-warp's 16-byte stores hit 8 different bank groups (a 144-byte row stride); both
// halves of a row are still fetched by one warp (threads t and t + 8)
static_assert(MM_TPR == 2 && MM_THREADS == 128, "the K-quant thread layout");
__device__ __forceinline__ int mm_kq_row() { return (threadIdx.x & 7) | ((threadIdx.x >> 4) << 3); }
__device__ __forceinline__ int mm_kq_part() { return (threadIdx.x >> 3) & 1; }

// get_scale_min_k4 on a K-quant block's first 16 bytes (scales[0..11] are hd.y, hd.z, hd.w), by shifts: a byte index
// into a register would put it on the stack
__device__ __forceinline__ void mm_scale_min_k4(int j, const uint4& hd, int& d, int& m) {
    if (j < 4) {
        d = (hd.y >> (8 * j)) & 63;
        m = (hd.z >> (8 * j)) & 63;
    } else {
        const int s = 8 * (j - 4);
        d = ((hd.w >> s) & 0xF) | (((hd.y >> (s + 6)) & 3) << 4);
        m = ((hd.w >> (s + 4)) & 0xF) | (((hd.z >> (s + 6)) & 3) << 4);
    }
}
// the 4 bytes of w (each 0..255) as two half2 {b0, b1}, {b2, b3}: each byte under 0x64 is 1024 + b exactly; minus `bias`
__device__ __forceinline__ void mm_bytes_h2(uint32_t w, __half2 bias, __half2& a, __half2& b) {
    uint32_t x = __byte_perm(w, 0x64646464u, 0x4140), y = __byte_perm(w, 0x64646464u, 0x4342);
    a = __hsub2(*reinterpret_cast<__half2*>(&x), bias);
    b = __hsub2(*reinterpret_cast<__half2*>(&y), bias);
}
__device__ __forceinline__ __half2 mm_k1024() { return __half2half2(__ushort_as_half(0x6400)); }
// Table results hold both half2 lanes in place; reinterpreting the pack as __half2 saves the pack.
__device__ __forceinline__ __half2 mm_h2_bits(unsigned u) {
    union { unsigned u; __half2 h; } v;
    v.u = u;
    return v.h;
}
// bit k of the low 4 bits of t to bit 4 of byte k
__device__ __forceinline__ uint32_t mm_spread4(uint32_t t) {
    return ((t & 1u) << 4) | ((t & 2u) << 11) | ((t & 4u) << 18) | ((t & 8u) << 25);
}
// 16 values (8 half2) to shared memory
__device__ __forceinline__ void mm_store8(__half* dst, const __half2* h) {
    reinterpret_cast<uint4*>(dst)[0] = *reinterpret_cast<const uint4*>(h);
    reinterpret_cast<uint4*>(dst)[1] = *reinterpret_cast<const uint4*>(h + 4);
}

// One k-step of the weight tile, a pass's rows x kc columns from column k0: fetch() reads this thread's raw bytes,
// put() writes their f16 values into shared memory, row stride MM_LD. The quants become f16 exactly (the 0x6400
// trick) and one half fma applies the scale: for Q5_1 and Q8_0 that is llama.cpp's dequantize_block_* value (its f32
// d * q + m is exact, rounded once to f16); for the K-quants the sub-block scale d * sc and min dmin * m are f16 here,
// rounded where llama.cpp keeps them f32 (at most an ulp of f16 per weight).
// The K-quants: 4 threads per row, each 16 bytes of the step's 64 quant bytes (one byte = a weight of sub-block 2j and
// one of 2j + 1). The 32-weight blocks: a block per thread (MM_TPR per row; those past a short last step idle).
template <int TYPE> struct MmTile;

// the K-quants' two sub-blocks 2j and 2j + 1 of one thread: lo / hi nibbles of the 16 quant bytes (plus, Q5_K, the
// high bits), scaled, into columns (i / 2) * 64 + l0 and + 32
template <bool Q5>
__device__ __forceinline__ void mm_put_k(const uint4& hd, const uint4& qv, const uint4& hv, bool live, int k0, __half* sw) {
    const int r = mm_kq_row(), i = mm_kq_part();
    const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
    __half2 lo[8], hi[8];
    if (live) {
        const float d = __half2float(__ushort_as_half((uint16_t) (hd.x & 0xFFFF))), dmin = __half2float(__ushort_as_half((uint16_t) (hd.x >> 16)));
        int sc, m;
        mm_scale_min_k4(2 * j, hd, sc, m);
        const __half2 d1 = __float2half2_rn(d * sc), nm1 = __float2half2_rn(-(dmin * m));
        mm_scale_min_k4(2 * j + 1, hd, sc, m);
        const __half2 d2 = __float2half2_rn(d * sc), nm2 = __float2half2_rn(-(dmin * m));
        const uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t h[4] = {hv.x, hv.y, hv.z, hv.w};
        const __half2 k = mm_k1024();
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t a = q[w] & 0x0F0F0F0Fu, b = (q[w] >> 4) & 0x0F0F0F0Fu;
            if (Q5) {
                a |= ((h[w] >> (2 * j)) & 0x01010101u) << 4;
                b |= ((h[w] >> (2 * j + 1)) & 0x01010101u) << 4;
            }
            __half2 x0, x1;
            mm_bytes_h2(a, k, x0, x1);
            lo[2 * w] = __hfma2(x0, d1, nm1);
            lo[2 * w + 1] = __hfma2(x1, d1, nm1);
            mm_bytes_h2(b, k, x0, x1);
            hi[2 * w] = __hfma2(x0, d2, nm2);
            hi[2 * w + 1] = __hfma2(x1, d2, nm2);
        }
    } else {
#pragma unroll
        for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
    }
    __half* dst = sw + r * MM_LD + (i / 2) * 64 + l0;
    mm_store8(dst, lo);
    mm_store8(dst + 32, hi);
}

template <> struct MmTile<GGML_TYPE_Q4_K> {
    uint4 hd, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 144;
            hd = *reinterpret_cast<const uint4*>(b);
            qv = *reinterpret_cast<const uint4*>(b + 16 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k<false>(hd, qv, qv, live, k0, sw); }
};
template <> struct MmTile<GGML_TYPE_Q5_K> {
    uint4 hd, hv, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 176;
            hd = *reinterpret_cast<const uint4*>(b);
            hv = *reinterpret_cast<const uint4*>(b + 16 + l0);
            qv = *reinterpret_cast<const uint4*>(b + 48 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k<true>(hd, qv, hv, live, k0, sw); }
};
template <> struct MmTile<GGML_TYPE_Q5_1> {
    uint2 v[3];
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const uint2* b = reinterpret_cast<const uint2*>((const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * 24);
            v[0] = b[0];
            v[1] = b[1];
            v[2] = b[2];
        }
    }
    // byte l of the 16 quant bytes: value l (low nibble, high bit qh bit l) and value l + 16 (high nibble, qh bit l + 16)
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 lo[8], hi[8];
        if (live) {
            const __half2 d = __half2half2(__ushort_as_half((uint16_t) (v[0].x & 0xFFFF))), m = __half2half2(__ushort_as_half((uint16_t) (v[0].x >> 16)));
            const uint32_t qh = v[0].y, q[4] = {v[1].x, v[1].y, v[2].x, v[2].y};
            const __half2 k = mm_k1024();
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t a = (q[w] & 0x0F0F0F0Fu) | mm_spread4(qh >> (4 * w));
                const uint32_t b = ((q[w] >> 4) & 0x0F0F0F0Fu) | mm_spread4(qh >> (16 + 4 * w));
                __half2 x0, x1;
                mm_bytes_h2(a, k, x0, x1);
                lo[2 * w] = __hfma2(x0, d, m);
                lo[2 * w + 1] = __hfma2(x1, d, m);
                mm_bytes_h2(b, k, x0, x1);
                hi[2 * w] = __hfma2(x0, d, m);
                hi[2 * w + 1] = __hfma2(x1, d, m);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, lo);
        mm_store8(sw + r * MM_LD + u * 32 + 16, hi);
    }
};
// The repacked K-quant blocks (moe_w.cuh): each value made in f32 and rounded once to f16, as llama.cpp's
// dequantize_block_q5_K / q6_K make theirs (d1 q - m1, d sc q) for the cuBLAS product
template <int TYPE> struct MmTileKs {
    uint32_t v[KS_BLOCK_BYTES / 4];
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const uint32_t* b = reinterpret_cast<const uint32_t*>((const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * KS_BLOCK_BYTES);
#pragma unroll
            for (int l = 0; l < KS_BLOCK_BYTES / 4; ++l) v[l] = b[l];
        }
    }
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 lo[8], hi[8];
        if (live) {
            float dl, dh, m;
            if constexpr (TYPE == T_Q5_KS) {
                dl = dh = __uint_as_float(v[0]);
                m = __uint_as_float(v[1]);
            } else {
                const float d = __half2float(__ushort_as_half((uint16_t) (v[0] & 0xFFFF)));
                dl = d * (float) (int8_t) (v[0] >> 16);
                dh = d * (float) (int8_t) (v[0] >> 24);
                m = 0.f;
            }
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t a, b;
                if constexpr (TYPE == T_Q5_KS) ks_q5(v, w, a, b);
                else ks_q6(v, w, a, b);
                float x[4], y[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int qa = (int) ((a >> (8 * k)) & 0xFF), qb = (int) ((b >> (8 * k)) & 0xFF);
                    if constexpr (TYPE == T_Q5_KS) x[k] = dl * (float) qa - m, y[k] = dh * (float) qb - m;
                    else x[k] = dl * (float) (qa - 32), y[k] = dh * (float) (qb - 32);
                }
                lo[2 * w] = __floats2half2_rn(x[0], x[1]);
                lo[2 * w + 1] = __floats2half2_rn(x[2], x[3]);
                hi[2 * w] = __floats2half2_rn(y[0], y[1]);
                hi[2 * w + 1] = __floats2half2_rn(y[2], y[3]);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, lo);
        mm_store8(sw + r * MM_LD + u * 32 + 16, hi);
    }
};
template <> struct MmTile<T_Q5_KS> : MmTileKs<T_Q5_KS> {};
template <> struct MmTile<T_Q6_KS> : MmTileKs<T_Q6_KS> {};

// Q6_K (210-byte blocks of 256, so 2-byte aligned: 16-bit loads). A thread's 32 columns are unit c of the block: half
// c / 4 of 128 values, group g = c % 4 within it. Value l is ql[64 (c / 4) + 32 (g & 1) + l]'s nibble g / 2 with bits
// 2g, 2g + 1 of qh[32 (c / 4) + l] above it, times scales[8 (c / 4) + 2g + l / 16]: d * sc * (q - 32) in f32, rounded
// once to f16, as llama.cpp's dequantize_block_q6_K makes it
template <> struct MmTile<GGML_TYPE_Q6_K> {
    uint16_t ql[16], qh[16], sc, d;
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const int c = (k0 % 256) / 32 + u, h = c / 4, g = c % 4;
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 210;
            const uint16_t* pl = reinterpret_cast<const uint16_t*>(b + 64 * h + 32 * (g & 1));
            const uint16_t* ph = reinterpret_cast<const uint16_t*>(b + 128 + 32 * h);
#pragma unroll
            for (int l = 0; l < 16; ++l) ql[l] = pl[l], qh[l] = ph[l];
            sc = *reinterpret_cast<const uint16_t*>(b + 192 + 8 * h + 2 * g);
            d = *reinterpret_cast<const uint16_t*>(b + 208);
        }
    }
    __device__ __forceinline__ void put(int k0, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 y[16];
        if (live) {
            const int g = ((k0 % 256) / 32 + u) % 4, ls = 4 * (g >> 1), hs = 2 * g;
            const float df = __half2float(__ushort_as_half(d));
            const float d0 = df * (float) (int8_t) (sc & 0xFF), d1 = df * (float) (int8_t) (sc >> 8);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t lw = (uint32_t) ql[2 * w] | ((uint32_t) ql[2 * w + 1] << 16);
                const uint32_t hw = (uint32_t) qh[2 * w] | ((uint32_t) qh[2 * w + 1] << 16);
                const uint32_t q = ((lw >> ls) & 0x0F0F0F0Fu) | (((hw >> hs) & 0x03030303u) << 4);
                const float ds = w < 4 ? d0 : d1;
                float x[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) x[k] = ds * (float) ((int) ((q >> (8 * k)) & 0xFF) - 32);
                y[2 * w] = __floats2half2_rn(x[0], x[1]);
                y[2 * w + 1] = __floats2half2_rn(x[2], x[3]);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 16; ++l) y[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, y);
        mm_store8(sw + r * MM_LD + u * 32 + 16, y + 8);
    }
};

template <> struct MmTile<GGML_TYPE_Q8_0> {
    uint16_t v[17];
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const uint16_t* b = reinterpret_cast<const uint16_t*>((const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * 34);
#pragma unroll
            for (int l = 0; l < 17; ++l) v[l] = b[l];
        }
    }
    // the signed quants offset by 128 (bytes 0..255), so the f16 is 1152 + q: minus 1152, times d
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 y[16];
        if (live) {
            const __half2 d = __half2half2(__ushort_as_half(v[0]));
            const __half2 k = __half2half2(__ushort_as_half(0x6480));   // 1152
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t a = ((uint32_t) v[1 + 2 * w] | ((uint32_t) v[2 + 2 * w] << 16)) ^ 0x80808080u;
                __half2 x0, x1;
                mm_bytes_h2(a, k, x0, x1);
                y[2 * w] = __hmul2(x0, d);
                y[2 * w + 1] = __hmul2(x1, d);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 16; ++l) y[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, y);
        mm_store8(sw + r * MM_LD + u * 32 + 16, y + 8);
    }
};

// MXFP4 (Nano's routed experts): 17 bytes a block, the e8m0 scale then 16 bytes (byte l: value l low nibble, value
// l + 16 high). An e2m1 value is exact in f16 and the scale 2^(e - 128) (llama.cpp's e8m0 times 0.5) is a power of
// two, so the product is exact where it stays a normal f16
template <> struct MmTile<T_MXFP4> {
    uint32_t q[4];
    uint32_t e;
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
#ifdef FNX_MX_BAND
        if (live) {
            const uint4 v = mx::fetch(we, row, k0 / 32 + u, row_a / 17, e);
            q[0] = v.x;
            q[1] = v.y;
            q[2] = v.z;
            q[3] = v.w;
        }
#else
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * 17;
            e = b[0];
#pragma unroll
            for (int w = 0; w < 4; ++w)
                q[w] = (uint32_t) b[1 + 4 * w] | ((uint32_t) b[2 + 4 * w] << 8) | ((uint32_t) b[3 + 4 * w] << 16) | ((uint32_t) b[4 + 4 * w] << 24);
        }
#endif
    }
    // ragged down experts: payload uint4s row-major, then all row scales
    __device__ __forceinline__ void fetch_ragged_down(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const int nb = (int) (row_a / 17);
            const uint4* pay = reinterpret_cast<const uint4*>(we);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(we) + (size_t) 16 * nrows * nb;
            const size_t idx = (size_t) row * nb + (k0 / 32 + u);
            const uint4 v = pay[idx];
            e = sc[idx];
            q[0] = v.x;
            q[1] = v.y;
            q[2] = v.z;
            q[3] = v.w;
        }
    }
    // an e2m1 code: magnitudes 0, 1, 2, 3, 4, 6, 8, 12, the sign in bit 3
    static __device__ __forceinline__ float e2m1(uint32_t c) {
        const uint32_t m = c & 7u;
        const float v = m < 4u ? (float) m : (float) ((4u + 2u * (m & 1u)) << ((m >> 1) - 2u));
        return (c & 8u) ? -v : v;
    }
    // Four e2m1 codes to two scaled half2s. Divide the lookup magnitudes by 2^14 and
    // multiply the scale by 2^14; both operands are normal halves for nonzero codes
    // and e in [100,129]. At e <= 99 even 12 * 2^(e-128) rounds to signed zero.
    static __device__ __forceinline__ void four(unsigned x, __half2 scale, __half2& lo, __half2& hi) {
        const unsigned mag = __byte_perm(0x0a080400, 0x12100e0c, x & 0x7777);
        // Interleave shifted and original bytes to put bits 3, 7, 11, 15 in the sign positions.
        const unsigned y = mag | (__byte_perm(x << 4, x, 0x5140) & 0x80808080u);
        const unsigned l = __byte_perm(y, 0, 0x2404), h = __byte_perm(y, 0, 0x3414);
        lo = __hmul2(mm_h2_bits(l), scale);
        hi = __hmul2(mm_h2_bits(h), scale);
    }
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 lo[8], hi[8];
        if (live && e <= 129) {
            const __half2 scale = __half2half2(__ushort_as_half((e < 100 ? 0u : e - 99) << 10));
#pragma unroll
            for (int p = 0; p < 8; ++p) four(q[p / 2] >> (16 * (p % 2)), scale, lo[p], hi[p]);
        } else if (live) {
            const float d = (e == 0 ? __uint_as_float(0x00400000u) : __uint_as_float(e << 23)) * 0.5f;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t b0 = (q[p / 2] >> (16 * (p % 2))) & 0xFFu, b1 = (q[p / 2] >> (16 * (p % 2) + 8)) & 0xFFu;
                lo[p] = __floats2half2_rn(e2m1(b0 & 15u) * d, e2m1(b1 & 15u) * d);
                hi[p] = __floats2half2_rn(e2m1(b0 >> 4) * d, e2m1(b1 >> 4) * d);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, lo);
        mm_store8(sw + r * MM_LD + u * 32 + 16, hi);
    }
};

// the job's activation rows for one k-step: rows past n (up to the token tiles' 16 * nt) are zeros. A thread's rows and
// columns are the same at every step (element e = threadIdx.x + i * Threads is row e / MM_V8, 8 columns e % MM_V8)
constexpr int MM_V8 = MM_KC / 8;
template <int Threads>
struct MmX {
    static_assert(Threads % MM_V8 == 0, "activation thread layout");
    static constexpr int XV = PF_JOB * MM_KC / 8 / Threads;   // activation uint4s per thread and step, at most
    uint4 v[XV];
    int y[XV];   // the row's token, -1 past the job's rows, -2 past its token tiles
    __device__ __forceinline__ void rows(const BigJob& jb, int nt) {
#pragma unroll
        for (int i = 0; i < XV; ++i) {
            const int j = (threadIdx.x + i * Threads) / MM_V8;
            y[i] = j < jb.n ? jb.y[j] : j < nt * 16 ? -1 : -2;
        }
    }
    __device__ __forceinline__ void fetch(const __half* x, int ldx, int k0, int kc) {
        const int c = threadIdx.x % MM_V8 * 8;   // Threads is a multiple of MM_V8
#pragma unroll
        for (int i = 0; i < XV; ++i) {
            v[i] = make_uint4(0, 0, 0, 0);
            if (y[i] >= 0 && c < kc) v[i] = *reinterpret_cast<const uint4*>(x + (size_t) y[i] * ldx + k0 + c);
        }
    }
    __device__ __forceinline__ void put(int kc, __half* sx) const {
        const int c = threadIdx.x % MM_V8 * 8;
#pragma unroll
        for (int i = 0; i < XV; ++i)
            if (y[i] >= -1 && c < kc) *reinterpret_cast<uint4*>(sx + (threadIdx.x + i * Threads) / MM_V8 * MM_LD + c) = v[i];
    }
};

// d (each quad-pair's 8 x 8) += a (8 x 4, row-major: this lane's row, 4 halves in a0 a1) b (4 x 8, col-major: this
// lane's column), f16 products with f32 accumulation: Volta's HMMA.884
__device__ __forceinline__ void mma_884(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// the output staging's row stride in floats (8 past the tile: fewer conflicts than none or 16)
template <int BM>
constexpr int MM_SLD = BM + 8;
// the block's shared memory: the weight and activation tiles, later the output staging over them
enum class JobSize { All, UpTo16, Over16 };
template <int BM, JobSize Size = JobSize::All>
constexpr size_t mm_smem() {
    constexpr int tokens = Size == JobSize::UpTo16 ? 16 : PF_JOB;
    // Short jobs produce two 16-token partial sums before the final store.
    constexpr int partials = Size == JobSize::UpTo16 ? 32 : PF_JOB;
    return std::max(sizeof(__half) * (BM + tokens) * MM_LD, partials * MM_SLD<BM> * sizeof(float));
}

// out[jb.out[j] * nrows + row] = sum_k W_e[row][k] * x[jb.y[j] * ldx + k] for the job's rows j, BM rows of the expert
// from row BM * blockIdx.x. Each warp holds a 32-row x (64 / WT)-token output (2 x TT WMMA tiles, so a fragment loaded
// from shared memory feeds TT or 2 products): warp w takes rows 32 (w % WR) and tokens (64 / WT) (w / WR). A job of at
// most TT token tiles runs on every warp anyway: the WT warps of a row group then take every WT-th 16 columns of each
// k-step, summed at the end.
template <int TYPE, int BM, class Tile = MmTile<TYPE>, class Output = float*, int Rows = 0, int Cols = 0, bool Pairs = false,
          JobSize Size = JobSize::All, int Threads = MM_THREADS>
__global__ void __launch_bounds__(Threads) k_moe_mma(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const __half* __restrict__ x, int ldx, Output out) {
    if constexpr (Rows && Cols) {
        w.nrows = Rows;
        w.ncols = ldx = Cols;
    }
    using namespace nvcuda;
    // The short specialization keeps both K groups and drops the empty
    // second token tile. Its two partial sums have the original order.
    constexpr bool small = Size == JobSize::UpTo16;
    static_assert(Size == JobSize::All || PF_JOB == 64);
    constexpr int PASS = Threads / MM_TPR;
    constexpr int WR = BM / 32, WT = Threads / 32 / WR, TT = small ? 1 : 4 / WT, NP = BM / PASS, LO = 16 * TT;
    static_assert(Threads % MM_TPR == 0 && WR * WT == Threads / 32 && TT * WT == (small ? 2 : 4) && NP * PASS == BM, "warp layout");
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    if constexpr (Size != JobSize::All)
        if ((jobs[ji].n <= 16) != small) return;
    __shared__ BigJob jb;
    extern __shared__ __align__(32) __half smem[];   // the weight tile (BM rows), then the activation rows (PF_JOB)
    __half* sw = smem;
    __half* sx = smem + BM * MM_LD;
    load_bigjob(jb, jobs + ji);
    const int expert = jb.w;
    int erows, ecols;
    size_t erow_a;
    int o_stride, x_ldx;
    if constexpr (Rows && Cols) {
        erows = Rows;
        ecols = Cols;
        erow_a = w.row_a;
        o_stride = Rows;
        x_ldx = ldx;
    } else {
        erows = w.nrows;
        ecols = w.ncols;
        erow_a = w.row_a;
        if (w.e_blocks) {
            if (w.ragged_kind == 1) erows = w.e_blocks[expert] * 32;
            else if (w.ragged_kind == 2) {
                ecols = w.e_blocks[expert] * 32;
                erow_a = (size_t) w.e_blocks[expert] * 17;
            }
        }
        o_stride = w.out_stride ? w.out_stride : w.nrows;
        x_ldx = w.x_stride ? w.x_stride : ldx;
    }
    const int n = jb.n, nt = (n + 15) / 16, warp = threadIdx.x >> 5, row0 = blockIdx.x * BM;
    if (row0 >= erows) return;
    const int rg = warp % WR, tg = warp / WR;
    const bool split = small || (WT > 1 && nt <= TT);
    const int tb = split ? 0 : tg * TT;   // the warp's first token tile
    // An odd nt's last warp takes only the 16-token slices it needs: otherwise a job of 33..48 rows (nt = 3) runs both
    // TT slices, wasting the last one's HMMA and loads.
    const int tt = min(TT, max(0, nt - tb));
    // the warp's 32 rows x 16 TT tokens on HMMA.884 (mma_884): quad-pair q (lanes 4q..4q+3, 4q+16..4q+19) takes rows
    // 16 (q >> 1) and tokens 8 TT (q & 1) of them, as 2 x TT tiles of 8 x 8; this lane loads row / token `rl` of a tile
    const int lane = threadIdx.x & 31, q = (lane >> 2) & 3, rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const __half* arow = sw + (rg * 32 + (q >> 1) * 16 + rl) * MM_LD;            // + 8 MM_LD for tile row 1
    // quad-pair 1's lanes take token rl ^ 4 of a tile: their loads share wavefronts with quad-pair 0's, whose rows are rl,
    // and rows 8 apart share banks (a 144-byte stride); its output columns are swizzled back below
    const int sw4 = (q & 1) << 2;
    const __half* bcol = sx + (tb * 16 + (q & 1) * 8 * tt + (rl ^ sw4)) * MM_LD;   // + 8 MM_LD per token tile
    float acc[2][TT][8];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < TT; ++b)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[a][b][j] = 0.f;
    const char* we = moe_expert(w, jb.w);
    Tile wt[NP];
    MmX<Threads> xt;
    xt.rows(jb, nt);
    auto fetch_tile = [&](Tile& t, int row0_, int k0_, int kc_) {
        if constexpr (std::is_same_v<Tile, MmTile<T_MXFP4>>) {
            if (w.ragged_kind == 2) {
                t.fetch_ragged_down(we, erow_a, erows, row0_, k0_, kc_);
                return;
            }
        }
        t.fetch(we, erow_a, erows, row0_, k0_, kc_);
    };
#pragma unroll
    for (int p = 0; p < NP; ++p) fetch_tile(wt[p], row0 + p * PASS, 0, min(MM_KC, ecols));
    xt.fetch(x, x_ldx, 0, min(MM_KC, ecols));
    for (int k0 = 0; k0 < ecols; k0 += MM_KC) {
        const int kc = min(MM_KC, ecols - k0);
#pragma unroll
        for (int p = 0; p < NP; ++p) wt[p].put(k0, kc, sw + p * PASS * MM_LD);
        xt.put(kc, sx);
        __syncthreads();
        if (k0 + MM_KC < ecols) {
            const int kn = min(MM_KC, ecols - k0 - MM_KC);
#pragma unroll
            for (int p = 0; p < NP; ++p) fetch_tile(wt[p], row0 + p * PASS, k0 + MM_KC, kn);
            xt.fetch(x, x_ldx, k0 + MM_KC, kn);
        }
        if (tt > 0) {
            const int kt0 = split ? tg : 0, kts = split ? WT : 1;
            // Full token tiles run unguarded; a partial last group (an odd job's tail) runs its own tiles without
            // predicating each mma.sync: ptxas puts a WARPSYNC around every predicated mma.sync, one per HMMA group.
            auto tiles = [&](auto full) {
                constexpr int NT = decltype(full)::value;
#pragma unroll
                for (int i = 0; i < MM_KC / 16; ++i) {
                    const int kt = kt0 + i * kts, kk = kt * 16;
                    if (kt >= kc / 16) break;
                    // 16 k: a 16-byte load per tile row (8 k) twice; each 4 k of it is one HMMA's operand
                    uint4 a[2][2], b[NT][2];
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int h = 0; h < 2; ++h) a[r][h] = *reinterpret_cast<const uint4*>(arow + r * 8 * MM_LD + kk + h * 8);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int h = 0; h < 2; ++h) b[t][h] = *reinterpret_cast<const uint4*>(bcol + t * 8 * MM_LD + kk + h * 8);
#pragma unroll
                    for (int k4 = 0; k4 < 4; ++k4)
#pragma unroll
                        for (int r = 0; r < 2; ++r)
#pragma unroll
                            for (int t = 0; t < NT; ++t) {
                                const uint4& A = a[r][k4 >> 1];
                                const uint4& B = b[t][k4 >> 1];
                                mma_884(acc[r][t], k4 & 1 ? A.z : A.x, k4 & 1 ? A.w : A.y, k4 & 1 ? B.z : B.x, k4 & 1 ? B.w : B.y);
                            }
                }
            };
            if constexpr (TT == 1) tiles(std::integral_constant<int, 1>{});
            else if (tt == TT) tiles(std::integral_constant<int, TT>{});
            else if constexpr (TT == 2) tiles(std::integral_constant<int, 1>{});
            else if constexpr (TT == 4) {
                if (tt == 3) tiles(std::integral_constant<int, 3>{});
                else if (tt == 2) tiles(std::integral_constant<int, 2>{});
                else tiles(std::integral_constant<int, 1>{});
            }
        }
        __syncthreads();
    }
    // the output through shared memory over the tiles, token-major [token][row] with rows padded to MM_SLD<BM> floats,
    // so the read back below takes consecutive rows; a split's partial sums are one such [LO][row] block per tg
    float* so = reinterpret_cast<float*>(smem);
    constexpr int SLD = MM_SLD<BM>;
    static_assert(MM_LD % 8 == 0, "16-byte operand loads");
    // a lane's accumulators in an 8 x 8 tile (measured, tools/m884_probe.cu): rows r0 and r0 + 2, columns cb, cb + 1,
    // cb + 4, cb + 5, in the order (r0,cb) (r0,cb+1) (r1,cb) (r1,cb+1) (r0,cb+4) (r0,cb+5) (r1,cb+4) (r1,cb+5)
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32 + (q >> 1) * 16;   // the warp's rows, its first token
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= tt) continue;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = r * 8 + r0 + ((j >> 1) & 1) * 2;
                const int tok = (q & 1) * 8 * tt + t * 8 + ((cb + (j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                sob[tok * SLD + row] = acc[r][t][j];
            }
        }
    __syncthreads();
    // Adjacent rows of one token share the same job lookup and split order.
    constexpr int V = Pairs ? 2 : 1;
    static_assert(!Pairs || (Rows > 0 && Rows % 2 == 0 && SLD % 2 == 0 && BM % 2 == 0));
    for (int e = threadIdx.x * V; e < n * BM; e += Threads * V) {
        const int j = e / BM, r = e % BM, row = row0 + r;
        if (row >= erows) continue;
        const size_t index = (size_t) jb.out[j] * o_stride + row;
        if constexpr (Pairs) {
            const float2* src = reinterpret_cast<const float2*>(so + j * SLD + r);
            float2 v = src[0];
            if (split) {
#pragma unroll
                for (int g = 1; g < WT; ++g) {
                    const float2 u = src[g * LO * SLD / 2];
                    v.x += u.x;
                    v.y += u.y;
                }
            }
            if constexpr (std::is_same_v<Output, float*>) *reinterpret_cast<float2*>(out + index) = v;
            else out(index, v);
        } else {
            float v = so[j * SLD + r];
            if (split) {
#pragma unroll
                for (int g = 1; g < WT; ++g) v += so[g * LO * SLD + j * SLD + r];
            }
            if constexpr (std::is_same_v<Output, float*>) out[index] = v;
            else out(index, v);
        }
    }
}

// h = silu(gate) * up of the stacked gate|up rows, rounded to f16 (llama.cpp's swiglu output, converted for cuBLAS)
__global__ void k_swiglu_h16(const float* __restrict__ gu, int ffs, int P, __half* __restrict__ h) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) P * ffs; e += (size_t) gridDim.x * blockDim.x) {
        const size_t r = e / ffs, i = e % ffs;
        const float g = gu[r * 2 * ffs + i];
        h[e] = __float2half(silu_(g) * gu[r * 2 * ffs + ffs + i]);
    }
}

}  // namespace
