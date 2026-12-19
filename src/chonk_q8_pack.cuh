// Packed Q8_0 (ggml type 8) for aligned 128-bit weight loads, sm_70.
//
// ggml's block_q8_0 is 34 bytes (f16 scale + 32 int8), so a row is not block aligned: block k
// starts at byte 34k, which is 4-byte aligned only for even k, 8-byte aligned only for k % 4 == 0,
// and 16-byte aligned for no k at all (34k = 0 mod 16 has no solution). Every 128-bit weight load
// is therefore impossible; chonk_q8.cuh has to build each 32-bit word from two 16-bit loads.
//
// This layout pulls the scale out of the block ("32+4", planar):
//   qs[i*32 .. i*32+32)   int8 values of block i, 32-byte aligned -> two aligned uint4 loads
//   d[i]                  fp32 scale of block i
// A 36-byte interleaved block (f32 scale + int8[32]) was rejected: 36k mod 16 = 4k mod 16, so
// three of every four blocks would still straddle a 128-bit boundary, and its 4-byte alignment
// would forbid uint4 loads outright.
//
// Cost: 36 bytes per block instead of 34 (+5.9% weight bytes), repacked once while the loader fills the arena.
// The scale is stored as fp32 through the same exact f16->f32 conversion the 34-byte path uses
// (q8_0_f16_to_f32), so a packed matvec is bit-identical to the 34-byte dp4a matvec: the integer
// sums are the same integers and the scale products are the same fp32 values.
//
// Matrix layout: row-major over blocks, block index (row * nb + kb) with nb = n_in / 32.
//
// Measured (tools/chonk_q8_pack_test.cu, V100, min-of-9 interleaved, results bit-exact):
//   3072x12288  34B 104 us (383 GB/s)  packed 55 us (765 GB/s, p1 52 us / 810 GB/s)  1.87x, p1 1.98x
//   3072x3072   34B 29-63 us           packed 16 us (650-690 GB/s)                  1.85x-3.9x
// The 3072x3072 baseline is SM-clock sensitive (29 us at boost, 53-63 us with GPU0 held at 100%
// by another tenant) while the packed kernel stays at 16 us: the 34-byte path is instruction
// bound (8 16-bit loads + 8 dp4a per block vs 2 uint4 + 8 dp4a), so its deficit grows as clocks
// drop. The 3072x12288 case is DRAM bound and stable at 1.87x-1.98x (91% of the 898 GB/s peak).
//
// Repack: 425 GB/s, i.e. 2.5 ms for one pass over 1.06 GB of q8_0 weights per card (a plain
// device copy of the same bytes runs at 820 GB/s; the 34-byte source phase cannot be fully
// coalesced against the 32-byte destination phase, and a 128-bit-load/128-bit-store variant
// measured slower, 163 GB/s, because per-thread spans of 272 bytes diverge per lane). That is
// ~3% of the 88 ms PCIe upload of the same bytes, once per model load, and it buys back ~50 us
// per token for every 3072x12288 Q8 matrix on the critical path.
//
// Integration: callers keep the q8_1_block activation path with q8_pack_matvec_dp4a, or also
// repack activations with q8_pack_1_quantize + q8_pack_matvec_dp4a_p1 (-6% matvec time again). chonk_load.cu packs
// every Q8_0 slice a matvec reads on the host while it stages it (see chonk_plan.hpp's TensorPlan::pack), so the
// forward needs no second arena and no device repack pass; CHONK_NOPACK keeps the 34-byte arena and the repack.

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

// fnx's own tag for a slice held in this layout, never a GGUF type (ggml's Q8_0 is 8, Q8_1 is 9): a Lin whose w
// points into a packed arena carries it so the dispatchers route to the kernels below. type_name() has no name for
// it and reports "type 4104" in the errors that print a type.
constexpr uint32_t T_Q8_PACK = 0x1008u;

constexpr int Q8P_QK = Q8_0_QK;              // 32 values per block
constexpr int Q8P_BLOCK_BYTES = Q8P_QK + 4;  // 32 int8 + one fp32 scale (in the d plane)

struct q8_pack_view {
    int8_t * qs;  // block i at qs + 32*i   (32-byte aligned when the allocation is)
    float * d;    // block i at d[i]
};

// Bytes for nblocks packed blocks: the qs plane followed by the scale plane.
inline size_t q8_pack_bytes(int64_t nblocks) {
    return (size_t) nblocks * (size_t) Q8P_BLOCK_BYTES;
}

// Carve both planes out of one allocation (cudaMalloc is 256-byte aligned; nblocks*32 keeps the
// scale plane aligned too).
inline q8_pack_view q8_pack_carve(void * base, int64_t nblocks) {
    q8_pack_view v;
    v.qs = (int8_t *) base;
    v.d = (float *) ((uint8_t *) base + (size_t) nblocks * Q8P_QK);
    return v;
}

// ---- repack from q8_0 blocks -------------------------------------------------------------

// Host-side repack of one block: the 32 int8 values verbatim, the f16 scale through the same exact conversion
// (q8_0_f16_to_f32) the 34-byte kernels apply. The loader streams a slice's qs plane and its scale plane in two
// passes (a whole slice does not fit one staging block), so it packs a block at a time through this.
inline void q8_pack_host_block(const q8_0_block * w, int8_t * qs, float * d) {
    const uint8_t * src = (const uint8_t *) w;
    uint16_t h;
    std::memcpy(&h, src, sizeof h);
    *d = q8_0_f16_to_f32(h);
    std::memcpy(qs, src + 2, Q8P_QK);
}

// Host-side repack of nblocks contiguous blocks (the loader can pack while it reads, or pack in place after an H2D
// copy).
inline void q8_pack_host(const q8_0_block * w, q8_pack_view v, int64_t nblocks) {
    for (int64_t i = 0; i < nblocks; ++i) {
        q8_pack_host_block(w + i, v.qs + (size_t) i * Q8P_QK, v.d + i);
    }
}

// Two source blocks (68 bytes) are 4-byte aligned in the 34-byte stream, so a thread reads 17
// aligned 32-bit words, rotates the 2-byte scale holes out, and writes two 128-bit halves per
// block. One pass, streaming: the source is read exactly once.
__global__ void q8_pack_kernel(const uint8_t * __restrict__ src, int8_t * __restrict__ qs,
                               float * __restrict__ d, int64_t npairs) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs) {
        return;
    }
    uint32_t w[17];
#pragma unroll
    for (int k = 0; k < 17; ++k) {
        memcpy(&w[k], src + (size_t) i * 68 + (size_t) k * 4, 4);
    }
    // qs of the even block: bytes 2..33 of the span = 32 bits from offset 2, i.e. each output word
    // is (w[j] >> 16) | (w[j+1] << 16).
    uint32_t q0[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        q0[j] = __funnelshift_r(w[j], w[j + 1], 16);
    }
    uint4 a, b;
    a.x = q0[0], a.y = q0[1], a.z = q0[2], a.w = q0[3];
    b.x = q0[4], b.y = q0[5], b.z = q0[6], b.w = q0[7];
    int8_t * dst = qs + (size_t) i * (2 * Q8P_QK);
    *reinterpret_cast<uint4 *>(dst) = a;
    *reinterpret_cast<uint4 *>(dst + 16) = b;
    // qs of the odd block: bytes 36..67 = w[9..16] verbatim.
    uint4 c, e;
    c.x = w[9], c.y = w[10], c.z = w[11], c.w = w[12];
    e.x = w[13], e.y = w[14], e.z = w[15], e.w = w[16];
    *reinterpret_cast<uint4 *>(dst + 32) = c;
    *reinterpret_cast<uint4 *>(dst + 48) = e;

    d[2 * i] = q8_0_f16_to_f32((uint16_t) (w[0] & 0xFFFFu));
    d[2 * i + 1] = q8_0_f16_to_f32((uint16_t) (w[8] >> 16));
}

// Odd block count: the leftover block, one thread.
__global__ void q8_pack_tail_kernel(const uint8_t * __restrict__ src, int8_t * __restrict__ qs,
                                    float * __restrict__ d, int64_t first) {
    if (blockIdx.x || threadIdx.x) {
        return;
    }
    const uint8_t * p = src + (size_t) first * sizeof(q8_0_block);
    uint16_t h;
    memcpy(&h, p, 2);
    d[first] = q8_0_f16_to_f32(h);
    uint32_t w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        memcpy(&w[k], p + 2 + (size_t) k * 4, 4);
    }
    uint4 a, b;
    a.x = w[0], a.y = w[1], a.z = w[2], a.w = w[3];
    b.x = w[4], b.y = w[5], b.z = w[6], b.w = w[7];
    int8_t * dst = qs + (size_t) first * Q8P_QK;
    *reinterpret_cast<uint4 *>(dst) = a;
    *reinterpret_cast<uint4 *>(dst + 16) = b;
}

// Repack nblocks contiguous q8_0 blocks (any count) into the 32+4 planes.
inline void q8_pack(const q8_0_block * w, q8_pack_view v, int64_t nblocks,
                    cudaStream_t stream = nullptr) {
    if (nblocks <= 0) {
        return;
    }
    const uint8_t * src = (const uint8_t *) w;
    const int64_t npairs = nblocks / 2;
    if (npairs > 0) {
        const int threads = 256;
        const int64_t blocks = (npairs + threads - 1) / threads;
        q8_pack_kernel<<<(unsigned) blocks, threads, 0, stream>>>(src, v.qs, v.d, npairs);
    }
    if (nblocks & 1) {
        q8_pack_tail_kernel<<<1, 1, 0, stream>>>(src, v.qs, v.d, nblocks - 1);
    }
}

// ---- Q8_1 activations, planar (aligned 128-bit activation loads too) ----------------------

struct q8_pack_1_view {
    int8_t * qs;  // block b at qs + 32*b
    float * d;    // block b at d[b]
};

// Same quantization as q8_1_quantize_kernel in chonk_q8.cuh (bit-identical int8 and scale); only
// the destination layout differs.
__global__ __launch_bounds__(32) void q8_pack_1_quantize_kernel(const float * __restrict__ x,
                                                                int8_t * __restrict__ qs,
                                                                float * __restrict__ d, int n) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const float v = x[b * Q8P_QK + lane];
    float m = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    const float s = m / 127.0f;
    if (lane == 0) {
        d[b] = s == 0.0f ? 1.0f : s;
    }
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    int q = (int) rintf(v * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    qs[(size_t) b * Q8P_QK + lane] = (int8_t) q;
}

inline void q8_pack_1_quantize(const float * x, q8_pack_1_view v, int n,
                               cudaStream_t stream = nullptr) {
    const int nb = n / Q8P_QK;
    if (nb > 0) {
        q8_pack_1_quantize_kernel<<<nb, 32, 0, stream>>>(x, v.qs, v.d, n);
    }
}

// ---- matvec ------------------------------------------------------------------------------

// Eight dp4a over the 32 values of one block, in ascending weight order (identical integer sum
// to the 34-byte kernel, which runs the same chain over wq[0..7]).
__device__ __forceinline__ int q8p_dp4a8(const uint4 wa, const uint4 wb, const uint4 xa,
                                        const uint4 xb) {
    int s = __dp4a((int) wa.x, (int) xa.x, 0);
    s = __dp4a((int) wa.y, (int) xa.y, s);
    s = __dp4a((int) wa.z, (int) xa.z, s);
    s = __dp4a((int) wa.w, (int) xa.w, s);
    s = __dp4a((int) wb.x, (int) xb.x, s);
    s = __dp4a((int) wb.y, (int) xb.y, s);
    s = __dp4a((int) wb.z, (int) xb.z, s);
    s = __dp4a((int) wb.w, (int) xb.w, s);
    return s;
}

// One warp per output row; lane kb = lane, lane + 32, ... so a warp reads 32 consecutive blocks
// (1024 contiguous bytes) and 32 consecutive scales per step.
//
// Q8P_MATVEC_WARPS rows per CTA: a warp's row is its own, so the reduction below is unchanged (bit-identical), but
// an SM runs at most 32 CTAs, so a one-warp CTA caps a card at 32 of its 64 warps per SM. In the forward these
// slices cost 5.0 ms/token at 168 GB/s with one warp per CTA (chonk_forward.cu's probe) -- latency bound, not
// bandwidth bound -- and four warps per CTA is the same lever gdp_mix's fused launch uses to reach 720 GB/s.
constexpr int Q8P_MATVEC_WARPS = 4;

__global__ __launch_bounds__(32 * Q8P_MATVEC_WARPS) void q8_pack_matvec_dp4a_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd,
        const q8_1_block * __restrict__ xq, float * __restrict__ y, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q8P_MATVEC_WARPS + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8P_QK;
    const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK + 16);
        // q8_1_block.qs sits at offset 4, so the activation side stays 32-bit loads here.
        const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq[kb].qs);
        const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
        const uint4 xb = make_uint4(xw[4], xw[5], xw[6], xw[7]);
        const int isum = q8p_dp4a8(wa, wb, xa, xb);
        acc = fmaf((float) isum, rd[kb] * xq[kb].d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// ---- decode q8_1-activation matvec variants ----------------------------------------------------------------
// One warp a row, the same lane -> block map (kb = lane, lane + 32, ...), the same ascending dp4a/fmaf chain and the
// same 32-lane shuffle tree as q8_pack_matvec_dp4a_kernel, so every variant is bit-identical; what changes is how
// many blocks a lane issues (BPL), how many rows a warp holds, or where the activation comes from.
//
// Measured isolated on a V100-PCIE-32GB (min of 15 interleaved rounds, tools/chonk_decode_matvec_test.cu's shapes):
//   3072x768  (gdp_wo, nb=24)    base 4.9 us (538 GB/s) -> rows2 4w 4.4 us (604 GB/s); plain uint4 read 3.3 us
//   3072x2048 (attn_wo, nb=64)   base 11.9 us (593 GB/s) -> hoist 8w BPL2 10.1 us; fused quantize+matvec 11.6 us
//                                against quantize+base 14.4 us (quantize 2.0 us + two launches)
//   768x3072  (moe_ldown, nb=96) base 5.8 us (455 GB/s) -> ptx-hoisted 2w BPL3 4.6 us (577 GB/s); read 3.3 us
//   6144x3072 (dense_up, nb=96)  base 29.8 us (713 GB/s) -> ptx-hoisted 2w BPL3 28.3 us (750 GB/s); read 27.4 us
//   qkv 2048+256+256 x 3072      base 3 launches 23.3 us -> fused 8w ptx BPL3 14.2 us (622 GB/s)
// The 34-byte gdp_mix is not here: it stays at 41.2 us/layer (737 GB/s vs a 38.0 us plain read); 4-byte and 8-byte
// aligned-window rewrites measured 42.0-42.2 us bit-identical and lost.
//
// Why the earlier planar-activation persistent kernel (DecodeMatvecRate.patch) gained nothing: its 48-byte shared
// slot made the 32 should-be-consecutive blocks 12 words apart, a 4-way shared-memory bank conflict on every
// activation load, and its qkv/moe_ldown paths paid a fresh quantize launch the ring-fused read already avoids.
// Here the q8_1_block layout in shared memory is 9 words a block (odd, so no conflict), and the only fused quantize is
// attn_wo's, where the input is the attention output (a separate 2 us launch with nothing upstream to fold it into).

__device__ __forceinline__ uint4 q8p_ldg128(const void * p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float q8p_ldgf(const float * p) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t q8p_ldgu32(const void * p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// nb <= 32 (the 768-wide GDN output): one block a lane, two rows a warp sharing the activation loads.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void q8_pack_matvec_rows2_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd,
        const q8_1_block * __restrict__ xq, float * __restrict__ y, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS + (int) (threadIdx.x >> 5)) * 2;
    if (row0 >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const bool has1 = row0 + 1 < n_out;
    const int row1 = has1 ? row0 + 1 : row0;
    const int8_t * aq = wq + (size_t) row0 * nb * Q8P_QK;
    const int8_t * bq = wq + (size_t) row1 * nb * Q8P_QK;
    const float * ad = wd + (size_t) row0 * nb;
    const float * bd = wd + (size_t) row1 * nb;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (lane < nb) {
        const uint4 wa0 = *reinterpret_cast<const uint4 *>(aq + (size_t) lane * Q8P_QK);
        const uint4 wb0 = *reinterpret_cast<const uint4 *>(aq + (size_t) lane * Q8P_QK + 16);
        const uint4 wa1 = *reinterpret_cast<const uint4 *>(bq + (size_t) lane * Q8P_QK);
        const uint4 wb1 = *reinterpret_cast<const uint4 *>(bq + (size_t) lane * Q8P_QK + 16);
        const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq[lane].qs);
        const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
        const uint4 xb = make_uint4(xw[4], xw[5], xw[6], xw[7]);
        const float xd = xq[lane].d;
        acc0 = fmaf((float) q8p_dp4a8(wa0, wb0, xa, xb), ad[lane] * xd, acc0);
        acc1 = fmaf((float) q8p_dp4a8(wa1, wb1, xa, xb), bd[lane] * xd, acc1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    if (lane == 0) {
        y[row0] = acc0;
        if (has1) {
            y[row1] = acc1;
        }
    }
}

// 32 < nb <= 64 (the 2048-wide attention output): two blocks a lane, eight warps a CTA.
template <int WARPS, int BPL>
__global__ __launch_bounds__(32 * WARPS) void q8_pack_matvec_hoist_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd,
        const q8_1_block * __restrict__ xq, float * __restrict__ y, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    uint4 wa[BPL], wb[BPL];
    float dw[BPL];
    int kb[BPL];
#pragma unroll
    for (int k = 0; k < BPL; ++k) {
        kb[k] = lane + 32 * k;
        if (kb[k] < nb) {
            wa[k] = *reinterpret_cast<const uint4 *>(rq + (size_t) kb[k] * Q8P_QK);
            wb[k] = *reinterpret_cast<const uint4 *>(rq + (size_t) kb[k] * Q8P_QK + 16);
            dw[k] = rd[kb[k]];
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < BPL; ++k) {
        if (kb[k] < nb) {
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq[kb[k]].qs);
            const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
            const uint4 xb = make_uint4(xw[4], xw[5], xw[6], xw[7]);
            acc = fmaf((float) q8p_dp4a8(wa[k], wb[k], xa, xb), dw[k] * xq[kb[k]].d, acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// 64 < nb <= 96 (the 3072-wide latent down and dense up): three blocks a lane, all loads issued before the dots.
// The volatile PTX loads keep ptxas from sinking the next block's loads behind the previous block's dp4a chain;
// at moe_ldown's 768 rows (9.6 warps an SM) that is the difference between 455 and 577 GB/s.
template <int WARPS, int BPL>
__global__ __launch_bounds__(32 * WARPS) void q8_pack_matvec_ptx_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd,
        const q8_1_block * __restrict__ xq, float * __restrict__ y, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    uint4 wa[BPL], wb[BPL], xa[BPL], xb[BPL];
    float dw[BPL], xd[BPL];
    int kb[BPL];
#pragma unroll
    for (int k = 0; k < BPL; ++k) {
        kb[k] = lane + 32 * k;
        if (kb[k] < nb) {
            wa[k] = q8p_ldg128(rq + (size_t) kb[k] * Q8P_QK);
            wb[k] = q8p_ldg128(rq + (size_t) kb[k] * Q8P_QK + 16);
            dw[k] = q8p_ldgf(rd + kb[k]);
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq[kb[k]].qs);
            xa[k] = make_uint4(q8p_ldgu32(xw + 0), q8p_ldgu32(xw + 1), q8p_ldgu32(xw + 2), q8p_ldgu32(xw + 3));
            xb[k] = make_uint4(q8p_ldgu32(xw + 4), q8p_ldgu32(xw + 5), q8p_ldgu32(xw + 6), q8p_ldgu32(xw + 7));
            xd[k] = xq[kb[k]].d;
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < BPL; ++k) {
        if (kb[k] < nb) {
            const int isum = q8p_dp4a8(wa[k], wb[k], xa[k], xb[k]);
            acc = fmaf((float) isum, dw[k] * xd[k], acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// Three matrices of one width in one launch: row g selects (matrix, row) and runs exactly the row loop above.
struct q8_pack_matvec_desc {
    const int8_t * qs;
    const float * d;
    float * y;
    int n_out;
};

template <int WARPS, int BPL>
__global__ __launch_bounds__(32 * WARPS) void q8_pack_matvec_qkv_kernel(
        q8_pack_matvec_desc a, q8_pack_matvec_desc b, q8_pack_matvec_desc c,
        const q8_1_block * __restrict__ xq, int n_in) {
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * WARPS + (int) (threadIdx.x >> 5);
    const int total = a.n_out + b.n_out + c.n_out;
    if (g >= total) {
        return;
    }
    q8_pack_matvec_desc e = a;
    int row = g;
    if (g >= a.n_out) {
        if (g >= a.n_out + b.n_out) {
            e = c;
            row = g - a.n_out - b.n_out;
        } else {
            e = b;
            row = g - a.n_out;
        }
    }
    const int nb = n_in >> 5;
    const int8_t * rq = e.qs + (size_t) row * nb * Q8P_QK;
    const float * rd = e.d + (size_t) row * nb;
    uint4 wa[BPL], wb[BPL], xa[BPL], xb[BPL];
    float dw[BPL], xd[BPL];
    int kb[BPL];
#pragma unroll
    for (int k = 0; k < BPL; ++k) {
        kb[k] = lane + 32 * k;
        if (kb[k] < nb) {
            wa[k] = q8p_ldg128(rq + (size_t) kb[k] * Q8P_QK);
            wb[k] = q8p_ldg128(rq + (size_t) kb[k] * Q8P_QK + 16);
            dw[k] = q8p_ldgf(rd + kb[k]);
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq[kb[k]].qs);
            xa[k] = make_uint4(q8p_ldgu32(xw + 0), q8p_ldgu32(xw + 1), q8p_ldgu32(xw + 2), q8p_ldgu32(xw + 3));
            xb[k] = make_uint4(q8p_ldgu32(xw + 4), q8p_ldgu32(xw + 5), q8p_ldgu32(xw + 6), q8p_ldgu32(xw + 7));
            xd[k] = xq[kb[k]].d;
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < BPL; ++k) {
        if (kb[k] < nb) {
            const int isum = q8p_dp4a8(wa[k], wb[k], xa[k], xb[k]);
            acc = fmaf((float) isum, dw[k] * xd[k], acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        e.y[row] = acc;
    }
}

// Fused quantize + matvec for a packed slice with a f32 activation and 32 < nb <= 64 (attn_wo): one launch, two CTAs
// a SM, 20 warps a CTA. Each CTA quantizes the row into its shared q8_1_block array (q8_1_quantize_kernel's exact
// math) and its warps take the CTA's balanced row range, so attn_wo's 3072-by-2048 slice runs in 11.6 us against
// 14.4 us for the separate quantize and matvec launches. nb sized for the 2048-wide activation (64 blocks, 2304 B).
template <int WARPS, int BPL>
__global__ __launch_bounds__(32 * WARPS) void q8_pack_matvec_persist_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd,
        const float * __restrict__ x, float * __restrict__ y, int n_out, int n_in) {
    extern __shared__ uint8_t q8p_persist_smem[];
    q8_1_block * sx = reinterpret_cast<q8_1_block *>(q8p_persist_smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = n_in >> 5;
    for (int b = warp; b < nb; b += WARPS) {
        const float v = x[(size_t) b * Q8P_QK + lane];
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        const float d = m / 127.0f;
        if (lane == 0) {
            sx[b].d = d == 0.0f ? 1.0f : d;
        }
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        int q = (int) rintf(v * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        sx[b].qs[lane] = (int8_t) q;
    }
    __syncthreads();
    const int G = (int) gridDim.x, blk = (int) blockIdx.x;
    const int base = n_out / G, rem = n_out - base * G;
    const int count = base + (blk < rem ? 1 : 0);
    const int start = blk * base + (blk < rem ? blk : rem);
    for (int row = start + warp; row < start + count; row += WARPS) {
        const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
        const float * rd = wd + (size_t) row * nb;
        uint4 wa[BPL], wb[BPL];
        float dw[BPL];
        int kb[BPL];
#pragma unroll
        for (int k = 0; k < BPL; ++k) {
            kb[k] = lane + 32 * k;
            if (kb[k] < nb) {
                wa[k] = *reinterpret_cast<const uint4 *>(rq + (size_t) kb[k] * Q8P_QK);
                wb[k] = *reinterpret_cast<const uint4 *>(rq + (size_t) kb[k] * Q8P_QK + 16);
                dw[k] = rd[kb[k]];
            }
        }
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < BPL; ++k) {
            if (kb[k] < nb) {
                const uint32_t * xw = reinterpret_cast<const uint32_t *>(sx[kb[k]].qs);
                const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
                const uint4 xb = make_uint4(xw[4], xw[5], xw[6], xw[7]);
                acc = fmaf((float) q8p_dp4a8(wa[k], wb[k], xa, xb), dw[k] * sx[kb[k]].d, acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            y[row] = acc;
        }
    }
}

// The f32 path's activation is 4 bytes a value and, at decode, one row: 24 KB for n_in = 6144, and its weight slice
// is 3072 * 6144 * (36/32) = 20.1 MB. The first form of this kernel (one warp per row, a lane taking every 32nd block
// of the row) re-read the whole activation row for every output row -- 75 MB of activation against 20 MB of weights,
// and that activation traffic is what pinned it at 115 GB/s (0.740 ms of a 9.47 ms token over the four dense layers).
//
// Here a CTA stages one 32-block chunk of the row in shared memory once and Q8P_F32_OUT output rows read it: the
// activation is read once per CTA, so the weights stream at the card's rate. This is chonk_rows_mm.cuh's staged tile
// at decode's row count (one staged row, so the tile is the chunk), and bit-identical for the reason that file's
// header gives: a lane still owns blocks lane, lane + 32, ..., its block's 32 terms still enter an fmaf chain in
// ascending order, fmaf(s, scale, acc) is the same expression in the same per-block order, and the final 32-lane
// shuffle tree is untouched. Only where the activation bytes come from changes -- and the rows a lane holds are
// independent accumulators, so no row's summation order moves either.
//
// Measured (tools/chonk_q8p_f32_test.cu, V100-PCIE-32GB, min of 10, loadavg 8.1, all six shapes memcmp-equal against
// the one-warp-per-row kernel):
//   3072x6144 (the dense down slice)  185.0 us (115 GB/s)  ->  31.2-31.5 us (680 GB/s), 5.9x
//   the same bytes read plainly                                   27.4 us (775 GB/s), so 87% of a pure read
//   in situ (CUPTI, 200 launches a card) 185.0 -> 34.4 us; decode 9.86 -> 9.18 ms/token, same 64 greedy tokens
// The two output rows a warp holds are what pays for the staging: with one row a warp the same kernel is 34.3 us.
constexpr int Q8P_F32_WARPS = 8;    // warps a CTA: 256 threads, so 192 CTAs for 3072 rows (a 32 GB card's 80 SMs)
constexpr int Q8P_F32_ROWS = 2;     // output rows a warp holds in registers across a staged chunk
constexpr int Q8P_F32_OUT = Q8P_F32_WARPS * Q8P_F32_ROWS;
constexpr int Q8P_F32_CHUNK = 192;  // activation blocks staged per pass: the whole 6144-wide row, 25 KB of smem
// A lane's staged block is padded one float, so lane L's value j lands in bank (L + j) % 32 instead of j for all L.
constexpr int Q8P_F32_SLOT = Q8P_QK + 1;

__global__ __launch_bounds__(32 * Q8P_F32_WARPS) void q8_pack_matvec_f32_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd, const float * __restrict__ x,
        float * __restrict__ y, int n_out, int n_in) {
    __shared__ float sm[Q8P_F32_CHUNK * Q8P_F32_SLOT];
    const int lane = threadIdx.x & 31;
    const int nb = n_in / Q8P_QK;
    const int row0 = (int) blockIdx.x * Q8P_F32_OUT + (int) (threadIdx.x >> 5) * Q8P_F32_ROWS;

    const int8_t * rq[Q8P_F32_ROWS];
    const float * rd[Q8P_F32_ROWS];
#pragma unroll
    for (int r = 0; r < Q8P_F32_ROWS; ++r) {
        const int g = row0 + r;
        const int row = g < n_out ? g : n_out - 1;  // rows past the slice compute values nobody reads
        rq[r] = wq + (size_t) row * nb * Q8P_QK;
        rd[r] = wd + (size_t) row * nb;
    }
    float acc[Q8P_F32_ROWS];
#pragma unroll
    for (int r = 0; r < Q8P_F32_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (int kb0 = 0; kb0 < nb; kb0 += Q8P_F32_CHUNK) {
        __syncthreads();
        const int nblk = nb - kb0 < Q8P_F32_CHUNK ? nb - kb0 : Q8P_F32_CHUNK;
        const int staged = nblk * Q8P_QK;
        for (int i = (int) threadIdx.x; i < staged; i += 32 * Q8P_F32_WARPS) {
            sm[(i >> 5) * Q8P_F32_SLOT + (i & 31)] = x[(size_t) kb0 * Q8P_QK + i];
        }
        // a chunk shorter than Q8P_F32_CHUNK blocks is zero-filled: the lanes it leaves without a block sum 0 and
        // fmaf(0, scale, acc) is an exact no-op, which is what lets their weight load clamp to the last block
        for (int i = staged + (int) threadIdx.x; i < Q8P_F32_CHUNK * Q8P_QK; i += 32 * Q8P_F32_WARPS) {
            sm[(i >> 5) * Q8P_F32_SLOT + (i & 31)] = 0.0f;
        }
        __syncthreads();
        // a lane's blocks are lane, lane + 32, ... over the staged chunk, in ascending order.
        for (int b = lane; b < nblk; b += 32) {
            const int kw = kb0 + b;
            const float * xs = sm + (size_t) b * Q8P_F32_SLOT;
            float xv[Q8P_QK];
#pragma unroll
            for (int j = 0; j < Q8P_QK; ++j) {
                xv[j] = xs[j];
            }
            uint4 wa[Q8P_F32_ROWS], wb[Q8P_F32_ROWS];
            float dw[Q8P_F32_ROWS];
#pragma unroll
            for (int r = 0; r < Q8P_F32_ROWS; ++r) {
                // the weights are read once, so their loads stream past the L2: the staged activation is what the
                // CTAs share, and it stays resident (7% of this kernel's time on the 3072 x 6144 slice)
                wa[r] = __ldcs(reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * Q8P_QK));
                wb[r] = __ldcs(reinterpret_cast<const uint4 *>(rq[r] + (size_t) kw * Q8P_QK + 16));
                dw[r] = rd[r][kw];
            }
#pragma unroll
            for (int r = 0; r < Q8P_F32_ROWS; ++r) {
                const int8_t * qa = reinterpret_cast<const int8_t *>(&wa[r]);
                const int8_t * qb = reinterpret_cast<const int8_t *>(&wb[r]);
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s = fmaf((float) qa[j], xv[j], s);
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s = fmaf((float) qb[j], xv[16 + j], s);
                }
                acc[r] = fmaf(s, dw[r], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8P_F32_ROWS; ++r) {
        const bool live = row0 + r < n_out;
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (live && lane == 0) {
            y[row0 + r] = a;
        }
    }
}

// Same, with the planar activation layout: both weight and activation loads are 128-bit.
__global__ __launch_bounds__(32) void q8_pack_matvec_dp4a_p1_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd,
        const int8_t * __restrict__ xqs, const float * __restrict__ xd, float * __restrict__ y,
        int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8P_QK;
    const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK + 16);
        const uint4 xa = *reinterpret_cast<const uint4 *>(xqs + (size_t) kb * Q8P_QK);
        const uint4 xb = *reinterpret_cast<const uint4 *>(xqs + (size_t) kb * Q8P_QK + 16);
        const int isum = q8p_dp4a8(wa, wb, xa, xb);
        acc = fmaf((float) isum, rd[kb] * xd[kb], acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// y[n_out] = w[n_out][n_in] * xq, n_in a multiple of 32, xq from q8_1_quantize (34-byte path).
inline void q8_pack_matvec_dp4a(const q8_pack_view & w, const q8_1_block * xq, float * y,
                               int n_out, int n_in, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    const int nb = n_in / Q8P_QK;
    if (nb > 0 && (n_in % Q8P_QK) == 0) {
        if (nb <= 32) {
            const int blocks = (n_out + 7) / 8;
            q8_pack_matvec_rows2_kernel<4><<<blocks, 128, 0, stream>>>(w.qs, w.d, xq, y, n_out, n_in);
            return;
        }
        if (nb <= 64) {
            const int blocks = (n_out + 7) / 8;
            q8_pack_matvec_hoist_kernel<8, 2><<<blocks, 256, 0, stream>>>(w.qs, w.d, xq, y, n_out, n_in);
            return;
        }
        if (nb <= 96) {
            const int blocks = (n_out + 1) / 2;
            q8_pack_matvec_ptx_kernel<2, 3><<<blocks, 64, 0, stream>>>(w.qs, w.d, xq, y, n_out, n_in);
            return;
        }
    }
    const int rows = (n_out + Q8P_MATVEC_WARPS - 1) / Q8P_MATVEC_WARPS;
    q8_pack_matvec_dp4a_kernel<<<rows, 32 * Q8P_MATVEC_WARPS, 0, stream>>>(w.qs, w.d, xq, y, n_out, n_in);
}

// The attention layer's q/k/v packed slices in one launch: the three shapes share one grid instead of the 256-row
// k and v slices each launching 64 CTAs on 80 SMs (the reason the three separate calls run at 379 GB/s). Falls back
// to the caller's three launches for any shape outside the 64 < nb <= 96 templates.
inline bool q8_pack_matvec_dp4a_qkv(const q8_pack_view & wq, float * yq, int nq,
                                    const q8_pack_view & wk, float * yk, int nk,
                                    const q8_pack_view & wv, float * yv, int nv,
                                    int n_in, const q8_1_block * xq, cudaStream_t stream = nullptr) {
    if (wq.qs == nullptr || wq.d == nullptr || wk.qs == nullptr || wk.d == nullptr || wv.qs == nullptr ||
        wv.d == nullptr || yq == nullptr || yk == nullptr || yv == nullptr || xq == nullptr || nq <= 0 ||
        nk <= 0 || nv <= 0 || n_in <= 0 || (n_in % Q8P_QK) != 0) {
        return false;
    }
    const int nb = n_in / Q8P_QK;
    if (nb <= 64 || nb > 96) {
        return false;
    }
    const q8_pack_matvec_desc a{wq.qs, wq.d, yq, nq};
    const q8_pack_matvec_desc b{wk.qs, wk.d, yk, nk};
    const q8_pack_matvec_desc c{wv.qs, wv.d, yv, nv};
    const int blocks = (nq + nk + nv + 7) / 8;
    q8_pack_matvec_qkv_kernel<8, 3><<<blocks, 256, 0, stream>>>(a, b, c, xq, n_in);
    return true;
}

// Fused quantize + matvec for a packed slice from a f32 activation (32 < nb <= 64): returns false without launching
// when the shape is outside the persistent template, so the caller keeps its quantize + matvec path.
inline bool q8_pack_matvec_quant(const q8_pack_view & w, const float * x, float * y, int n_out, int n_in,
                                 cudaStream_t stream = nullptr) {
    if (w.qs == nullptr || w.d == nullptr || x == nullptr || y == nullptr || n_out <= 0 || n_in <= 0 ||
        (n_in % Q8P_QK) != 0) {
        return false;
    }
    const int nb = n_in / Q8P_QK;
    if (nb <= 32 || nb > 64) {
        return false;
    }
    int G = q8_device_sm_count() * 2;
    if (G > n_out) G = n_out;
    if (G < 1) G = 1;
    const size_t smem = (size_t) nb * sizeof(q8_1_block);
    q8_pack_matvec_persist_kernel<20, 2><<<G, 640, smem, stream>>>(w.qs, w.d, x, y, n_out, n_in);
    return true;
}

inline void q8_pack_matvec_f32(const q8_pack_view & w, const float * x, float * y, int n_out, int n_in,
                               cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8P_QK) != 0) return;
    const int tiles = (n_out + Q8P_F32_OUT - 1) / Q8P_F32_OUT;
    q8_pack_matvec_f32_kernel<<<tiles, 32 * Q8P_F32_WARPS, 0, stream>>>(w.qs, w.d, x, y, n_out, n_in);
}

// Same, with planar Q8_1 activations.
inline void q8_pack_matvec_dp4a_p1(const q8_pack_view & w, const q8_pack_1_view & xq, float * y,
                                  int n_out, int n_in, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    q8_pack_matvec_dp4a_p1_kernel<<<n_out, 32, 0, stream>>>(w.qs, w.d, xq.qs, xq.d, y, n_out,
                                                          n_in);
}

}  // namespace fnx
