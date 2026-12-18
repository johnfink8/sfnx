// The chunk path's cross-card sum (chonk_rows.cu's rows_ring_push): publish this card's partial into a slot, signal the
// tag into the peer's flag, poll our OWN flag, then add the peer's slot into upd -- with the phases timed, so the copy
// separates from the rendezvous and from the two cards' imbalance.
//
// Which slot matters more than the shape.  The kernel publishes into `send` and adds `recv`, so the caller chooses the
// direction by the pointers it passes:
//
//   push  send = the PEER's slot: every byte of the payload is an SM store across PCIe.  786 KB of them take 585.7 us
//         in tools/chonk_ring_chunk_test.cu's part 0 (1.34 GB/s at 4x512) and 705.3 / 991.4 us at 8x512 / 16x512 --
//         1.11 / 0.79 GB/s, i.e. worse the more SMs store -- because a peer write from an SM is not a DMA: the store
//         path queues and the SM stalls.  Inside the exchange the publish phase alone measured 411-458 us with the
//         phases timed (part 2b, 4x512, 200 exchanges).  That is what the chunk path ran: 517 us an exchange.
//   pull  send = MY OWN slot, recv = the PEER's: the 786 KB published is a local store (5 us) and the 786 KB read is
//         an __ldcg across the link, which runs at the link's rate -- 82.4 us at 4, 8 or 16 blocks, 9.5 GB/s, the
//         same as the DMA engine's 79.5 us for the same bytes.  The tag still goes into the peer's flag word (a
//         4-byte store), so the poll stays local, which is the one thing chonk_ring.cuh's decode measurements care
//         about.  In situ (a T=64 chunk, 100 exchanges: 72 wide, 28 latent) pull is 113-128 us an exchange on the
//         wide sum and 36-38 on the latent one, against 517 for the push exchange it replaces -- 24.3% of a chunk
//         down to 6.9% (CHONK_ROWS_PROF, 640 tokens: 300.2 -> 369.9 tok/s; 2418 tokens: 284.0 -> 344.2).
//
// The add is one round-to-nearest float add per element in the same order either way, so both directions are
// bit-identical to the one-token path's sum.
//
// %globaltimer: ns since boot, the same counter on every SM of a card.  The two cards' counters are NOT the same clock
// (measured: 3.08 s apart on this box), so a record only ever compares one card's own phases -- which is all the
// breakdown needs, since the card that waits is the card that reports the wait.
//
// Layout of one exchange's record, RECSTRIDE = BLOCKS * kPhases + 2 unsigned long long:
//   [block * kPhases + 0..4]   that block's t0..t4 (absolute ns)
//   [BLOCKS * kPhases + 0]     t_tag, the signaller's release store
//   [BLOCKS * kPhases + 1]     the exchange's width

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_ring.cuh"

namespace fnx::chonk {
namespace ring_chunk {

// one exchange's five stamps, per block
enum { RC_T0 = 0, RC_T1 = 1, RC_T2 = 2, RC_T3 = 3, RC_T4 = 4, kPhases = 5 };

__device__ __forceinline__ unsigned long long rc_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ---- compressed partials (CHONK_RING_F16): the exchange carries f16 / bf16 instead of f32 ----
//
// The link carries one partial a card; today f32 is 4 bytes an element and the peer read is bandwidth-bound at
// 4.6 GB/s in situ.  A half-width payload halves the link bytes; the publisher rounds its own partial (a local store
// either way) and the receiver widens the peer's rows and adds them to its own f32 partial, so the add stays f32.
// MODE 0 f32 (default), 1 f16 (round-to-nearest), 2 bf16, 3 per-row max-scaled f16.  The scaled form puts one
// reciprocal into the round and one float a row after the payload; scaling never changes f16's relative precision
// (it only moves the exponent), it exists to rule out range/clipping on the activations.
//
// The slot geometry is unchanged: the slot base is the same float* pointer and the compressed payload occupies the
// first 2 bytes an element of the same slot, so the alternating-width / alternating-slot protection is untouched.
//
// Measured on the 2418-token prompt: f16 halves the ring (355 -> 190 ms at chunk 4096) and prefill goes 2144 -> 2543
// tok/s at chunk 1024 and 2410 -> 2891 at 4096 (+19-20%), but it is not token-identical across widths: at current
// HEAD gen64 chunk 1024 matches llama tokens 2..65 (64/64, offset 1) and gen32 chunk 4096 matches 2..32 with the
// leading near-tie (31/32), while gen32 chunk 128 and chunk 370 diverge at token 25 (24/32). On the base the agent
// measured 40/64 at gen64 chunk 1024 and the same 24/32 at chunk 370. bf16 is coarser still; per-row f16 scaling
// leaves the relative precision unchanged and measured slower than f32 (2074 vs 1903 us an exchange). lo8 (3
// bytes: f16 high + int8 residual in ULP units) cuts the ring 355 -> 290 ms and holds gen64 chunk 1024 / chunk 128 /
// chunk 370, but breaks gen32 chunk 4096 at token 25. Push direction is far worse (18.6 ms vs 1.9 ms lockstep).
// All of them are opt-in; the default stays RING_F32 (bit-identical, strict recipe 1024/1024 at 0).

enum { RING_F32 = 0, RING_F16 = 1, RING_BF16 = 2, RING_F16S = 3, RING_F16LO8 = 4 };

inline int mode_from_env() {
    const char * e = std::getenv("CHONK_RING_F16");
    if (e == nullptr || e[0] == '\0' || e[0] == '0') return RING_F32;
    if (std::strcmp(e, "bf16") == 0) return RING_BF16;
    if (std::strcmp(e, "scaled") == 0) return RING_F16S;
    if (std::strcmp(e, "lo8") == 0) return RING_F16LO8;
    return RING_F16;
}

union H2U { __half2 h; unsigned u; };

__device__ __forceinline__ uint2 f4_to_half4(float4 v) {
    H2U a, b;
    a.h = __floats2half2_rn(v.x, v.y);
    b.h = __floats2half2_rn(v.z, v.w);
    return make_uint2(a.u, b.u);
}

__device__ __forceinline__ float4 half4_to_f4(uint2 h) {
    H2U a, b;
    a.u = h.x;
    b.u = h.y;
    const float2 p = __half22float2(a.h), q = __half22float2(b.h);
    return make_float4(p.x, p.y, q.x, q.y);
}

__device__ __forceinline__ unsigned f_to_bf16(float f) {
    unsigned u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);   // round-to-nearest-even at the 16-bit boundary
    return u >> 16;
}

__device__ __forceinline__ uint2 f4_to_bf16x4(float4 v) {
    return make_uint2(f_to_bf16(v.x) | (f_to_bf16(v.y) << 16), f_to_bf16(v.z) | (f_to_bf16(v.w) << 16));
}

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 h) {
    return make_float4(__uint_as_float((h.x & 0xffffu) << 16), __uint_as_float(h.x & 0xffff0000u),
                       __uint_as_float((h.y & 0xffffu) << 16), __uint_as_float(h.y & 0xffff0000u));
}

// f16 hi + int8 lo (3 bytes a value): the f16 high half is the round-to-nearest half, the low byte is the residual
// in units of the half's ULP, scaled to +-127 over +-0.5 ULP (q = rn((v - hf) / ulp * 254)).  The decoder derives
// the ULP from the half's exponent, so no scale is transmitted and the residual error is <= ulp / 508
// (~2^-20 relative to v): 64x finer than plain f16, at 3/4 the f32 bytes.  The low bytes live in a second array
// right after the half payload in the same slot (2*n + 1*n bytes <= the 4*n a float slot already holds).
__device__ __forceinline__ float half_ulp_f16(unsigned bits) {
    unsigned e = (bits >> 10) & 31u;
    if (e < 1u) e = 1u;   // zero / subnormal: half's smallest step 2^-24
    if (e > 30u) e = 30u;
    return __uint_as_float((e + 102u) << 23);
}

union H1U { __half h; unsigned short u; };

__device__ __forceinline__ unsigned lo8_quant(float v, unsigned & hbits, float & rk) {
    H1U h;
    h.h = __float2half_rn(v);
    hbits = (unsigned) h.u;
    const float hf = __half2float(h.h);
    const float ulp = half_ulp_f16(hbits);
    float r = (v - hf) / ulp;
    int q = __float2int_rn(r * 254.0f);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    rk = hf + (float) q * (1.0f / 254.0f) * ulp;
    return (unsigned) (q & 0xff);
}

__device__ __forceinline__ float lo8_dequant(unsigned bits, int q) {
    H1U h;
    h.u = (unsigned short) bits;
    return __half2float(h.h) + (float) q * (1.0f / 254.0f) * half_ulp_f16(bits);
}

__device__ __forceinline__ int lo8_s8(unsigned q) {
    return q >= 128u ? (int) q - 256 : (int) q;
}

// Optional error statistics of the compressed partials on the real activations (CHONK_RING_F16_ERR): the publisher
// sees its own f32 partial and its rounding, which is the whole error a sum acquires since the receiver's own add
// stays f32.  Only allocated / passed under the env var; nullptr leaves the untimed kernel's loop without atomics.
struct RingDiag {
    double sqdiff = 0.0, sqval = 0.0;
    unsigned long long count = 0;
    float maxdiff = 0.0f, maxrel = 0.0f, maxval = 0.0f;
};

struct DLocal {
    float md = 0.0f, mr = 0.0f, mv = 0.0f;
    double sd = 0.0, sv = 0.0;
    unsigned long long n = 0;
};

__device__ __forceinline__ void dlocal_add(DLocal & l, float v, float rk) {
    const float d = fabsf(rk - v);
    const float av = fabsf(v);
    l.md = fmaxf(l.md, d);
    l.mr = fmaxf(l.mr, av > 1e-12f ? d / av : 0.0f);
    l.mv = fmaxf(l.mv, av);
    l.sd += (double) d * (double) d;
    l.sv += (double) v * (double) v;
    l.n += 1;
}

__device__ __forceinline__ void dlocal_flush(const DLocal & l, RingDiag * __restrict__ dg) {
    if (l.md > 0.0f) atomicMax(reinterpret_cast<unsigned *>(&dg->maxdiff), __float_as_uint(l.md));
    if (l.mr > 0.0f) atomicMax(reinterpret_cast<unsigned *>(&dg->maxrel), __float_as_uint(l.mr));
    if (l.mv > 0.0f) atomicMax(reinterpret_cast<unsigned *>(&dg->maxval), __float_as_uint(l.mv));
    atomicAdd(&dg->sqdiff, l.sd);
    atomicAdd(&dg->sqval, l.sv);
    atomicAdd(&dg->count, l.n);
}

template <int BLOCKS, int THREADS, bool PROF, int MODE>
__global__ __launch_bounds__(THREADS) void k_push(float * __restrict__ upd, float * __restrict__ send_base,
                                                  float * __restrict__ recv_base, unsigned * __restrict__ sig_out,
                                                  const volatile unsigned * sig_in, unsigned * __restrict__ cnt_base,
                                                  unsigned * __restrict__ tagw, int n_rows, int n, int stride,
                                                  unsigned long long * __restrict__ rec,
                                                  int ex, RingDiag * __restrict__ diag) {
    constexpr int RECSTRIDE = BLOCKS * kPhases + 2;
    unsigned long long * mine = PROF ? rec + (size_t) ex * RECSTRIDE + (size_t) blockIdx.x * kPhases : nullptr;
    unsigned long long t2 = 0;
    if (PROF && threadIdx.x == 0) mine[RC_T0] = rc_now();
    // The tag lives on the device and the kernel advances it (chonk_ring.cuh's dev_seq): an exchange is a barrier, so
    // the two cards' words stay in step and slot = tag & 1 alternates between the chunk's two slots.
    const unsigned tag = tagw[0] + 1u;
    const unsigned slot = tag & 1u;
    float * send = send_base + (size_t) slot * n_rows * n;
    float * recv = recv_base + (size_t) slot * n_rows * n;
    unsigned * cnt = cnt_base + slot;
    unsigned * sig_o = sig_out + slot;
    const volatile unsigned * sig_i = sig_in + slot;
    const int gid = (int) blockIdx.x * THREADS + (int) threadIdx.x;
    constexpr int STR = BLOCKS * THREADS;
    const int n4 = n / 4;
    // The payload is walked flat -- one strided loop over the (row, float4) pairs -- rather than one row at a time.
    // Per row only min(n4, STR) threads have work, so a row-major loop leaves the grid idle for a narrow width and,
    // worse, makes every thread wait a full link latency per row: the 768-wide latent sum (192 float4 a row, 64 rows)
    // read 196 KB in 101 us that way, one serialized peer read a row, against 12 KB a thread's worth of independent
    // loads this way.
    const int tot = n_rows * n4;
    DLocal dl;
    if constexpr (MODE == 0) {
        for (int i = gid; i < tot; i += STR) {
            const int r = i / n4;
            const int c = i - r * n4;
            const float4 * u4 = reinterpret_cast<const float4 *>(upd + (size_t) r * stride);
            float4 * s4 = reinterpret_cast<float4 *>(send + (size_t) r * n);
            s4[c] = u4[c];
        }
    } else if constexpr (MODE == 1 || MODE == 2) {
        for (int i = gid; i < tot; i += STR) {
            const int r = i / n4;
            const int c = i - r * n4;
            const float4 v = reinterpret_cast<const float4 *>(upd + (size_t) r * stride)[c];
            const uint2 h = MODE == 1 ? f4_to_half4(v) : f4_to_bf16x4(v);
            reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(send) + (size_t) r * n + (size_t) c * 4)[0] = h;
            if (diag != nullptr) {
                const float4 rk = MODE == 1 ? half4_to_f4(h) : bf16x4_to_f4(h);
                dlocal_add(dl, v.x, rk.x);
                dlocal_add(dl, v.y, rk.y);
                dlocal_add(dl, v.z, rk.z);
                dlocal_add(dl, v.w, rk.w);
            }
        }
    } else if constexpr (MODE == 4) {
        uint2 * harr = reinterpret_cast<uint2 *>(send);
        unsigned * larr = reinterpret_cast<unsigned *>(reinterpret_cast<unsigned char *>(send) +
                                                       (size_t) 2 * n_rows * n);
        for (int i = gid; i < tot; i += STR) {
            const int r = i / n4;
            const int c = i - r * n4;
            const float4 v = reinterpret_cast<const float4 *>(upd + (size_t) r * stride)[c];
            unsigned h0, h1, h2, h3;
            float k0, k1, k2, k3;
            const unsigned q0 = lo8_quant(v.x, h0, k0);
            const unsigned q1 = lo8_quant(v.y, h1, k1);
            const unsigned q2 = lo8_quant(v.z, h2, k2);
            const unsigned q3 = lo8_quant(v.w, h3, k3);
            harr[i] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
            larr[i] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (diag != nullptr) {
                dlocal_add(dl, v.x, k0);
                dlocal_add(dl, v.y, k1);
                dlocal_add(dl, v.z, k2);
                dlocal_add(dl, v.w, k3);
            }
        }
    } else {
        // per-row scaled f16: one warp a row (widths the ring sums are multiples of 32 float4; a warp's lanes walk
        // the row coalesced and the row max reduces with shuffles)
        const int nwarps = (BLOCKS * THREADS) / 32;
        const int wid = gid / 32;
        const int lane = (int) threadIdx.x & 31;
        float * scales = reinterpret_cast<float *>(reinterpret_cast<__half *>(send) + (size_t) n_rows * n);
        for (int r = wid; r < n_rows; r += nwarps) {
            const float4 * u4 = reinterpret_cast<const float4 *>(upd + (size_t) r * stride);
            float m = 0.0f;
            for (int c = lane; c < n4; c += 32) {
                const float4 v = u4[c];
                m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float scale = m > 0.0f ? m / 32767.0f : 0.0f;
            const float inv = m > 0.0f ? 32767.0f / m : 0.0f;
            if (lane == 0) scales[r] = scale;
            uint2 * dst = reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(send) + (size_t) r * n);
            for (int c = lane; c < n4; c += 32) {
                float4 v = u4[c];
                v.x *= inv;
                v.y *= inv;
                v.z *= inv;
                v.w *= inv;
                const uint2 h = f4_to_half4(v);
                dst[c] = h;
                if (diag != nullptr) {
                    const float4 rk = half4_to_f4(h);
                    dlocal_add(dl, u4[c].x, rk.x * scale);
                    dlocal_add(dl, u4[c].y, rk.y * scale);
                    dlocal_add(dl, u4[c].z, rk.z * scale);
                    dlocal_add(dl, u4[c].w, rk.w * scale);
                }
            }
        }
    }
    if (diag != nullptr) dlocal_flush(dl, diag);
    __syncthreads();
    if (PROF && threadIdx.x == 0) mine[RC_T1] = rc_now();
    if (threadIdx.x == 0) {
        if (BLOCKS == 1) {
            ring_st_release(sig_o, tag);   // covers every store the block made before the barrier
            *tagw = tag;
            if (PROF) {
                t2 = rc_now();
                mine[RC_T2] = t2;
                rec[(size_t) ex * RECSTRIDE + BLOCKS * kPhases] = t2;
            }
        } else {
            // Every block has published: the one that completes the count signals for the whole launch. The fence is
            // per block and before its arrival bump, because a bump orders nothing on its own -- without it the
            // signaller's release would cover only its own block's stores and the peer could read the other blocks'
            // rows before they landed (chonk_ring.cuh's "Thread0" form).
            __threadfence_system();
            const unsigned arrived = atomicAdd(cnt, 1u);
            if (PROF) {
                t2 = rc_now();
                mine[RC_T2] = t2;
            }
            if (arrived == (unsigned) (BLOCKS - 1)) {
                __threadfence_system();
                *cnt = 0u;
                ring_st_release(sig_o, tag);
                *tagw = tag;
                if (PROF) rec[(size_t) ex * RECSTRIDE + BLOCKS * kPhases] = rc_now();
            }
        }
        ring_wait_tag_acquire(sig_i, tag);   // the acquire orders the recv reads below after the peer's tag
        if (PROF) mine[RC_T3] = rc_now();
    }
    __syncthreads();
    if constexpr (MODE == 0) {
        for (int i = gid; i < tot; i += STR) {
            const int r = i / n4;
            const int c = i - r * n4;
            float4 * u4 = reinterpret_cast<float4 *>(upd + (size_t) r * stride);
            const float4 * r4 = reinterpret_cast<const float4 *>(recv + (size_t) r * n);
            const float4 b = __ldcg(r4 + c);
            float4 a = u4[c];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
            u4[c] = a;
        }
    } else if constexpr (MODE == 1 || MODE == 2) {
        for (int i = gid; i < tot; i += STR) {
            const int r = i / n4;
            const int c = i - r * n4;
            float4 * u4 = reinterpret_cast<float4 *>(upd + (size_t) r * stride);
            const uint2 * r2 = reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(recv) +
                                                               (size_t) r * n) + c;
            const uint2 h = __ldcg(r2);
            const float4 b = MODE == 1 ? half4_to_f4(h) : bf16x4_to_f4(h);
            float4 a = u4[c];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
            u4[c] = a;
        }
    } else if constexpr (MODE == 4) {
        const uint2 * harr = reinterpret_cast<const uint2 *>(recv);
        const unsigned * larr = reinterpret_cast<const unsigned *>(reinterpret_cast<const unsigned char *>(recv) +
                                                                   (size_t) 2 * n_rows * n);
        for (int i = gid; i < tot; i += STR) {
            const int r = i / n4;
            const int c = i - r * n4;
            float4 * u4 = reinterpret_cast<float4 *>(upd + (size_t) r * stride);
            const uint2 hh = __ldcg(harr + i);
            const unsigned qw = __ldcg(larr + i);
            float4 b;
            b.x = lo8_dequant(hh.x & 0xffffu, lo8_s8(qw & 0xffu));
            b.y = lo8_dequant(hh.x >> 16, lo8_s8((qw >> 8) & 0xffu));
            b.z = lo8_dequant(hh.y & 0xffffu, lo8_s8((qw >> 16) & 0xffu));
            b.w = lo8_dequant(hh.y >> 16, lo8_s8(qw >> 24));
            float4 a = u4[c];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
            u4[c] = a;
        }
    } else {
        const int nwarps = (BLOCKS * THREADS) / 32;
        const int wid = gid / 32;
        const int lane = (int) threadIdx.x & 31;
        const float * scales = reinterpret_cast<const float *>(reinterpret_cast<const __half *>(recv) +
                                                               (size_t) n_rows * n);
        for (int r = wid; r < n_rows; r += nwarps) {
            float sc = lane == 0 ? __ldcg(scales + r) : 0.0f;
            sc = __shfl_sync(0xffffffffu, sc, 0);
            float4 * u4 = reinterpret_cast<float4 *>(upd + (size_t) r * stride);
            const uint2 * src = reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(recv) +
                                                                (size_t) r * n);
            for (int c = lane; c < n4; c += 32) {
                const unsigned * p = reinterpret_cast<const unsigned *>(src + c);
                const uint2 h = make_uint2(__ldcg(p), __ldcg(p + 1));
                float4 b = half4_to_f4(h);
                b.x *= sc;
                b.y *= sc;
                b.z *= sc;
                b.w *= sc;
                float4 a = u4[c];
                a.x += b.x;
                a.y += b.y;
                a.z += b.z;
                a.w += b.w;
                u4[c] = a;
            }
        }
    }
    if (PROF) {
        __syncthreads();
        if (threadIdx.x == 0) {
            mine[RC_T4] = rc_now();
            rec[(size_t) ex * RECSTRIDE + BLOCKS * kPhases + 1] = (unsigned long long) n;
        }
    }
}

// rows_ring_push's shape and signature, plus an optional per-exchange record buffer (nullptr: no timing at all, and
// the kernel is the untimed instantiation) and optional compressed-partial diagnostics.  CHONK_RING_F16 selects the
// payload width/format (see mode_from_env above), read on the host per call.
inline void push(float * upd, float * send, float * recv, unsigned * sig_out, const volatile unsigned * sig_in,
                 unsigned * cnt, unsigned * tagw, int n_rows, int n, int stride, int blocks, int threads,
                 cudaStream_t st, unsigned long long * rec = nullptr, int ex = 0, RingDiag * diag = nullptr) {
    const int mode = mode_from_env();
#define RING_CHUNK_BT(B, T)                                                                                         \
    if (blocks == (B) && threads == (T)) {                                                                          \
        if (rec != nullptr) {                                                                                       \
            if (mode == RING_F16)                                                                                   \
                k_push<B, T, true, RING_F16><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows,  \
                                                              n, stride, rec, ex, diag);                            \
            else if (mode == RING_BF16)                                                                             \
                k_push<B, T, true, RING_BF16><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, \
                                                               n, stride, rec, ex, diag);                           \
            else if (mode == RING_F16S)                                                                             \
                k_push<B, T, true, RING_F16S><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, \
                                                               n, stride, rec, ex, diag);                           \
            else if (mode == RING_F16LO8)                                                                           \
                k_push<B, T, true, RING_F16LO8><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw,       \
                                                                 n_rows, n, stride, rec, ex, diag);                 \
            else                                                                                                    \
                k_push<B, T, true, RING_F32><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows,  \
                                                              n, stride, rec, ex, diag);                            \
        } else {                                                                                                    \
            if (mode == RING_F16)                                                                                   \
                k_push<B, T, false, RING_F16><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, \
                                                               n, stride, nullptr, 0, diag);                        \
            else if (mode == RING_BF16)                                                                             \
                k_push<B, T, false, RING_BF16><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows,\
                                                                n, stride, nullptr, 0, diag);                       \
            else if (mode == RING_F16S)                                                                             \
                k_push<B, T, false, RING_F16S><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows,\
                                                                n, stride, nullptr, 0, diag);                       \
            else if (mode == RING_F16LO8)                                                                           \
                k_push<B, T, false, RING_F16LO8><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw,      \
                                                                  n_rows, n, stride, nullptr, 0, diag);             \
            else                                                                                                    \
                k_push<B, T, false, RING_F32><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, \
                                                               n, stride, nullptr, 0, diag);                        \
        }                                                                                                           \
        return;                                                                                                     \
    }
    RING_CHUNK_BT(1, 512)
    RING_CHUNK_BT(2, 512)
    RING_CHUNK_BT(4, 512)
    RING_CHUNK_BT(6, 512)
    RING_CHUNK_BT(8, 512)
    RING_CHUNK_BT(12, 512)
    RING_CHUNK_BT(16, 512)
    RING_CHUNK_BT(8, 256)
    RING_CHUNK_BT(12, 256)
    RING_CHUNK_BT(16, 256)
#undef RING_CHUNK_BT
    if (mode == RING_F16)
        k_push<1, 512, false, RING_F16><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n,
                                                           stride, nullptr, 0, diag);
    else if (mode == RING_BF16)
        k_push<1, 512, false, RING_BF16><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows,
                                                             n, stride, nullptr, 0, diag);
    else if (mode == RING_F16S)
        k_push<1, 512, false, RING_F16S><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows,
                                                             n, stride, nullptr, 0, diag);
    else if (mode == RING_F16LO8)
        k_push<1, 512, false, RING_F16LO8><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows,
                                                               n, stride, nullptr, 0, diag);
    else
        k_push<1, 512, false, RING_F32><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n,
                                                            stride, nullptr, 0, diag);
}

// The exchange's launch shape, CHONK_RING_CHUNK="<blocks>x<threads>".  Eight blocks of 512, and the shape is no longer
// worth much: pull's phases are the link read (which every grid of 4 blocks or more saturates: part 0 reads 786 KB in
// 82.4 us at 4, 8 and 16 blocks alike) plus a handshake.  In situ over 10 chunks of 640 tokens (medians of each
// width, us an exchange, tools/chonk_rows_chunk_test.cu's records through CHONK_RING_CHUNK_PROF): 4x512 publishes
// 8.2 / adds 105.5 on the wide sum, 8x512 publishes 5.1 / adds 100.4, 16x512 publishes 3.1 but pays a 68.6 us wait
// for it; the chunk runs 373.8, 372.2 and 371.2 tok/s respectively, i.e. 4 and 8 are the same run and 16 is worse.
inline void shape(int & blocks, int & threads) {
    blocks = 8;
    threads = 512;
    const char * e = std::getenv("CHONK_RING_CHUNK");
    if (e == nullptr || e[0] == '\0') return;
    const int b = std::atoi(e);
    const char * x = std::strchr(e, 'x');
    const int t = x != nullptr ? std::atoi(x + 1) : 512;
    if (b <= 0 || t <= 0 || t > 1024) return;
    blocks = b;
    threads = t;
}

// ---- the overlap ring: the pull exchange, issued where the partial is produced and consumed where it is needed ----
//
// push() is one launch that publishes, waits for the peer and adds: the link read and the card's own compute are
// strictly sequential, and in situ that read is 484 ms of a 2059 ms prefill pass (23.5%), 2.23 GB at 4.6 GB/s.  The
// link has nothing to do with the SMs -- a peer copy is a copy-engine transfer (the isolation floor measured in
// tools/chonk_ring_overlap_test.cu part 0) -- and a sum does not need the peer's rows until the add.  So the exchange
// is split in three:
//
//   publish  compute stream  pack my rows into my slot, and the block that completes the arrival count writes the
//                            tag into the peer's flag (a release store after __threadfence_system, the pair push()
//                            uses).  Local traffic only.
//   fetch    dma stream      one warp spins on MY flag for the tag, then the peer's slot is a cudaMemcpyPeerAsync into
//                            recv, then a done event.  Same pull direction as push(): the peer's rows are read, never
//                            written, which is the only ordering this box makes correct (chonk_ring_dma.cuh's note).
//   consume  compute stream  wait the done event, then upd += recv (__ldcg: the copy engine puts recv's lines in L2
//                            and V100's L1 is not coherent with that, as push() says).
//
// Between publish and consume the compute stream runs whatever the caller has that does not need the peer's rows --
// that is the overlap: the link read happens while the card computes, so the exposed cost is the read's tail beyond
// the caller's independent work instead of the whole read.
//
// Two things this deliberately does not do, both measured on this box (chonk_ring_dma.cuh's header and its tool):
// the tag wait is a *device* spin in a stream kernel, never cuStreamWaitValue32 -- a peer copy queued behind a value
// wait on one stream never completes, and while any stream is parked in one a kernel launch on the other card blocks
// the host -- and the flags are never written by the copy engine, so there is no remote-write ordering window to
// close (CU_STREAM_WAIT_VALUE_FLUSH is unsupported on these V100s).
//
// Tag k uses slot k & 1 and receive buffer k & 3, as ring_dma's does, and the same chain of events protects them: my
// publish for k+2 is behind my consume for k+1, my consume for k+1 waits on the peer's fetch for k+1, and the peer's
// fetch for k+1 is gated by my flag for k+1 -- written after the peer's fetch for k-1 finished reading that slot.  So
// a caller must issue exchange k+1's publish after exchange k's consume, which is the order the row path runs them.

// my rows into my slot, then the tag into the peer's flag.  The last block to arrive signals, after a fence of its
// own (push()'s reasoning: a bump orders nothing, so each block fences before its bump and the signaller fences again
// before the release store).
template <int BLOCKS, int THREADS>
__global__ __launch_bounds__(THREADS) void k_ovl_publish(float * __restrict__ dst, const float * __restrict__ src,
                                                         int rows, int n, int stride, unsigned * __restrict__ sig_out,
                                                         unsigned * __restrict__ cnt, unsigned tag) {
    const int n4 = n / 4;
    const int tot = rows * n4;
    const int str = (int) gridDim.x * THREADS;
    for (int i = (int) (blockIdx.x * THREADS + threadIdx.x); i < tot; i += str) {
        const int r = i / n4;
        const int c = i - r * n4;
        reinterpret_cast<float4 *>(dst + (size_t) r * n)[c] =
            reinterpret_cast<const float4 *>(src + (size_t) r * stride)[c];
    }
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned arrived = atomicAdd(cnt, 1u);
        if (arrived == gridDim.x - 1) {
            __threadfence_system();
            *cnt = 0u;
            ring_st_release(sig_out, tag);
        }
    }
}

// one warp spins on my own flag.  The poll is a plain volatile load with a backoff (ring_wait_tag's loop, whose
// reasoning on the peer's read bandwidth applies here too); one acquire after it orders anything this thread does
// with the peer's payload.  The copy engine's read is ordered by the stream: the kernel completes, then the DMA
// transfer is dispatched, and the peer's release store was after its own __threadfence_system.
__global__ void k_ovl_gate(const volatile unsigned * flag, unsigned tag) {
    if (threadIdx.x == 0) {
        ring_wait_tag(flag, tag);
        (void) ring_ld_acquire(flag);
    }
}

template <int BLOCKS, int THREADS>
__global__ __launch_bounds__(THREADS) void k_ovl_add(float * __restrict__ upd, const float * __restrict__ recv, int rows,
                                                     int n, int stride) {
    const int n4 = n / 4;
    const int tot = rows * n4;
    const int str = (int) gridDim.x * THREADS;
    for (int i = (int) (blockIdx.x * THREADS + threadIdx.x); i < tot; i += str) {
        const int r = i / n4;
        const int c = i - r * n4;
        float4 * u4 = reinterpret_cast<float4 *>(upd + (size_t) r * stride);
        const float4 b = __ldcg(reinterpret_cast<const float4 *>(recv + (size_t) r * n) + c);
        float4 a = u4[c];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        u4[c] = a;
    }
}

inline void ovl_publish_launch(float * dst, const float * src, int rows, int n, int stride, unsigned * sig_out,
                               unsigned * cnt, unsigned tag, int blocks, int threads, cudaStream_t st) {
#define RING_OVL_PT(B, T)                                                                                          \
    if (blocks == (B) && threads == (T)) {                                                                         \
        k_ovl_publish<B, T><<<B, T, 0, st>>>(dst, src, rows, n, stride, sig_out, cnt, tag);                         \
        return;                                                                                                    \
    }
    RING_OVL_PT(1, 512)
    RING_OVL_PT(4, 512)
    RING_OVL_PT(8, 512)
    RING_OVL_PT(12, 512)
    RING_OVL_PT(16, 512)
    RING_OVL_PT(8, 256)
    RING_OVL_PT(16, 256)
#undef RING_OVL_PT
    k_ovl_publish<8, 512><<<8, 512, 0, st>>>(dst, src, rows, n, stride, sig_out, cnt, tag);
}

inline void ovl_add_launch(float * upd, const float * recv, int rows, int n, int stride, int blocks, int threads,
                           cudaStream_t st) {
#define RING_OVL_AT(B, T)                                                                                          \
    if (blocks == (B) && threads == (T)) {                                                                         \
        k_ovl_add<B, T><<<B, T, 0, st>>>(upd, recv, rows, n, stride);                                              \
        return;                                                                                                    \
    }
    RING_OVL_AT(1, 512)
    RING_OVL_AT(4, 512)
    RING_OVL_AT(8, 512)
    RING_OVL_AT(12, 512)
    RING_OVL_AT(16, 512)
    RING_OVL_AT(8, 256)
    RING_OVL_AT(16, 256)
#undef RING_OVL_AT
    k_ovl_add<8, 512><<<8, 512, 0, st>>>(upd, recv, rows, n, stride);
}

// One card's half of the overlap ring: the slots are the row path's own (RowsBuf::ring_send and the peer's through its
// RowsBuf), the flags are its ring_flag pair, and recv is this ring's own [4][cap][n].
struct Pipe {
    int dev = -1;
    int cap = 0;
    int n = 0;
    cudaStream_t dma = nullptr;    // this card's copy-engine stream: the peer read and nothing else
    cudaEvent_t done[4] = {};      // dma -> compute: recv's slot for the tag has its rows
    float * slots = nullptr;       // [2][cap][n] mine
    float * nslots = nullptr;      // [2][cap][n] the peer's
    float * recv = nullptr;        // [4][cap][n] the peer's rows, copied locally
    unsigned * flags = nullptr;    // [2] mine, the peer writes them
    unsigned * nflags = nullptr;   // [2] the peer's, I write them
    unsigned * cnt = nullptr;      // [2] the arrival counters (this card's)
    bool ok = false;
};

inline int pipe_open(Pipe & p, int dev, int cap, int n, float * slots, float * nslots, float * recv, unsigned * flags,
                     unsigned * nflags, unsigned * cnt) {
    p.dev = dev;
    p.cap = cap;
    p.n = n;
    p.slots = slots;
    p.nslots = nslots;
    p.recv = recv;
    p.flags = flags;
    p.nflags = nflags;
    p.cnt = cnt;
    if (p.dma == nullptr) {
        int saved = -1;
        cudaGetDevice(&saved);
        cudaSetDevice(dev);
        const cudaError_t e = cudaStreamCreateWithFlags(&p.dma, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(saved);
            return 1;
        }
        for (int s = 0; s < 4; ++s) {
            if (cudaEventCreateWithFlags(&p.done[s], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(saved);
                return 1;
            }
        }
        cudaSetDevice(saved);
    }
    p.ok = true;
    return 0;
}

inline void pipe_close(Pipe & p) {
    if (p.dma == nullptr) return;
    int saved = -1;
    cudaGetDevice(&saved);
    cudaSetDevice(p.dev);
    for (int s = 0; s < 4; ++s) cudaEventDestroy(p.done[s]);
    cudaStreamDestroy(p.dma);
    cudaSetDevice(saved);
    p.dma = nullptr;
    p.ok = false;
}

// The slots are indexed by fixed cap * n strides, not rows * width: the row path alternates widths (3072 and 768), and
// a narrow exchange's slot would otherwise land inside a wide exchange's slot at another index (a 768-wide slot is a
// quarter of a 3072-wide one), so the tag chain that protects slot k against k+2 / k+4 would not cover it.
// on the compute stream: my rows into my slot, the tag into the peer's flag
inline void pipe_publish(Pipe & p, float * upd, int rows, int width, int stride, unsigned tag, cudaStream_t compute,
                         int blocks, int threads) {
    if (rows <= 0 || width <= 0) return;
    const unsigned slot = tag & 1u;
    ovl_publish_launch(p.slots + (size_t) slot * (size_t) p.cap * (size_t) p.n, upd, rows, width, stride,
                       p.nflags + slot, p.cnt + slot, tag, blocks, threads, compute);
}

// on the dma stream: wait for the peer's tag, copy its slot into recv, record the done event
inline int pipe_fetch(Pipe & p, int rows, int width, unsigned tag) {
    if (!p.ok) return 1;
    if (rows <= 0 || width <= 0) return 0;
    if (rows > p.cap || width > p.n) return 1;
    const unsigned slot = tag & 1u, rs = tag & 3u;
    const size_t sstride = (size_t) p.cap * (size_t) p.n;
    k_ovl_gate<<<1, 32, 0, p.dma>>>(p.flags + slot, tag);
    if (cudaMemcpyPeerAsync(p.recv + (size_t) rs * sstride, p.dev, p.nslots + (size_t) slot * sstride, 1 - p.dev,
                            (size_t) rows * (size_t) width * sizeof(float), p.dma) != cudaSuccess) {
        cudaGetLastError();
        return 2;
    }
    if (cudaEventRecord(p.done[rs], p.dma) != cudaSuccess) {
        cudaGetLastError();
        return 3;
    }
    return 0;
}

// on the compute stream: wait for the fetch's done event (the peer's rows are in recv)
inline int pipe_wait(Pipe & p, unsigned tag, cudaStream_t compute) {
    if (!p.ok) return 1;
    const unsigned rs = tag & 3u;
    if (cudaStreamWaitEvent(compute, p.done[rs], 0) != cudaSuccess) {
        cudaGetLastError();
        return 4;
    }
    return 0;
}

// on the compute stream: add the fetched rows into upd (pipe_wait must have run for this tag)
inline int pipe_add(Pipe & p, float * upd, int rows, int width, int stride, unsigned tag, cudaStream_t compute,
                    int blocks, int threads) {
    if (rows <= 0 || width <= 0) return 0;
    const unsigned rs = tag & 3u;
    ovl_add_launch(upd, p.recv + (size_t) rs * (size_t) p.cap * (size_t) p.n, rows, width, stride, blocks, threads,
                   compute);
    return 0;
}

// the two in order
inline int pipe_consume(Pipe & p, float * upd, int rows, int width, int stride, unsigned tag, cudaStream_t compute,
                        int blocks, int threads) {
    if (!p.ok) return 1;
    if (rows <= 0 || width <= 0) return 0;
    const int e = pipe_wait(p, tag, compute);
    if (e != 0) return e;
    return pipe_add(p, upd, rows, width, stride, tag, compute, blocks, threads);
}

// publish, fetch, consume in order: what a caller with no independent work between them runs
inline int pipe_exchange(Pipe & p, float * upd, int rows, int width, int stride, unsigned tag, cudaStream_t compute,
                         int blocks, int threads) {
    pipe_publish(p, upd, rows, width, stride, tag, compute, blocks, threads);
    const int e = pipe_fetch(p, rows, width, tag);
    if (e != 0) return e;
    return pipe_consume(p, upd, rows, width, stride, tag, compute, blocks, threads);
}

// ---- the host side of the timing ------------------------------------------------------------------------------
//
// One buffer a card, one record an exchange.  With CHONK_RING_CHUNK_PROF unset nothing is allocated and every push()
// call takes the untimed kernel; set, a chunk's records are printed at its end (prof.finish()).
//
// The dump is per phase, median and max over the exchanges, for each card: the median is a typical exchange, the max
// the most imbalanced one.  The phases are derived from the absolute stamps, so no phase is a sum of another:
//
//   publish  t1 - t0        the payload out of upd into the slot (pull: a local store; push: stores across the link)
//   signal   t2 - t1        the fence and the arrival bump (the fence waits for the payload to be system-visible)
//   tag      t_tag - max t2 the signaller's second fence and its release store, for the launch
//   wait     t3 - t2        the spin for the peer's tag in our own L2: on the card that finished its stage first this
//                           is the whole rendezvous -- the peer's remaining work plus its publish
//   add      t4 - t3        the payload read (pull: across the link, __ldcg) and the in-place float add
//   span     max t4 - min t0 the launch's own duration; compare it with the medians' sum to see the pipeline

struct Prof {
    bool on = false;
    int blocks = 0;
    int cap = 0;
    int stride = 0;
    unsigned long long * d[16] = {};
    int n[16] = {};

    // The per-device cursor: the caller asks for the record buffer and this exchange's index before its launch and
    // gets nullptr once the buffer is full (the run then continues untimed rather than wrapping onto old records).
    unsigned long long * rec(int dev) {
        if (!on || dev < 0 || dev >= 16 || n[dev] >= cap) return nullptr;
        return d[dev];
    }
    int next(int dev) { return n[dev]++; }

    void init(int dev, int blk, int max_ex) {
        if (!on || dev < 0 || dev >= 16) return;
        blocks = blk;
        cap = max_ex;
        stride = blk * kPhases + 2;
        // room for the widest grid the dispatcher has, so a shape change between runs never reallocates
        const size_t bytes = (size_t) cap * (32 * kPhases + 2) * sizeof(unsigned long long);
        if (d[dev] == nullptr) {
            if (cudaMalloc((void **) &d[dev], bytes) != cudaSuccess) {
                cudaGetLastError();
                on = false;
                return;
            }
        }
        n[dev] = 0;
        cudaMemset(d[dev], 0, bytes);
    }

    static double pct(std::vector<double> & v, double q) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t i = (size_t) (q * (double) (v.size() - 1));
        return v[i];
    }

    void dump(int dev, const char * label) {
        if (!on || dev < 0 || dev >= 16 || d[dev] == nullptr) return;
        const int ex = n[dev];
        if (ex <= 0) return;
        std::vector<unsigned long long> h((size_t) ex * stride);
        if (cudaMemcpy(h.data(), d[dev], (size_t) ex * stride * sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        // The chunk runs two shapes of exchange: the N-wide one (the mixer's and the FFN's partials, 3072 floats a
        // row, 786 KB a card) and the MoE's 768-wide latent one (196 KB).  They are 100 exchanges a chunk between
        // them and cost different amounts, so the two are reported apart under one header line a width class.
        std::vector<int> widths;
        for (int e = 0; e < ex; ++e) {
            const int w = (int) h[(size_t) e * stride + blocks * kPhases + 1];
            if (w > 0 && std::find(widths.begin(), widths.end(), w) == widths.end()) widths.push_back(w);
        }
        std::sort(widths.begin(), widths.end());
        std::printf("ring-chunk %s dev %d: %d exchanges, us\n", label, dev, ex);
        for (int width : widths) {
            std::vector<double> pub, sig, tag, wait, add, span;
            for (int e = 0; e < ex; ++e) {
                const unsigned long long * r = h.data() + (size_t) e * stride;
                if ((int) r[blocks * kPhases + 1] != width) continue;
                unsigned long long t0min = ~0ull, t4max = 0, t2max = 0;
                double wp = 0, ws = 0, ww = 0, wa = 0;
                for (int b = 0; b < blocks; ++b) {
                    const unsigned long long * q = r + b * kPhases;
                    t0min = std::min(t0min, q[RC_T0]);
                    t4max = std::max(t4max, q[RC_T4]);
                    t2max = std::max(t2max, q[RC_T2]);
                    wp = std::max(wp, (double) (q[RC_T1] - q[RC_T0]));
                    ws = std::max(ws, (double) (q[RC_T2] - q[RC_T1]));
                    ww = std::max(ww, (double) (q[RC_T3] - q[RC_T2]));
                    wa = std::max(wa, (double) (q[RC_T4] - q[RC_T3]));
                }
                pub.push_back(wp / 1000.0);
                sig.push_back(ws / 1000.0);
                tag.push_back(((double) r[blocks * kPhases] - (double) t2max) / 1000.0);
                wait.push_back(ww / 1000.0);
                add.push_back(wa / 1000.0);
                span.push_back(((double) t4max - (double) t0min) / 1000.0);
            }
            if (pub.empty()) continue;
            std::printf("  width %d, %d exchanges: publish %.1f  signal %.1f  tag %.1f  wait %.1f  add %.1f  span %.1f"
                        " (median); span p90 %.1f max %.1f\n",
                        width, (int) pub.size(), pct(pub, 0.5), pct(sig, 0.5), pct(tag, 0.5), pct(wait, 0.5),
                        pct(add, 0.5), pct(span, 0.5), pct(span, 0.9), pct(span, 1.0));
        }
        std::fflush(stdout);
    }

    void finish(const char * label) {
        if (!on) return;
        int saved = 0;
        cudaGetDevice(&saved);
        for (int dev = 0; dev < 16; ++dev) {
            if (d[dev] == nullptr) continue;
            cudaSetDevice(dev);
            dump(dev, label);
            cudaFree(d[dev]);
            d[dev] = nullptr;
            n[dev] = 0;
        }
        cudaSetDevice(saved);
        on = false;
    }
};

}  // namespace ring_chunk
}  // namespace fnx::chonk
