// Nano's sums across the cards: s27_ring3.cuh's ring (three fp16 values and a 16-bit tag a word), over rows of a width
// each call names (at most NANO_RW): the mixer's partial with the routed latent's beside it (N + LAT), or N. The
// buffers are sized for NANO_RW; a call's chunks follow its own width, the same on every card.
#pragma once

#include <cuda_fp16.h>

#include "kernels.hpp"
#include "model.hpp"
#include "nano_kernels.hpp"
#include "s27_ring3.cuh"

namespace fnx {

constexpr int NANO_RW = N + LAT;
constexpr int NR_NT = (NANO_RW + 2) / 3;
constexpr int NR_CH = NR_NT / NCARD + 1;
constexpr int NR_BLOCKS = 40;
#ifdef FNX_WINDOW_RING
// Only verification and drafting use this ring. A warp stays in one token and
// every hop uses the same thread for a triple, including the final local store.
constexpr int NR_PITCH = (NR_CH + 31) / 32 * 32;
static_assert(NCARD == 3 && NR_BLOCKS * 256 >= MAXT * NR_PITCH && N % 3 == 0 && NANO_RW % 3 == 0);
constexpr size_t NR_IN_SET = (size_t) R3_STEPS * MAXT * NR_PITCH;
constexpr size_t NR_AG_SET = (size_t) MAXT * NCARD * NR_PITCH;
static constexpr size_t nr_in_words() { return 2 * NR_IN_SET; }
static constexpr size_t nr_ag_words() { return 2 * NR_AG_SET; }

static __global__ void __launch_bounds__(256) k_nano_ring(R3 r, float* x, int width, int stride, int T, const unsigned* tagp, int call) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, t = tid / NR_PITCH, i = tid % NR_PITCH;
    if (t >= T) return;
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, nt = width / 3;
    const size_t in = (tag & 1u) * NR_IN_SET + t * NR_PITCH + i;
    const size_t ag = (tag & 1u) * NR_AG_SET + t * NCARD * NR_PITCH + i;
    constexpr int hop = MAXT * NR_PITCH;
    float* row = x + (size_t) t * stride;
    auto begin = [&](int part) { return part * nt / NCARD; };
    auto valid = [&](int part) { return i < begin(part + 1) - begin(part); };
    auto index = [&](int part) { return 3 * (begin(part) + i); };

    // Start our partition and forward the preceding card's partial sum.
    if (valid(g)) {
        const int j = index(g);
        r3_put(r.next_in + in, row[j], row[j + 1], row[j + 2], tag, r.err);
    }
    const int middle = (g + 2) % NCARD;
    if (valid(middle)) {
        const int j = index(middle);
        const float3 a = r3_take(r.in + in, tag, r.err);
        r3_put(r.next_in + in + hop, a.x + row[j], a.y + row[j + 1], a.z + row[j + 2], tag, r.err);
    }
    // Each of the three inputs is dead before its own thread writes the result.
    // Round the local share just as if it had traveled in a tagged word.
    const int last = (g + 1) % NCARD;
    if (valid(last)) {
        const int j = index(last);
        const float3 a = r3_take(r.in + in + hop, tag, r.err);
        const float u = a.x + row[j], v = a.y + row[j + 1], w = a.z + row[j + 2];
        r3_put(r.next_ag + ag + last * NR_PITCH, u, v, w, tag, r.err);
        row[j] = __half2float(__float2half_rn(u));
        row[j + 1] = __half2float(__float2half_rn(v));
        row[j + 2] = __half2float(__float2half_rn(w));
    }
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int part = step ? middle : g;
        if (!valid(part)) continue;
        const int j = index(part);
        const size_t slot = ag + part * NR_PITCH;
        const float3 v = r3_take(r.ag + slot, tag, r.err);
        if (!step) r3_put(r.next_ag + slot, v.x, v.y, v.z, tag, r.err);
        row[j] = v.x;
        row[j + 1] = v.y;
        row[j + 2] = v.z;
    }
}
#elif FNX_NCARD == 2
// Two cards: a sum is one exchange, not the ring's two hops (reduce, then spread). Each card
// sends its whole partial to the other card's `in` buffer and reads the other's from its own;
// both add the two partials as fp16, so they store the same bits: each picks the experts it computes from its own copy.
static_assert(N % 3 == 0 && NANO_RW % 3 == 0);
constexpr size_t NR_SET = (size_t) MAXT * NR_NT;
static constexpr size_t nr_in_words() { return 2 * NR_SET; }
static constexpr size_t nr_ag_words() { return 2 * NR_SET; }   // unused by this ring

static __global__ void __launch_bounds__(256) k_nano_ring(R3 r, float* x, int width, int stride, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, nt = (width + 2) / 3;
    const size_t set = (size_t) (tag & 1u) * NR_SET;
    unsigned long long* out = r.next_in + set;   // the other card's in
    const unsigned long long* in = r.in + set;   // the other card's partial arrives here
    for (int e = tid; e < T * nt; e += n) {
        const int t = e / nt, i = e % nt, j = 3 * i;
        float* row = x + (size_t) t * stride;
        const float a = __half2float(__float2half_rn(row[j])), b = __half2float(__float2half_rn(row[j + 1])),
                    c = __half2float(__float2half_rn(row[j + 2]));
        r3_put(out + (size_t) t * NR_NT + i, a, b, c, tag, r.err);
        const float3 v = r3_take(in + (size_t) t * NR_NT + i, tag, r.err);
        const float ua = v.x + a, ub = v.y + b, uc = v.z + c;
        if (!(fabsf(ua) <= RING_MAX && fabsf(ub) <= RING_MAX && fabsf(uc) <= RING_MAX)) atomicOr(r.err, 2u);
        row[j] = __half2float(__float2half_rn(ua));
        row[j + 1] = __half2float(__float2half_rn(ub));
        row[j + 2] = __half2float(__float2half_rn(uc));
    }
}

// The same exchange by peer reads: each card stores its own partial into its `in` buffer and reads the other
// card's from `next_in`. On some Intel root complexes SM stores into a peer's BAR1 run far below the link's
// bandwidth while peer reads stay at it (docs/config.md), so a wide window's exchange (lookup drafts: 16 rows,
// 160 KiB) is several times cheaper pulled than pushed. The value and its tag share one word, so the receiver
// seeing the tag sees the value: no separate flag or fence is needed, as in the push kernel.
static __global__ void __launch_bounds__(256) k_nano_ring_pull(R3 r, float* x, int width, int stride, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, nt = (width + 2) / 3;
    const size_t set = (size_t) (tag & 1u) * NR_SET;
    unsigned long long* own = r.in + set;              // this card's partial
    const unsigned long long* peer = r.next_in + set;  // the other card's partial
    for (int e = tid; e < T * nt; e += n) {
        const int t = e / nt, i = e % nt, j = 3 * i;
        float* row = x + (size_t) t * stride;
        const float a = __half2float(__float2half_rn(row[j])), b = __half2float(__float2half_rn(row[j + 1])),
                    c = __half2float(__float2half_rn(row[j + 2]));
        r3_put(own + (size_t) t * NR_NT + i, a, b, c, tag, r.err);
        const float3 v = r3_take(peer + (size_t) t * NR_NT + i, tag, r.err);
        const float ua = v.x + a, ub = v.y + b, uc = v.z + c;
        if (!(fabsf(ua) <= RING_MAX && fabsf(ub) <= RING_MAX && fabsf(uc) <= RING_MAX)) atomicOr(r.err, 2u);
        row[j] = __half2float(__float2half_rn(ua));
        row[j + 1] = __half2float(__float2half_rn(ub));
        row[j + 2] = __half2float(__float2half_rn(uc));
    }
}
#else
// rows of a call: a prompt chunk's at most
static inline size_t nr_in_words() { return (size_t) 2 * R3_STEPS * NANO_PFR * NR_CH; }
static inline size_t nr_ag_words() { return (size_t) 2 * NANO_PFR * NR_NT; }

// x: T rows of `width` values at row stride `stride`; every card ends with the sum in place
static __global__ void __launch_bounds__(256) k_nano_ring(R3 r, float* x, int width, int stride, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, g = r.card, set = tag & 1;
    const int nt = (width + 2) / 3;
    auto lo_of = [&](int k) { return k * nt / NCARD; };
    auto xv = [&](int t, int i) { return i < width ? x[(size_t) t * stride + i] : 0.f; };
    const size_t in_set = (size_t) R3_STEPS * NANO_PFR * NR_CH, ag_set = (size_t) NANO_PFR * NR_NT;
    unsigned long long* in = r.in + set * in_set;
    unsigned long long* nin = r.next_in + set * in_set;
    unsigned long long* ag = r.ag + set * ag_set;
    unsigned long long* nag = r.next_ag + set * ag_set;
    auto slot = [&](unsigned long long* b, int s, int t, int i) { return b + ((size_t) s * NANO_PFR + t) * NR_CH + i; };
    {
        const int lo = lo_of(g), len = lo_of(g + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, j = 3 * (lo + e % len);
            r3_put(slot(nin, 0, t, e % len), xv(t, j), xv(t, j + 1), xv(t, j + 2), tag, r.err);
        }
    }
#pragma unroll
    for (int s = 1; s < R3_STEPS; ++s) {
        const int c = (g + NCARD - s) % NCARD, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, s - 1, t, i), tag, r.err);
            r3_put(slot(nin, s, t, i), a.x + xv(t, j), a.y + xv(t, j + 1), a.z + xv(t, j + 2), tag, r.err);
        }
    }
    {
        const int c = (g + 1) % NCARD, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, R3_STEPS - 1, t, i), tag, r.err);
            const float v0 = a.x + xv(t, j), v1 = a.y + xv(t, j + 1), v2 = a.z + xv(t, j + 2);
            r3_put(ag + (size_t) t * NR_NT + lo + i, v0, v1, v2, tag, r.err);
            r3_put(nag + (size_t) t * NR_NT + lo + i, v0, v1, v2, tag, r.err);
        }
    }
#pragma unroll
    for (int f = 1; f < R3_STEPS; ++f) {
        const int c = (g + NCARD - f + 1) % NCARD, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float3 v = r3_take(ag + (size_t) t * NR_NT + lo + i, tag, r.err);
            r3_put(nag + (size_t) t * NR_NT + lo + i, v.x, v.y, v.z, tag, r.err);
        }
    }
    for (int e = tid; e < T * nt; e += n) {
        const int t = e / nt, j = 3 * (e % nt);
        const float3 v = r3_take(ag + (size_t) t * NR_NT + e % nt, tag, r.err);
        float* row = x + (size_t) t * stride;
        row[j] = v.x;
        if (j + 1 < width) row[j + 1] = v.y;
        if (j + 2 < width) row[j + 2] = v.z;
    }
}

#endif

}  // namespace fnx
