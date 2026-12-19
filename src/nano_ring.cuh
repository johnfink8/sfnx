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
// rows of a call: a prompt chunk's at most
inline size_t nr_in_words() { return (size_t) 2 * R3_STEPS * NANO_PFR * NR_CH; }
inline size_t nr_ag_words() { return (size_t) 2 * NANO_PFR * NR_NT; }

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

}  // namespace fnx
