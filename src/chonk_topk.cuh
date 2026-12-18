// NemoChonk's sampler on the devices: the vocabulary's CHONK_TOPK_N highest logits per card (src/topk.cuh's radix
// select, reused here with its penalty list empty), those lists merged into the global top CHONK_TOPK_N on card 0, so
// a token costs 512 B of D2H instead of the whole vocabulary and a host partial_sort of 262144 (0.6-1.3 ms).
//
// The draw is src/session.cpp's make_dist/draw (lines 40-134), over the candidates exactly as the engine's sampler
// takes them: the nucleus over untempered probabilities when top_p < 1, min_p, top_k (0, or above the candidate count:
// no cut), then temperature on what is kept, and the inverse CDF at u in [0, 1) from the caller's seeded stream.
// temp <= 0 is greedy: the first candidate, which is the highest logit and, among equals, the lowest token id (the
// host's max_element rule).
//
// The candidate order is logit descending, token ascending, so the merged list is the one a host sort of the whole
// vocabulary by that order gives, and a draw over it is the same token as the host sampler's.
//
// One block per chunk, not per card: topk.cuh's radix select is serial over the logits it is given (four passes walking
// them a warp at a time), and one block over a card's 131072 of them takes 0.24 ms. 16 KB a block, so a card is a few
// blocks whose lists the merge folds together; every candidate the global top 64 can hold is in one of them, ties
// included (see chonk_topk_card).
//
// Host compilable? No: this header is device code (chonk_forward.hpp stays free of it).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace fnx::chonk {
constexpr int CHONK_TOPK_N = 64;   // the candidates kept per list, and in all (src/kernels.hpp's TOPK_N)
}

// topk.cuh writes exactly TOPK_N candidates; this sampler wants the 64 the engine's head kernel returns. The macro is
// how that header is told the count, and it is not left defined for anything else in the translation unit.
#define TOPK_N fnx::chonk::CHONK_TOPK_N
#include "topk.cuh"
#undef TOPK_N

namespace fnx::chonk {

constexpr int CHONK_TOPK_CHUNK = 16384;   // logits one block selects from
// The merge's sort network: a candidate list is CHONK_TOPK_N long, so this many lists at once; the chunk count a card
// gets is cut to fit it (chonk_topk_chunks).
constexpr int CHONK_TOPK_MERGE_CAP = 1024;
constexpr int CHONK_TOPK_MAX_CHUNKS = 8;   // per card, whatever the card count
constexpr unsigned CHONK_TOPK_ERR_NONFINITE = 16u;   // topk.cuh's bit: a logit was NaN or inf

// How many blocks one card's n logits are cut into: 16 KB each, and no more than the merge's network holds with the
// cards' lists together (so a card's staging is CHONK_TOPK_MAX_CHUNKS lists and the merge's is the sum of the cards').
inline int chonk_topk_chunks(int n, int ncard) {
    int cap = CHONK_TOPK_MERGE_CAP / (CHONK_TOPK_N * (ncard < 1 ? 1 : ncard));
    if (cap > CHONK_TOPK_MAX_CHUNKS) cap = CHONK_TOPK_MAX_CHUNKS;
    if (cap < 1) cap = 1;
    int c = n / CHONK_TOPK_CHUNK;
    if (c < 1) c = 1;
    if (c > cap) c = cap;
    return c;
}

// tk_key's inverse: the float a candidate's key was made from
__device__ __forceinline__ float chonk_tk_val(unsigned key) {
    const unsigned u = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
    return __uint_as_float(u);
}

// The lists (contiguous, CHONK_TOPK_N each, on one device) as the global top CHONK_TOPK_N: one key per candidate,
// (logit, id) as an order-preserving 64-bit value, through the same descending bitonic network topk.cuh sorts with.
// Ties at the cut keep the lowest ids, so the answer depends on no list's order or on how the cards were cut.
__global__ __launch_bounds__(1024) void k_topk_merge(const float* __restrict__ v, const int* __restrict__ i,
                                                     int nlists, float* __restrict__ out_v, int* __restrict__ out_i) {
    __shared__ unsigned long long cand[CHONK_TOPK_MERGE_CAP];
    const int tid = (int) threadIdx.x, total = nlists * CHONK_TOPK_N;
    for (int t = tid; t < CHONK_TOPK_MERGE_CAP; t += 1024) cand[t] = 0ull;
    __syncthreads();
    for (int t = tid; t < total; t += 1024) {
        const unsigned k = tk_key(v[t]);
        cand[t] = ((unsigned long long) k << 32) | (0xffffffffu - (unsigned) i[t]);
    }
    __syncthreads();
    for (int size = 2; size <= CHONK_TOPK_MERGE_CAP; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < CHONK_TOPK_MERGE_CAP) {
                const int o = tid ^ stride;
                if (o > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = cand[tid], b = cand[o];
                    if (desc ? a < b : a > b) {
                        cand[tid] = b;
                        cand[o] = a;
                    }
                }
            }
            __syncthreads();
        }
    if (tid < CHONK_TOPK_N) {
        const unsigned long long c = cand[tid];
        out_v[tid] = chonk_tk_val((unsigned) (c >> 32));
        out_i[tid] = (int) (0xffffffffu - (unsigned) c);
    }
}

// topk.cuh's rows are one vocabulary on every block, so the ids it writes are local to the chunk a block was given;
// block r's list is that chunk's, r * cl further into the slice.
__global__ void k_topk_chunk_ids(int* __restrict__ i, int lists, int cl) {
    for (int t = (int) threadIdx.x; t < lists * CHONK_TOPK_N; t += (int) blockDim.x) i[t] += (t / CHONK_TOPK_N) * cl;
}

namespace detail {

// topk.cuh's kernel takes the row's penalty list and reads pen_par[0..2] and pen_n[0] before the list can be empty, so
// an empty list is a few zero ints and zero floats per device: made once and kept for the life of the process (48 B,
// and freeing it after a launch would drain the device).
inline cudaError_t topk_empty_penalties(int dev, const int** zi, const float** zf) {
    static int* ibuf[16] = {};
    static float* fbuf[16] = {};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    if (ibuf[dev] == nullptr) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaError_t e = cudaSetDevice(dev);
        if (e == cudaSuccess) {
            e = cudaMalloc((void**) &ibuf[dev], 4 * sizeof(int));
            if (e == cudaSuccess) e = cudaMemset(ibuf[dev], 0, 4 * sizeof(int));
        }
        if (e == cudaSuccess) {
            e = cudaMalloc((void**) &fbuf[dev], 4 * sizeof(float));
            if (e == cudaSuccess) e = cudaMemset(fbuf[dev], 0, 4 * sizeof(float));
        }
        const cudaError_t back = cudaSetDevice(prev);
        if (e != cudaSuccess) {
            if (ibuf[dev] != nullptr) cudaFree(ibuf[dev]);
            if (fbuf[dev] != nullptr) cudaFree(fbuf[dev]);
            ibuf[dev] = nullptr;
            fbuf[dev] = nullptr;
            return e;
        }
        if (back != cudaSuccess) return back;
    }
    *zi = ibuf[dev];
    *zf = fbuf[dev];
    return cudaSuccess;
}

}  // namespace detail

// One card's slice: the highest CHONK_TOPK_N of logits[0..n) (a row of token ids v0 + row) as nchunk lists of
// CHONK_TOPK_N in v/i, ordered logit descending and id ascending. The chunks partition the slice in order: the even
// ones, then the last taking what the split leaves over (when nchunk is 1, all of it), so the merge's union holds every
// candidate the global top CHONK_TOPK_N can have -- a chunk's own list keeps enough of a value that ties at the cut
// never drop one.
// A non-finite logit sets err bit CHONK_TOPK_ERR_NONFINITE; err is cleared first, so it describes this call alone.
inline cudaError_t chonk_topk_card(float* logits, int n, int v0, int nchunk, float* v, int* i, unsigned* err,
                                   cudaStream_t st) {
    if (n < CHONK_TOPK_N || nchunk < 1 || nchunk > CHONK_TOPK_MAX_CHUNKS) return cudaErrorInvalidValue;
    int dev = 0;
    cudaGetDevice(&dev);
    const int* zi = nullptr;
    const float* zf = nullptr;
    cudaError_t e = detail::topk_empty_penalties(dev, &zi, &zf);
    if (e != cudaSuccess) return e;
    if ((e = cudaMemsetAsync(err, 0, sizeof(unsigned), st)) != cudaSuccess) return e;
    const int cl = n / nchunk, rest = n - cl * nchunk;
    int even = nchunk;   // the blocks the grid launch covers (their ids are chunk-local until the fixup)
    if (rest == 0) {   // the slice splits evenly: one launch, block r on [r*cl, (r+1)*cl) by the kernel's row stride
        k_topk_rows<<<nchunk, TOPK_THREADS, 0, st>>>(logits, cl, v0, zi, zi, zi, 0, zf, v, i, err);
    } else {
        if (nchunk > 1) {
            k_topk_rows<<<nchunk - 1, TOPK_THREADS, 0, st>>>(logits, cl, v0, zi, zi, zi, 0, zf, v, i, err);
        }
        even = nchunk - 1;
        const int tail = n - even * cl;   // the last chunk takes what the split leaves over
        k_topk_rows<<<1, TOPK_THREADS, 0, st>>>(logits + even * cl, tail, v0 + even * cl, zi, zi, zi, 0, zf,
                                                v + even * CHONK_TOPK_N, i + even * CHONK_TOPK_N, err);
    }
    if (even > 1) k_topk_chunk_ids<<<1, 1024, 0, st>>>(i, even, cl);
    return cudaGetLastError();
}

// The global top CHONK_TOPK_N from the lists: v/i hold `nlists * CHONK_TOPK_N` candidates, contiguous, on the device st
// runs on; out_v/out_i get CHONK_TOPK_N. `st` must have seen the lists (a peer or host copy into the staging).
inline cudaError_t chonk_topk_merge(const float* v, const int* i, int nlists, float* out_v, int* out_i,
                                    cudaStream_t st) {
    if (nlists < 1 || nlists * CHONK_TOPK_N > CHONK_TOPK_MERGE_CAP) return cudaErrorInvalidValue;
    k_topk_merge<<<1, 1024, 0, st>>>(v, i, nlists, out_v, out_i);
    return cudaGetLastError();
}

// src/session.cpp's make_dist + draw over n candidates ordered (logit descending, id ascending): the nucleus over
// untempered probabilities, min_p, top_k (0, or above n: no cut), temperature, and the draw of u in [0, 1). temp <= 0
// returns the first candidate: the argmax, the lowest id among equals. Arithmetic as that sampler writes it, in double.
inline int chonk_sample(const float* v, const int* ids, int n, float temp, float top_p, int top_k, float min_p,
                        double u) {
    if (n <= 0) return -1;
    if (!(temp > 0.f)) return ids[0];
    const int k = (top_k <= 0 || top_k > n) ? n : top_k;
    int keep = k;
    const double mx = v[0];
    if (top_p < 1.f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) v[i] - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) v[i] - mx) / sum;
            if (cum >= (double) top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (min_p > 0.f) {
        const float thresh = v[0] + std::log(min_p);
        for (int i = 1; i < keep; ++i)
            if (v[i] < thresh) {
                keep = i;
                break;
            }
    }
    std::vector<double> p((size_t) keep);
    const double inv_t = 1.0 / (double) temp, smx = (double) v[0] * inv_t;
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        p[(size_t) i] = std::exp((double) v[i] * inv_t - smx);
        sum += p[(size_t) i];
    }
    for (double& x : p) x /= sum;
    double cum = 0.0;
    for (int i = 0; i < keep; ++i) {
        cum += p[(size_t) i];
        if (u < cum) return ids[i];
    }
    return ids[keep - 1];
}

}  // namespace fnx::chonk
