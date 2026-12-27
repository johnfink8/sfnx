#define EXPERTS 512
#define PICKS 10
// the chunk cap the object is built for: 2,560 on two cards (NANO_PFR), 2,048 on three; the kernel's
// tiles and job ranges are dynamic in rows
#define MAX_ROWS 2560
#define ENTRY route_512_10_2048_512_1
#define TILE 512
#define WARPS 1
// Input order is token, then top-k slot. Keep that order within each expert
// so the same rows share a matrix multiply even when GPU blocks run out of order.
#include "expert_job.hpp"
#include <cuda_runtime.h>

namespace {
using namespace fnx;
constexpr int E = EXPERTS, K = PICKS;
constexpr int threads = (E + 31) / 32 * 32;
constexpr unsigned full = 0xffffffffu;

__global__ void histogram(const int* ids, int n, int* counts, int span) {
    __shared__ int bins[E];
    for (int e = threadIdx.x; e < E; e += blockDim.x) bins[e] = 0;
    __syncthreads();
    const int start = blockIdx.x * span;
    for (int i = start + threadIdx.x; i < min(n, start + span); i += blockDim.x) atomicAdd(bins + ids[i], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) counts[blockIdx.x * E + e] = bins[e];
}

// The list scratch holds one histogram per tile. Convert counts to pick
// offsets within an expert, then scan job counts across experts.
__global__ void prefix(int* counts, int tiles, unsigned* ranges, int* jobs) {
    __shared__ int sums[threads / 32];
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    int total = 0;
    if (e < E) {
        for (int t = 0; t < tiles; ++t) {
            int& bin = counts[t * E + e];
            int count = bin;
            bin = total;
            total += count;
        }
    }
    int own = (total + PF_JOB - 1) / PF_JOB, end = own;
    for (int d = 1; d < 32; d *= 2) {
        int prev = __shfl_up_sync(full, end, d);
        if (lane >= d) end += prev;
    }
    if (lane == 31) sums[warp] = end;
    __syncthreads();
    if (e == 0) {
        int base = 0;
        for (int i = 0; i < threads / 32; ++i) {
            int count = sums[i];
            sums[i] = base;
            base += count;
        }
        jobs[0] = jobs[1] = base;
    }
    __syncthreads();
    // Both fields are bounded by the number of picks.
    if (e < E) ranges[e] = (unsigned(total) << 16) | (sums[warp] + end - own);
}

__device__ void emit(int i, int e, int rank, unsigned range, BigJob* up, BigJob* down) {
    int j = (range & 65535) + rank / PF_JOB, r = rank % PF_JOB;
    if (!r) {
        up[j].w = down[j].w = e;
        up[j].n = down[j].n = min(PF_JOB, int(range >> 16) - rank);
    }
    up[j].y[r] = i / K;
    down[j].y[r] = up[j].out[r] = down[j].out[r] = i;
}

#if TILE
// One warp owns a contiguous tile. Matching lanes take consecutive slots.
// The first lane advances the cursor for the next group of 32 picks.
__global__ void scatter(const int* ids, int n, const int* offsets, int span, const unsigned* ranges, BigJob* up, BigJob* down) {
    __shared__ int cursor[E];
    const int lane = threadIdx.x;
    for (int e = lane; e < E; e += 32) cursor[e] = offsets ? offsets[blockIdx.x * E + e] : 0;
    const int start = blockIdx.x * span;
    for (int group = start; group < min(n, start + span); group += 32) {
        const int i = group + lane;
        int e = i < min(n, start + span) ? ids[i] : -1;
        unsigned peers = __match_any_sync(full, e);
        __syncwarp();
        int base = e >= 0 ? cursor[e] : 0;
        __syncwarp();
        if (e >= 0) {
            int earlier = __popc(peers & ((1u << lane) - 1));
            if (!earlier) cursor[e] = base + __popc(peers);
            emit(i, e, base + earlier, ranges[e], up, down);
        }
    }
}
#else
// Alternative for narrow routers. Warps read the same cache lines.
__global__ void scatter(const int* ids, int n, const unsigned* ranges, BigJob* up, BigJob* down) {
    int e = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (e >= E) return;
    unsigned range = ranges[e];
    int rank = 0;
    for (int group = 0; group < n && rank < int(range >> 16); group += 32) {
        int i = group + lane;
        bool hit = i < n && ids[i] == e;
        unsigned mask = __ballot_sync(full, hit);
        if (hit) emit(i, e, rank + __popc(mask & ((1u << lane) - 1)), range, up, down);
        rank += __popc(mask);
    }
}
#endif
}  // namespace

extern "C" cudaError_t ENTRY(const int* ids, int rows, int* off, int* list, fnx::BigJob* up, fnx::BigJob* down,
                             int* jobs, cudaStream_t stream) {
    if (rows < 1 || rows > MAX_ROWS || !ids || !off || !list || !jobs || !up || !down) return cudaErrorInvalidValue;
    int n = rows * K;
    // Below E picks, borrow off for the sole histogram. Prefix consumes
    // each count before overwriting it. No tile needs an offset then.
    int tiles = TILE ? max(1, n / max(E, TILE)) : 1;
    int span = (n + tiles - 1) / tiles;
    int* counts = n < E ? off : list;
    auto* ranges = reinterpret_cast<unsigned*>(off);
    histogram<<<tiles, 256, 0, stream>>>(ids, n, counts, span);
    if (auto err = cudaGetLastError()) return err;
    prefix<<<1, threads, 0, stream>>>(counts, tiles, ranges, jobs);
    if (auto err = cudaGetLastError()) return err;
#if TILE
    scatter<<<tiles, 32, 0, stream>>>(ids, n, tiles == 1 ? nullptr : list, span, ranges, up, down);
#else
    scatter<<<(E + WARPS - 1) / WARPS, WARPS * 32, 0, stream>>>(ids, n, ranges, up, down);
#endif
    return cudaGetLastError();
}
