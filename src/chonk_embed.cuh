// The token embedding's read on the device.
//
// Forward::token used to dequantize the token's row on the host, out of the GGUF mapping, into a pageable std::vector
// and copy those 3072 floats into each card's three residual streams with three blocking H2D memcpys and a stream
// sync. The row is already on the cards: the loader copied each card's token_embd slice of the arena as the GGUF's
// raw Q8_0 rows (chonk_plan.hpp splits the vocabulary by rows). One launch per card dequantizes it in place, and a
// card whose slice does not hold the row reads its peer's slice -- the same peer access the ring sums already use.
//
// The id arrives as four pinned bytes the kernel reads from device memory, so the launch's parameters are the same
// for every token: a captured token replays it with the new id and no graph update (chonk_graph.cuh's embed row).
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

// One card's token_embd rows as its arena holds them: the GGUF's raw Q8_0 rows [row0, row0 + rows), 34 bytes a block.
struct EmbedSlice {
    const uint8_t* w = nullptr;
    int row0 = 0;
    int rows = 0;
};

// chonk_plan.hpp splits the vocabulary over at most 8 cards.
constexpr int kEmbedMaxCards = 8;

struct EmbedSlices {
    EmbedSlice s[kEmbedMaxCards] = {};
    int n = 0;
};

// The token's id, written by a 4-byte async copy from the pinned bytes below rather than passed as a kernel argument.
__device__ int chonk_embed_tok;

// One warp a Q8_0 block: the block's two scale bytes, then each lane its int8, and the value goes to all three
// residual streams. The block resolves the row once, from the device id, so no row address is a host argument.
__global__ void chonk_embed_row_kernel(EmbedSlices sl, float* __restrict__ x, int n) {
    const int id = chonk_embed_tok;
    const int nb = n / Q8_0_QK;
    __shared__ const uint8_t* row;
    if (threadIdx.x == 0) {
        row = nullptr;
        for (int c = 0; c < sl.n; ++c) {
            const EmbedSlice& e = sl.s[c];
            if (id >= e.row0 && id < e.row0 + e.rows)
                row = e.w + (int64_t) (id - e.row0) * (int64_t) nb * (int64_t) sizeof(q8_0_block);
        }
    }
    __syncthreads();
    if (row == nullptr) return;   // callers check the id against the vocabulary; a miss writes nothing
    const int kb = blockIdx.x * (int) (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (kb >= nb) return;
    const uint8_t* p = row + (int64_t) kb * sizeof(q8_0_block);
    // The bytes, not the 34-byte struct: a row is not 2-byte aligned in the arena (chonk_q8.cuh's q8_0_dequant_row).
    const uint16_t d = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
    const float v = (float) (int8_t) p[2 + (threadIdx.x & 31)] * q8_0_f16_to_f32(d);
    const int i = kb * Q8_0_QK + (int) (threadIdx.x & 31);
    x[i] = v;
    x[n + i] = v;
    x[2 * (int64_t) n + i] = v;
}

// one warp a block, 32 warps a CTA: n = 3072 is 3 CTAs
inline void chonk_embed_row_launch(const EmbedSlices& sl, float* x, int n, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    const int nb = n / Q8_0_QK;
    const int warps = 32;
    chonk_embed_row_kernel<<<(unsigned) ((nb + warps - 1) / warps), warps * Q8_0_QK, 0, stream>>>(sl, x, n);
}

// The four pinned bytes the id crosses in: allocated once (the forward's ctor calls this, before any capture) and at
// one address for the process, so a replay's copy node reads whatever the host staged for that token.
inline int* chonk_embed_tok_stage() {
    static int* p = nullptr;
    if (p == nullptr) {
        if (cudaHostAlloc((void**) &p, sizeof(int), cudaHostAllocPortable) != cudaSuccess) {
            p = nullptr;
            return nullptr;
        }
        *p = 0;
    }
    return p;
}

// Stage the id and launch the row on the current device's stream: two async calls, no host round trip.
inline cudaError_t chonk_embed(int id, const EmbedSlices& sl, float* x, int n, cudaStream_t stream = nullptr) {
    int* stage = chonk_embed_tok_stage();
    if (stage == nullptr) return cudaErrorMemoryAllocation;
    *stage = id;
    const cudaError_t e =
        cudaMemcpyToSymbolAsync(chonk_embed_tok, stage, sizeof(int), 0, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    chonk_embed_row_launch(sl, x, n, stream);
    return cudaSuccess;
}

}  // namespace fnx
