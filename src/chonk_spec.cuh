// The speculative window's device side: the per-row answers a window returns, and the kernel that picks a row's
// token. src/chonk_rows.cu's Forward::verify/commit drive it and own the buffers; nothing here knows the sequence.
//
// What a rollback has to restore, and what it does not. The forward's state between two tokens is the GDN state
// (chonk_gdp_fast.cuh's [n_group][kGdpS][kGdpV], this card's groups) and each GDN layer's conv window (three rows of
// the mixer's 128+3*128 channels per group). The KV cache and the DSA index keys are written one position at a time
// and every reader of them is bounded by the position in flight, so a position above the accepted prefix is never
// read: the token that lands there writes it first. The MoE's and the attention's scratch (upd, x, gdp_y, ...) is
// per token, and a token's residual streams start from its own embedding, so neither crosses a commit. That leaves
// exactly the state and the conv window (chonk_forward.cu's ckpt_save keeps the same two for a sequence prefix).
//
// The window keeps the state *once*, at the window's start, and the rows' step inputs, not the state at every row
// boundary: a GDN layer's state is 393 KB a card, so n+1 boundaries would be 250 MB a card copied on every window,
// while the inputs are 74 KB a layer, and the state after n rows is what the same bit-identical step produces when it
// runs over the n rows that stood, from the start state the pass left in place. A rollback therefore costs one GDN
// step over the rows it keeps, and the common case (every row stood) costs one copy of the end state.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace fnx {
namespace chonk {

// A window's pass, alive for the duration of verify(): its rows, where they start, and whether the caller asked for
// every row's logits.
struct SpecCtx {
    int T = 0;        // rows the window holds
    int pos0 = 0;     // the first row's position
    bool logits = false;
};

// One row's argmax over a card's vocabulary slice: block t is row t, `stride` floats from the previous row, and the
// rule is k_argmax's (chonk_forward.cu) -- a tie keeps the lower id, so a window's row and the one-token path's
// argmax agree on the token.
__global__ __launch_bounds__(1024) void spec_row_argmax_kernel(const float* __restrict__ x, int n, int stride,
                                                              float* __restrict__ bv, int* __restrict__ bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* xr = x + (int64_t) blockIdx.x * stride;
    float v = -INFINITY;
    int id = 0;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        const float t = xr[i];
        if (t > v) {
            v = t;
            id = i;
        }
    }
    for (int w = 16; w > 0; w >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, v, w);
        const int oi = __shfl_down_sync(0xffffffffu, id, w);
        if (o > v || (o == v && oi < id)) {
            v = o;
            id = oi;
        }
    }
    const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5);
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = id;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int) (blockDim.x >> 5) ? sv[lane] : -INFINITY;
        id = si[lane];
        for (int w = 16; w > 0; w >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, v, w);
            const int oi = __shfl_down_sync(0xffffffffu, id, w);
            if (o > v || (o == v && oi < id)) {
                v = o;
                id = oi;
            }
        }
        if (lane == 0) {
            bv[blockIdx.x] = v;
            bi[blockIdx.x] = id;
        }
    }
}

// every row's argmax in one launch: bv[t] and bi[t] are the row's best logit and its row inside the card's slice
inline void spec_row_argmax(const float* x, int n, int stride, int rows, float* bv, int* bi, cudaStream_t st) {
    if (rows <= 0 || n <= 0) return;
    spec_row_argmax_kernel<<<rows, 1024, 0, st>>>(x, n, stride, bv, bi);
}

}  // namespace chonk
}  // namespace fnx
