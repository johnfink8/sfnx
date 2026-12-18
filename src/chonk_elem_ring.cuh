// Cross-card sums without the extra add pass: the ring's publish/signal/wait fused into the consumer.
//
// chonk_forward.cu's sum_across() launches the ring exchange per card -- publish upd into the send slot, signal the
// tag, spin for the peer's tag, then upd[i] += recv[i] over the whole row -- and then launches the consumer
// (elem_hc_write for N, elem_rms_norm for the 768-wide latent) as a second kernel per card.  That add is a full
// extra pass over the partial (12 KB read of upd, 12 KB read of recv, 12 KB write of upd) and a second launch.
//
// Here the same barrier runs inside the consumer, which reads its own upd and the peer's slot and adds inline
// (Forward::token()'s four sites -- 72 N-wide and 28 latent exchanges a token -- take this form; sum_across() plus the
// plain consumer stay for the host fallback, a dump or a trace, and CHONK_NOSUM):
//
//   elem_hc_write_ring   : publish, signal, wait, then y = hc_write(x, mix, wr, upd + peer)   (one launch)
//   elem_rms_norm_ring   : publish, signal, wait, then the routed norm of upd + peer           (one launch)
//
// Bit-compatibility: every variant adds with a single float add (upd[i] + recv[i], round-to-nearest) before the
// double-precision work the consumer already did, exactly like k_ring_sum's in-place `upd[i] += recv[i]` followed
// by the old consumer.  The norm reduction is a verbatim copy of chonk_elem.cuh's elem_rms_norm_kernel.
//
// Barrier shape: block 0 publishes the whole row (as k_ring_sum's one block does) and thread 0 then signals with the
// exchange's own fence form -- ring_st_release and ring_wait_tag_acquire, the st.release.sys/ld.acquire.sys pair
// chonk_ring.cuh measured at 9.30 against __threadfence_system's 11.06 (in these kernels the swap was worth 3.7 us:
// 10.30 -> 6.57 at N = 3072) -- and every block then waits for the peer's tag itself and reads the peer's slot.  A
// block depends only on the peer card, never on
// another block of its own launch, so any grid size is deadlock-free, and block 0 is in the first dispatch wave
// (CUDA dispatches blocks in ascending order), so the publisher is never starved by its own spinning siblings.
// The x/upd prefetch happens before that spin, so the barrier overlaps the only reads that do not need the peer;
// what remains after it is one peer read, one float add and the consumer's stores.
//
// The grid is EXACTLY ceil(n / 256) -- one element per thread, no cap: a capped grid would leave the tail of the row
// unpublished and unconsumed, silently.  Both kernels are __launch_bounds__(256) so that shape is pinned.
//
// The tag comes from device memory (`*tagw + tag_off`), never from a kernel argument.  A host tag frozen into a CUDA
// graph would replay the token's first value and the peer's flag check would pass on stale slots
// (chonk_graph.cuh:37-40 calls this out).  The host writes the token's base tag once per token to ring_flag[2];
// tag_off is this exchange's constant index within the token, so tags stay consecutive and slot parity alternates.
//
// In-place: the real call site of elem_hc_write_ring is x == y -- elem_hc_write(b.x, ..., b.x).  Every thread loads
// its three x values into registers before its spin and before any store, so each thread reads exactly the values it
// is about to overwrite.  For that to be defined, neither x nor y may be __restrict__-qualified here: with restrict
// on pointers that alias, ptxas is free to sink the loads below the stores and silently change the result.  `send`
// must not alias `x` or `y` (it is the ring's publish slot, a separate buffer).
//
// Measured (V100-PCIE-32GB, the card alone, tools/chonk_elem_ring_test.cu: min of 9 interleaved rounds of 500
// launches on one stream, us per exchange, k_ring_sum's own single block included in "current"):
//   N = 3072  k_ring_sum + elem_hc_write 11.62  ->  elem_hc_write_ring  6.57   (-5.05, 43.5%)
//   n =  768  k_ring_sum + elem_hc_write 10.18  ->  elem_hc_write_ring  4.77   (-5.41, 53.2%)
//   n =  768  k_ring_sum + elem_rms_norm 11.29  ->  elem_rms_norm_ring  6.10   (-5.20, 46.0%)
// i.e. 509 us of the 100 exchanges a token by that measurement.  The test also runs the exchange on two real cards,
// 40 consecutive tags through both slots, and at n = 1.1M (4297 blocks) to prove the grid covers the whole row.
//
// In situ (the decode token on 2x V100-PCIE-32GB, CUPTI over 30 tokens, the two cards summed): these kernels are
// slower than the standalone numbers by the wait for the peer's arrival, but the exchange and its consumer still go
// 1.177 -> 0.979 ms a token a card (k_ring_sum_par 8.26 us median + elem_hc_write 2.27 x 72 + elem_rms_norm 3.74 x 28
// -> 9.44 x 72 + 9.34 x 28), and 739 -> 639 kernels a token a card (before the hyper-connection read's own launch
// cut, which moves both counts).  CHONK_NORING is that A/B on an otherwise identical tree -- the pair, tags and all:
// bin/chonk_bench --gen 256 reads 9.18 9.22 against 8.99 8.96 (108.7 -> 111.4 tok/s) and 300 tokens through
// Forward::token() read 8.787 against 8.561 ms, with both paths' 64-wide logits byte-identical over all 300 steps.
// CHONK_NOSUM is not that A/B: it drops the barrier's wait as well as the add, so its ~0.7 ms is the whole exchange
// rather than what folding it into the consumer is worth (0.22).
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_ring.cuh"   // ring_st_release / ring_wait_tag_acquire: the exchange's tuned fence form

namespace fnx::chonk {

// y[s * n + i] = sum_j mix[s][j] * x[j][i] + wr[s] * (upd[i] + recv[i]), and this card's upd row is published into
// `send` for the peer.  x and y may be the same buffer (see the in-place note above).
__global__ __launch_bounds__(256) void k_elem_hc_write_ring(const float * x, const float * __restrict__ mix,
                                                            const float * __restrict__ wr,
                                                            const float * __restrict__ upd, float * send,
                                                            const float * recv, unsigned * my_flag,
                                                            const volatile unsigned * peer_flag,
                                                            const unsigned * __restrict__ tagw, unsigned tag_off,
                                                            float * y, int n) {
    const unsigned tag = *tagw + tag_off;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = i < n;
    float x0 = 0.f, x1 = 0.f, x2 = 0.f, u0 = 0.f;
    if (live) {
        x0 = x[i];
        x1 = x[n + i];
        x2 = x[2 * (int64_t) n + i];
        u0 = upd[i];
    }
    if (blockIdx.x == 0) {
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            send[j] = upd[j];
        }
        __syncthreads();   // the block's stores before thread 0's release (it covers the block: chonk_ring.cuh)
        if (threadIdx.x == 0) {
            ring_st_release(my_flag, tag);
            // the same acquire k_ring_sum's block does: observe the peer's flag, then read its slot
            ring_wait_tag_acquire(peer_flag, tag);
        }
    } else if (threadIdx.x == 0) {
        ring_wait_tag_acquire(peer_flag, tag);
    }
    __syncthreads();
    if (live) {
        const float ui = u0 + recv[i];
#pragma unroll
        for (int s = 0; s < ELEM_HC; ++s) {
            const double acc = (double) mix[s * ELEM_HC + 0] * x0 +
                               (double) mix[s * ELEM_HC + 1] * x1 +
                               (double) mix[s * ELEM_HC + 2] * x2 + (double) wr[s] * ui;
            y[(int64_t) s * n + i] = (float) acc;
        }
    }
}

inline void elem_hc_write_ring(const float * x, const float * mix, const float * wr, const float * upd, float * send,
                               const float * recv, unsigned * my_flag, const volatile unsigned * peer_flag,
                               const unsigned * tagw, unsigned tag_off, float * y, int n = ELEM_N,
                               cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    k_elem_hc_write_ring<<<blocks, 256, 0, stream>>>(x, mix, wr, upd, send, recv, my_flag, peer_flag, tagw, tag_off,
                                                     y, n);
}

// The routed latent: publish, signal, wait, then the RMS norm of upd + recv (one block, as elem_rms_norm).  y may
// alias upd (each thread reads index i before it writes index i); neither is __restrict__-qualified.
__global__ __launch_bounds__(256) void k_elem_rms_norm_ring(const float * upd, float * __restrict__ send,
                                                           const float * __restrict__ recv,
                                                           const float * __restrict__ w, float * y,
                                                           unsigned * my_flag, const volatile unsigned * peer_flag,
                                                           const unsigned * __restrict__ tagw, unsigned tag_off,
                                                           int n, float eps) {
    const unsigned tag = *tagw + tag_off;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        send[i] = upd[i];
    }
    __syncthreads();   // the block's stores before the release, which covers them (chonk_ring.cuh)
    if (threadIdx.x == 0) {
        ring_st_release(my_flag, tag);
        ring_wait_tag_acquire(peer_flag, tag);
    }
    __syncthreads();

    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float t = upd[i] + recv[i];
        const double v = (double) t;
        s += v * v;
    }

    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
        red[wid] = s;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nwarp = (blockDim.x + 31) >> 5;
        double v = threadIdx.x < (unsigned) nwarp ? red[threadIdx.x] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) {
            red[0] = v;
        }
    }
    __syncthreads();

    const float mean = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float t = upd[i] + recv[i];
        y[i] = (t * scale) * w[i];
    }
}

inline void elem_rms_norm_ring(const float * upd, float * send, const float * recv, const float * w, float * y,
                               unsigned * my_flag, const volatile unsigned * peer_flag, const unsigned * tagw,
                               unsigned tag_off, int n = ELEM_N, float eps = ELEM_EPS,
                               cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    k_elem_rms_norm_ring<<<1, 256, 0, stream>>>(upd, send, recv, w, y, my_flag, peer_flag, tagw, tag_off, n, eps);
}

}  // namespace fnx::chonk
