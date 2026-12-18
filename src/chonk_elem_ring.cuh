// Cross-card sums without the extra add pass: the ring's publish/signal/wait fused into the consumer.
//
// The current forward (chonk_forward.cu, sum_across()) launches k_ring_sum per card -- publish upd into the send
// slot, signal the tag, spin for the peer's tag, then upd[i] += recv[i] over the whole row -- and then launches the
// consumer (elem_hc_write for N, elem_rms_norm for the 768-wide latent) as a second kernel per card.  That add is a
// full extra pass over the partial (12 KB read of upd, 12 KB read of recv, 12 KB write of upd) and a second launch.
//
// Here the same barrier runs inside the consumer, which reads its own upd and the peer's slot and adds inline:
//
//   elem_hc_write_ring   : publish, signal, wait, then y = hc_write(x, mix, wr, upd + recv)        (1 launch)
//   ring_barrier         : publish, signal, wait, no add                                            (2 launches with
//   elem_hc_write_2buf   : y = hc_write(x, mix, wr, u + peer)                                       a 2-buffer consumer)
//   elem_rms_norm_ring   : publish, signal, wait, then the routed norm of upd + recv               (1 launch)
//
// Bit-compatibility: every variant adds with a single float add (upd[i] + recv[i], round-to-nearest) before the
// double-precision accumulate the consumer already does, exactly like k_ring_sum's in-place `upd[i] += recv[i]`
// followed by the old consumer.  The norm reduction is a verbatim copy of chonk_elem.cuh's elem_rms_norm_kernel.
//
// Barrier shape: block 0 publishes the whole row (as k_ring_sum's one block does), fences and signals; every block
// then spins on the peer's tag itself and reads the peer's slot.  A block depends only on the peer card, never on
// another block of its own launch, so any grid is deadlock-free, and the existing ring_send/ring_flag buffers are
// all the fused consumers need.  The x/upd prefetch happens before that spin, so the barrier overlaps the only
// reads that do not need the peer; what remains after it is one peer read, one float add and the consumer's stores.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"

namespace fnx::chonk {

// Publish this block's row, signal, wait for the peer.  No add: the consumer reads upd and recv itself.
__global__ __launch_bounds__(1024) void k_ring_barrier(const float * __restrict__ upd, float * __restrict__ send,
                                                       unsigned * my_flag, const volatile unsigned * peer_flag,
                                                       int n, unsigned tag) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        send[i] = upd[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *my_flag = tag;
        __threadfence_system();
        while (*peer_flag != tag) {
        }
        __threadfence_system();
    }
    __syncthreads();
}

inline void ring_barrier(const float * upd, float * send, unsigned * my_flag, const volatile unsigned * peer_flag,
                         int n, unsigned tag, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    k_ring_barrier<<<1, 1024, 0, stream>>>(upd, send, my_flag, peer_flag, n, tag);
}

// y[s * n + i] = sum_j mix[s][j] * x[j][i] + wr[s] * (u[i] + peer[i])
__global__ void k_elem_hc_write_2buf(const float * __restrict__ x, const float * __restrict__ mix,
                                     const float * __restrict__ wr, const float * __restrict__ u,
                                     const float * __restrict__ peer, float * __restrict__ y, int n) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        const float x0 = x[i], x1 = x[n + i], x2 = x[2 * (int64_t) n + i];
        const float ui = u[i] + peer[i];
#pragma unroll
        for (int s = 0; s < ELEM_HC; ++s) {
            const double acc = (double) mix[s * ELEM_HC + 0] * x0 +
                               (double) mix[s * ELEM_HC + 1] * x1 +
                               (double) mix[s * ELEM_HC + 2] * x2 + (double) wr[s] * ui;
            y[(int64_t) s * n + i] = (float) acc;
        }
    }
}

inline void elem_hc_write_2buf(const float * x, const float * mix, const float * wr, const float * u,
                               const float * peer, float * y, int n = ELEM_N, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    k_elem_hc_write_2buf<<<blocks, 256, 0, stream>>>(x, mix, wr, u, peer, y, n);
}

// Publish, signal, wait, and write the hyper-connection streams in the same launch.  Block 0 owns the ring (as
// k_ring_sum's only block does) and publishes the whole row before it signals; this card's other blocks spin on the
// peer's tag themselves (the peer's flag is the only thing they need) and then consume.  Every thread loads x and
// its own upd value before that wait: those loads do not depend on the peer, so they overlap the barrier, and the
// work left after it is one peer read, one add and the 3n stores.  One element per thread (the launcher's grid is
// ceil(n / 256) blocks of 256), so the prefetched values fit in registers.  No extra buffer: the existing ring
// flags are enough.
__global__ void k_elem_hc_write_ring(const float * __restrict__ x, const float * __restrict__ mix,
                                     const float * __restrict__ wr, const float * __restrict__ upd,
                                     float * __restrict__ send, const float * __restrict__ recv,
                                     unsigned * my_flag, const volatile unsigned * peer_flag,
                                     float * __restrict__ y, int n, unsigned tag) {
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
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            *my_flag = tag;
            __threadfence_system();
            while (*peer_flag != tag) {
            }
            __threadfence_system();
        }
    } else if (threadIdx.x == 0) {
        // the same acquire k_ring_sum's one block does: observe the peer's flag, then its slot
        while (*peer_flag != tag) {
        }
        __threadfence_system();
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
                               float * y, int n = ELEM_N, unsigned tag = 1, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    k_elem_hc_write_ring<<<blocks, 256, 0, stream>>>(x, mix, wr, upd, send, recv, my_flag, peer_flag, y, n, tag);
}

// The routed latent's sum: publish, signal, wait, then the RMS norm of upd + recv (one block, as elem_rms_norm).
__global__ __launch_bounds__(256) void k_elem_rms_norm_ring(const float * __restrict__ upd, float * __restrict__ send,
                                                           const float * __restrict__ recv,
                                                           const float * __restrict__ w, float * __restrict__ y,
                                                           unsigned * my_flag, const volatile unsigned * peer_flag,
                                                           int n, float eps, unsigned tag) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        send[i] = upd[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *my_flag = tag;
        __threadfence_system();
        while (*peer_flag != tag) {
        }
        __threadfence_system();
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
                               unsigned * my_flag, const volatile unsigned * peer_flag, int n = ELEM_N,
                               float eps = ELEM_EPS, unsigned tag = 1, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    k_elem_rms_norm_ring<<<1, 256, 0, stream>>>(upd, send, recv, w, y, my_flag, peer_flag, n, eps, tag);
}

}  // namespace fnx::chonk
