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
// Barrier shape: the fused kernels publish from block 0 (as k_ring_sum's one block does), signal, spin for the
// peer, and then release this card's other blocks through a device-local `go` word, so only one thread per card
// touches the peer's flag.  The grid must be resident (blocks <= the device's SMs; the forward's N = 3072 needs
// just 12 blocks of 256), and `go` must be a device word this card can write (it needs one more unsigned next to
// the two ring_flag slots, or one word reused by every call -- tags increase monotonically, so a stale go never
// matches).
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

// Publish, signal, wait, and write the hyper-connection streams in the same launch.  `go` releases this card's
// blocks 1.. after block 0 has seen the peer's tag (see the header comment).
__global__ void k_elem_hc_write_ring(const float * __restrict__ x, const float * __restrict__ mix,
                                     const float * __restrict__ wr, const float * __restrict__ upd,
                                     float * __restrict__ send, const float * __restrict__ recv,
                                     unsigned * my_flag, const volatile unsigned * peer_flag,
                                     unsigned * go, float * __restrict__ y, int n, unsigned tag) {
    if (blockIdx.x == 0) {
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
            *reinterpret_cast<volatile unsigned *>(go) = tag;
        }
    } else if (threadIdx.x == 0) {
        while (*reinterpret_cast<volatile unsigned *>(go) != tag) {
        }
        __threadfence_system();
    }
    __syncthreads();
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        const float x0 = x[i], x1 = x[n + i], x2 = x[2 * (int64_t) n + i];
        const float ui = upd[i] + recv[i];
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
                               unsigned * go, float * y, int n = ELEM_N, unsigned tag = 1,
                               cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    k_elem_hc_write_ring<<<blocks, 256, 0, stream>>>(x, mix, wr, upd, send, recv, my_flag, peer_flag, go, y, n, tag);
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
