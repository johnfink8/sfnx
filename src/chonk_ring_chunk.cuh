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

template <int BLOCKS, int THREADS, bool PROF>
__global__ __launch_bounds__(THREADS) void k_push(float * __restrict__ upd, float * __restrict__ send_base,
                                                  float * __restrict__ recv_base, unsigned * __restrict__ sig_out,
                                                  const volatile unsigned * sig_in, unsigned * __restrict__ cnt_base,
                                                  unsigned * __restrict__ tagw, int n_rows, int n, int stride,
                                                  unsigned long long * __restrict__ rec,
                                                  int ex) {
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
    for (int i = gid; i < tot; i += STR) {
        const int r = i / n4;
        const int c = i - r * n4;
        const float4 * u4 = reinterpret_cast<const float4 *>(upd + (size_t) r * stride);
        float4 * s4 = reinterpret_cast<float4 *>(send + (size_t) r * n);
        s4[c] = u4[c];
    }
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
    if (PROF) {
        __syncthreads();
        if (threadIdx.x == 0) {
            mine[RC_T4] = rc_now();
            rec[(size_t) ex * RECSTRIDE + BLOCKS * kPhases + 1] = (unsigned long long) n;
        }
    }
}

// rows_ring_push's shape and signature, plus an optional per-exchange record buffer (nullptr: no timing at all, and
// the kernel is the untimed instantiation).
inline void push(float * upd, float * send, float * recv, unsigned * sig_out, const volatile unsigned * sig_in,
                 unsigned * cnt, unsigned * tagw, int n_rows, int n, int stride, int blocks, int threads,
                 cudaStream_t st, unsigned long long * rec = nullptr, int ex = 0) {
#define RING_CHUNK_BT(B, T)                                                                                         \
    if (blocks == (B) && threads == (T)) {                                                                          \
        if (rec != nullptr)                                                                                         \
            k_push<B, T, true><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n, stride, rec, \
                                                ex);                                                               \
        else                                                                                                        \
            k_push<B, T, false><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n, stride,     \
                                                 nullptr, 0);                                                      \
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
    k_push<1, 512, false><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n, stride, nullptr, 0);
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
