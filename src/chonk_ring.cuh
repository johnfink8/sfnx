// The cross-card sum's exchange: publish this card's partial, signal the tag, spin for the peer's tag, read the
// peer's partial, add -- with the shape and both directions of the link as knobs.
//
// chonk_forward.cu's sum_across() ran this as ONE block of 1024 threads (k_ring_sum): the whole 12 KB publish, its
// fence, the 12 KB peer read and the add all issued from a single SM.  Measured (nsys, 42 forwards): 15.3 us per
// exchange x 200 a forward = 3.07 ms, the largest kernel in the profile of the 87.4 tok/s baseline.  What the bench
// (tools/chonk_ring_test.cu) shows is that the bytes are not the problem -- the *link's round trip for the tag* is,
// and the direction in which the exchange crosses the link decides most of the cost:
//
//   data pull (k_ring_sum's shape): I write MY slot (local), fence the tag out, and the peer reads MY slot over the
//          link.  data push: I write the PEER's slot and read my own, so its add is a local read (this is the shape
//          a host-enqueued cudaMemcpyPeerAsync + add takes, which is why that beats the pull kernel while it is not
//          graph-capturable).
//   flag pull (k_ring_sum's shape): I store my tag in MY flag, so the peer polls MY memory over the link -- a
//          read, per poll, with the link's read latency behind it.  flag push: I store the tag in the PEER's flag
//          word, so it polls its own word in L2 and wakes in a few hundred cycles.  This is the single biggest win
//          in the table below: the poll is off the link.
//
// The knobs (RingCfg):
//   blocks/threads  how many SMs publish and read.  More blocks put more transactions in flight, but every block
//                   pays its own fence and its own poll, so past one block the handshake per block is the cost.
//   fence           AllThreads: every thread fences before the block's arrival bump (k_ring_sum's form).
//                   Thread0:    __syncthreads(), then thread 0 fences and bumps (one fence a block instead of 1024;
//                               sound, because __syncthreads orders the block's writes before thread 0's fence).
//                   RelAcq:     no fence at all on the single-block path: an st.release.sys of the tag and an
//                               ld.acquire.sys poll (the release covers everything the block wrote, since the
//                               __syncthreads above it happens-before thread 0's release).
//                   Once:       only the signaller fences (a __threadfence_system orders the CALLING thread's
//                               accesses, so this does not order another block's stores) -- measured only.
//   data_push       write the peer's slot and read my own (true), or write mine and read the peer's (false).
//   flag_push       store the tag into the peer's flag word and poll my own (true), or store mine and poll the
//                   peer's (false).
//
// The signal is one store from one thread, after EVERY block has published: each block fences and bumps a per-slot
// arrival counter on this card; the block that sees the count reach BLOCKS - 1 resets it, fences and stores the tag.
// (BLOCKS == 1 skips the counter entirely.)  Each block polls only the peer card -- never a sibling block of its own
// launch -- so the grid cannot deadlock as long as it fits on the card (12 blocks <= 80 SMs).
//
// The peer's slot, when it is read over the link, is read with __ldcg (L1 bypass: its line was read two exchanges ago
// and a stale one would be silently wrong) as float4; the add is `upd[i] += peer[i]`, one round-to-nearest float add
// per element -- exactly what k_ring_sum did, so the result is bit-identical (the float4 lanes are four independent
// scalar adds, same order, same rounding).
//
// Tags live in DEVICE memory and the kernel advances them (dev_seq): exchange k takes tag = tagw[0] + 1 and the
// signaller stores it back, so the host passes nothing that changes per exchange and a captured graph replays a live
// tag instead of the first token's frozen one (chonk_graph.cuh:52-56).  Both cards run the same sequence of exchanges
// -- each one is a barrier, so a card cannot get ahead -- and every block reads the word before its arrival bump,
// while the signaller writes it only after all bumps, so no block of a launch sees the new value.  (dev_seq = false
// takes tag = tagw[0] + tag_off instead, for a caller that owns the count; the bench uses it to compare against a
// host-tagged reference.)  The slot, tag & 1, follows on the device: tag k and k+2 share one, and k+2's kernel on
// this card is stream-ordered behind k's while the peer cannot publish tag k+1 before its own kernel for k finished,
// so neither side is still reading slot k when k+2 writes it.
//
// Measured (tools/chonk_ring_test.cu, 2x V100-PCIE-32GB over PCIe, us per exchange, min of 30 rounds of 200 real
// exchanges of a 12 KB row; the whole 128-config matrix is in that tool's output):
//
//   baseline k_ring_sum 1x1024                 15.70     the profile's 15.3 us, reproduced
//   memcpyPeerAsync + add                       9.51     not graph-capturable (part 6: refused in a capture)
//   1x1024 rel pull/push                        9.30     the best here, and not the best in place (below)
//   1x512  rel push/push                        9.34
//   1x256  rel push/push                        9.41
//   1x512  rel push/pull                        9.56
//   1x1024 rel pull/pull                        9.74
//   1x512  rel pull/push                       10.66     the same direction with 512 or 256 threads instead
//   2x512  rel pull/pull                       15.13
//   4x1024 all pull/pull                       22.58
//   12x256 all pull/pull                       48.46     every block polls the link and fences for itself
//
// i.e. one block is not the problem -- fences and polls are, and the link's round trip for the tag is what the
// 15.3 us was made of (the same exchange with nothing crossing the link costs ~1.0 us).  Fence form on the winner:
// __threadfence_system by every thread 11.86, one per block 11.06, nothing at all (Once, unsound) 11.06,
// release/acquire 9.30.  Directions at 1x1024 with the release/acquire fence: pull/push 9.30 (local publish, the tag
// pushed into the peer's flag, the peer's slot read over the link -- the baseline's data path, unchanged),
// pull/pull 9.74, push/push 10.47, push/pull 10.62.
//
// The microbenchmark's tidy loop is not the forward's regime: there both cards reach the sum together, so the poll's
// latency dominates and a LOCAL publish wins.  In the forward the cards arrive apart, the wait is the peer's arrival,
// and what has to be local is the read after the wake -- so the pick is the push/push shape.  In situ, on the same
// tree, top-1 8/8 in every row (chonk_bench, --gen 128, two runs each):
//
//   unpatched k_ring_sum 1x1024                91.48 91.46 tok/s   10.93 ms/token
//   RING_SUM_CFG 1x512 push/push               97.17 97.07         10.29       +6.2%, -0.64 ms
//
// and the shapes that earned that pick, each with the release/acquire fence on the older tree whose unpatched baselines
// were 87.95-88.06 tok/s:
//
//   1x512  push/push   91.5    (91.36 / 91.53 / 91.48)
//   1x256  push/push   91.1
//   1x1024 push/push   90.8
//   1x1024 pull/push   89.7    the microbenchmark's own pick, for the reason above
//   1x1024 pull/pull   89.1
//   12x256 all pull/push 87.9
//
// sum_across's own share of the profile was 3.07 ms of a 11.4 ms token; what is left of the exchange's cost after
// this is the other card's arrival, which the sum k+1 cannot start without.
//
// The decode widths, and the direction at them.  The chunk path's pick (pull) does NOT carry over: 12 KB is not the
// regime the 1.34 GB/s store measurement describes.  tools/chonk_ring_test.cu's part 4b sends the exchange to a
// captured graph -- the forward's regime, where a node costs 0.95 us and a host launch does not exist -- replayed 8
// rounds of 50, and gets (us an exchange, one run of three; the two push shapes swap places inside the run-to-run
// spread of ~0.7 us, the pulls never do):
//
//          config            12 288 B   3 072 B   2 304 B     what the phases say
//   push/push 1x256              7.90      5.19      5.19     publish 1 us (posted: the store returns, the bytes
//   push/push 1x512              8.08      5.33      5.28     leave inside the tag's release), tag 2 us, wait 1 us,
//   pull/push 1x512              9.06      6.43      6.40     add 1 us
//   pull/push 1x1024             7.70      6.52      6.55
//   push/push 2x512             11.90      9.16      9.08     the multi-block fence at these widths: the arrival
//   push/push 4x256             13.79      9.37      9.28     chain costs more than the payload is worth
//   push/push 1x512, host      9.88      7.22      7.12       what the 9.3 us figure above is made of
//
// A pull's add phase is a peer read: synchronous, issued after the wake, 3-5 us for 12 KB at 1x256-1x1024 against the
// 1 us local add a push leaves.  So the pull costs 1.0-1.4 us more at 3 KB and 1.1-1.8 us more at 12 KB, and its best
// shape is not the in-situ one.  In situ the direction is neutral -- interleaved runs of the same sources, 3 each:
// push 9.84 / 9.77 / 9.80 ms a token, pull 9.83 / 9.85 / 9.83 -- because what an exchange costs the token there is
// the other card's arrival, not the transfer.  nsys on the same bench (24 tokens + a 10-token prompt) counts 6800
// k_ring_sum_par<1,512,RelAcq,true> launches, i.e. 100 exchanges a forward at 2 cards, median 8.42 us and mean
// 8.63 us of kernel; against a CHONK_NOSUM run of the same tree 9.87 -> 8.89 ms a token, 0.98 ms of the 9.87.  Of
// that 8.4 us only 7.2-7.9 is the exchange with an otherwise empty graph -- the rest is the peer's node arriving --
// so the shape's own floor is ~5 us of work plus the rendezvous, and neither direction nor thread count moves the
// token: 1x256 9.81 / 9.82 / 9.83, 1x1024 9.81 / 9.85 / 9.82 ms a token.  Keeping the payload local (pull) is what a
// 786 KB chunk wants; at these widths it buys nothing and costs the wake.  (Both directions stay wired and
// bit-identical: part 4b memcmps every shape against this config over 40 tags at the three widths.)

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace fnx::chonk {

enum class RingFence { AllThreads, Thread0, RelAcq, Once };

struct RingCfg {
    int blocks = 1;
    int threads = 512;
    RingFence fence = RingFence::RelAcq;
    bool data_push = true;
    bool flag_push = true;
    bool dev_seq = true;   // tag = tagw[0] + 1 and the kernel advances tagw (nothing host-side); false: + tag_off
};

// the tag's release store and acquire load at system scope (sm_70+): the ordering a release/acquire pair gives
// without a full __threadfence_system
__device__ __forceinline__ void ring_st_release(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned ring_ld_acquire(const volatile unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void ring_wait_tag(const volatile unsigned* flag, unsigned tag) {
    // A few free polls, then a clock64 backoff that doubles from 32 cycles to 512 (~0.35 us at 1.4 GHz), so a waiter
    // costs the peer a read per third of a us instead of one per 30 ns.  sm_70 has no __nanosleep.
    unsigned tries = 0;
    while (*flag != tag) {
        if (tries < 4) {
            ++tries;
            continue;
        }
        const long long d = 32LL << (tries - 4 < 4 ? tries - 4 : 4);
        const long long t0 = clock64();
        while (clock64() - t0 < d) {
        }
        if (tries < 8) ++tries;
    }
}

__device__ __forceinline__ void ring_wait_tag_acquire(const volatile unsigned* flag, unsigned tag) {
    unsigned tries = 0;
    while (ring_ld_acquire(flag) != tag) {
        if (tries < 4) {
            ++tries;
            continue;
        }
        const long long d = 32LL << (tries - 4 < 4 ? tries - 4 : 4);
        const long long t0 = clock64();
        while (clock64() - t0 < d) {
        }
        if (tries < 8) ++tries;
    }
}

// One exchange over BLOCKS blocks: publish upd into the send slot for the tag's parity, signal the tag, spin for the
// peer's tag, then upd[i] += the recv slot[i] over [0, n).  sig_out is the flag word I store into and sig_in the one
// I poll; the caller swaps them for flag_push, so the kernel never needs to know which is which.
template <int BLOCKS, int THREADS, RingFence F, bool DEV_SEQ>
__global__ __launch_bounds__(THREADS) void k_ring_sum_par(float* __restrict__ upd, float* __restrict__ send_base,
                                                          const float* __restrict__ recv_base,
                                                          unsigned* __restrict__ sig_out,
                                                          const volatile unsigned* sig_in,
                                                          unsigned* __restrict__ cnt_base,
                                                          unsigned* __restrict__ tagw, unsigned tag_off, int n,
                                                          int slot_stride) {
    // A device-driven tag: every exchange takes tagw[0] + 1 and the signaller advances the word.  Both cards run the
    // same sequence of exchanges (each one is a barrier), so the two words stay in step, and nothing the host passes
    // in changes from one exchange to the next -- which is what a graph replay needs.  Every block reads the word at
    // its start and bumps the arrival counter afterwards, and the signaller advances it only once every block has
    // bumped, so no block of this launch can read the advanced value.
    const unsigned tag = DEV_SEQ ? tagw[0] + 1u : tagw[0] + tag_off;
    const unsigned slot = tag & 1u;
    const size_t off = (size_t) slot * (size_t) slot_stride;
    float* __restrict__ send = send_base + off;
    const float* __restrict__ recv = recv_base + off;
    unsigned* __restrict__ cnt = cnt_base + slot;
    unsigned* sig_o = sig_out + slot;
    const volatile unsigned* sig_i = sig_in + slot;

    const int gid = (int) blockIdx.x * THREADS + (int) threadIdx.x;
    constexpr int STRIDE = BLOCKS * THREADS;
    const int nv = n >> 2;
    const int tail = n & 3;
    const bool last_block = blockIdx.x == BLOCKS - 1;

    float4* __restrict__ s4 = reinterpret_cast<float4*>(send);
    float4* __restrict__ u4 = reinterpret_cast<float4*>(upd);
    for (int v = gid; v < nv; v += STRIDE) s4[v] = u4[v];
    if (last_block && (int) threadIdx.x < tail) {
        const int i = (nv << 2) + (int) threadIdx.x;
        send[i] = upd[i];
    }

    if (F == RingFence::AllThreads) __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (F == RingFence::RelAcq && BLOCKS == 1) {
            ring_st_release(sig_o, tag);   // covers every store the block made before the barrier
            if (DEV_SEQ) *tagw = tag;
        } else {
            if (F != RingFence::AllThreads) __threadfence_system();   // one fence a block, ordered after the barrier
            if (BLOCKS == 1) {
                *(volatile unsigned*) sig_o = tag;
                if (DEV_SEQ) *tagw = tag;
            } else {
                const unsigned arrived = atomicAdd(cnt, 1u);
                if (arrived == (unsigned) (BLOCKS - 1)) {
                    __threadfence_system();   // the acquire half of the arrival chain and the release for the peer
                    *cnt = 0u;                // free again: every block of this launch has published
                    *(volatile unsigned*) sig_o = tag;
                    if (DEV_SEQ) *tagw = tag;
                }
            }
        }
    }

    if (threadIdx.x == 0) {
        if (F == RingFence::RelAcq && BLOCKS == 1) {
            ring_wait_tag_acquire(sig_i, tag);   // the acquire orders the recv reads below after the peer's tag
        } else {
            ring_wait_tag(sig_i, tag);
            __threadfence_system();
        }
    }
    __syncthreads();

    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(recv);
    for (int v = gid; v < nv; v += STRIDE) {
        const float4 b = __ldcg(r4 + v);
        float4 a = u4[v];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        u4[v] = a;
    }
    if (last_block && (int) threadIdx.x < tail) {
        const int i = (nv << 2) + (int) threadIdx.x;
        upd[i] += __ldcg(recv + i);
    }
}

template <int BLOCKS, int THREADS, bool DEV_SEQ>
inline void ring_launch_seq(RingFence f, float* upd, float* send, const float* recv, unsigned* sig_out,
                            const volatile unsigned* sig_in, unsigned* cnt, unsigned* tagw, unsigned tag_off, int n,
                            int slot_stride, cudaStream_t stream) {
    if (f == RingFence::AllThreads)
        k_ring_sum_par<BLOCKS, THREADS, RingFence::AllThreads, DEV_SEQ><<<BLOCKS, THREADS, 0, stream>>>(
            upd, send, recv, sig_out, sig_in, cnt, tagw, tag_off, n, slot_stride);
    else if (f == RingFence::Thread0)
        k_ring_sum_par<BLOCKS, THREADS, RingFence::Thread0, DEV_SEQ><<<BLOCKS, THREADS, 0, stream>>>(
            upd, send, recv, sig_out, sig_in, cnt, tagw, tag_off, n, slot_stride);
    else if (f == RingFence::RelAcq)
        k_ring_sum_par<BLOCKS, THREADS, RingFence::RelAcq, DEV_SEQ><<<BLOCKS, THREADS, 0, stream>>>(
            upd, send, recv, sig_out, sig_in, cnt, tagw, tag_off, n, slot_stride);
    else
        k_ring_sum_par<BLOCKS, THREADS, RingFence::Once, DEV_SEQ><<<BLOCKS, THREADS, 0, stream>>>(
            upd, send, recv, sig_out, sig_in, cnt, tagw, tag_off, n, slot_stride);
}

template <int BLOCKS, int THREADS>
inline void ring_launch_fence(RingFence f, bool dev_seq, float* upd, float* send, const float* recv,
                              unsigned* sig_out, const volatile unsigned* sig_in, unsigned* cnt, unsigned* tagw,
                              unsigned tag_off, int n, int slot_stride, cudaStream_t stream) {
    if (dev_seq)
        ring_launch_seq<BLOCKS, THREADS, true>(f, upd, send, recv, sig_out, sig_in, cnt, tagw, tag_off, n, slot_stride,
                                               stream);
    else
        ring_launch_seq<BLOCKS, THREADS, false>(f, upd, send, recv, sig_out, sig_in, cnt, tagw, tag_off, n, slot_stride,
                                                stream);
}

// The exchange sum_across() wants: my/peer slot and flag bases in, the cfg picks the directions.
inline void ring_exchange(const RingCfg& c, float* upd, float* my_send, const float* peer_send, unsigned* my_flag,
                          const volatile unsigned* peer_flag, unsigned* my_cnt, unsigned* tagw, unsigned tag_off,
                          int n, int slot_stride, cudaStream_t stream = nullptr) {
    if (n <= 0) return;
    float* send = c.data_push ? const_cast<float*>(peer_send) : my_send;
    const float* recv = c.data_push ? my_send : peer_send;
    unsigned* sig_out = c.flag_push ? const_cast<unsigned*>(peer_flag) : my_flag;
    const volatile unsigned* sig_in = c.flag_push ? (const volatile unsigned*) my_flag : peer_flag;
    const int b = c.blocks, t = c.threads;
#define RING_BT(B, T)                                                                                         \
    do {                                                                                                      \
        if (b == (B) && t == (T)) {                                                                            \
            ring_launch_fence<B, T>(c.fence, c.dev_seq, upd, send, recv, sig_out, sig_in, my_cnt, tagw, tag_off,  \
                                    n, slot_stride, stream);                                                   \
            return;                                                                                            \
        }                                                                                                      \
    } while (0)
    RING_BT(1, 128);
    RING_BT(1, 192);
    RING_BT(1, 256);
    RING_BT(1, 384);
    RING_BT(1, 512);
    RING_BT(1, 768);
    RING_BT(1, 1024);
    RING_BT(2, 256);
    RING_BT(2, 512);
    RING_BT(2, 1024);
    RING_BT(4, 256);
    RING_BT(4, 1024);
    RING_BT(12, 256);
    RING_BT(12, 1024);
#undef RING_BT
}

// sum_across's shape: the numbers behind this pick are in tools/chonk_ring_test.cu's part 3 table.
constexpr RingCfg RING_SUM_CFG = {1, 512, RingFence::RelAcq, true, true, true};

}  // namespace fnx::chonk
