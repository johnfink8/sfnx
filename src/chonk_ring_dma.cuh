// The chunk path's cross-card sum on the copy engines: my partial is packed into my own slot by an 8x512 kernel, the
// peer is told it is there (cuStreamWriteValue32 into its flag), and when my flag says the peer's slot is written, the
// peer's rows are *read* over the link by the copy engine (cudaMemcpyPeerAsync, one contiguous transfer -- both slots
// are packed at the sum's own width) into a local receive buffer, which the SM then adds: no SM store or load across
// the link, and no SM spinning for a tag.
//
// The direction is the one chonk_ring_chunk.cuh's kernel already argues for, and not by preference: a push -- the copy
// engine writing my payload into the peer's memory -- cannot be made correct on this box.  The payload arrives as
// remote writes, and cuStreamWaitValue32 satisfies the peer's wait when the *flag* write lands, which PCIe may deliver
// before the payload's tail; the flag that would fix that (CU_STREAM_WAIT_VALUE_FLUSH) is not supported here
// (cudaDevAttrCanFlushRemoteWrites is 0 on both V100s, tools/chonk_ring_dma_test.cu part 0).  Measured in the full
// path, the push form gave --check 60/64 and then 62/64 rows (max|dlogit| 8.8), and a diagnostic that had the host
// synchronize both cards between every publish and its consume gave 64/64 at 0.000e+00 -- the arithmetic was always
// right, the ordering was not.  A pull has no such window: the peer's payload writes are *its own local* stores, and
// the stream-level fence before its flag write is what __threadfence_system is, so once my wait sees the tag the peer's
// slot is there to be read.  That is exactly what the SM kernel has been doing since the pull rewrite.
//
// What the copy engine buys is the link read off the SMs: the pull kernel reads 786 KB from the peer with 4,096
// threads and adds as it reads, while a copy engine transfer of the same bytes is 79.5 us (9.9 GB/s, part 0) that the
// SM spends nothing on, the local pack is 6.0 us (130 GB/s) and the add 7.3 us (108 GB/s) -- so the exchange is: pack
// and flag, the peer's flag wait, the copy engine's read, the add.
//
// Where that wins: in lockstep (tools/chonk_ring_dma_test.cu parts 2-3, 200 exchanges, both cards entered together, us
// an exchange, the final event-done form) it is 123 vs the SM kernel's 141 at 64 rows on the wide sum (16x512: 120),
// 54 vs 51 on the 768-wide latent one, and from 256 rows up: 419 vs 491, 512 rows 846 vs 967, 1024 rows 1723 vs 1897,
// 4096 rows 6618 vs 7474 (13%).  In situ, with the compute kernels between exchanges, it was 2.8% *slower* on the
// prompt at a 64-row chunk (2418 tokens: 549.3 vs 565.1 tok/s, 4.402 vs 4.279 s) and at a 256-row chunk (546.3 vs
// 563.9, 4.426 vs 4.288 s): each exchange pays the peer's arrival skew at the flag wait, which the SM kernel absorbs
// inside its own grid.  chonk_rows.cu therefore keeps the SM kernel by default and takes this path only for a 4096-row
// exchange (where the lockstep says it wins 13% and the row path's other work can hide the hand-offs), or with
// CHONK_RING_DMA=1.
//   publish()   on the compute stream: pack upd into my slot, then write the tag into the peer's flag
//   gate()      on the compute stream: wait for my flag (the peer's slot is written), then record an event for the
//               DMA stream to go and read it
//   fetch()     on the DMA stream: wait for that event, copy the peer's slot into recv, then record a done event
//   consume()   on the compute stream: wait for that event, add recv into upd
//
// The split into four calls is so a caller with work of its own can run it between gate() and consume(); exchange()
// runs them in order.  A caller with two cards must run the four steps as four passes over the cards -- publish both,
// gate both, fetch both, consume both -- not card 0's whole exchange then card 1's: while one card's stream is parked
// in a cuStreamWaitValue32, a *kernel launch* on the other card blocks the host (measured: the pack launch for card 1
// never returns once card 0's stream holds the wait; the four passes go through).  chonk_rows.cu's sum_rows does
// that.
//
// One thing a stream cannot do: a peer copy queued directly behind a value wait on the same stream hangs (measured with
// a stepped probe: cuStreamWaitValue32 followed by cudaMemcpyPeerAsync on one stream never completes, while the same
// statements with the wait replaced by a recorded event go through).  Hence the event between gate() and fetch(): the
// tag wait is never in the DMA queue, and the copy follows an event wait, which is the order prefill.cu's ring uses.
//
// The exchanged slots are tag & 1, as the SM kernel's are: tag k and k+2 share one, which is safe because my publish
// for k+2 is behind my consume for k+1, and my consume for k+1 waits on my flag for k+1 -- which the peer writes only
// after its fetch for k has finished reading my slot for k.  The local receive buffer has two tags of slack (four,
// tag & 3): my add for k runs on my compute stream while a fetch into the same buffer at k+2 is gated only by the
// peer's publish for k+2, which only needs its consume for k+1, which needs my flag for k+1 -- written before my add
// for k.  At k+4 the chain closes: the peer's publish for k+4 needs its consume for k+3, which needs my flag for k+3,
// which is behind my consume for k on my own stream.
//
// Tags come from the caller, one unsigned per card, equal on the two cards and increasing for as long as the flags own
// their buffers (they are zeroed with the buffers, so the counter must be too -- chonk_rows.cu keeps it in RowsBuf next
// to ring_tag).  A captured CUDA graph cannot hold cuStreamWriteValue32/cuStreamWaitValue32 (chonk_ring.cuh, part 6:
// refused in a capture); the row path is the eager one, and the graph-captured token body does not come through here.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fnx::chonk {
namespace ring_dma {

// ---------------------------------------------------------------- error text
// 0 is success everywhere here (cudaError_t and CUresult both spell it 0); a failure leaves a line for the caller to
// put in its own message, since neither rck nor rbad can name a driver call.
inline char* errbuf() {
    static thread_local char b[256] = {};
    return b;
}
inline const char* error() { return errbuf(); }
inline int fail(const char* what, int code) {
    std::snprintf(errbuf(), 256, "%s: %d", what, code);
    return code != 0 ? code : -1;
}
#define RING_DMA_CK(call, what)                                                              \
    do {                                                                                     \
        const int e_ = (int) (call);                                                         \
        if (e_ != 0) return fail(what, e_);                                                  \
    } while (0)

// ---------------------------------------------------------------- the driver entry points
// The exchange needs two driver calls the runtime has no equivalent for.  They are fetched through the runtime
// (cudaGetDriverEntryPoint), so nothing that includes this header links -lcuda: prefill.cu does because it is built for
// the other models, and a chonk binary with this header and no -lcuda must still build.
struct Api {
    CUresult (*write32)(CUstream, CUdeviceptr, cuuint32_t, unsigned) = nullptr;
    CUresult (*wait32)(CUstream, CUdeviceptr, cuuint32_t, unsigned) = nullptr;
    bool ok() const { return write32 != nullptr && wait32 != nullptr; }
};

inline bool load_one(void** fn, const char* a, const char* b) {
    *fn = nullptr;
    cudaDriverEntryPointQueryResult st = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPoint(a, fn, cudaEnableDefault, &st) == cudaSuccess && *fn != nullptr) return true;
    if (b != nullptr && cudaGetDriverEntryPoint(b, fn, cudaEnableDefault, &st) == cudaSuccess && *fn != nullptr) return true;
    *fn = nullptr;
    cudaGetLastError();
    return false;
}

inline Api& api() {
    static Api a = [] {
        Api x;
        void *w = nullptr, *r = nullptr;
        // the header's own names resolve to the _v2 forms; both spellings are tried
        load_one(&w, "cuStreamWriteValue32", "cuStreamWriteValue32_v2");
        load_one(&r, "cuStreamWaitValue32", "cuStreamWaitValue32_v2");
        x.write32 = reinterpret_cast<decltype(x.write32)>(w);
        x.wait32 = reinterpret_cast<decltype(x.wait32)>(r);
        return x;
    }();
    return a;
}

// whether the wait's FLUSH variant is available (it is what a *push* would need, and it is 0 on V100)
inline bool can_flush_remote(int dev) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrCanFlushRemoteWrites, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return v != 0;
}

// ---------------------------------------------------------------- the local kernels
// dst[r][c] = src[r][c] for r < rows, c < n: my partial into my slot.  Flat over (row, float4) pairs, as the pull
// kernel's publish is, so a narrow width still fills the grid.
template <int BLOCKS, int THREADS>
__global__ __launch_bounds__(THREADS) void k_pack(float* __restrict__ dst, const float* __restrict__ src, int rows, int n,
                                                  int stride) {
    const int n4 = n / 4;
    const int tot = rows * n4;
    constexpr int STR = BLOCKS * THREADS;
    for (int i = (int) (blockIdx.x * THREADS + threadIdx.x); i < tot; i += STR) {
        const int r = i / n4;
        const int c = i - r * n4;
        reinterpret_cast<float4*>(dst + (size_t) r * n)[c] = reinterpret_cast<const float4*>(src + (size_t) r * stride)[c];
    }
}

// upd[r][c] += recv[r][c]: one round-to-nearest float add per element, the same add in the same order
// chonk_ring_chunk.cuh's kernel does (a float4's lanes are four independent scalar adds), so the sum is bit-identical
// to it.
//
// recv is read with __ldcg for the reason that kernel gives for its peer read: the line was read two exchanges ago out
// of the same address, and V100's L1 is not coherent with what the copy engine wrote into this card's L2, so a stale
// line here is silently wrong.
template <int BLOCKS, int THREADS>
__global__ __launch_bounds__(THREADS) void k_add(float* __restrict__ upd, const float* __restrict__ recv, int rows, int n,
                                                int stride) {
    const int n4 = n / 4;
    const int tot = rows * n4;
    constexpr int STR = BLOCKS * THREADS;
    for (int i = (int) (blockIdx.x * THREADS + threadIdx.x); i < tot; i += STR) {
        const int r = i / n4;
        const int c = i - r * n4;
        float4* u4 = reinterpret_cast<float4*>(upd + (size_t) r * stride);
        const float4 b = __ldcg(reinterpret_cast<const float4*>(recv + (size_t) r * n) + c);
        float4 a = u4[c];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        u4[c] = a;
    }
}

// The kernels' shape, CHONK_RING_DMA="<blocks>x<threads>".  Eight blocks of 512 was the pull kernel's shape and is this
// one's: 786 KB of local traffic is past the point where more blocks help.
inline void shape(int& blocks, int& threads) {
    blocks = 8;
    threads = 512;
    const char* e = std::getenv("CHONK_RING_DMA");
    if (e == nullptr || e[0] == '\0') return;
    const int b = std::atoi(e);
    const char* x = std::strchr(e, 'x');
    const int t = x != nullptr ? std::atoi(x + 1) : 512;
    if (b <= 0 || t <= 0 || t > 1024) return;
    blocks = b;
    threads = t;
}

#define RING_DMA_KT(K, B, T)                                                                  \
    if (blocks == (B) && threads == (T)) {                                                    \
        K<B, T><<<B, T, 0, st>>>(a, b_, rows, n, stride);                                      \
        return;                                                                               \
    }

inline void pack(float* dst, const float* src, int rows, int n, int stride, int blocks, int threads, cudaStream_t st) {
    if (rows <= 0 || n <= 0) return;
    float* a = dst;
    const float* b_ = src;
    RING_DMA_KT(k_pack, 1, 512)
    RING_DMA_KT(k_pack, 2, 512)
    RING_DMA_KT(k_pack, 4, 512)
    RING_DMA_KT(k_pack, 8, 512)
    RING_DMA_KT(k_pack, 12, 512)
    RING_DMA_KT(k_pack, 16, 512)
    RING_DMA_KT(k_pack, 8, 256)
    RING_DMA_KT(k_pack, 16, 256)
    k_pack<8, 512><<<rows * (n / 4) < 512 ? 1 : 8, 512, 0, st>>>(dst, src, rows, n, stride);
}

inline void add(float* upd, const float* recv, int rows, int n, int stride, int blocks, int threads, cudaStream_t st) {
    if (rows <= 0 || n <= 0) return;
    float* a = upd;
    const float* b_ = recv;
    RING_DMA_KT(k_add, 1, 512)
    RING_DMA_KT(k_add, 2, 512)
    RING_DMA_KT(k_add, 4, 512)
    RING_DMA_KT(k_add, 8, 512)
    RING_DMA_KT(k_add, 12, 512)
    RING_DMA_KT(k_add, 16, 512)
    RING_DMA_KT(k_add, 8, 256)
    RING_DMA_KT(k_add, 16, 256)
    k_add<8, 512><<<rows * (n / 4) < 512 ? 1 : 8, 512, 0, st>>>(upd, recv, rows, n, stride);
}

#undef RING_DMA_KT

// ---------------------------------------------------------------- one card's half of the exchange
// slots: my [2][cap][n] slot buffer, the peer's through nslots; flags: my [2] flag words (the peer writes them), the
// peer's through nflags.  All four are what chonk_rows.cu's RowsBuf already holds (ring_send and ring_flag, the peer's
// through its RowsBuf); recv is this ring's own [4][cap][n] buffer, where the peer's rows land.
struct Ctx {
    int dev = -1;
    int peer = -1;
    int cap = 0;                   // rows the slots and recv were sized for
    int n = 0;                     // their row width
    cudaStream_t dma = nullptr;    // this card's copy-engine stream: the peer read, and nothing else
    cudaEvent_t go[4] = {};        // compute -> dma: the tag wait is over, the peer's slot may be read
    cudaEvent_t done[4] = {};      // dma -> compute: recv's slot has its rows (an event, not a value flag: see below)
    float* slots = nullptr;        // [2][cap][n] mine
    float* nslots = nullptr;       // [2][cap][n] the peer's
    float* recv = nullptr;         // [4][cap][n] the peer's rows, copied locally
    unsigned* flags = nullptr;     // [2] mine, the peer writes them
    unsigned* nflags = nullptr;    // [2] the peer's, I write them
    bool flush = false;
    bool ok = false;
};

// the slots' allocated width: the widest sum the caller will ask for (chonk_rows.cu passes N)
inline int open(Ctx& c, int dev, int peer, float* slots, float* nslots, unsigned* flags, unsigned* nflags, int cap,
                int n) {
    if (c.ok) return 0;
    if (!api().ok()) return fail("ring dma: the driver's value-flag entry points", 1);
    if (cap <= 0 || n <= 0) return fail("ring dma: an empty ring", 1);
    c.dev = dev;
    c.peer = peer;
    c.cap = cap;
    c.n = n;
    c.slots = slots;
    c.nslots = nslots;
    c.flags = flags;
    c.nflags = nflags;
    c.flush = can_flush_remote(dev);
    int saved = -1;
    cudaGetDevice(&saved);
    cudaSetDevice(dev);
    const size_t bytes = 4 * (size_t) cap * n * sizeof(float);
    RING_DMA_CK(cudaMalloc((void**) &c.recv, bytes), "ring dma: recv");
    RING_DMA_CK(cudaMemset(c.recv, 0, bytes), "ring dma: recv");
    RING_DMA_CK(cudaStreamCreateWithFlags(&c.dma, cudaStreamNonBlocking), "ring dma: stream");
    for (int s = 0; s < 4; ++s) {
        RING_DMA_CK(cudaEventCreateWithFlags(&c.go[s], cudaEventDisableTiming), "ring dma: event");
        RING_DMA_CK(cudaEventCreateWithFlags(&c.done[s], cudaEventDisableTiming), "ring dma: event");
    }
    cudaSetDevice(saved);
    c.ok = true;
    return 0;
}

inline void close(Ctx& c) {
    if (c.recv != nullptr) {   // an open that failed after an allocation still owns it
        int saved = -1;
        cudaGetDevice(&saved);
        cudaSetDevice(c.dev);
        cudaFree(c.recv);
        cudaSetDevice(saved);
        c.recv = nullptr;
    }
    if (!c.ok) return;
    int saved = -1;
    cudaGetDevice(&saved);
    cudaSetDevice(c.dev);
    for (int s = 0; s < 4; ++s) {
        cudaEventDestroy(c.go[s]);
        cudaEventDestroy(c.done[s]);
    }
    cudaStreamDestroy(c.dma);
    cudaSetDevice(saved);
    c.dma = nullptr;
    c.ok = false;
}

// ---- the steps -------------------------------------------------------------------------------------------------
//
// The slot is tag & 1 and the receive buffer tag & 3; both are indexed by this exchange's rows*width, as the pull
// kernel indexes its slots, so an exchange narrower than the buffer's cap uses the front of every slot.

struct Stamp {   // optional: events for the caller to time the steps (nullptr in the row path)
    cudaEvent_t publish = nullptr;   // compute: about to pack and flag
    cudaEvent_t flagged = nullptr;   // compute: the tag is in the peer's flag
    cudaEvent_t prewait = nullptr;   // compute: about to wait for the peer's flag
    cudaEvent_t add = nullptr;       // compute: the add is done
};

// my partial into my slot, then the tag into the peer's flag: both local work, on `compute` (the flag's stream fence is
// what makes the packed rows visible to the peer before its wait can be satisfied)
inline int publish(Ctx& c, float* upd, int rows, int n, int stride, unsigned tag, cudaStream_t compute, int blocks,
                   int threads, Stamp* st = nullptr) {
    if (!c.ok) return fail("ring dma: open", 1);
    if (rows <= 0 || n <= 0) return 0;
    if (rows > c.cap || n > c.n) return fail("ring dma: an exchange wider than the slots", 1);
    const unsigned slot = tag & 1u;
    if (st != nullptr && st->publish != nullptr) RING_DMA_CK(cudaEventRecord(st->publish, compute), "ring dma: stamp");
    pack(c.slots + (size_t) slot * rows * n, upd, rows, n, stride, blocks, threads, compute);
    RING_DMA_CK(api().write32((CUstream) compute, (CUdeviceptr) (c.nflags + slot), tag, CU_STREAM_WRITE_VALUE_DEFAULT),
                "ring dma: flag write");
    if (st != nullptr && st->flagged != nullptr) RING_DMA_CK(cudaEventRecord(st->flagged, compute), "ring dma: stamp");
    return 0;
}

// wait for the peer's flag for the tag, then hand the go-ahead to the DMA stream through an event
inline int gate(Ctx& c, int rows, int n, unsigned tag, cudaStream_t compute, Stamp* st = nullptr) {
    if (!c.ok) return fail("ring dma: open", 1);
    if (rows <= 0 || n <= 0) return 0;
    const unsigned slot = tag & 1u, rs = tag & 3u;
    const unsigned wf = CU_STREAM_WAIT_VALUE_GEQ | (c.flush ? CU_STREAM_WAIT_VALUE_FLUSH : 0u);
    if (st != nullptr && st->prewait != nullptr) RING_DMA_CK(cudaEventRecord(st->prewait, compute), "ring dma: stamp");
    RING_DMA_CK(api().wait32((CUstream) compute, (CUdeviceptr) (c.flags + slot), tag, wf), "ring dma: flag wait");
    RING_DMA_CK(cudaEventRecord(c.go[rs], compute), "ring dma: go event");
    return 0;
}

// on the DMA stream: the peer's rows for the tag into recv, then a done event for the compute stream.  An event and
// not a local value flag: a value wait parked on one card's stream makes a kernel launch on the *other* card block
// the host until it clears (the same quirk as the header's note on a copy behind a value wait), which cost a whole
// copy per exchange in situ (4.681 s rather than 4.402 s at a 64-row chunk).
inline int fetch(Ctx& c, int rows, int n, int stride, unsigned tag, Stamp* st = nullptr) {
    (void) stride;   // the fetch moves two slot buffers of the same layout: width n on both sides
    if (!c.ok) return fail("ring dma: open", 1);
    if (rows <= 0 || n <= 0) return 0;
    if (rows > c.cap || n > c.n) return fail("ring dma: an exchange wider than the slots", 1);
    const unsigned slot = tag & 1u, rs = tag & 3u;
    RING_DMA_CK(cudaStreamWaitEvent(c.dma, c.go[rs], 0), "ring dma: go wait");
    float* dst = c.recv + (size_t) rs * rows * n;
    const float* src = c.nslots + (size_t) slot * rows * n;
    RING_DMA_CK(cudaMemcpyPeerAsync(dst, c.dev, src, c.peer, (size_t) rows * n * sizeof(float), c.dma),
                "ring dma: peer copy");
    RING_DMA_CK(cudaEventRecord(c.done[rs], c.dma), "ring dma: done event");
    return 0;
}

// on the compute stream: the fetch's rows are there, add them
inline int consume(Ctx& c, float* upd, int rows, int n, int stride, unsigned tag, cudaStream_t compute, int blocks,
                   int threads, Stamp* st = nullptr) {
    if (!c.ok) return fail("ring dma: open", 1);
    if (rows <= 0 || n <= 0) return 0;
    if (rows > c.cap || n > c.n) return fail("ring dma: an exchange wider than the slots", 1);
    const unsigned rs = tag & 3u;
    RING_DMA_CK(cudaStreamWaitEvent(compute, c.done[rs], 0), "ring dma: fetch wait");
    add(upd, c.recv + (size_t) rs * rows * n, rows, n, stride, blocks, threads, compute);
    if (st != nullptr && st->add != nullptr) RING_DMA_CK(cudaEventRecord(st->add, compute), "ring dma: stamp");
    return 0;
}

// the exchange the row path runs: publish (compute), the flag wait and go-ahead (compute), the peer read (DMA), the add
// (compute).  The steps are separate calls so a caller with work of its own can issue it between gate() and consume().
inline int exchange(Ctx& c, float* upd, int rows, int n, int stride, unsigned tag, cudaStream_t compute, int blocks,
                    int threads, Stamp* st = nullptr) {
    if (rows <= 0 || n <= 0) return 0;
    int e = publish(c, upd, rows, n, stride, tag, compute, blocks, threads, st);
    if (e != 0) return e;
    e = gate(c, rows, n, tag, compute, st);
    if (e != 0) return e;
    e = fetch(c, rows, n, stride, tag, st);
    if (e != 0) return e;
    return consume(c, upd, rows, n, stride, tag, compute, blocks, threads, st);
}

}  // namespace ring_dma
}  // namespace fnx::chonk
