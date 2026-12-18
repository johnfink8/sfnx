// The chunk path's cross-card sum on the copy engines (src/chonk_ring_dma.cuh) against the SM kernel it replaces
// (src/chonk_ring_chunk.cuh), measured on the same box:
//
//   part 0  the link on its own: the copy engine's 1D and 2D peer transfers, the local add kernel, the flag write and
//           an already-satisfied wait, and whether this card's wait can flush remote writes.
//   part 1  bit-identity: the DMA exchange against chonk_ring_chunk's pull kernel over 48 consecutive tags, widths
//           3072 and 768, rows 64 and 256 -- memcmp of every upd word.
//   part 2  cost per exchange in lockstep (both cards entering together, so the rendezvous is the link's own latency):
//           wall us and the halves' own medians, per width and add shape, plus 512- and 4096-row exchanges (the shape
//           the 4096-row chunk needs).
//   part 3  what a chunk's ring stage costs: the measured median per exchange times the in-situ widths per chunk
//           (72 x 3072 + 28 x 768 at T=64) against the ring_chunk kernel's in-situ 113-128 / 36-38 us.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -o bin/chonk_ring_dma_test \
//            tools/chonk_ring_dma_test.cu
// Run:   CUDA_VISIBLE_DEVICES=1,2 bin/chonk_ring_dma_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../src/chonk_ring_chunk.cuh"
#include "../src/chonk_ring_dma.cuh"

#define CK(x)                                                                                          \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

using namespace fnx::chonk;

static constexpr int N = 3072;   // sum_across's widest row, and the slots' per-row stride
static constexpr int LAT = 768;  // the MoE latent's width
static constexpr int MAXROWS = 4096;

static int g_fail = 0;
static unsigned g_tag = 0;   // the copy-engine ring's tag: monotonic for the life of its buffers

// ---- the reference ---------------------------------------------------------------------------------
// chonk_ring_chunk.cuh's kernel, the exchange chonk_rows.cu runs today: the pull direction (this card's partial into
// its own slot, the peer's slot read over the link and added as it is read).
static void ref_push(float* upd, float* send, float* recv, unsigned* sig_out, const volatile unsigned* sig_in,
                     unsigned* cnt, unsigned* tagw, int n_rows, int n, int stride, cudaStream_t st) {
    ring_chunk::push(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n, stride, 8, 512, st);
}

// ---- helpers ---------------------------------------------------------------------------------------

__device__ __forceinline__ float h2f(unsigned h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (float) (h & 0xffffffu) / 8388608.0f - 1.0f;
}

__global__ void k_fill(float* __restrict__ p, int n, unsigned seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = h2f(seed * 1000003u + (unsigned) i);
}

struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    float* upd = nullptr;       // the reference path's partial
    float* upd2 = nullptr;      // the DMA path's partial (both start from the same values)
    float* send = nullptr;      // the reference path's slots
    float* slots = nullptr;     // the DMA path's slots (mine; the peer's publishes land here)
    unsigned* flags = nullptr;  // [2] the reference kernel's
    unsigned* dflags = nullptr; // [2] the DMA exchange's (kept apart: the two paths would overwrite each other's tags)
    unsigned* tag = nullptr;
    unsigned* cnt = nullptr;
};

static Card g_c[2];

static void reset(Card& c, unsigned seed, int rows) {
    CK(cudaSetDevice(c.dev));
    CK(cudaMemsetAsync(c.send, 0, 2 * (size_t) rows * N * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.slots, 0, 2 * (size_t) rows * N * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.flags, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.dflags, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.tag, 0, sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.cnt, 0, 2 * sizeof(unsigned), c.st));
    const int n = rows * N;
    k_fill<<<(n + 255) / 256, 256, 0, c.st>>>(c.upd, n, seed);
    k_fill<<<(n + 255) / 256, 256, 0, c.st>>>(c.upd2, n, seed);
    CK(cudaStreamSynchronize(c.st));
}

// ---- part 0 ----------------------------------------------------------------------------------------

static void bench_call(const char* what, double bytes, int iters, cudaStream_t st, const std::function<void()>& body) {
    for (int i = 0; i < 3; ++i) body();
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double best = 1e18;
    for (int r = 0; r < 15; ++r) {
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) body();
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, (double) ms * 1000.0 / iters);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    if (bytes > 0)
        std::printf("  %-46s %8.1f us  %5.2f GB/s\n", what, best, bytes / best / 1e3);
    else
        std::printf("  %-46s %8.2f us\n", what, best);
    std::fflush(stdout);
}

static void part_link() {
    std::printf("part 0  the link, the local add and the flags on their own (min of 15 x 10)\n");
    Card& a = g_c[0];
    Card& b = g_c[1];
    const double wide = (double) 64 * N * 4, lat = (double) 64 * LAT * 4;
    CK(cudaSetDevice(a.dev));
    bench_call("cudaMemcpyPeerAsync, 786 KB (3072-wide slot)", wide, 10, a.st,
               [&] { CK(cudaMemcpyPeerAsync(b.slots, b.dev, a.slots, a.dev, (size_t) wide, a.st)); });
    bench_call("cudaMemcpyPeerAsync, 196 KB (768-wide slot)", lat, 10, a.st,
               [&] { CK(cudaMemcpyPeerAsync(b.slots, b.dev, a.slots, a.dev, (size_t) lat, a.st)); });
    for (int width : {N, LAT})
        bench_call(width == N ? "the pack kernel, 786 KB local (8x512)" : "the pack kernel, 196 KB local (8x512)",
                   (double) 64 * width * 4, 10, a.st, [&] {
                       ring_dma::pack(a.slots, a.upd, 64, width, N, 8, 512, a.st);
                   });
    for (int width : {N, LAT})
        bench_call(width == N ? "the add kernel, 786 KB local (8x512)" : "the add kernel, 196 KB local (8x512)",
                   (double) 64 * width * 4, 10, a.st, [&] {
                       ring_dma::add(a.upd, a.slots, 64, width, N, 8, 512, a.st);
                   });
    bench_call("cuStreamWriteValue32 into the peer's flag", 0, 100, a.st, [&] {
        static unsigned v = 0;
        CK((cudaError_t) ring_dma::api().write32((CUstream) a.st, (CUdeviceptr) b.dflags, ++v, 0));
    });
    // a wait on a flag that is already past the value: the memop's own cost, with the data there
    {
        CK(cudaSetDevice(a.dev));
        // GEQ is cyclic: a flag 0xff..ff would have to wrap around to reach 1, so hold the word at the value waited for
        CK(cudaMemsetAsync(a.dflags, 0, 2 * sizeof(unsigned), a.st));
        CK(cudaMemsetAsync(a.dflags + 1, 2, sizeof(unsigned), a.st));
        CK(cudaStreamSynchronize(a.st));
        bench_call("cuStreamWaitValue32, already satisfied", 0, 100, a.st, [&] {
            CK((cudaError_t) ring_dma::api().wait32((CUstream) a.st, (CUdeviceptr) (a.dflags + 1), 2u,
                                                    CU_STREAM_WAIT_VALUE_GEQ |
                                                        (ring_dma::can_flush_remote(a.dev) ? CU_STREAM_WAIT_VALUE_FLUSH : 0u)));
        });
    }
    std::printf("  can flush remote writes: dev %d %d, dev %d %d;  driver entry points %s\n", a.dev,
                (int) ring_dma::can_flush_remote(a.dev), b.dev, (int) ring_dma::can_flush_remote(b.dev),
                ring_dma::api().ok() ? "loaded" : "MISSING");
    std::fflush(stdout);
}

// The exchange for both cards, with every card's kernels enqueued before any stream is parked in a value wait: a
// kernel launch on the other card blocks the host while a stream in this process is waiting on a value flag
// (measured: publish(0)..consume(0) then publish(1) hangs the host in the pack launch; the same steps as four passes
// go through -- /tmp/lprobe-style, and the row path in chonk_rows.cu does the same four passes).
static void exchange_both(ring_dma::Ctx* ctx, int rows, int width, unsigned tag, int blocks, int threads,
                          ring_dma::Stamp* st) {
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        const int e = ring_dma::publish(ctx[k], g_c[k].upd2, rows, width, N, tag, g_c[k].st, blocks, threads,
                                        st != nullptr ? &st[k] : nullptr);
        if (e != 0) std::exit(2);
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        const int e = ring_dma::gate(ctx[k], rows, width, tag, g_c[k].st, st != nullptr ? &st[k] : nullptr);
        if (e != 0) std::exit(2);
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        const int e = ring_dma::fetch(ctx[k], rows, width, N, tag, nullptr);
        if (e != 0) std::exit(2);
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        const int e = ring_dma::consume(ctx[k], g_c[k].upd2, rows, width, N, tag, g_c[k].st, blocks, threads,
                                        st != nullptr ? &st[k] : nullptr);
        if (e != 0) std::exit(2);
    }
}

// ---- part 1 ----------------------------------------------------------------------------------------

static void part_identity(const std::vector<std::pair<int, int>>& rows_widths) {
    std::printf("\npart 1  bit-identity vs rows_ring_push_kernel: 48 tags, both slots, memcmp of every word\n");
    ring_dma::Ctx ctx[2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        const int e = ring_dma::open(ctx[k], g_c[k].dev, g_c[1 - k].dev, g_c[k].slots, g_c[1 - k].slots,
                                     g_c[k].dflags, g_c[1 - k].dflags, MAXROWS, N);
        if (e != 0) {
            std::printf("  open failed: %s\n", ring_dma::error());
            ++g_fail;
            return;
        }
    }
    for (auto rw : rows_widths) {
        const int rows = rw.first, width = rw.second;
        for (int k = 0; k < 2; ++k) reset(g_c[k], 11u + (unsigned) k * 37u, rows);
        const int ntags = std::getenv("RING_DMA_TAGS") != nullptr ? std::atoi(std::getenv("RING_DMA_TAGS")) : 48;
        for (int t = 0; t < ntags; ++t) {
            const unsigned tag = ++g_tag;

            if (std::getenv("RING_DMA_TRACE") != nullptr) std::fprintf(stderr, "[t%u]", tag);
            for (int k = 0; k < 2; ++k) {
                Card& cd = g_c[k];
                Card& p = g_c[1 - k];
                CK(cudaSetDevice(cd.dev));
                // the reference: pull (my partial into my own slot, the peer's slot read over the link)
                ref_push(cd.upd, cd.send, p.send, p.flags, cd.flags, cd.cnt, cd.tag, rows, width, N, cd.st);
            }
            exchange_both(ctx, rows, width, tag, 8, 512, nullptr);
        }
        int bad = 0;
        std::vector<float> hr, hc;
        for (int k = 0; k < 2; ++k) {
            Card& cd = g_c[k];
            CK(cudaSetDevice(cd.dev));
            CK(cudaStreamSynchronize(cd.st));
            CK(cudaStreamSynchronize(ctx[k].dma));
            hr.resize((size_t) rows * N);
            hc.resize((size_t) rows * N);
            CK(cudaMemcpy(hr.data(), cd.upd, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hc.data(), cd.upd2, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < rows * N; ++i) {
                if (std::memcmp(&hr[(size_t) i], &hc[(size_t) i], sizeof(float)) != 0) {
                    if (bad < 4)
                        std::printf("  dev %d row %d col %d: ref %.9g dma %.9g\n", cd.dev, i / N, i % N, (double) hr[i],
                                    (double) hc[i]);
                    ++bad;
                }
            }
        }
        if (bad == 0) {
            std::printf("  rows %4d width %4d  %d exchanges  ok\n", rows, width, ntags);
        } else {
            std::printf("  rows %4d width %4d  %d differing words\n", rows, width, bad);
            ++g_fail;
        }
        std::fflush(stdout);
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        ring_dma::close(ctx[k]);
    }
}

// ---- part 2 ----------------------------------------------------------------------------------------

struct Run {
    double us = 0;
    double copy = 0, flag = 0, waitadd = 0;   // medians, us (CE modes)
};

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(size_t) (q * (double) (v.size() - 1))];
}

enum Mode { SM_PULL = 0, CE = 1 };

// e exchanges back to back, both cards entered together (so the rendezvous is the link's own latency)
static Run run_lockstep(ring_dma::Ctx* ctx, int rows, int width, int e, Mode mode, int blocks, int threads) {
    Run r;
    for (int k = 0; k < 2; ++k) reset(g_c[k], 3u + (unsigned) k, rows);
    cudaEvent_t ev[2][2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventCreate(&ev[k][0]));
        CK(cudaEventCreate(&ev[k][1]));
        CK(cudaEventRecord(ev[k][0], g_c[k].st));
    }
    ring_dma::Stamp st[2] = {};
    std::vector<double> copy, flag, waitadd;
    if (mode != SM_PULL)
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            CK(cudaEventCreate(&st[k].publish));
            CK(cudaEventCreate(&st[k].flagged));
            CK(cudaEventCreate(&st[k].prewait));
            CK(cudaEventCreate(&st[k].add));
        }
    for (int i = 0; i < e; ++i) {
        const unsigned tag = ++g_tag;
        if (mode == SM_PULL) {
            for (int k = 0; k < 2; ++k) {
                Card& cd = g_c[k];
                CK(cudaSetDevice(cd.dev));
                Card& p = g_c[1 - k];
                ref_push(cd.upd, cd.send, p.send, p.flags, cd.flags, cd.cnt, cd.tag, rows, width, N, cd.st);
            }
        } else {
            exchange_both(ctx, rows, width, tag, blocks, threads, st);
        }
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventRecord(ev[k][1], g_c[k].st));
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventSynchronize(ev[k][1]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ev[k][0], ev[k][1]));
        r.us = std::max(r.us, (double) ms * 1000.0 / (double) e);
        CK(cudaEventDestroy(ev[k][0]));
        CK(cudaEventDestroy(ev[k][1]));
        if (mode != SM_PULL) {
            CK(cudaEventSynchronize(st[k].add));
            CK(cudaStreamSynchronize(g_c[k].st));
            CK(cudaStreamSynchronize(ctx[k].dma));
            float d = 0;
            CK(cudaEventElapsedTime(&d, st[k].publish, st[k].flagged));
            flag.push_back((double) d * 1000.0);
            waitadd.push_back((double) d * 1000.0);
            CK(cudaEventDestroy(st[k].publish));
            CK(cudaEventDestroy(st[k].flagged));
            CK(cudaEventDestroy(st[k].prewait));
            CK(cudaEventDestroy(st[k].add));
        }
    }
    r.copy = pct(copy, 0.5);
    r.flag = pct(flag, 0.5);
    r.waitadd = pct(waitadd, 0.5);
    return r;
}

static const char* mode_name(Mode m) { return m == SM_PULL ? "SM" : "CE"; }

static void part_cost(ring_dma::Ctx* ctx) {
    std::printf("\npart 2  cost per exchange in lockstep, 200 back to back, both cards entering together (us)\n");
    std::printf("    rows width form add     wall | pack+flag  wait+add  (medians; SM = ring_chunk's pull kernel, CE =\n");
    std::printf("                                       chonk_ring_dma: publish+gate on compute, fetch on the DMA stream)\n");
    for (int width : {N, LAT}) {
        const Run ref = run_lockstep(ctx, 64, width, 200, SM_PULL, 8, 512);
        std::printf("      64 %5d SM   -     %6.1f |  (ring_chunk::push pull 8x512, what runs today)\n", width, ref.us);
        for (Mode m : {CE})
            for (auto sh : {std::pair<int, int>{4, 512}, std::pair<int, int>{8, 512}, std::pair<int, int>{16, 512}}) {
                const Run r = run_lockstep(ctx, 64, width, 200, m, sh.first, sh.second);
                std::printf("      64 %5d %-4s %dx%-3d %6.1f | %9.1f %9.1f\n", width, mode_name(m), sh.first,
                            sh.second, r.us, r.flag, r.waitadd);
            }
    }
    for (int rows : {256, 512, 1024, 4096}) {
        const int iters = rows >= 4096 ? 12 : (rows >= 1024 ? 24 : 40);
        const Run a = run_lockstep(ctx, rows, N, iters, SM_PULL, 8, 512);
        const Run c = run_lockstep(ctx, rows, N, iters, CE, 8, 512);
        std::printf("    %4d %5d SM   -     %6.1f | CE %6.1f  (pack+flag %.1f, wait+add %.1f)\n", rows, N, a.us,
                    c.us, c.flag, c.waitadd);
    }
    std::fflush(stdout);
}

// ---- main ------------------------------------------------------------------------------------------

int main() {
    int ncards = 0;
    CK(cudaGetDeviceCount(&ncards));
    if (ncards < 2) {
        std::printf("need two cards\n");
        return 1;
    }
    for (int k = 0; k < 2; ++k) {
        Card& c = g_c[k];
        c.dev = k;
        CK(cudaSetDevice(k));
        CK(cudaStreamCreate(&c.st));
        CK(cudaMalloc((void**) &c.upd, (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void**) &c.upd2, (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void**) &c.send, 2 * (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void**) &c.slots, 2 * (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void**) &c.flags, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void**) &c.dflags, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void**) &c.tag, sizeof(unsigned)));
        CK(cudaMalloc((void**) &c.cnt, 2 * sizeof(unsigned)));
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(k));
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - k, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            std::printf("dev %d: no peer access (%s)\n", k, cudaGetErrorString(e));
            return 1;
        }
        cudaGetLastError();
        cudaDeviceProp pr;
        CK(cudaGetDeviceProperties(&pr, k));
        std::printf("dev %d: %s\n", k, pr.name);
    }

    part_link();
    part_identity({{64, N}, {64, LAT}, {256, N}, {256, LAT}});
    if (g_fail) {
        std::printf("identity failed; no timing\n");
        return 1;
    }
    ring_dma::Ctx ctx[2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        if (ring_dma::open(ctx[k], g_c[k].dev, g_c[1 - k].dev, g_c[k].slots, g_c[1 - k].slots, g_c[k].dflags,
                           g_c[1 - k].dflags, MAXROWS, N) != 0) {
            std::printf("open failed: %s\n", ring_dma::error());
            return 1;
        }
    }
    part_cost(ctx);
    std::printf("\npart 3  a T=64 chunk's ring stage: 72 x 3072-wide + 28 x 768-wide exchanges (medians, us)\n");
    for (int width : {N, LAT}) {
        const Run a = run_lockstep(ctx, 64, width, 200, SM_PULL, 8, 512);
        const Run c = run_lockstep(ctx, 64, width, 200, CE, 8, 512);
        const int count = width == N ? 72 : 28;
        std::printf("    width %4d x %2d: SM %6.1f -> %.2f ms | CE %6.1f -> %.2f ms\n", width, count, a.us,
                    a.us * count / 1000.0, c.us, c.us * count / 1000.0);
    }
    double ssum = 0, csum = 0;
    for (int width : {N, LAT}) {
        const int count = width == N ? 72 : 28;
        ssum += run_lockstep(ctx, 64, width, 200, SM_PULL, 8, 512).us * count;
        csum += run_lockstep(ctx, 64, width, 200, CE, 8, 512).us * count;
    }
    std::printf("    chunk total:   SM %.2f ms | CE %.2f ms\n", ssum / 1000.0, csum / 1000.0);
    std::printf("\n%s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
