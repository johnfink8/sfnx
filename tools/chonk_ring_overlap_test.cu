// The cross-card sum on the copy engines against the SM pull (chonk_ring_chunk.cuh), and the overlap the copy engine
// makes possible: the exchange is issued where the partial is produced and consumed where the value is needed, so the
// link read runs under the card's own compute instead of in front of it.
//
//   part 0  the link's floor at the ring's real message sizes (16 KB - 4 MB), both directions at once with one event
//           handoff a message: the copy-engine pull (chonk_ring_chunk's Pipe), per card, against the SM pull
//           (push(), the kernel the row path runs by default) on the same bytes.
//   part 1  bit-identity: the Pipe against push() over 48 consecutive tags, widths 3072 and 768, rows 64 / 256 /
//           1024 / 2418 -- memcmp of every upd word.
//   part 2  the in-situ shapes: an exchange of 2418 rows at the widths a 2418-token chunk sums (3072, 768), the SM
//           path against the Pipe, and what a pass of 40 layers comes to.
//   part 3  the overlap: a compute kernel of a chosen duration on the compute stream between publish and consume.
//           Wall time against the two halves run in sequence, for compute shorter and longer than the read; first an
//           ALU chain, then a memory-bound stream (k_scan) -- the second is what an in-situ layer puts the link under.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -o bin/chonk_ring_overlap_test \
//            tools/chonk_ring_overlap_test.cu
// Run:   CUDA_VISIBLE_DEVICES=1,2 bin/chonk_ring_overlap_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/chonk_ring_chunk.cuh"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

using namespace fnx::chonk;

static constexpr int N = 3072;    // the widest row the sums run at
static constexpr int LAT = 768;   // the MoE latent's width
static constexpr int MAXROWS = 4096;

static int g_fail = 0;

// ---- one card's buffers ------------------------------------------------------------------------------

struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;     // the compute stream
    float *upd = nullptr;          // [MAXROWS][N] the partial, both paths start from the same values
    float *upd2 = nullptr;         // [MAXROWS][N] the Pipe's partial
    float *send = nullptr;         // [2][MAXROWS][N] the SM pull's slots
    unsigned *flags = nullptr;     // [2] its flags
    unsigned *cnt = nullptr;       // [2] its arrival counters
    unsigned *tag = nullptr;       // [1]
    float *slots = nullptr;        // [2][MAXROWS][N] the Pipe's slots
    float *recv = nullptr;         // [4][MAXROWS][N]
    unsigned *dflags = nullptr;    // [2] the Pipe's flags
    float *burn = nullptr;         // [BURN] the overlap test's compute (an ALU chain)
    float *scan = nullptr;         // [SCAN] a memory-bound compute: streaming reads at the card's bandwidth
    bool peer = false;
};

static Card g_c[2];

__device__ __forceinline__ float h2f(unsigned h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (float) (h & 0xffffffu) / 8388608.0f - 1.0f;
}

__global__ void k_fill(float * __restrict__ p, int n, unsigned seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = h2f(seed * 1000003u + (unsigned) i);
}

// both paths start from the same partials and the same zeroed slots and flags
static void reset(Card & c, unsigned seed, int rows) {
    const int n = rows * N;
    CK(cudaSetDevice(c.dev));
    CK(cudaMemsetAsync(c.send, 0, 2 * (size_t) rows * N * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.slots, 0, 2 * (size_t) rows * N * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.flags, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.dflags, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.tag, 0, sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.cnt, 0, 2 * sizeof(unsigned), c.st));
    k_fill<<<(n + 255) / 256, 256, 0, c.st>>>(c.upd, n, seed);
    k_fill<<<(n + 255) / 256, 256, 0, c.st>>>(c.upd2, n, seed);
    CK(cudaStreamSynchronize(c.st));
}

// the elapsed us of a sequence on one stream, e0 recorded before its work is enqueued
struct Bracket {
    cudaEvent_t a = nullptr, b = nullptr;
    int dev = 0;
    Bracket(int d, cudaStream_t st) : dev(d) {
        CK(cudaSetDevice(dev));
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, st));
    }
    double us(cudaStream_t st) {
        CK(cudaSetDevice(dev));
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
        return (double) ms * 1000.0;
    }
};

// ---- helpers -----------------------------------------------------------------------------------------


// the overlap test's stand-in for "the layer's own compute": a dependent FMA chain over a buffer, so it costs time
// without touching anything the ring owns.  80 blocks of 512 = the whole card.
static constexpr int BURN = 4 << 20;   // floats
__global__ __launch_bounds__(512) void k_burn(float * __restrict__ p, int iters) {
    const int gid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float a = p[gid % BURN], b = a + 1.0f, c = a + 2.0f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, 1.000001f, b);
        b = fmaf(b, 0.999999f, c);
        c = fmaf(c, 1.000002f, a);
    }
    if (a == 1234.5f) p[gid % BURN] = b + c;   // never taken; keeps the chain alive
}


// ---- part 0 ------------------------------------------------------------------------------------------
//
// One message a call: card 0's copy engine reads the peer's buffer while card 1's reads card 0's, then one event a
// message is handed to each card's compute stream (the handoff the Pipe uses, and the only ordering on the transfer).
// Timed on each card's dma stream, so the number is the link's.

struct Pipe0 {
    cudaStream_t dma = nullptr;
    cudaEvent_t done[4] = {};
    float *dst = nullptr;
    float *src = nullptr;
    int dev = 0;
};

static void p0_open(Pipe0 & p, Card & c, Card & peer) {
    p.dev = c.dev;
    p.dst = c.recv;
    p.src = peer.slots;   // the peer's memory: the copy reads it over the link
    CK(cudaSetDevice(c.dev));
    CK(cudaStreamCreateWithFlags(&p.dma, cudaStreamNonBlocking));
    for (int s = 0; s < 4; ++s) CK(cudaEventCreateWithFlags(&p.done[s], cudaEventDisableTiming));
}

static double p0_run(Pipe0 p[2], size_t bytes, int iters) {
    cudaEvent_t e0[2], e1[2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventCreate(&e0[k]));
        CK(cudaEventCreate(&e1[k]));
        CK(cudaEventRecord(e0[k], p[k].dma));
    }
    for (int i = 0; i < iters; ++i) {
        const unsigned rs = (unsigned) i & 3u;
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            CK(cudaMemcpyPeerAsync(p[k].dst + (size_t) rs * bytes / sizeof(float), p[k].dev,
                                   p[k].src + (size_t) rs * bytes / sizeof(float), 1 - p[k].dev, bytes, p[k].dma));
            CK(cudaEventRecord(p[k].done[rs], p[k].dma));
            CK(cudaStreamWaitEvent(g_c[k].st, p[k].done[rs], 0));   // the one event handoff a message
        }
    }
    double best = 1e18;
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventRecord(e1[k], p[k].dma));
        CK(cudaEventSynchronize(e1[k]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0[k], e1[k]));
        best = std::min(best, (double) ms * 1000.0 / (double) iters);
        CK(cudaEventDestroy(e0[k]));
        CK(cudaEventDestroy(e1[k]));
    }
    return best;
}

static void part_floor() {
    std::printf("part 0  the link at the ring's message sizes, both directions at once, one event handoff a message\n");
    std::printf("        (min of 5 x iters; GB/s per card -- both cards copy in both directions at once)\n");
    std::printf("    %-10s %10s %10s | %10s %10s %10s\n", "bytes", "CE us", "CE GB/s", "SM us", "SM GB/s", "SM/CE");
    Pipe0 p[2];
    for (int k = 0; k < 2; ++k) p0_open(p[k], g_c[k], g_c[1 - k]);
    for (size_t bytes : {(size_t) 16 << 10, (size_t) 64 << 10, (size_t) 256 << 10, (size_t) 1 << 20, (size_t) 4 << 20}) {
        const int iters = bytes <= (64 << 10) ? 200 : (bytes <= (1 << 20) ? 40 : 12);
        const int rows = (int) (bytes / (1024 * sizeof(float)));   // a 1024-wide slot of this many rows is `bytes`
        double ce = 1e18, sm = 1e18;
        for (int r = 0; r < 5; ++r) ce = std::min(ce, p0_run(p, bytes, iters));
        // the SM path on the same bytes: pull's publish + tag + peer read + add, both cards entered together
        if (rows >= 1) {
            for (int r = 0; r < 5; ++r) {
                for (int k = 0; k < 2; ++k) reset(g_c[k], 2u + (unsigned) k, rows);
                Bracket br(g_c[0].dev, g_c[0].st);
                for (int k = 0; k < 2; ++k) {
                    Card & cd = g_c[k];
                    Card & pe = g_c[1 - k];
                    CK(cudaSetDevice(cd.dev));
                    ring_chunk::push(cd.upd, cd.send, pe.send, pe.flags, cd.flags, cd.cnt, cd.tag, rows, 1024, N,
                                     8, 512, cd.st);
                }
                sm = std::min(sm, br.us(g_c[0].st));
            }
        }
        const double gb = (double) bytes / 1e9;
        std::printf("    %-10zu %10.1f %10.2f | %10.1f %10.2f %10.2f\n", bytes, ce, gb / ce * 1e6, sm, gb / sm * 1e6,
                    sm / ce);
        std::fflush(stdout);
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        for (int s = 0; s < 4; ++s) cudaEventDestroy(p[k].done[s]);
        cudaStreamDestroy(p[k].dma);
    }
}

// ---- part 1 ------------------------------------------------------------------------------------------
//
// The same partial on both paths, 48 tags, every word compared: the Pipe's exchange against push() (the pull kernel).

static void part_identity(const std::vector<std::pair<int, int>> & shapes, ring_chunk::Pipe * pipe, unsigned * seq) {
    std::printf("\npart 1  bit-identity: the Pipe against push(), 48 tags, both slots, every word\n");
    for (auto sh : shapes) {
        const int rows = sh.first, width = sh.second;
        for (int k = 0; k < 2; ++k) reset(g_c[k], 11u + (unsigned) k * 37u, rows);
        // the reference first, into upd, then a copy of its result into upd2 and the deterministic start back into
        // upd for the Pipe (k_fill(5) is what main put there)
        for (int t = 0; t < 48; ++t) {
            for (int k = 0; k < 2; ++k) {
                Card & cd = g_c[k];
                Card & pe = g_c[1 - k];
                CK(cudaSetDevice(cd.dev));
                ring_chunk::push(cd.upd, cd.send, pe.send, pe.flags, cd.flags, cd.cnt, cd.tag, rows, width, N, 8, 512,
                                 cd.st);
            }
        }
        for (int k = 0; k < 2; ++k) {
            Card & cd = g_c[k];
            CK(cudaSetDevice(cd.dev));
            CK(cudaMemcpyAsync(cd.upd2, cd.upd, (size_t) rows * N * sizeof(float), cudaMemcpyDefault, cd.st));
            k_fill<<<(rows * N + 255) / 256, 256, 0, cd.st>>>(cd.upd, rows * N, 11u + (unsigned) k * 37u);
        }
        for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
        // then the Pipe, from that same start
        // the Pipe's own tags start from 1 against zeroed flags
        for (int k = 0; k < 2; ++k) CK(cudaMemsetAsync(g_c[k].dflags, 0, 2 * sizeof(unsigned), g_c[k].st));
        for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
        unsigned tag = 0;
        for (int t = 0; t < 48; ++t) {
            ++tag;
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(g_c[k].dev));
                ring_chunk::pipe_publish(pipe[k], g_c[k].upd, rows, width, N, tag, g_c[k].st, 8, 512);
            }
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(g_c[k].dev));
                const int e = ring_chunk::pipe_fetch(pipe[k], rows, width, tag);
                if (e != 0) {
                    std::printf("    fetch failed on dev %d: %d\n", k, e);
                    std::exit(2);
                }
            }
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(g_c[k].dev));
                if (ring_chunk::pipe_consume(pipe[k], g_c[k].upd, rows, width, N, tag, g_c[k].st, 8, 512) != 0) {
                    std::printf("    consume failed\n");
                    std::exit(2);
                }
            }
        }
        for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
        if (std::getenv("OVL_PROBE") != nullptr) {
            std::vector<float> hs(8), hrev(8), hup(8);
            for (int k = 0; k < 2; ++k) {
                Card & cd = g_c[k];
                CK(cudaSetDevice(cd.dev));
                CK(cudaMemcpy(hs.data(), cd.slots, 4 * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hrev.data(), cd.recv, 4 * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hup.data(), cd.upd, 4 * sizeof(float), cudaMemcpyDeviceToHost));
                std::printf("    probe dev %d: slot0 %.4f %.4f  recv0 %.4f %.4f  upd %.4f %.4f  flags %u %u\n", k, hs[0],
                            hs[1], hrev[0], hrev[1], hup[0], hup[1], 0u, 0u);
            }
        }
        *seq = tag;
        int bad = 0;
        std::vector<float> hr((size_t) rows * N), hc((size_t) rows * N);
        for (int k = 0; k < 2; ++k) {
            Card & cd = g_c[k];
            CK(cudaSetDevice(cd.dev));
            CK(cudaMemcpy(hr.data(), cd.upd2, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hc.data(), cd.upd, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
            int first = -1;
            double mx = 0;
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < width; ++i) {
                    const size_t o = (size_t) r * N + i;
                    if (std::memcmp(&hr[o], &hc[o], sizeof(float)) != 0) {
                        if (first < 0) first = (int) o;
                        mx = std::max(mx, (double) std::fabs(hr[o] - hc[o]));
                        ++bad;
                    }
                }
            if (first >= 0)
                std::printf("    dev %d: %d of %d words differ, first at %d (ref %.9g pipe %.9g), max |d| %.3g\n", k, bad,
                            rows * width, first, hr[(size_t) first], hc[(size_t) first], mx);
        }
        std::printf("    %5d rows x %4d wide: %s\n", rows, width, bad == 0 ? "identical" : "DIFFER");
        if (bad != 0) g_fail = 1;
        // the next shape restarts its tags, so the flags go back to zero with its slots
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            CK(cudaMemsetAsync(g_c[k].dflags, 0, 2 * sizeof(unsigned), g_c[k].st));
        }
        for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
    }
}

// The row path alternates widths inside one pass (the 3072-wide residual sum and the 768-wide latent sum), and a
// narrow exchange's slot is a quarter of a wide one: with slots indexed by rows * width a narrow slot can land inside
// a still-live wide slot at another index.  This runs the same mixed width sequence through push() and the Pipe from
// the same partials and compares the whole partial buffer.
static void part_mixed(ring_chunk::Pipe * pipe) {
    std::printf("\npart 1b mixed widths in one session (the pass's 3072 / 768 alternation), full upd compared\n");
    const int rows = 1024;
    static const int seqw[] = {LAT, N, LAT, LAT, N, N, LAT, N, LAT, N, LAT, N};
    const int nseq = (int) (sizeof(seqw) / sizeof(seqw[0]));
    for (int k = 0; k < 2; ++k) reset(g_c[k], 23u + (unsigned) k * 37u, rows);
    // the reference: push() for the whole sequence, the result saved in upd2, the initial partial restored into upd
    for (int t = 0; t < nseq; ++t)
        for (int k = 0; k < 2; ++k) {
            Card & cd = g_c[k];
            CK(cudaSetDevice(cd.dev));
            ring_chunk::push(cd.upd, cd.send, g_c[1 - k].send, g_c[1 - k].flags, cd.flags, cd.cnt, cd.tag, rows,
                             seqw[t], N, 8, 512, cd.st);
        }
    for (int k = 0; k < 2; ++k) {
        Card & cd = g_c[k];
        CK(cudaSetDevice(cd.dev));
        CK(cudaMemcpyAsync(cd.upd2, cd.upd, (size_t) rows * N * sizeof(float), cudaMemcpyDefault, cd.st));
        k_fill<<<(rows * N + 255) / 256, 256, 0, cd.st>>>(cd.upd, rows * N, 23u + (unsigned) k * 37u);
    }
    for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
    // the Pipe for the same sequence, its tags from 1 against zeroed flags
    for (int k = 0; k < 2; ++k) CK(cudaMemsetAsync(g_c[k].dflags, 0, 2 * sizeof(unsigned), g_c[k].st));
    for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
    unsigned tag = 0;
    for (int t = 0; t < nseq; ++t) {
        ++tag;
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            ring_chunk::pipe_publish(pipe[k], g_c[k].upd, rows, seqw[t], N, tag, g_c[k].st, 8, 512);
        }
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            const int e = ring_chunk::pipe_fetch(pipe[k], rows, seqw[t], tag);
            if (e != 0) {
                std::printf("    fetch failed on dev %d: %d\n", k, e);
                std::exit(2);
            }
        }
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            if (ring_chunk::pipe_consume(pipe[k], g_c[k].upd, rows, seqw[t], N, tag, g_c[k].st, 8, 512) != 0) {
                std::printf("    consume failed\n");
                std::exit(2);
            }
        }
    }
    for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
    int bad = 0;
    std::vector<float> hr((size_t) rows * N), hc((size_t) rows * N);
    for (int k = 0; k < 2; ++k) {
        Card & cd = g_c[k];
        CK(cudaSetDevice(cd.dev));
        CK(cudaMemcpy(hr.data(), cd.upd2, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hc.data(), cd.upd, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
        int first = -1;
        double mx = 0;
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < N; ++i) {
                const size_t o = (size_t) r * N + i;
                if (std::memcmp(&hr[o], &hc[o], sizeof(float)) != 0) {
                    if (first < 0) first = (int) o;
                    mx = std::max(mx, (double) std::fabs(hr[o] - hc[o]));
                    ++bad;
                }
            }
        if (first >= 0)
            std::printf("    dev %d: %d of %d words differ, first at %d (ref %.9g pipe %.9g), max |d| %.3g\n", k, bad,
                        rows * N, first, hr[(size_t) first], hc[(size_t) first], mx);
    }
    std::printf("    %d exchanges of %d / %d wide: %s\n", nseq, N, LAT, bad == 0 ? "identical" : "DIFFER");
    if (bad != 0) g_fail = 1;
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaMemsetAsync(g_c[k].dflags, 0, 2 * sizeof(unsigned), g_c[k].st));
    }
    for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
}

// ---- part 2 ------------------------------------------------------------------------------------------
//
// One exchange in lockstep (both cards entering together, nothing else on either card), the SM pull against the Pipe,
// at the widths a 2418-token chunk sums, then a pass of 40 layers: 40 x (3072, 3072, 768).

// the memory-bound compute: one pass over SCAN floats, 16 bytes a thread, summed into an accumulator.  At 815 GB/s a
// card a pass is ~0.26 ms, so a few of them saturate the memory system the way the row path's weight reads do.
static constexpr int SCAN = 64 << 20;   // floats: 256 MB a card
__global__ __launch_bounds__(512) void k_scan(const float * __restrict__ p, int passes, float * __restrict__ sink) {
    const int gid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int str = (int) (gridDim.x * blockDim.x);
    const int n4 = SCAN / 4;
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
    const float4 * q = reinterpret_cast<const float4 *>(p);
    for (int k = 0; k < passes; ++k)
        for (int i = gid; i < n4; i += str) {
            const float4 v = __ldcg(q + i);
            a += v.x;
            b += v.y;
            c += v.z;
            d += v.w;
        }
    if (a == 1234.5f) sink[gid % 1024] = b + c + d;   // never taken; keeps the loads alive
}

static double run_sm(int rows, int width, int iters) {
    for (int k = 0; k < 2; ++k) reset(g_c[k], 3u + (unsigned) k, rows);
    cudaEvent_t e[2][2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventCreate(&e[k][0]));
        CK(cudaEventCreate(&e[k][1]));
        CK(cudaEventRecord(e[k][0], g_c[k].st));
    }
    for (int i = 0; i < iters; ++i)
        for (int k = 0; k < 2; ++k) {
            Card & cd = g_c[k];
            Card & pe = g_c[1 - k];
            CK(cudaSetDevice(cd.dev));
            ring_chunk::push(cd.upd, cd.send, pe.send, pe.flags, cd.flags, cd.cnt, cd.tag, rows, width, N, 8, 512,
                             cd.st);
        }
    double best = 0;
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventRecord(e[k][1], g_c[k].st));
        CK(cudaEventSynchronize(e[k][1]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e[k][0], e[k][1]));
        best = std::max(best, (double) ms * 1000.0 / (double) iters);
        CK(cudaEventDestroy(e[k][0]));
        CK(cudaEventDestroy(e[k][1]));
    }
    return best;
}

static double run_pipe(ring_chunk::Pipe * pipe, int rows, int width, int iters, int burn_iters, unsigned * seq) {
    for (int k = 0; k < 2; ++k) reset(g_c[k], 3u + (unsigned) k, rows);
    cudaEvent_t e[2][2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventCreate(&e[k][0]));
        CK(cudaEventCreate(&e[k][1]));
        CK(cudaEventRecord(e[k][0], g_c[k].st));
    }
    for (int i = 0; i < iters; ++i) {
        const unsigned tag = ++*seq;
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            ring_chunk::pipe_publish(pipe[k], g_c[k].upd, rows, width, N, tag, g_c[k].st, 8, 512);
        }
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            if (ring_chunk::pipe_fetch(pipe[k], rows, width, tag) != 0) {
                std::printf("fetch failed\n");
                std::exit(2);
            }
        }
        // the caller's own compute, which does not need the peer's rows: burn_iters > 0 is the ALU chain, < 0 the
        // memory-bound streaming kernel with -burn_iters passes
        if (burn_iters > 0)
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(g_c[k].dev));
                k_burn<<<80, 512, 0, g_c[k].st>>>(g_c[k].burn, burn_iters);
            }
        if (burn_iters < 0)
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(g_c[k].dev));
                k_scan<<<80, 512, 0, g_c[k].st>>>(g_c[k].scan, -burn_iters, g_c[k].recv);
            }
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            if (ring_chunk::pipe_consume(pipe[k], g_c[k].upd, rows, width, N, tag, g_c[k].st, 8, 512) != 0) {
                std::printf("consume failed\n");
                std::exit(2);
            }
        }
    }
    double best = 0;
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaEventRecord(e[k][1], g_c[k].st));
        CK(cudaEventSynchronize(e[k][1]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e[k][0], e[k][1]));
        best = std::max(best, (double) ms * 1000.0 / (double) iters);
        CK(cudaEventDestroy(e[k][0]));
        CK(cudaEventDestroy(e[k][1]));
    }
    return best;
}

// one card's compute alone: 20 launches, the per-launch cost of the same k_burn the overlap test runs
static double burn_alone(int iters) {
    for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
    double best = 1e18;
    for (int r = 0; r < 3; ++r) {
        Bracket br(g_c[0].dev, g_c[0].st);
        for (int i = 0; i < 20; ++i) k_burn<<<80, 512, 0, g_c[0].st>>>(g_c[0].burn, iters);
        best = std::min(best, br.us(g_c[0].st) / 20.0);
    }
    return best;
}

static void part_cost(ring_chunk::Pipe * pipe, unsigned * seq) {
    std::printf("\npart 2  one exchange, both cards entering together, nothing else on either card (us)\n");
    std::printf("    %5s %6s | %9s %9s | %8s %8s\n", "rows", "width", "SM push", "Pipe", "SM GB/s", "Pipe GB/s");
    for (auto sh : {std::pair<int, int>{2418, N}, {2418, LAT}, {1024, N}, {256, N}}) {
        const int rows = sh.first, width = sh.second;
        const int iters = rows >= 2418 ? 12 : 40;
        double sm = 0, pp = 0;
        for (int r = 0; r < 3; ++r) {
            sm = r == 0 ? run_sm(rows, width, iters) : std::min(sm, run_sm(rows, width, iters));
            const double one = run_pipe(pipe, rows, width, iters, 0, seq);
            pp = r == 0 ? one : std::min(pp, one);
        }
        const double gb = (double) rows * width * 4 / 1e9;
        std::printf("    %5d %6d | %9.1f %9.1f | %8.2f %8.2f\n", rows, width, sm, pp, gb / sm * 1e6, gb / pp * 1e6);
        std::fflush(stdout);
    }
    // a pass: 40 layers, three sums each (3072, 3072, 768 wide), at 2418 rows
    const int iters = 12;
    const double sm_w = run_sm(2418, N, iters), pp_w = run_pipe(pipe, 2418, N, iters, 0, seq);
    const double sm_l = run_sm(2418, LAT, iters), pp_l = run_pipe(pipe, 2418, LAT, iters, 0, seq);
    const double sm_pass = 40.0 * (2.0 * sm_w + sm_l) / 1000.0, pp_pass = 40.0 * (2.0 * pp_w + pp_l) / 1000.0;
    std::printf("    40 layers x (3072, 3072, 768) at 2418 rows: SM %.1f ms -> Pipe %.1f ms (of a 2059 ms pass)\n",
                sm_pass, pp_pass);
}

static double scan_alone(int passes);

static void part_overlap(ring_chunk::Pipe * pipe, unsigned * seq) {
    std::printf("\npart 3  the overlap: the exchange with the card's own compute between publish and consume, 2418 rows\n"
                "        x 3072 (%.1f MB a card). Wall us an exchange, and the two halves in sequence for scale\n",
                (double) 2418 * N * 4 / 1e6);
    const int rows = 2418, iters = 12;
    const double ring = run_pipe(pipe, rows, N, iters, 0, seq);
    std::printf("    ring alone %8.1f us   (%.2f GB/s)\n", ring, (double) rows * N * 4 / 1e9 / ring * 1e6);
    std::printf("    %10s %10s | %10s %10s %10s\n", "compute us", "seq us", "overlap us", "saved us", "hidden");
    for (int b : {30000, 120000, 300000}) {
        const double cst = burn_alone(b);
        double seqp = 0, ovl = 0;
        for (int r = 0; r < 3; ++r) {
            const double one = run_pipe(pipe, rows, N, iters, b, seq);
            ovl = r == 0 ? one : std::min(ovl, one);
        }
        seqp = ring + cst;
        std::printf("    %10.1f %10.1f | %10.1f %10.1f %9.0f%%\n", cst, seqp, ovl, seqp - ovl,
                    100.0 * (seqp - ovl) / cst);
        std::fflush(stdout);
    }
    // the same, with the card's compute being memory-bound streaming reads (k_scan): the case an in-situ layer puts
    // the link under
    std::printf("    memory-bound compute (k_scan over 256 MB a card, one pass ~ %.0f us):\n", scan_alone(1));
    for (int passes : {4, 12, 24}) {
        const double cst = scan_alone(passes);
        double ovl = 0;
        for (int r = 0; r < 3; ++r) {
            const double one = run_pipe(pipe, rows, N, iters, -passes, seq);
            ovl = r == 0 ? one : std::min(ovl, one);
        }
        const double seqp = ring + cst;
        std::printf("    %10.1f %10.1f | %10.1f %10.1f %9.0f%%\n", cst, seqp, ovl, seqp - ovl,
                    100.0 * (seqp - ovl) / cst);
        std::fflush(stdout);
    }
}

// one card streaming over its scan buffer, passes at a time
static double scan_alone(int passes) {
    for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
    double best = 1e18;
    for (int r = 0; r < 3; ++r) {
        Bracket br(g_c[0].dev, g_c[0].st);
        k_scan<<<80, 512, 0, g_c[0].st>>>(g_c[0].scan, passes, g_c[0].recv);
        best = std::min(best, br.us(g_c[0].st));
    }
    return best;
}

// ---- part 4 ------------------------------------------------------------------------------------------
//
// The compressed exchange (CHONK_RING_F16): accuracy of the rounded partials against the f32 sum on the same
// start (synthetic uniform partials here; CHONK_RING_F16_ERR on the chunk path measures the real activations),
// then us an exchange and both the f32-byte and the wire-byte rate.  Pull and push directions are both measured;
// the push direction publishes the peer's slot (SM stores across the link) and reads its own slot locally.

static void part_f16(const char * mode, bool push_dir) {
    const bool f32 = std::strcmp(mode, "0") == 0 || mode[0] == '\0';
    const double wire_elem = f32 ? 4.0 : (std::strcmp(mode, "lo8") == 0 ? 3.0 : 2.0);
    std::printf("\npart 4  compressed partials: mode %s, %s direction\n", mode, push_dir ? "push" : "pull");
    std::printf("    %5s %6s | %6s %9s %9s %9s | %10s %10s\n", "rows", "width", "shape", "us", "f32 GB/s",
                "wire GB/s", "max|err|", "max rel");
    auto run_one = [&](int rows, int width, int iters) -> double {
        cudaEvent_t e[2][2];
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            CK(cudaEventCreate(&e[k][0]));
            CK(cudaEventCreate(&e[k][1]));
            CK(cudaEventRecord(e[k][0], g_c[k].st));
        }
        for (int i = 0; i < iters; ++i)
            for (int k = 0; k < 2; ++k) {
                Card & cd = g_c[k];
                Card & pe = g_c[1 - k];
                CK(cudaSetDevice(cd.dev));
                float * snd = push_dir ? pe.send : cd.send;
                float * rcv = push_dir ? cd.send : pe.send;
                ring_chunk::push(cd.upd, snd, rcv, pe.flags, cd.flags, cd.cnt, cd.tag, rows, width, N, 8, 512, cd.st);
            }
        double best = 0;
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(g_c[k].dev));
            CK(cudaEventRecord(e[k][1], g_c[k].st));
            CK(cudaEventSynchronize(e[k][1]));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e[k][0], e[k][1]));
            best = std::max(best, (double) ms * 1000.0 / (double) iters);
            CK(cudaEventDestroy(e[k][0]));
            CK(cudaEventDestroy(e[k][1]));
        }
        return best;
    };
    for (auto sh : {std::pair<int, int>{1024, N}, {1024, LAT}, {2418, N}}) {
        const int rows = sh.first, width = sh.second;
        const int iters = rows >= 2418 ? 12 : 40;
        // f32 reference (the env off)
        setenv("CHONK_RING_F16", "0", 1);
        for (int k = 0; k < 2; ++k) reset(g_c[k], 3u + (unsigned) k, rows);
        for (int k = 0; k < 2; ++k) {
            Card & cd = g_c[k];
            Card & pe = g_c[1 - k];
            CK(cudaSetDevice(cd.dev));
            ring_chunk::push(cd.upd, cd.send, pe.send, pe.flags, cd.flags, cd.cnt, cd.tag, rows, width, N, 8, 512,
                             cd.st);
        }
        for (int k = 0; k < 2; ++k)
            CK(cudaMemcpyAsync(g_c[k].upd2, g_c[k].upd, (size_t) rows * N * sizeof(float), cudaMemcpyDefault,
                               g_c[k].st));
        for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
        // compressed from the same start, in the chosen direction: reset the exchange state and the partial, but
        // keep upd2 (the saved f32 sum)
        setenv("CHONK_RING_F16", mode, 1);
        for (int k = 0; k < 2; ++k) {
            Card & c = g_c[k];
            CK(cudaSetDevice(c.dev));
            CK(cudaMemsetAsync(c.send, 0, 2 * (size_t) rows * N * sizeof(float), c.st));
            CK(cudaMemsetAsync(c.slots, 0, 2 * (size_t) rows * N * sizeof(float), c.st));
            CK(cudaMemsetAsync(c.flags, 0, 2 * sizeof(unsigned), c.st));
            CK(cudaMemsetAsync(c.tag, 0, sizeof(unsigned), c.st));
            CK(cudaMemsetAsync(c.cnt, 0, 2 * sizeof(unsigned), c.st));
            k_fill<<<(rows * N + 255) / 256, 256, 0, c.st>>>(c.upd, rows * N, 3u + (unsigned) k);
            CK(cudaStreamSynchronize(c.st));
        }
        for (int k = 0; k < 2; ++k) {
            Card & cd = g_c[k];
            Card & pe = g_c[1 - k];
            CK(cudaSetDevice(cd.dev));
            float * snd = push_dir ? pe.send : cd.send;
            float * rcv = push_dir ? cd.send : pe.send;
            ring_chunk::push(cd.upd, snd, rcv, pe.flags, cd.flags, cd.cnt, cd.tag, rows, width, N, 8, 512, cd.st);
        }
        for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(g_c[k].st));
        double mx = 0, mr = 0;
        for (int k = 0; k < 2; ++k) {
            std::vector<float> hr((size_t) rows * N), hc((size_t) rows * N);
            CK(cudaSetDevice(g_c[k].dev));
            CK(cudaMemcpy(hr.data(), g_c[k].upd2, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hc.data(), g_c[k].upd, (size_t) rows * N * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < width; ++i) {
                    const size_t o = (size_t) r * N + i;
                    const double d = std::fabs((double) hr[o] - (double) hc[o]);
                    mx = std::max(mx, d);
                    const double a = std::fabs((double) hr[o]);
                    if (a > 1e-6) mr = std::max(mr, d / a);
                }
        }
        // timing
        for (int k = 0; k < 2; ++k) reset(g_c[k], 7u + (unsigned) k, rows);
        const double us = run_one(rows, width, iters);
        const double bytes_f32 = (double) rows * width * 4.0 / 1e9;
        const double bytes_wire = (double) rows * width * wire_elem / 1e9;
        std::printf("    %5d %6d | %6s %9.1f %9.2f %9.2f | %10.3g %10.3g\n", rows, width,
                    push_dir ? "push" : "pull", us, bytes_f32 / us * 1e6, bytes_wire / us * 1e6, mx, mr);
        std::fflush(stdout);
    }
    unsetenv("CHONK_RING_F16");
}

// ---- main --------------------------------------------------------------------------------------------

int main(int argc, char ** argv) {
    int ncards = 0;
    CK(cudaGetDeviceCount(&ncards));
    if (ncards < 2) {
        std::printf("need two cards\n");
        return 1;
    }
    for (int k = 0; k < 2; ++k) {
        Card & c = g_c[k];
        c.dev = k;
        CK(cudaSetDevice(k));
        CK(cudaStreamCreate(&c.st));
        CK(cudaMalloc((void **) &c.upd, (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void **) &c.upd2, (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void **) &c.send, 2 * (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void **) &c.slots, 2 * (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void **) &c.recv, 4 * (size_t) MAXROWS * N * sizeof(float)));
        CK(cudaMalloc((void **) &c.flags, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void **) &c.dflags, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void **) &c.cnt, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void **) &c.tag, sizeof(unsigned)));
        CK(cudaMalloc((void **) &c.burn, BURN * sizeof(float)));
        CK(cudaMalloc((void **) &c.scan, (size_t) SCAN * sizeof(float)));
        const int tot = MAXROWS * N;
        k_fill<<<(tot + 255) / 256, 256, 0, c.st>>>(c.upd, tot, 5u);
        CK(cudaMemcpyAsync(c.upd2, c.upd, (size_t) tot * sizeof(float), cudaMemcpyDefault, c.st));
        k_fill<<<(BURN + 255) / 256, 256, 0, c.st>>>(c.burn, BURN, 9u);
        CK(cudaMemsetAsync(c.scan, 0, (size_t) SCAN * sizeof(float), c.st));
        CK(cudaMemsetAsync(c.slots, 0, 2 * (size_t) MAXROWS * N * sizeof(float), c.st));
        CK(cudaMemsetAsync(c.flags, 0, 2 * sizeof(unsigned), c.st));
        CK(cudaMemsetAsync(c.dflags, 0, 2 * sizeof(unsigned), c.st));
        CK(cudaMemsetAsync(c.cnt, 0, 2 * sizeof(unsigned), c.st));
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
        CK(cudaDeviceSynchronize());
    }

    if (argc > 1 && std::strcmp(argv[1], "compress") == 0) {
        for (const char * mode : {"0", "f16", "bf16", "scaled", "lo8"}) {
            part_f16(mode, false);
            part_f16(mode, true);
        }
        return 0;
    }

    part_floor();

    ring_chunk::Pipe pipe[2];
    for (int k = 0; k < 2; ++k)
        if (ring_chunk::pipe_open(pipe[k], g_c[k].dev, MAXROWS, N, g_c[k].slots, g_c[1 - k].slots, g_c[k].recv,
                                  g_c[k].dflags, g_c[1 - k].dflags, g_c[k].cnt) != 0) {
            std::printf("pipe open failed on dev %d\n", k);
            return 1;
        }
    unsigned seq = 0;
    part_identity({{64, N}, {64, LAT}, {256, N}, {1024, N}, {2418, N}}, pipe, &seq);
    part_mixed(pipe);
    if (g_fail) {
        std::printf("identity failed; no timing\n");
        return 1;
    }
    seq = 0;   // the identity pass left the flags at its own tags; part 2 restarts the tags, so zero them
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(g_c[k].dev));
        CK(cudaMemsetAsync(g_c[k].dflags, 0, 2 * sizeof(unsigned), g_c[k].st));
        CK(cudaStreamSynchronize(g_c[k].st));
    }
    part_cost(pipe, &seq);
    part_overlap(pipe, &seq);

    std::printf("\n%s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
