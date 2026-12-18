// Where a T-row chunk's cross-card exchange spends its 535 us (chonk_rows.cu's rows_ring_push): the copy, the
// rendezvous, or the two cards' arrival skew -- and which direction of the link the copy should use.
//
// The candidate is src/chonk_ring_chunk.cuh, the chunk path's own kernel with %globaltimer stamps around its phases.
// The kernel publishes into `send` and adds `recv`, so the direction is the caller's pointers:
//
//   push  send = the peer's slot (786 KB of SM stores across PCIe), recv = my own
//   pull  send = my own slot (a local store), recv = the peer's (an __ldcg across PCIe)
//
// The reference for bit-identity is a verbatim copy of rows_ring_push_kernel below.
//
//   part 0  the link on its own: 786 KB of stores to the peer against the same read back, and the DMA engine's copy.
//   part 1  bit-identity: 40 consecutive tags through both slots, widths 3072 and 768, every shape in both directions
//           against the reference, and the two directions against each other.
//   part 2  cost per exchange in lockstep (both cards entering together, so the rendezvous is the flag's propagation
//           alone): wall from events + the kernel's own phase medians, per direction, shape and width.
//   part 3  skew: the same exchange with card 1's arrival delayed by a known amount -- the fast card's wait must track
//           the delay, which is what calibrates the phases.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -o bin/chonk_ring_chunk_test \
//            tools/chonk_ring_chunk_test.cu
// Run:   CUDA_VISIBLE_DEVICES=1,2 bin/chonk_ring_chunk_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "../src/chonk_ring_chunk.cuh"

#define CK(x)                                                                                          \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

using namespace fnx::chonk;

static constexpr int N = 3072;   // sum_across's widest row, and the send slot's per-row stride
static constexpr int LAT = 768;  // the MoE latent's width
static constexpr int T = 64;     // the chunk width

// chonk_rows.cu's rows_ring_push_kernel, verbatim but for the name: the reference every candidate must equal.
template <int BLOCKS, int THREADS>
__global__ __launch_bounds__(THREADS) void k_ref_push(float * __restrict__ upd, float * __restrict__ send_base,
                                                      float * __restrict__ recv_base, unsigned * __restrict__ sig_out,
                                                      const volatile unsigned * sig_in,
                                                      unsigned * __restrict__ cnt_base, unsigned * __restrict__ tagw,
                                                      int n_rows, int n, int stride) {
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
    for (int r = 0; r < n_rows; ++r) {
        const float4 * u4 = reinterpret_cast<const float4 *>(upd + (size_t) r * stride);
        float4 * s4 = reinterpret_cast<float4 *>(send + (size_t) r * n);
        for (int v = gid; v < n4; v += STR) s4[v] = u4[v];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (BLOCKS == 1) {
            ring_st_release(sig_o, tag);
            *tagw = tag;
        } else {
            __threadfence_system();
            const unsigned arrived = atomicAdd(cnt, 1u);
            if (arrived == (unsigned) (BLOCKS - 1)) {
                __threadfence_system();
                *cnt = 0u;
                ring_st_release(sig_o, tag);
                *tagw = tag;
            }
        }
        ring_wait_tag_acquire(sig_i, tag);
    }
    __syncthreads();
    for (int r = 0; r < n_rows; ++r) {
        float4 * u4 = reinterpret_cast<float4 *>(upd + (size_t) r * stride);
        const float4 * r4 = reinterpret_cast<const float4 *>(recv + (size_t) r * n);
        for (int v = gid; v < n4; v += STR) {
            const float4 b = __ldcg(r4 + v);
            float4 a = u4[v];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
            u4[v] = a;
        }
    }
}

static void ref_push(float * upd, float * send, float * recv, unsigned * sig_out, const volatile unsigned * sig_in,
                     unsigned * cnt, unsigned * tagw, int n_rows, int n, int stride, int blocks, int threads,
                     cudaStream_t st) {
#define REF_BT(B, T_)                                                                                       \
    if (blocks == (B) && threads == (T_)) {                                                                 \
        k_ref_push<B, T_><<<B, T_, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n, stride); \
        return;                                                                                             \
    }
    REF_BT(1, 512)
    REF_BT(2, 512)
    REF_BT(4, 512)
    REF_BT(6, 512)
    REF_BT(8, 512)
    REF_BT(12, 512)
    REF_BT(16, 512)
    REF_BT(8, 256)
    REF_BT(12, 256)
    REF_BT(16, 256)
#undef REF_BT
    k_ref_push<1, 512><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n, stride);
}

// ---- helpers ---------------------------------------------------------------------------------------

static int g_fail = 0;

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

// the link's two directions on their own: a store of the payload into the peer's memory, and the same read back
__global__ void k_st(float4 * __restrict__ dst, const float4 * __restrict__ src, int n4) {
    const int gid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int str = (int) (gridDim.x * blockDim.x);
    for (int v = gid; v < n4; v += str) dst[v] = src[v];
}

__global__ void k_ld(float4 * __restrict__ dst, const float4 * __restrict__ src, int n4) {
    const int gid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int str = (int) (gridDim.x * blockDim.x);
    for (int v = gid; v < n4; v += str) dst[v] = __ldcg(src + v);
}

// a card's arrival pushed back by a known number of ns (part 3's stand-in for that card's remaining stage work)
__global__ void k_delay(unsigned long long ns) {
    const unsigned long long t0 = ring_chunk::rc_now();
    while (ring_chunk::rc_now() - t0 < ns) {
    }
}

struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    float *upd_r = nullptr, *upd_c = nullptr;    // [T][N]
    float *send_r = nullptr, *send_c = nullptr;  // [2][T][N]
    unsigned *flag_r = nullptr, *tag_r = nullptr, *cnt_r = nullptr;
    unsigned *flag_c = nullptr, *tag_c = nullptr, *cnt_c = nullptr;
};

// the direction: push writes the peer's slot, pull writes our own
enum class Dir { Push, Pull };

static void reset(Card & c, float * upd, unsigned seed) {
    CK(cudaSetDevice(c.dev));
    CK(cudaMemsetAsync(c.send_r, 0, 2 * (size_t) T * N * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.flag_r, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.tag_r, 0, sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.cnt_r, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.send_c, 0, 2 * (size_t) T * N * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.flag_c, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.tag_c, 0, sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.cnt_c, 0, 2 * sizeof(unsigned), c.st));
    const int n = T * N;
    k_fill<<<(n + 255) / 256, 256, 0, c.st>>>(upd, n, seed);
    CK(cudaStreamSynchronize(c.st));
}

// the buffers a call reads and writes, per direction (r: the reference set, c: the candidate set)
struct Pair {
    float *send;
    float *recv;
};
static Pair dir_bufs(Dir d, float * own, float * peer) {
    return d == Dir::Push ? Pair{peer, own} : Pair{own, peer};
}

// ---- part 0 ----------------------------------------------------------------------------------------

static void part_link(Card * c) {
    const int bytes = T * N * 4;
    const int n4 = bytes / 16;
    std::printf("part 0  the link on its own, per 786 KB copy, min of 30 x 10\n");
    float * a = c[0].upd_c;
    float * b = c[1].upd_c;
    cudaEvent_t e0, e1;
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int shape : {0, 1, 2}) {
        const int bl = shape == 0 ? 4 : (shape == 1 ? 8 : 16);
        double sw = 1e9, sr = 1e9;
        for (int it = 0; it < 30; ++it) {
            CK(cudaEventRecord(e0, c[0].st));
            for (int i = 0; i < 10; ++i) k_st<<<bl, 512, 0, c[0].st>>>((float4 *) b, (const float4 *) a, n4);
            CK(cudaEventRecord(e1, c[0].st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            sw = std::min(sw, (double) ms * 100.0);
            CK(cudaEventRecord(e0, c[0].st));
            for (int i = 0; i < 10; ++i) k_ld<<<bl, 512, 0, c[0].st>>>((float4 *) a, (const float4 *) b, n4);
            CK(cudaEventRecord(e1, c[0].st));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1));
            sr = std::min(sr, (double) ms * 100.0);
        }
        std::printf("  %2dx512: store to peer %7.1f us (%5.2f GB/s) | __ldcg from peer %7.1f us (%5.2f GB/s)\n", bl, sw,
                    bytes / sw / 1e3, sr, bytes / sr / 1e3);
    }
    double dm = 1e9;
    for (int it = 0; it < 30; ++it) {
        CK(cudaEventRecord(e0, c[0].st));
        for (int i = 0; i < 10; ++i) CK(cudaMemcpyPeerAsync(b, 1, a, 0, bytes, c[0].st));
        CK(cudaEventRecord(e1, c[0].st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        dm = std::min(dm, (double) ms * 100.0);
    }
    std::printf("  DMA (cudaMemcpyPeerAsync) %7.1f us (%5.2f GB/s)\n", dm, bytes / dm / 1e3);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    std::fflush(stdout);
}

// ---- part 1 ----------------------------------------------------------------------------------------

static void part_identity(Card * c, const std::vector<std::pair<int, int>> & shapes) {
    std::printf("\npart 1  bit-identity vs rows_ring_push_kernel (40 tags, both slots) and between directions\n");
    for (int width : {N, LAT}) {
        for (auto sh : shapes) {
            const int b = sh.first, t = sh.second;
            for (int k = 0; k < 2; ++k) {
                Card & cd = c[k];
                reset(cd, cd.upd_r, 11u + (unsigned) k * 37u);
                CK(cudaSetDevice(cd.dev));
                CK(cudaMemcpyAsync(cd.upd_c, cd.upd_r, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToDevice,
                                   cd.st));
                CK(cudaStreamSynchronize(cd.st));
            }
            for (unsigned tag = 0; tag < 40; ++tag) {
                for (int k = 0; k < 2; ++k) {
                    Card & cd = c[k];
                    Card & p = c[1 - k];
                    CK(cudaSetDevice(cd.dev));
                    const Pair pr = dir_bufs(Dir::Push, cd.send_r, p.send_r);
                    ref_push(cd.upd_r, pr.send, pr.recv, p.flag_r, cd.flag_r, cd.cnt_r, cd.tag_r, T, width, N, b, t,
                             cd.st);
                    const Pair pc = dir_bufs(Dir::Push, cd.send_c, p.send_c);
                    ring_chunk::push(cd.upd_c, pc.send, pc.recv, p.flag_c, cd.flag_c, cd.cnt_c, cd.tag_c, T, width, N,
                                     b, t, cd.st);
                }
            }
            int bad = 0;
            for (int k = 0; k < 2; ++k) {
                Card & cd = c[k];
                CK(cudaSetDevice(cd.dev));
                static std::vector<float> hr, hc;
                hr.resize((size_t) T * N);
                hc.resize((size_t) T * N);
                CK(cudaMemcpy(hr.data(), cd.upd_r, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hc.data(), cd.upd_c, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                for (int i = 0; i < T * width; ++i) {
                    if (std::memcmp(&hr[i], &hc[i], sizeof(float)) != 0) {
                        if (bad < 4)
                            std::printf("  dev %d row %d col %d: ref %.9g cand %.9g\n", cd.dev, i / width, i % width,
                                        (double) hr[i], (double) hc[i]);
                        ++bad;
                    }
                }
            }
            // and pull against the same reference, from the same partials
            for (int k = 0; k < 2; ++k) {
                Card & cd = c[k];
                reset(cd, cd.upd_r, 11u + (unsigned) k * 37u);
                CK(cudaSetDevice(cd.dev));
                CK(cudaMemcpyAsync(cd.upd_c, cd.upd_r, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToDevice,
                                   cd.st));
                CK(cudaStreamSynchronize(cd.st));
            }
            for (unsigned tag = 0; tag < 40; ++tag) {
                for (int k = 0; k < 2; ++k) {
                    Card & cd = c[k];
                    Card & p = c[1 - k];
                    CK(cudaSetDevice(cd.dev));
                    const Pair pr = dir_bufs(Dir::Pull, cd.send_r, p.send_r);
                    ref_push(cd.upd_r, pr.send, pr.recv, p.flag_r, cd.flag_r, cd.cnt_r, cd.tag_r, T, width, N, b, t,
                             cd.st);
                    const Pair pc = dir_bufs(Dir::Pull, cd.send_c, p.send_c);
                    ring_chunk::push(cd.upd_c, pc.send, pc.recv, p.flag_c, cd.flag_c, cd.cnt_c, cd.tag_c, T, width, N,
                                     b, t, cd.st);
                }
            }
            int badp = 0;
            for (int k = 0; k < 2; ++k) {
                Card & cd = c[k];
                CK(cudaSetDevice(cd.dev));
                static std::vector<float> hr, hc;
                hr.resize((size_t) T * N);
                hc.resize((size_t) T * N);
                CK(cudaMemcpy(hr.data(), cd.upd_r, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hc.data(), cd.upd_c, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                for (int i = 0; i < T * width; ++i)
                    if (std::memcmp(&hr[i], &hc[i], sizeof(float)) != 0) ++badp;
            }
            if (bad == 0 && badp == 0) {
                std::printf("  width %4d  %2dx%-3d  ok\n", width, b, t);
            } else {
                std::printf("  width %4d  %2dx%-3d  %d / %d differing floats (push / pull)\n", width, b, t, bad, badp);
                ++g_fail;
            }
            std::fflush(stdout);
        }
    }
}

// ---- part 2 and 3 ----------------------------------------------------------------------------------

struct Run {
    double us = 0;
    double us_card[2] = {0, 0};
    double pub[2] = {0, 0}, sig[2] = {0, 0}, wait[2] = {0, 0}, add[2] = {0, 0}, span[2] = {0, 0};
    double wait90[2] = {0, 0}, span90[2] = {0, 0};
};

static std::vector<double> g_pub, g_sig, g_wait, g_add, g_span, g_tag;
static void collect(const std::vector<unsigned long long> & h, int ex, int b, int width_only) {
    const int stride = b * ring_chunk::kPhases + 2;
    for (int e = 0; e < ex; ++e) {
        const unsigned long long * r = h.data() + (size_t) e * stride;
        if (width_only > 0 && (int) r[b * ring_chunk::kPhases + 1] != width_only) continue;
        unsigned long long t0min = ~0ull, t4max = 0, t2max = 0;
        double wp = 0, ws = 0, ww = 0, wa = 0;
        for (int bl = 0; bl < b; ++bl) {
            const unsigned long long * q = r + bl * ring_chunk::kPhases;
            t0min = std::min(t0min, q[ring_chunk::RC_T0]);
            t4max = std::max(t4max, q[ring_chunk::RC_T4]);
            t2max = std::max(t2max, q[ring_chunk::RC_T2]);
            wp = std::max(wp, (double) (q[ring_chunk::RC_T1] - q[ring_chunk::RC_T0]));
            ws = std::max(ws, (double) (q[ring_chunk::RC_T2] - q[ring_chunk::RC_T1]));
            ww = std::max(ww, (double) (q[ring_chunk::RC_T3] - q[ring_chunk::RC_T2]));
            wa = std::max(wa, (double) (q[ring_chunk::RC_T4] - q[ring_chunk::RC_T3]));
        }
        g_pub.push_back(wp / 1000.0);
        g_sig.push_back(ws / 1000.0);
        g_wait.push_back(ww / 1000.0);
        g_add.push_back(wa / 1000.0);
        g_span.push_back(((double) t4max - (double) t0min) / 1000.0);
        g_tag.push_back(((double) r[b * ring_chunk::kPhases] - (double) t2max) / 1000.0);
    }
}

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(size_t) (q * (double) (v.size() - 1))];
}

// e exchanges on both cards back to back, optionally with card 1's arrival delayed
static Run run_lockstep(Card * c, Dir d, int width, int b, int t, int e, ring_chunk::Prof & prof,
                        unsigned long long delay1, unsigned seed) {
    Run r;
    for (int k = 0; k < 2; ++k) {
        reset(c[k], c[k].upd_c, seed + (unsigned) k);
        prof.init(c[k].dev, b, 1024);
    }
    cudaEvent_t ev[2][2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(c[k].dev));
        CK(cudaEventCreate(&ev[k][0]));
        CK(cudaEventCreate(&ev[k][1]));
        CK(cudaEventRecord(ev[k][0], c[k].st));
    }
    for (int i = 0; i < e; ++i) {
        for (int k = 0; k < 2; ++k) {
            Card & cd = c[k];
            Card & p = c[1 - k];
            CK(cudaSetDevice(cd.dev));
            if (k == 1 && delay1 != 0) k_delay<<<1, 1, 0, cd.st>>>(delay1);
            const Pair pc = dir_bufs(d, cd.send_c, p.send_c);
            unsigned long long * rr = prof.rec(cd.dev);
            const int ex = prof.next(cd.dev);
            ring_chunk::push(cd.upd_c, pc.send, pc.recv, p.flag_c, cd.flag_c, cd.cnt_c, cd.tag_c, T, width, N, b, t,
                             cd.st, rr, ex);
        }
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(c[k].dev));
        CK(cudaEventRecord(ev[k][1], c[k].st));
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(c[k].dev));
        CK(cudaEventSynchronize(ev[k][1]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ev[k][0], ev[k][1]));
        r.us_card[k] = (double) ms * 1000.0 / (double) e;
        r.us = std::max(r.us, r.us_card[k]);
        CK(cudaEventDestroy(ev[k][0]));
        CK(cudaEventDestroy(ev[k][1]));
    }
    const int stride = b * ring_chunk::kPhases + 2;
    static std::vector<unsigned long long> h;
    for (int k = 0; k < 2; ++k) {
        Card & cd = c[k];
        const int ex = prof.n[cd.dev];
        if (ex <= 0) continue;
        h.resize((size_t) ex * stride);
        CK(cudaSetDevice(cd.dev));
        CK(cudaMemcpy(h.data(), prof.d[cd.dev], (size_t) ex * stride * sizeof(unsigned long long),
                      cudaMemcpyDeviceToHost));
        g_pub.clear();
        g_sig.clear();
        g_wait.clear();
        g_add.clear();
        g_span.clear();
        g_tag.clear();
        collect(h, ex, b, 0);
        r.pub[k] = pct(g_pub, 0.5);
        r.sig[k] = pct(g_sig, 0.5);
        r.wait[k] = pct(g_wait, 0.5);
        r.wait90[k] = pct(g_wait, 0.9);
        r.add[k] = pct(g_add, 0.5);
        r.span[k] = pct(g_span, 0.5);
        r.span90[k] = pct(g_span, 0.9);
    }
    return r;
}

int main() {
    int ncards = 0;
    CK(cudaGetDeviceCount(&ncards));
    if (ncards < 2) {
        std::printf("need two cards\n");
        return 1;
    }
    Card c[2];
    for (int k = 0; k < 2; ++k) {
        c[k].dev = k;
        CK(cudaSetDevice(k));
        CK(cudaStreamCreate(&c[k].st));
        const size_t rows = (size_t) T * N;
        CK(cudaMalloc((void **) &c[k].upd_r, rows * sizeof(float)));
        CK(cudaMalloc((void **) &c[k].upd_c, rows * sizeof(float)));
        CK(cudaMalloc((void **) &c[k].send_r, 2 * rows * sizeof(float)));
        CK(cudaMalloc((void **) &c[k].send_c, 2 * rows * sizeof(float)));
        CK(cudaMalloc((void **) &c[k].flag_r, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void **) &c[k].flag_c, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void **) &c[k].tag_r, sizeof(unsigned)));
        CK(cudaMalloc((void **) &c[k].tag_c, sizeof(unsigned)));
        CK(cudaMalloc((void **) &c[k].cnt_r, 2 * sizeof(unsigned)));
        CK(cudaMalloc((void **) &c[k].cnt_c, 2 * sizeof(unsigned)));
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(c[k].dev));
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - k, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            std::printf("dev %d: no peer access (%s)\n", k, cudaGetErrorString(e));
            ++g_fail;
        }
        cudaGetLastError();
        cudaDeviceProp pr;
        CK(cudaGetDeviceProperties(&pr, k));
        std::printf("dev %d: %s\n", k, pr.name);
    }
    if (g_fail) return 1;

    part_link(c);

    const std::vector<std::pair<int, int>> shapes = {{1, 512}, {2, 512}, {4, 512}, {6, 512}, {8, 512},
                                                     {12, 512}, {16, 512}, {8, 256}, {16, 256}};
    part_identity(c, shapes);
    if (g_fail) {
        std::printf("part 1 failed; the timing would be of a wrong kernel\n");
        return 1;
    }

    std::printf("\npart 2  lockstep cost, us per exchange (200 back to back, both cards entering together)\n");
    std::printf("    dir  width shape     wall  span  span90 | publish wait  wait90  add | publish wait  add (card1)\n");
    ring_chunk::Prof prof;
    prof.on = true;
    for (Dir d : {Dir::Push, Dir::Pull}) {
        for (int width : {N, LAT}) {
            for (auto sh : shapes) {
                const Run r = run_lockstep(c, d, width, sh.first, sh.second, 200, prof, 0, 3u);
                std::printf("    %-4s %5d %2dx%-4d %6.1f %6.1f %6.1f | %7.1f %4.1f %6.1f %4.1f | %6.1f %4.1f %5.1f\n",
                            d == Dir::Push ? "push" : "pull", width, sh.first, sh.second, r.us,
                            std::max(r.span[0], r.span[1]), std::max(r.span90[0], r.span90[1]), r.pub[0], r.wait[0],
                            r.wait90[0], r.add[0], r.pub[1], r.wait[1], r.add[1]);
                std::fflush(stdout);
            }
        }
    }

    std::printf("\npart 2b per-phase detail (median / p90 / max), width 3072\n");
    for (Dir d : {Dir::Push, Dir::Pull}) {
        for (auto sh : {std::pair<int, int>{4, 512}, std::pair<int, int>{8, 512}}) {
            for (int k = 0; k < 2; ++k) {
                reset(c[k], c[k].upd_c, 5u + (unsigned) k);
                prof.init(c[k].dev, sh.first, 512);
            }
            for (int i = 0; i < 200; ++i) {
                for (int k = 0; k < 2; ++k) {
                    Card & cd = c[k];
                    Card & p = c[1 - k];
                    CK(cudaSetDevice(cd.dev));
                    const Pair pc = dir_bufs(d, cd.send_c, p.send_c);
                    unsigned long long * rr = prof.rec(cd.dev);
                    const int ex = prof.next(cd.dev);
                    ring_chunk::push(cd.upd_c, pc.send, pc.recv, p.flag_c, cd.flag_c, cd.cnt_c, cd.tag_c, T, N, N,
                                     sh.first, sh.second, cd.st, rr, ex);
                }
            }
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(c[k].dev));
                CK(cudaStreamSynchronize(c[k].st));
            }
            char label[64];
            std::snprintf(label, sizeof label, "%s %dx%d", d == Dir::Push ? "push" : "pull", sh.first, sh.second);
            for (int k = 0; k < 2; ++k) prof.dump(c[k].dev, label);
        }
    }

    std::printf("\npart 3  arrival skew: card 1's exchange delayed by d, 100 exchanges, width 3072, 8x512\n");
    std::printf("    dir  d(us)   wall | wait0  wait0_p90 | publish0 publish1 add0\n");
    for (Dir d : {Dir::Push, Dir::Pull}) {
        for (unsigned long long dl : {0ull, 50000ull, 100000ull, 200000ull, 400000ull}) {
            const Run r = run_lockstep(c, d, N, 8, 512, 100, prof, dl, 7u);
            std::printf("    %-4s %5.0f %7.1f | %6.1f %9.1f | %8.1f %8.1f %5.1f\n",
                        d == Dir::Push ? "push" : "pull", (double) dl / 1000.0, r.us, r.wait[0], r.wait90[0],
                        r.pub[0], r.pub[1], r.add[0]);
            std::fflush(stdout);
        }
    }
    prof.finish("final");
    std::printf("\n%s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
