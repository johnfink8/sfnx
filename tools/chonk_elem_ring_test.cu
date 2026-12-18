// Bit-identity, in-place safety, grid cover and per-sum cost of the ring add fused into its consumers
// (src/chonk_elem_ring.cuh).
//
// The reference is chonk_forward.cu's pair: k_ring_sum (publish, signal, spin, add the peer's slot) followed by
// elem_hc_write / elem_rms_norm.  k_ring_sum lives in an anonymous namespace there, so a verbatim copy is below.
// Every result is compared bit-for-bit (memcmp of the f32 bits) against that pair, and against a host double
// reference.
//
//   part 1  one card: the fused consumer against k_ring_sum + the old consumer, with the peer's send slot pre-filled
//           and the peer's tag pre-set (a single card cannot make the peer's store, and a real spin needs the peer).
//   part 2  the in-place forms the real call sites use: elem_hc_write_ring with y == x, elem_rms_norm_ring with
//           y == upd.  Both alias, so neither buffer may be __restrict__-qualified.
//   part 3  grid cover: n = 1.1M, i.e. more than 4096 blocks of 256 -- the whole row must be published and consumed.
//   part 4  two cards, real spins, real peer reads, 40 consecutive tags alternating the two slots: the exchange must
//           complete and both cards' outputs must match.  Skipped (with a note) when the box has one card.
//   part 5  cost: one stream, 500 launches per variant, min of 9 interleaved rounds.
//
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src \
//       -o /tmp/chonk_elem_ring_test tools/chonk_elem_ring_test.cu
//   CUDA_VISIBLE_DEVICES=1,2 /tmp/chonk_elem_ring_test      (two cards: part 4 runs; one card: it says so)
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "chonk_elem.cuh"
#include "chonk_elem_ring.cuh"

#define CK(x)                                                                                         \
    do {                                                                                              \
        cudaError_t e_ = (x);                                                                         \
        if (e_ != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));    \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

using namespace fnx;
using namespace fnx::chonk;

static constexpr int N = ELEM_N;      // 3072 floats, the hyper-connection sums
static constexpr int LAT = 768;       // the MoE routed latent
static constexpr int BIG = 1100000;   // more than 4096 blocks of 256: the grid cover must not be capped
static constexpr int ITERS = 500;
static constexpr int ROUNDS = 9;

// chonk_forward.cu's k_ring_sum, verbatim (it is in an anonymous namespace there).
__global__ __launch_bounds__(1024) void k_ring_sum_ref(float * __restrict__ upd, float * __restrict__ send,
                                                       const float * __restrict__ recv, unsigned * my_flag,
                                                       const volatile unsigned * peer_flag, int n, unsigned tag) {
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        upd[i] += recv[i];
    }
}

// ---- helpers ---------------------------------------------------------------------------------------

static int g_fail = 0;

static float * dalloc(size_t n) {
    float * p = nullptr;
    CK(cudaMalloc((void **) &p, n * sizeof(float)));
    return p;
}

static unsigned * ualloc(size_t n) {
    unsigned * p = nullptr;
    CK(cudaMalloc((void **) &p, n * sizeof(unsigned)));
    return p;
}

static void fill(std::vector<float> & v, uint64_t seed) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<float> d(-2.0f, 2.0f);
    for (float & f : v) f = d(g);
}

static std::vector<float> to_host(const float * p, size_t n) {
    std::vector<float> h(n, 0.f);
    CK(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

static bool bit_same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static void report(const char * what, const std::vector<float> & a, const std::vector<float> & b) {
    const bool ok = bit_same(a, b);
    std::printf("  %-46s %s", what, ok ? "bit-identical" : "MISMATCH");
    if (!ok) {
        size_t bad = 0;
        double worst = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                ++bad;
                if (bad <= 3) std::printf("\n      [%zu] %.9g vs %.9g", i, (double) a[i], (double) b[i]);
                worst = std::max(worst, (double) std::fabs((double) a[i] - (double) b[i]));
            }
        }
        std::printf(" (%zu of %zu differ, max %.3g)", bad, a.size(), worst);
        ++g_fail;
    }
    std::printf("\n");
}

// The hc write's arithmetic on the host, in the kernel's own order: y[s*n+i] = mix_x + wr[s]*(u[i]+peer[i]).
static std::vector<float> hc_write_host(const std::vector<float> & x, const std::vector<float> & mix,
                                        const std::vector<float> & wr, const std::vector<float> & u,
                                        const std::vector<float> & peer, int n) {
    std::vector<float> y((size_t) ELEM_HC * n);
    for (int i = 0; i < n; ++i) {
        const float ui = u[(size_t) i] + peer[(size_t) i];
        for (int s = 0; s < ELEM_HC; ++s) {
            const double acc = (double) mix[(size_t) s * ELEM_HC + 0] * x[(size_t) i] +
                               (double) mix[(size_t) s * ELEM_HC + 1] * x[(size_t) n + i] +
                               (double) mix[(size_t) s * ELEM_HC + 2] * x[2 * (size_t) n + i] +
                               (double) wr[(size_t) s] * ui;
            y[(size_t) s * n + i] = (float) acc;
        }
    }
    return y;
}

template <class Run>
static double us_per_round(Run run) {
    for (int i = 0; i < 8; ++i) run(i);   // warmup
    CK(cudaStreamSynchronize(nullptr));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0, nullptr));
    for (int i = 0; i < ITERS; ++i) run(i);
    CK(cudaEventRecord(t1, nullptr));
    CK(cudaEventSynchronize(t1));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return (double) ms * 1000.0 / ITERS;   // us per exchange
}

// ---- part 1/2: one card, the pair as the reference --------------------------------------------------

struct RingBuf {
    float * x = nullptr, * mix = nullptr, * wr = nullptr, * peer = nullptr;
    float * upd_ref = nullptr, * upd_f = nullptr;
    float * send_ref = nullptr, * send_f = nullptr;
    float * y_ref = nullptr, * y_f = nullptr;
    unsigned * my_ref = nullptr, * my_f = nullptr, * peer_f = nullptr, * tagw = nullptr;
    int n = 0;
};

static void ring_buf_init(RingBuf & b, int n, const std::vector<float> & hx, const std::vector<float> & hmix,
                          const std::vector<float> & hwr, const std::vector<float> & hpeer,
                          const std::vector<float> & hupd) {
    b.n = n;
    b.x = dalloc((size_t) ELEM_HC * n);
    b.mix = dalloc((size_t) ELEM_HC * ELEM_HC);
    b.wr = dalloc((size_t) ELEM_HC);
    b.peer = dalloc((size_t) n);
    b.upd_ref = dalloc((size_t) n);
    b.upd_f = dalloc((size_t) n);
    b.send_ref = dalloc((size_t) n);
    b.send_f = dalloc((size_t) n);
    b.y_ref = dalloc((size_t) ELEM_HC * n);
    b.y_f = dalloc((size_t) ELEM_HC * n);
    b.my_ref = ualloc(1);
    b.my_f = ualloc(1);
    b.peer_f = ualloc(1);
    b.tagw = ualloc(1);
    CK(cudaMemcpy(b.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.mix, hmix.data(), hmix.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.wr, hwr.data(), hwr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.peer, hpeer.data(), hpeer.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.upd_ref, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.upd_f, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(b.my_ref, 0, sizeof(unsigned)));
    CK(cudaMemset(b.my_f, 0, sizeof(unsigned)));
}

static void ring_buf_free(RingBuf & b) {
    for (float * p : {b.x, b.mix, b.wr, b.peer, b.upd_ref, b.upd_f, b.send_ref, b.send_f, b.y_ref, b.y_f})
        CK(cudaFree(p));
    for (unsigned * p : {b.my_ref, b.my_f, b.peer_f, b.tagw}) CK(cudaFree(p));
}

// Pre-set the peer's flag and this card's tag word, so the fused kernel's spin completes at once.
static void arm(const RingBuf & b, unsigned tag) {
    CK(cudaMemcpy(b.peer_f, &tag, sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.tagw, &tag, sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemset(b.my_ref, 0, sizeof(unsigned)));
    CK(cudaMemset(b.my_f, 0, sizeof(unsigned)));
}

int main() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s (SM %d.%d), %d visible\n", prop.name, prop.major, prop.minor, ndev);

    const float eps = ELEM_EPS;
    std::vector<float> hmix((size_t) ELEM_HC * ELEM_HC), hwr((size_t) ELEM_HC);
    fill(hmix, 12);
    fill(hwr, 13);

    // ---- part 1: N-wide hyper-connection sum, k_ring_sum + elem_hc_write vs the fused consumer ----------
    {
        std::vector<float> hx((size_t) ELEM_HC * N), hpeer(N), hupd(N);
        fill(hx, 11);
        fill(hpeer, 14);
        fill(hupd, 15);
        RingBuf b;
        ring_buf_init(b, N, hx, hmix, hwr, hpeer, hupd);
        const unsigned tag = 1;
        arm(b, tag);

        k_ring_sum_ref<<<1, 1024>>>(b.upd_ref, b.send_ref, b.peer, b.my_ref, b.peer_f, N, tag);
        elem_hc_write(b.x, b.mix, b.wr, b.upd_ref, b.y_ref, N);
        elem_hc_write_ring(b.x, b.mix, b.wr, b.upd_f, b.send_f, b.peer, b.my_f, b.peer_f, b.tagw, 0, b.y_f, N);
        CK(cudaStreamSynchronize(nullptr));

        std::vector<float> total = hupd;
        for (int i = 0; i < N; ++i) total[(size_t) i] += hpeer[(size_t) i];

        std::printf("part 1: N = %d, the pair vs the fused ring consumer:\n", N);
        report("k_ring_sum's total vs host upd+peer", to_host(b.upd_ref, N), total);
        report("k_ring_sum publishes the partial", to_host(b.send_ref, N), hupd);
        report("fused y vs elem_hc_write y", to_host(b.y_f, ELEM_HC * N), to_host(b.y_ref, ELEM_HC * N));
        report("fused y vs host double reference", to_host(b.y_f, ELEM_HC * N), hc_write_host(hx, hmix, hwr, hupd, hpeer, N));
        report("fused leaves upd the partial", to_host(b.upd_f, N), hupd);
        report("fused publishes the partial", to_host(b.send_f, N), hupd);
        {
            unsigned mine = 0;
            CK(cudaMemcpy(&mine, b.my_f, sizeof(unsigned), cudaMemcpyDeviceToHost));
            std::printf("  %-46s %s (flag %u, tag %u)\n", "fused my_flag carries the tag", mine == tag ? "ok" : "WRONG",
                        mine, tag);
            if (mine != tag) ++g_fail;
        }

        // the real call site updates the streams in place (x == y): every thread reads its three x values before
        // it writes its three y values, so the fused prefetch and the old kernel see the same inputs
        std::vector<float> hx2 = hx;
        CK(cudaMemcpy(b.x, hx2.data(), hx2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.y_ref, hx2.data(), hx2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.y_f, hx2.data(), hx2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.upd_ref, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.upd_f, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
        arm(b, tag);
        k_ring_sum_ref<<<1, 1024>>>(b.upd_ref, b.send_ref, b.peer, b.my_ref, b.peer_f, N, tag);
        elem_hc_write(b.y_ref, b.mix, b.wr, b.upd_ref, b.y_ref, N);
        elem_hc_write_ring(b.y_f, b.mix, b.wr, b.upd_f, b.send_f, b.peer, b.my_f, b.peer_f, b.tagw, 0, b.y_f, N);
        CK(cudaStreamSynchronize(nullptr));
        report("in-place x == y streams (fused vs pair)", to_host(b.y_f, ELEM_HC * N), to_host(b.y_ref, ELEM_HC * N));

        // n not a multiple of the 256-thread block
        const int n = 1000;
        std::vector<float> sx((size_t) ELEM_HC * n), speer(n), supd(n);
        fill(sx, 31);
        fill(speer, 32);
        fill(supd, 33);
        RingBuf s;
        ring_buf_init(s, n, sx, hmix, hwr, speer, supd);
        arm(s, tag);
        k_ring_sum_ref<<<1, 1024>>>(s.upd_ref, s.send_ref, s.peer, s.my_ref, s.peer_f, n, tag);
        elem_hc_write(s.x, s.mix, s.wr, s.upd_ref, s.y_ref, n);
        elem_hc_write_ring(s.x, s.mix, s.wr, s.upd_f, s.send_f, s.peer, s.my_f, s.peer_f, s.tagw, 0, s.y_f, n);
        CK(cudaStreamSynchronize(nullptr));
        report("n = 1000 (partial block) y", to_host(s.y_f, ELEM_HC * n), to_host(s.y_ref, ELEM_HC * n));
        ring_buf_free(s);

        // ---- part 3: the grid must cover the whole row, however many blocks that is -------------------
        {
            std::vector<float> bx((size_t) ELEM_HC * BIG), bpeer(BIG), bupd(BIG);
            fill(bx, 41);
            fill(bpeer, 42);
            fill(bupd, 43);
            RingBuf g;
            ring_buf_init(g, BIG, bx, hmix, hwr, bpeer, bupd);
            arm(g, tag);
            elem_hc_write_ring(g.x, g.mix, g.wr, g.upd_f, g.send_f, g.peer, g.my_f, g.peer_f, g.tagw, 0, g.y_f, BIG);
            CK(cudaStreamSynchronize(nullptr));
            std::printf("part 3: grid cover, n = %d (%d blocks of 256):\n", BIG, (BIG + 255) / 256);
            report("whole row consumed", to_host(g.y_f, ELEM_HC * BIG), hc_write_host(bx, hmix, hwr, bupd, bpeer, BIG));
            report("whole row published", to_host(g.send_f, BIG), bupd);
            ring_buf_free(g);
        }

        ring_buf_free(b);
    }

    // ---- part 1b: the 768-wide routed latent, k_ring_sum + elem_rms_norm vs the fused norm --------------
    {
        std::vector<float> hw768(LAT), hpeer(LAT), hupd(LAT);
        fill(hw768, 21);
        fill(hpeer, 22);
        fill(hupd, 23);
        float * w768 = dalloc(LAT);
        float * peer = dalloc(LAT);
        float * upd_ref = dalloc(LAT), * upd_f = dalloc(LAT), * upd_ip = dalloc(LAT);
        float * send_ref = dalloc(LAT), * send_f = dalloc(LAT);
        float * y_ref = dalloc(LAT), * y_f = dalloc(LAT);
        unsigned * my_ref = ualloc(1), *my_f = ualloc(1), *peer_f = ualloc(1), *tagw = ualloc(1);
        CK(cudaMemcpy(w768, hw768.data(), hw768.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(peer, hpeer.data(), hpeer.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (float * p : {upd_ref, upd_f, upd_ip}) CK(cudaMemcpy(p, hupd.data(), hupd.size() * sizeof(float),
                                                               cudaMemcpyHostToDevice));
        const unsigned tag = 1;
        CK(cudaMemcpy(peer_f, &tag, sizeof(unsigned), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tagw, &tag, sizeof(unsigned), cudaMemcpyHostToDevice));
        CK(cudaMemset(my_ref, 0, sizeof(unsigned)));
        CK(cudaMemset(my_f, 0, sizeof(unsigned)));

        k_ring_sum_ref<<<1, 1024>>>(upd_ref, send_ref, peer, my_ref, peer_f, LAT, tag);
        elem_rms_norm(upd_ref, w768, y_ref, 1, LAT, eps);
        elem_rms_norm_ring(upd_f, send_f, peer, w768, y_f, my_f, peer_f, tagw, 0, LAT, eps);
        // y == upd, the in-place form: the reduction reads upd, then the norm overwrites the same index it read
        CK(cudaMemcpy(upd_ip, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
        elem_rms_norm_ring(upd_ip, send_f, peer, w768, upd_ip, my_f, peer_f, tagw, 0, LAT, eps);
        CK(cudaStreamSynchronize(nullptr));

        std::printf("part 1b: n = %d, the routed norm:\n", LAT);
        report("fused norm y vs pair y", to_host(y_f, LAT), to_host(y_ref, LAT));
        report("fused norm leaves upd the partial", to_host(upd_f, LAT), hupd);
        report("fused norm publishes the partial", to_host(send_f, LAT), hupd);
        report("in-place y == upd norm", to_host(upd_ip, LAT), to_host(y_ref, LAT));

        for (float * p : {w768, peer, upd_ref, upd_f, upd_ip, send_ref, send_f, y_ref, y_f}) CK(cudaFree(p));
        for (unsigned * p : {my_ref, my_f, peer_f, tagw}) CK(cudaFree(p));
    }

    // ---- part 4: two cards, real spins ---------------------------------------------------------------
    if (ndev < 2) {
        std::printf("part 4: skipped (one visible device; the real exchange needs two)\n");
    } else {
        int can = 0;
        CK(cudaDeviceCanAccessPeer(&can, 0, 1));
        int can2 = 0;
        CK(cudaDeviceCanAccessPeer(&can2, 1, 0));
        if (!can || !can2) {
            std::printf("part 4: skipped (no peer access between the two cards)\n");
        } else {
            struct C {
                int dev;
                cudaStream_t s;
                float *x, *mix, *wr, *upd, *send, *y;
                unsigned *flag, *tagw;
            } c[2];
            std::vector<float> hupd(2 * (size_t) N);
            std::vector<float> hx((size_t) ELEM_HC * N);
            fill(hx, 51);
            fill(hupd, 52);
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(k));
                const cudaError_t e = cudaDeviceEnablePeerAccess(1 - k, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
                cudaGetLastError();
                CK(cudaStreamCreateWithFlags(&c[k].s, cudaStreamNonBlocking));
                c[k].dev = k;
                c[k].x = dalloc((size_t) ELEM_HC * N);
                c[k].mix = dalloc((size_t) ELEM_HC * ELEM_HC);
                c[k].wr = dalloc((size_t) ELEM_HC);
                c[k].upd = dalloc(N);
                c[k].send = dalloc(2 * (size_t) N);
                c[k].y = dalloc((size_t) ELEM_HC * N);
                c[k].flag = ualloc(2);
                c[k].tagw = ualloc(1);
                CK(cudaMemcpy(c[k].x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(c[k].mix, hmix.data(), hmix.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(c[k].wr, hwr.data(), hwr.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(c[k].upd, hupd.data() + (size_t) k * N, (size_t) N * sizeof(float),
                              cudaMemcpyHostToDevice));
                CK(cudaMemset(c[k].flag, 0, 2 * sizeof(unsigned)));
            }
            const int tags = 40;
            size_t bad = 0, checked = 0;
            for (int it = 0; it < tags; ++it) {
                const unsigned tag = 1u + (unsigned) it;
                const size_t slot = tag & 1u;
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    CK(cudaMemcpyAsync(c[k].tagw, &tag, sizeof(unsigned), cudaMemcpyHostToDevice, c[k].s));
                    CK(cudaMemcpyAsync(c[k].upd, hupd.data() + (size_t) k * N, (size_t) N * sizeof(float),
                                       cudaMemcpyHostToDevice, c[k].s));
                    elem_hc_write_ring(c[k].x, c[k].mix, c[k].wr, c[k].upd, c[k].send + slot * N,
                                       c[1 - k].send + slot * N, c[k].flag + slot, c[1 - k].flag + slot, c[k].tagw,
                                       0, c[k].y, N, c[k].s);
                    CK(cudaGetLastError());
                }
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    CK(cudaStreamSynchronize(c[k].s));
                }
                std::vector<float> part[2], got[2];
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    part[k] = to_host(c[k].upd, N);
                    got[k] = to_host(c[k].y, ELEM_HC * N);
                }
                for (int k = 0; k < 2; ++k) {
                    const std::vector<float> want = hc_write_host(hx, hmix, hwr, part[k], part[1 - k], N);
                    if (!bit_same(got[k], want)) {
                        if (bad == 0) {
                            for (size_t i = 0; i < want.size(); ++i) {
                                if (std::memcmp(&got[k][i], &want[i], 4) != 0) {
                                    std::printf("      card %d, tag %u: first mismatch at %zu (%.9g vs %.9g)\n", k, tag,
                                                i, (double) got[k][i], (double) want[i]);
                                    break;
                                }
                            }
                        }
                        bad += 1;
                    }
                    ++checked;
                }
            }
            std::printf("part 4: two cards, %d tags through both slots:\n", tags);
            std::printf("  %-46s %s (%zu of %zu card-exchanges)\n", "both cards' y vs upd + peer",
                        bad == 0 ? "bit-identical" : "MISMATCH", bad, checked);
            if (bad != 0) ++g_fail;

            // the same exchange in place (y == x), ten tags
            for (int it = 0; it < 10; ++it) {
                const unsigned tag = 100u + (unsigned) it;
                const size_t slot = tag & 1u;
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    CK(cudaMemcpyAsync(c[k].tagw, &tag, sizeof(unsigned), cudaMemcpyHostToDevice, c[k].s));
                    CK(cudaMemcpyAsync(c[k].upd, hupd.data() + (size_t) k * N, (size_t) N * sizeof(float),
                                       cudaMemcpyHostToDevice, c[k].s));
                    CK(cudaMemcpyAsync(c[k].x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, c[k].s));
                    elem_hc_write_ring(c[k].x, c[k].mix, c[k].wr, c[k].upd, c[k].send + slot * N,
                                       c[1 - k].send + slot * N, c[k].flag + slot, c[1 - k].flag + slot, c[k].tagw,
                                       0, c[k].x, N, c[k].s);
                    CK(cudaGetLastError());
                }
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    CK(cudaStreamSynchronize(c[k].s));
                }
                std::vector<float> part[2], got[2];
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    part[k] = to_host(c[k].upd, N);
                    got[k] = to_host(c[k].x, ELEM_HC * N);
                }
                for (int k = 0; k < 2; ++k) {
                    if (!bit_same(got[k], hc_write_host(hx, hmix, hwr, part[k], part[1 - k], N))) {
                        std::printf("      in-place card %d, tag %u: MISMATCH\n", k, tag);
                        ++bad;
                    }
                    ++checked;
                }
            }
            std::printf("  %-46s %s\n", "both cards, in-place x == y",
                        bad == 0 ? "bit-identical" : "MISMATCH (see above)");
            if (bad != 0) ++g_fail;

            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(k));
                for (float * p : {c[k].x, c[k].mix, c[k].wr, c[k].upd, c[k].send, c[k].y}) CK(cudaFree(p));
                for (unsigned * p : {c[k].flag, c[k].tagw}) CK(cudaFree(p));
                CK(cudaStreamDestroy(c[k].s));
                cudaDeviceDisablePeerAccess(1 - k);
                cudaGetLastError();
            }
        }
    }

    // ---- part 5: cost, one card, one stream, min of interleaved rounds -------------------------------
    {
        CK(cudaSetDevice(0));
        std::vector<float> hx((size_t) ELEM_HC * N), hpeer(N), hupd(N);
        fill(hx, 61);
        fill(hpeer, 62);
        fill(hupd, 63);
        RingBuf b;
        ring_buf_init(b, N, hx, hmix, hwr, hpeer, hupd);
        const unsigned one = 1;
        CK(cudaMemcpy(b.peer_f, &one, sizeof(unsigned), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.tagw, &one, sizeof(unsigned), cudaMemcpyHostToDevice));

        // the 768-wide shapes: the hc write touches 3 x n floats, the norm n
        float * w768 = dalloc(LAT);
        float * lx = dalloc((size_t) ELEM_HC * LAT);
        float * lpeer = dalloc(LAT);
        float * lupd = dalloc(LAT);
        float * lsend = dalloc(LAT);
        float * ly = dalloc((size_t) ELEM_HC * LAT);
        std::vector<float> hw768(LAT), hlx((size_t) ELEM_HC * LAT), hlpeer(LAT), hlupd(LAT);
        fill(hw768, 21);
        fill(hlx, 24);
        fill(hlpeer, 22);
        fill(hlupd, 23);
        CK(cudaMemcpy(w768, hw768.data(), hw768.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(lx, hlx.data(), hlx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(lpeer, hlpeer.data(), hlpeer.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(lupd, hlupd.data(), hlupd.size() * sizeof(float), cudaMemcpyHostToDevice));
        unsigned * lmy = ualloc(1);
        unsigned * lpeer_f = ualloc(1);
        unsigned * ltagw = ualloc(1);
        CK(cudaMemcpy(lpeer_f, &one, sizeof(unsigned), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ltagw, &one, sizeof(unsigned), cudaMemcpyHostToDevice));

        double cur = 1e9, sum = 1e9, cons = 1e9, fus = 1e9;
        double cur768 = 1e9, fus768 = 1e9;
        double lcur = 1e9, lfus = 1e9, lnorm = 1e9;
        for (int r = 0; r < ROUNDS; ++r) {
            cur = std::min(cur, us_per_round([&](int) {
                               k_ring_sum_ref<<<1, 1024>>>(b.upd_ref, b.send_ref, b.peer, b.my_ref, b.peer_f, N, one);
                               elem_hc_write(b.x, b.mix, b.wr, b.upd_ref, b.y_ref, N);
                           }));
            sum = std::min(sum, us_per_round([&](int) {
                               k_ring_sum_ref<<<1, 1024>>>(b.upd_ref, b.send_ref, b.peer, b.my_ref, b.peer_f, N, one);
                           }));
            cons = std::min(cons, us_per_round([&](int) { elem_hc_write(b.x, b.mix, b.wr, b.upd_ref, b.y_ref, N); }));
            fus = std::min(fus, us_per_round([&](int) {
                               elem_hc_write_ring(b.x, b.mix, b.wr, b.upd_f, b.send_f, b.peer, b.my_f, b.peer_f,
                                                  b.tagw, 0, b.y_f, N);
                           }));
            // 768-wide hyper-connection write: the same exchange one third the width
            cur768 = std::min(cur768, us_per_round([&](int) {
                                  k_ring_sum_ref<<<1, 1024>>>(lupd, lsend, lpeer, lmy, lpeer_f, LAT, one);
                                  elem_hc_write(lx, b.mix, b.wr, lupd, ly, LAT);
                              }));
            fus768 = std::min(fus768, us_per_round([&](int) {
                                  elem_hc_write_ring(lx, b.mix, b.wr, lupd, lsend, lpeer, lmy, lpeer_f, ltagw, 0,
                                                     ly, LAT);
                              }));
            lcur = std::min(lcur, us_per_round([&](int) {
                                k_ring_sum_ref<<<1, 1024>>>(lupd, lsend, lpeer, lmy, lpeer_f, LAT, one);
                                elem_rms_norm(lupd, w768, ly, 1, LAT, eps);
                            }));
            lnorm = std::min(lnorm, us_per_round([&](int) { elem_rms_norm(lupd, w768, ly, 1, LAT, eps); }));
            lfus = std::min(lfus, us_per_round([&](int) {
                                elem_rms_norm_ring(lupd, lsend, lpeer, w768, ly, lmy, lpeer_f, ltagw, 0, LAT, eps);
                            }));
        }

        std::printf("\npart 5: one stream, min of %d interleaved rounds of %d launches (us per exchange):\n", ROUNDS,
                    ITERS);
        std::printf("  n = %d, grid %d x 256\n", N, (N + 255) / 256);
        std::printf("    current  k_ring_sum + elem_hc_write      %7.3f\n", cur);
        std::printf("      of which k_ring_sum alone              %7.3f\n", sum);
        std::printf("      of which elem_hc_write alone           %7.3f\n", cons);
        std::printf("    fused    elem_hc_write_ring (1 launch)   %7.3f   saving %+7.3f (%.1f%%)\n", fus, cur - fus,
                    100.0 * (cur - fus) / cur);
        std::printf("  n = %d (hyper-connection write at a third the width)\n", LAT);
        std::printf("    current  k_ring_sum + elem_hc_write      %7.3f\n", cur768);
        std::printf("    fused    elem_hc_write_ring (1 launch)   %7.3f   saving %+7.3f (%.1f%%)\n", fus768,
                    cur768 - fus768, 100.0 * (cur768 - fus768) / cur768);
        std::printf("  n = %d (the routed latent's norm)\n", LAT);
        std::printf("    current  k_ring_sum + elem_rms_norm      %7.3f\n", lcur);
        std::printf("      of which elem_rms_norm alone           %7.3f\n", lnorm);
        std::printf("    fused    elem_rms_norm_ring (1 launch)   %7.3f   saving %+7.3f (%.1f%%)\n", lfus, lcur - lfus,
                    100.0 * (lcur - lfus) / lcur);
        std::printf("    per token (72 N-wide + 28 latent): %.1f us\n", (cur - fus) * 72.0 + (lcur - lfus) * 28.0);

        ring_buf_free(b);
        for (float * p : {w768, lx, lpeer, lupd, lsend, ly}) CK(cudaFree(p));
        for (unsigned * p : {lmy, lpeer_f, ltagw}) CK(cudaFree(p));
    }

    if (g_fail != 0) {
        std::printf("\n%d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("\nall bit-identity checks passed\n");
    return 0;
}
