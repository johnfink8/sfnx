// Bit-identity and cost of the cross-card sum's exchange (src/chonk_ring.cuh): shape, fence and link direction.
//
// The reference is chonk_forward.cu's k_ring_sum (one block of 1024: publish the whole row, fence, signal, spin, read
// the peer's slot, add) -- a verbatim copy is below, since it lives in an anonymous namespace there.
//
//   part 1   one card, 3000 random vectors per config: every config of the matrix is compared bit-for-bit
//            (__float_as_uint per element) against the reference.  n is drawn from {3072, 768, every float4 tail
//            class, uniform 1..3072}, the data from a per-iteration hash (plus NaN/-0/inf/denormal cases), tags
//            advance one per vector so both slots are used and each slot is reused while the other is live.  The two
//            flag words are aliased on one card (a single card cannot spin for a peer), so publish + arrival chain +
//            spin + peer read + add all run for real.
//   part 2   two real cards, 4 consecutive tags per config, compared against the reference pair on the same tags.
//   part 3   cost: two cards, real spins and real peer reads, us per exchange, min of 6 rounds of 200; the baseline
//            k_ring_sum, the memcpyPeerAsync + add alternative, and the single-card floor (nothing waits across cards).
//   part 4   two real cards, 40 consecutive tags through both slots on the best config.
//   part 4b  the decode path's own widths (3072, 768 and 576 floats) as a captured graph node replayed EX times --
//            the forward's regime -- with push and pull and two shapes, each bit-compared against the in-situ config
//            over 40 tags; and the in-situ config launched from the host, for the launch cost the graph removes.
//   part 5   1e5 random vectors on the best configs (the acceptance's 1e5 vectors, n = 3072 and 768 included).
//   part 6   whether cudaMemcpyPeerAsync is legal inside a stream capture.
//
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src -o /tmp/chonk_ring_test_RingFast \
//       tools/chonk_ring_test.cu
//   CUDA_VISIBLE_DEVICES=1,2 /tmp/chonk_ring_test_RingFast        (one card: parts 2-6 report what they skip)
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "chonk_ring.cuh"

#define CK(x)                                                                                         \
    do {                                                                                              \
        cudaError_t e_ = (x);                                                                         \
        if (e_ != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));    \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

using namespace fnx::chonk;

static constexpr int N = 3072;            // sum_across's widest row, and the send slot's stride
static constexpr int LAT = 768;           // the MoE latent's width
static constexpr unsigned BASE = 1000;    // tagw[0]: exchange 0's tag is BASE + 0

// chonk_forward.cu's k_ring_sum, verbatim.
__global__ __launch_bounds__(1024) void k_ring_sum_ref(float* __restrict__ upd, float* __restrict__ send,
                                                       const float* __restrict__ recv, unsigned* my_flag,
                                                       const volatile unsigned* peer_flag, int n, unsigned tag) {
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

// the memcpyPeerAsync + add engine's local half
__global__ void k_add_inbox(float* __restrict__ upd, const float* __restrict__ inbox, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) upd[i] += inbox[i];
}

// ---- helpers ---------------------------------------------------------------------------------------

static int g_fail = 0;

static float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc((void**) &p, n * sizeof(float)));
    return p;
}

static unsigned* ualloc(size_t n) {
    unsigned* p = nullptr;
    CK(cudaMalloc((void**) &p, n * sizeof(unsigned)));
    return p;
}

__device__ __forceinline__ float h2f(unsigned h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (float) (h & 0xffffffu) / 8388608.0f - 1.0f;   // [-1, 1)
}

// a and b get identical partials, both read slots the same peer data (a wrong slot is a wrong answer); the first
// four seeds use exact zeros, denormals, NaN/inf and near-overflow values instead
__global__ void k_prep(float* __restrict__ a, float* __restrict__ b, float* __restrict__ r0, float* __restrict__ r1,
                       int n, int stride, unsigned seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = h2f(seed * 1000003u + (unsigned) i);
    float v0 = h2f(seed * 7u + (unsigned) i + 11u);
    float v1 = h2f(seed * 13u + (unsigned) i + 5u);
    if (seed <= 4) {
        float sv[4];
        const int k = (int) (seed - 1u) & 3;
        if (k == 0) {
            sv[0] = 0.f; sv[1] = -0.f; sv[2] = 1.f; sv[3] = -1.f;
        } else if (k == 1) {
            const float d = 1e-45f;
            sv[0] = d; sv[1] = -d; sv[2] = 0.f; sv[3] = -0.f;
        } else if (k == 2) {
            sv[0] = __uint_as_float(0x7fc00000u); sv[1] = __uint_as_float(0xff800000u); sv[2] = 1.f; sv[3] = -1.f;
        } else {
            sv[0] = 3.4e38f; sv[1] = -3.4e38f; sv[2] = 1e-45f; sv[3] = 0.f;
        }
        v = sv[i & 3];
        v0 = sv[(i + 1) & 3];
        v1 = sv[(i + 2) & 3];
    }
    a[i] = v;
    b[i] = v;
    r0[i] = v0;
    r1[i] = v0;              // both buffers carry the same peer data, so pull and push read the same values
    r0[i + stride] = v1;     // the other slot's data differs: a wrong slot shows up
    r1[i + stride] = v1;
}

__global__ void k_cmp(const float* __restrict__ a, const float* __restrict__ b, int n, unsigned long long* miss,
                      unsigned long long* first, unsigned long long key) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
        atomicAdd(miss, 1ull);
        atomicMin(first, (key << 32) | (unsigned) i);
    }
}

static void fill(std::vector<float>& v, uint64_t seed) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<float> d(-2.f, 2.f);
    for (float& f : v) f = d(g);
}

static std::vector<float> to_host(const float* p, size_t n) {
    std::vector<float> h(n, 0.f);
    CK(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

static bool bit_same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// the n of vector it: both widths, every float4 tail class, and the rest uniform under N
static int size_of(int it, std::mt19937& rng) {
    static const int tails[] = {N - 1, N - 2, N - 3, LAT - 1, LAT - 2, LAT - 3, 1023, 1022, 1021, 4, 8, 9};
    if (it < 4) return it + 1;
    switch (it % 5) {
        case 0: return N;
        case 1: return LAT;
        case 2: return tails[(size_t) (rng() % 12)];
        case 3: return 1 + (int) (rng() % N);
        default: return 1 + (int) (rng() % N);
    }
}

// ---- the config matrix ------------------------------------------------------------------------------

static const char* fname(RingFence f) {
    switch (f) {
        case RingFence::AllThreads: return "all";
        case RingFence::Thread0: return "t0 ";
        case RingFence::RelAcq: return "rel";
        default: return "one";
    }
}

static std::string cname(const RingCfg& c) {
    char b[96];
    std::snprintf(b, sizeof b, "%2dx%-4d %s %s/%s", c.blocks, c.threads, fname(c.fence), c.data_push ? "push" : "pull",
                  c.flag_push ? "push" : "pull");
    return std::string(b);
}

static std::vector<RingCfg> matrix() {
    static const int shapes[][2] = {{1, 256},   {1, 512},   {1, 1024}, {2, 512},
                                    {4, 256},   {4, 1024},  {12, 256}, {12, 1024}};
    std::vector<RingCfg> v;
    for (const auto& sh : shapes)
        for (RingFence f : {RingFence::AllThreads, RingFence::Thread0, RingFence::RelAcq, RingFence::Once})
            for (int dp = 0; dp < 2; ++dp)
                for (int fp = 0; fp < 2; ++fp) {
                    RingCfg c;
                    c.blocks = sh[0];
                    c.threads = sh[1];
                    c.fence = f;
                    c.data_push = dp != 0;
                    c.flag_push = fp != 0;
                    v.push_back(c);
                }
    return v;
}

int main() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s (SM %d.%d), %d visible\n", prop.name, prop.major, prop.minor, ndev);

    const std::vector<RingCfg> cfgs = matrix();
    const int NC = (int) cfgs.size();

    const unsigned zero2[2] = {0u, 0u};
    unsigned long long *miss = nullptr, *first = nullptr;
    CK(cudaMalloc((void**) &miss, sizeof(*miss)));
    CK(cudaMalloc((void**) &first, sizeof(*first)));

    // single card harness: A and B are two slot sets of the same peer data (one of them is the publish target,
    // whichever way the config pushes), and the two flag words are aliased
    struct One {
        cudaStream_t s = nullptr;
        float *upd = nullptr, *updr = nullptr, *A = nullptr, *B = nullptr, *sendr = nullptr;
        unsigned *flag = nullptr, *flagr = nullptr, *cnt = nullptr, *tagw = nullptr;
    } one;
    CK(cudaStreamCreateWithFlags(&one.s, cudaStreamNonBlocking));
    one.upd = dalloc(N);
    one.updr = dalloc(N);
    one.A = dalloc(2 * (size_t) N);
    one.B = dalloc(2 * (size_t) N);
    one.sendr = dalloc(2 * (size_t) N);
    one.flag = ualloc(2);
    one.flagr = ualloc(2);
    one.cnt = ualloc(2);
    one.tagw = ualloc(1);
    {
        const unsigned base = BASE;
        CK(cudaMemcpy(one.tagw, &base, sizeof(unsigned), cudaMemcpyHostToDevice));
        CK(cudaMemset(one.flag, 0, 2 * sizeof(unsigned)));
        CK(cudaMemset(one.flagr, 0, 2 * sizeof(unsigned)));
        CK(cudaMemset(one.cnt, 0, 2 * sizeof(unsigned)));
    }

    // one-card bit check of every config against the reference, all on one stream
    auto one_card_check = [&](const RingCfg& c, int iters, int& bad) {
        CK(cudaMemsetAsync(miss, 0, sizeof(*miss), one.s));
        CK(cudaMemsetAsync(first, 0, sizeof(*first), one.s));
        // dev_seq: the device advances the tag itself, so it has to start one below the first tag the reference is
        // given (BASE + 0); host-offset mode reads tagw[0] + tag_off, so there it is BASE
        {
            const unsigned init = c.dev_seq ? BASE - 1u : BASE;
            CK(cudaMemcpyAsync(one.tagw, &init, sizeof(unsigned), cudaMemcpyHostToDevice, one.s));
            if (!c.dev_seq) CK(cudaMemcpyAsync(one.flag, zero2, 2 * sizeof(unsigned), cudaMemcpyHostToDevice, one.s));
        }
        std::mt19937 rng(4242);
        for (int it = 0; it < iters; ++it) {
            const unsigned tag = BASE + (unsigned) it;
            const size_t slot = tag & 1u;
            const int n = size_of(it, rng);
            k_prep<<<12, 256, 0, one.s>>>(one.upd, one.updr, one.A, one.B, n, N, (unsigned) it + 1);
            // the reference with the caller's own slot pointers, an explicit tag, its flags aliased to itself
            k_ring_sum_ref<<<1, 1024, 0, one.s>>>(one.updr, one.sendr + slot * N, one.A + slot * N, one.flagr + slot,
                                                  one.flagr + slot, n, tag);
            ring_exchange(c, one.upd, one.A, one.B, one.flag, one.flag, one.cnt, one.tagw, (unsigned) it, n, N, one.s);
            k_cmp<<<12, 256, 0, one.s>>>(one.upd, one.updr, n, miss, first, (unsigned long long) it);
        }
        CK(cudaStreamSynchronize(one.s));
        unsigned long long m = 0, f = 0;
        CK(cudaMemcpy(&m, miss, sizeof(m), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&f, first, sizeof(f), cudaMemcpyDeviceToHost));
        bad = (int) std::min<unsigned long long>(m, 1);
        return std::make_pair(m, f);
    };

    // ---- part 1 ----------------------------------------------------------------------------------------
    {
        std::printf("\npart 1: one card, 3000 random vectors per config (flag words aliased), vs k_ring_sum:\n");
        int nbad = 0;
        for (int i = 0; i < NC; ++i) {
            int bad = 0;
            const auto r = one_card_check(cfgs[(size_t) i], 3000, bad);
            if (r.first) {
                std::printf("  %s  MISMATCH (%llu values; first at vector %llu, index %llu)\n",
                            cname(cfgs[(size_t) i]).c_str(), r.first, r.second >> 32, r.second & 0xffffffffull);
                ++g_fail;
                ++nbad;
            }
        }
        std::printf("  %d of %d configs bit-identical\n", NC - nbad, NC);
        // part 5's 1e5 run is on the best configs, selected after part 3
    }

    // ---- two-card setup --------------------------------------------------------------------------------
    int can = 0, can2 = 0;
    if (ndev >= 2) {
        CK(cudaDeviceCanAccessPeer(&can, 0, 1));
        CK(cudaDeviceCanAccessPeer(&can2, 1, 0));
    }
    if (!(can && can2)) {
        std::printf("\nparts 2-6: skipped (need two visible devices with peer access; %d visible, peer %d/%d)\n", ndev,
                    can, can2);
        CK(cudaFree(miss));
        CK(cudaFree(first));
        return g_fail ? 1 : 0;
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(k));
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - k, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
        cudaGetLastError();
    }
    int rank = -1, natomic = -1;
    CK(cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank, 0, 1));
    CK(cudaDeviceGetP2PAttribute(&natomic, cudaDevP2PAttrNativeAtomicSupported, 0, 1));
    std::printf("\nlink: peer 0<->1 performance rank %d (lower is faster), native atomics %d\n", rank, natomic);

    struct Side {
        int dev = 0;
        cudaStream_t s = nullptr, sr = nullptr;
        float *upd = nullptr, *updr = nullptr, *send = nullptr, *sendr = nullptr, *inbox = nullptr, *peer_send = nullptr,
              *peer_inbox = nullptr;
        unsigned *flag = nullptr, *flagr = nullptr, *cnt = nullptr, *tagw = nullptr, *peer_flag = nullptr;
    } c[2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(k));
        c[k].dev = k;
        CK(cudaStreamCreateWithFlags(&c[k].s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&c[k].sr, cudaStreamNonBlocking));
        c[k].upd = dalloc(N);
        c[k].updr = dalloc(N);
        c[k].send = dalloc(2 * (size_t) N);
        c[k].sendr = dalloc(2 * (size_t) N);
        c[k].inbox = dalloc(2 * (size_t) N);
        c[k].flag = ualloc(2);
        c[k].flagr = ualloc(2);
        c[k].cnt = ualloc(2);
        c[k].tagw = ualloc(1);
    }
    for (int k = 0; k < 2; ++k) {
        c[k].peer_send = c[1 - k].send;
        c[k].peer_inbox = c[1 - k].inbox;
        c[k].peer_flag = c[1 - k].flag;
    }

    auto reset_pair = [&]() {
        const unsigned init = BASE - 1u;   // dev_seq: the first exchange's tag is BASE
        std::vector<float> hupd[2];
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(k));
            hupd[k].resize(N);
            fill(hupd[k], 500 + (uint64_t) k);
            CK(cudaMemcpy(c[k].upd, hupd[k].data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(c[k].updr, hupd[k].data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(c[k].tagw, &init, sizeof(unsigned), cudaMemcpyHostToDevice));
            CK(cudaMemset(c[k].flag, 0, 2 * sizeof(unsigned)));
            CK(cudaMemset(c[k].flagr, 0, 2 * sizeof(unsigned)));
            CK(cudaMemset(c[k].cnt, 0, 2 * sizeof(unsigned)));
            CK(cudaMemset(c[k].send, 0, 2 * (size_t) N * sizeof(float)));
            CK(cudaMemset(c[k].inbox, 0, 2 * (size_t) N * sizeof(float)));
        }
        // the peer flags were just zeroed from this card's perspective too
    };

    cudaEvent_t cev[2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(k));
        CK(cudaEventCreateWithFlags(&cev[k], cudaEventDisableTiming));
    }

    // the two-card exchange of one tag on both cards, on each card's stream s (or the reference pair on sr)
    auto exchange = [&](const RingCfg* cfg, bool memcpy_engine, unsigned off, int n) {
        const unsigned tag = BASE + off;
        const size_t slot = tag & 1u;
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(k));
            if (memcpy_engine) {
                CK(cudaMemcpyPeerAsync(c[1 - k].inbox + slot * N, 1 - k, c[k].upd, k, (size_t) n * sizeof(float),
                                       c[k].s));
                CK(cudaEventRecord(cev[k], c[k].s));
            } else if (cfg == nullptr) {
                k_ring_sum_ref<<<1, 1024, 0, c[k].s>>>(c[k].upd, c[k].send + slot * N, c[1 - k].send + slot * N,
                                                        c[k].flag + slot, c[1 - k].flag + slot, n, tag);
            } else {
                ring_exchange(*cfg, c[k].upd, c[k].send, c[k].peer_send, c[k].flag, c[k].peer_flag, c[k].cnt, c[k].tagw,
                              off, n, N, c[k].s);
            }
        }
        if (memcpy_engine) {
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(k));
                CK(cudaStreamWaitEvent(c[k].s, cev[1 - k], 0));
                k_add_inbox<<<12, 256, 0, c[k].s>>>(c[k].upd, c[k].inbox + slot * N, n);
            }
        }
    };

    auto pair_sync = [&]() {
        for (int k = 0; k < 2; ++k) {
            CK(cudaSetDevice(k));
            CK(cudaStreamSynchronize(c[k].s));
            CK(cudaStreamSynchronize(c[k].sr));
        }
    };

    // ---- part 2: two cards, a few tags per config, against the reference pair ----------------------------
    {
        const int tags = 4;
        int nbad = 0;
        std::vector<int> badidx;
        for (int i = 0; i < NC; ++i) {
            reset_pair();
            for (int it = 0; it < tags; ++it) {
                const unsigned off = (unsigned) it;
                const size_t slot = (BASE + off) & 1u;
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    k_ring_sum_ref<<<1, 1024, 0, c[k].sr>>>(c[k].updr, c[k].sendr + slot * N, c[1 - k].sendr + slot * N,
                                                            c[k].flagr + slot, c[1 - k].flagr + slot, N, BASE + off);
                }
                exchange(&cfgs[(size_t) i], false, off, N);
                pair_sync();
            }
            int bad = 0;
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(k));
                if (!bit_same(to_host(c[k].upd, N), to_host(c[k].updr, N))) ++bad;
            }
            if (bad) {
                ++nbad;
                badidx.push_back(i);
            }
        }
        std::printf("\npart 2: two cards, %d consecutive tags per config vs the reference pair:\n", tags);
        for (int i : badidx)
            std::printf("  MISMATCH: %s\n", cname(cfgs[(size_t) i]).c_str());
        std::printf("  %d of %d configs bit-identical\n", NC - nbad, NC);
        g_fail += nbad;
    }

    // ---- part 3: cost ----------------------------------------------------------------------------------
    const int ITERS = 200, ROUNDS = 6;
    std::vector<double> cost((size_t) NC, 1e9);
    double base_cost = 1e9, mc_cost = 1e9;
    int picked = 0;   // the recommendation, decided by the 30-round bake-off below and used by parts 4 and 5
    {
        auto round = [&](const RingCfg* cfg, bool memcpy_engine) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < ITERS; ++it) exchange(cfg, memcpy_engine, (unsigned) it, N);
            for (int k = 0; k < 2; ++k) {
                CK(cudaSetDevice(k));
                CK(cudaStreamSynchronize(c[k].s));
            }
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
        };
        reset_pair();
        for (int r = 0; r < ROUNDS; ++r) base_cost = std::min(base_cost, round(nullptr, false));
        for (int r = 0; r < ROUNDS; ++r) mc_cost = std::min(mc_cost, round(nullptr, true));
        for (int r = 0; r < ROUNDS; ++r)
            for (int i = 0; i < NC; ++i) cost[(size_t) i] = std::min(cost[(size_t) i], round(&cfgs[(size_t) i], false));

        // the single-card floor: the same shape with the peer flag aliased, i.e. nothing waits across cards
        auto floor_of = [&](const RingCfg& cfg) {
            double best = 1e9;
            for (int r = 0; r < ROUNDS; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < ITERS; ++it)
                    ring_exchange(cfg, one.upd, one.A, one.B, one.flag, one.flag, one.cnt, one.tagw, (unsigned) it, N, N,
                                  one.s);
                CK(cudaStreamSynchronize(one.s));
                const auto t1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS);
            }
            return best;
        };

        std::vector<int> order((size_t) NC);
        for (int i = 0; i < NC; ++i) order[(size_t) i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return cost[(size_t) a] < cost[(size_t) b]; });

        std::printf("\npart 3: two cards, real spins and peer reads, %d exchanges a round, min of %d rounds, us:\n",
                    ITERS, ROUNDS);
        std::printf("  %-30s %8s %9s %9s\n", "config", "us", "vs base", "1-card");
        std::printf("  %-30s %8.2f %9s %9.2f\n", "baseline k_ring_sum 1x1024", base_cost, "-",
                    floor_of({1, 1024, RingFence::AllThreads, false, false}));
        std::printf("  %-30s %8.2f %+9.2f\n", "memcpyPeerAsync + add", mc_cost, mc_cost - base_cost);
        for (int idx : order) {
            std::printf("  %-30s %8.2f %+9.2f %9.2f\n", cname(cfgs[(size_t) idx]).c_str(), cost[(size_t) idx],
                        cost[(size_t) idx] - base_cost, floor_of(cfgs[(size_t) idx]));
        }
        std::printf("  best: %s -- %.2f us (%+.2f vs baseline)\n", cname(cfgs[(size_t) order[0]]).c_str(),
                    cost[(size_t) order[0]], cost[(size_t) order[0]] - base_cost);

        // ---- part 3b: the top six again, 30 rounds, so the recommendation is not a round of noise ----------
        {
            const int ROUNDS2 = 30;
            std::vector<double> c2((size_t) NC, 1e9);
            std::vector<int> top(order.begin(), order.begin() + 6);
            for (int r = 0; r < ROUNDS2; ++r)
                for (int i : top) c2[(size_t) i] = std::min(c2[(size_t) i], round(&cfgs[(size_t) i], false));
            double b2 = 1e9, m2 = 1e9;
            for (int r = 0; r < ROUNDS2; ++r) {
                b2 = std::min(b2, round(nullptr, false));
                m2 = std::min(m2, round(nullptr, true));
            }
            std::sort(top.begin(), top.end(), [&](int a, int b) { return c2[(size_t) a] < c2[(size_t) b]; });
            std::printf("\npart 3b: the top six again, %d rounds: \n", ROUNDS2);
            std::printf("  %-30s %8s %9s\n", "config", "us", "vs base");
            std::printf("  %-30s %8.2f\n", "baseline k_ring_sum 1x1024", b2);
            std::printf("  %-30s %8.2f %+9.2f\n", "memcpyPeerAsync + add", m2, m2 - b2);
            for (int i : top)
                std::printf("  %-30s %8.2f %+9.2f\n", cname(cfgs[(size_t) i]).c_str(), c2[(size_t) i],
                            c2[(size_t) i] - b2);
            std::printf("  pick: %s -- %.2f us, %.0f%% below the baseline exchange\n",
                        cname(cfgs[(size_t) top[0]]).c_str(), c2[(size_t) top[0]],
                        100.0 * (1.0 - c2[(size_t) top[0]] / b2));
            picked = top[0];
        }

        // ---- part 4: 40 consecutive tags on the best config --------------------------------------------
        {
            // the header's own recommendation (the in-situ pick), whatever this run's bake-off ranked first
            const RingCfg& best = RING_SUM_CFG;
            reset_pair();
            const int tags = 40;
            int bad = 0;
            size_t checked = 0;
            for (int it = 0; it < tags; ++it) {
                const unsigned off = (unsigned) it;
                const size_t slot = (BASE + off) & 1u;
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    k_ring_sum_ref<<<1, 1024, 0, c[k].sr>>>(c[k].updr, c[k].sendr + slot * N, c[1 - k].sendr + slot * N,
                                                            c[k].flagr + slot, c[1 - k].flagr + slot, N, BASE + off);
                }
                exchange(&best, false, off, N);
                pair_sync();
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    if (!bit_same(to_host(c[k].upd, N), to_host(c[k].updr, N))) ++bad;
                    ++checked;
                }
            }
            // and the 768-wide row through the same slots
            std::printf("\npart 4: two cards, %d consecutive tags through both slots, best config (%s):\n", tags,
                        cname(best).c_str());
            std::printf("  %-40s %s (%d of %zu card-exchanges)\n", "identical to k_ring_sum",
                        bad == 0 ? "bit-identical" : "MISMATCH", bad, checked);
            if (bad) ++g_fail;
            reset_pair();
            bad = 0;
            for (int it = 0; it < tags; ++it) {
                const unsigned off = (unsigned) it;
                const size_t slot = (BASE + off) & 1u;
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    k_ring_sum_ref<<<1, 1024, 0, c[k].sr>>>(c[k].updr, c[k].sendr + slot * N, c[1 - k].sendr + slot * N,
                                                            c[k].flagr + slot, c[1 - k].flagr + slot, LAT, BASE + off);
                }
                exchange(&best, false, off, LAT);
                pair_sync();
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    if (!bit_same(to_host(c[k].upd, LAT), to_host(c[k].updr, LAT))) ++bad;
                }
            }
            std::printf("  %-40s %s\n", "n = 768, same tags", bad == 0 ? "bit-identical" : "MISMATCH");
            if (bad) ++g_fail;
        }

        // ---- part 4b: the decode widths, and what a graph replay does to the exchange ------------------
        //
        // sum_across's real widths are 3072 floats (12 288 B, the mixer's and the FFN's partials) and 768 (3 072 B,
        // the MoE's latent sum); 576 floats (2 304 B) is here for the record.  Decode issues ~100 of them a token,
        // and the forward captures them into a whole-token graph, so the cost that matters is a node's, not a host
        // launch's: this part measures the same exchange both ways, min of 8 rounds of 50.
        {
            const int dn[] = {N, LAT, 576};
            const int nw = (int) (sizeof dn / sizeof dn[0]);
            struct Dv {
                const char* nm;
                RingCfg c;
            };
            const Dv dv[] = {
                {"push/push 1x256", {1, 256, RingFence::RelAcq, true, true, true}},
                {"push/push 1x512", {1, 512, RingFence::RelAcq, true, true, true}},
                {"pull/push 1x512", {1, 512, RingFence::RelAcq, false, true, true}},
                {"pull/push 1x1024", {1, 1024, RingFence::RelAcq, false, true, true}},
                {"push/push 2x512", {2, 512, RingFence::RelAcq, true, true, true}},
                {"push/push 4x256", {4, 256, RingFence::RelAcq, true, true, true}},
            };
            const int nv = (int) (sizeof dv / sizeof dv[0]);
            const int EX = 50, ROUNDS = 8;
            const unsigned init = BASE - 1u;

            // one card's whole body as a graph: EX exchange nodes, replayed ROUNDS times
            auto graph_us = [&](const RingCfg& cfg, int n) {
                cudaGraph_t g[2] = {nullptr, nullptr};
                cudaGraphExec_t e[2] = {nullptr, nullptr};
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    CK(cudaStreamBeginCapture(c[k].s, cudaStreamCaptureModeThreadLocal));
                    for (int it = 0; it < EX; ++it)
                        ring_exchange(cfg, c[k].upd, c[k].send, c[k].peer_send, c[k].flag, c[k].peer_flag, c[k].cnt,
                                      c[k].tagw, (unsigned) it, n, N, c[k].s);
                    CK(cudaStreamEndCapture(c[k].s, &g[k]));
                    CK(cudaGraphInstantiate(&e[k], g[k], nullptr, nullptr, 0));
                }
                double best = 1e9;
                for (int r = 0; r < ROUNDS; ++r) {
                    for (int k = 0; k < 2; ++k) {
                        CK(cudaSetDevice(k));
                        CK(cudaMemcpy(c[k].tagw, &init, sizeof(unsigned), cudaMemcpyHostToDevice));
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int k = 0; k < 2; ++k) {
                        CK(cudaSetDevice(k));
                        CK(cudaGraphLaunch(e[k], c[k].s));
                    }
                    pair_sync();
                    const auto t1 = std::chrono::steady_clock::now();
                    best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / EX);
                }
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    CK(cudaGraphExecDestroy(e[k]));
                    CK(cudaGraphDestroy(g[k]));
                }
                return best;
            };

            // the same body launched from the host, so the two regimes are in the same table
            auto eager_us = [&](const RingCfg& cfg, int n) {
                double best = 1e9;
                for (int r = 0; r < ROUNDS; ++r) {
                    for (int k = 0; k < 2; ++k) {
                        CK(cudaSetDevice(k));
                        CK(cudaMemcpy(c[k].tagw, &init, sizeof(unsigned), cudaMemcpyHostToDevice));
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < EX; ++it)
                        for (int k = 0; k < 2; ++k) {
                            CK(cudaSetDevice(k));
                            ring_exchange(cfg, c[k].upd, c[k].send, c[k].peer_send, c[k].flag, c[k].peer_flag, c[k].cnt,
                                          c[k].tagw, (unsigned) it, n, N, c[k].s);
                        }
                    pair_sync();
                    const auto t1 = std::chrono::steady_clock::now();
                    best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / EX);
                }
                return best;
            };

            // the tags' worth of exchanges through both slots, eager, read back for a memcmp
            auto tags_of = [&](const RingCfg& cfg, int n, int tags, std::vector<float> out[2]) {
                reset_pair();
                for (int it = 0; it < tags; ++it)
                    for (int k = 0; k < 2; ++k) {
                        CK(cudaSetDevice(k));
                        ring_exchange(cfg, c[k].upd, c[k].send, c[k].peer_send, c[k].flag, c[k].peer_flag, c[k].cnt,
                                      c[k].tagw, (unsigned) it, n, N, c[k].s);
                    }
                pair_sync();
                for (int k = 0; k < 2; ++k) {
                    CK(cudaSetDevice(k));
                    out[k] = to_host(c[k].upd, (size_t) n);
                }
            };

            std::printf("\npart 4b: the decode widths, us per exchange under graph replay, min of %d rounds of %d:\n",
                        ROUNDS, EX);
            std::printf("  %-18s", "config");
            for (int w = 0; w < nw; ++w) std::printf(" %5d B", dn[w] * 4);
            std::printf("   %s\n", "(graph / host)");
            std::vector<float> ref[2], got[2];
            int bad = 0;
            for (int v = 0; v < nv; ++v) {
                std::printf("  %-18s", dv[v].nm);
                for (int w = 0; w < nw; ++w) {
                    reset_pair();
                    std::printf(" %5.2f", graph_us(dv[v].c, dn[w]));
                    // the same 40 tags as the in-situ config, on the same data: memcmp
                    tags_of(dv[v].c, dn[w], 40, got);
                    tags_of(RING_SUM_CFG, dn[w], 40, ref);
                    for (int k = 0; k < 2; ++k)
                        if (!bit_same(got[k], ref[k])) ++bad;
                }
                std::printf("\n");
            }
            std::printf("  %-18s", "host-launched");
            for (int w = 0; w < nw; ++w) {
                reset_pair();
                std::printf(" %5.2f", eager_us(RING_SUM_CFG, dn[w]));
            }
            std::printf("\n  %-18s %s (%d width/variant pairs, 40 tags each, both cards, vs the in-situ config)\n",
                        "decode widths", bad == 0 ? "bit-identical" : "MISMATCH", nw * nv);
            if (bad) ++g_fail;
        }

        // ---- part 5: 1e5 vectors on the best configs ---------------------------------------------------
        {
            std::printf("\npart 5: one card, 1e5 random vectors (n = 3072 and 768 included):\n");
            std::vector<int> pick;
            pick.push_back(picked);
            for (int idx : order) {
                if ((int) pick.size() == 3) break;
                if (idx != picked) pick.push_back(idx);
            }
            if (std::find(pick.begin(), pick.end(), 0) == pick.end()) {
                // the 1x1024 t0 push/push default, if the sweep did not already rank it
                for (int i = 0; i < NC; ++i)
                    if (cfgs[(size_t) i].blocks == RING_SUM_CFG.blocks &&
                        cfgs[(size_t) i].threads == RING_SUM_CFG.threads &&
                        cfgs[(size_t) i].fence == RING_SUM_CFG.fence &&
                        cfgs[(size_t) i].data_push == RING_SUM_CFG.data_push &&
                        cfgs[(size_t) i].flag_push == RING_SUM_CFG.flag_push && pick.size() < 4)
                        pick.push_back(i);
            }
            for (int idx : pick) {
                int bad = 0;
                const auto r = one_card_check(cfgs[(size_t) idx], 100000, bad);
                std::printf("  %-30s %s", cname(cfgs[(size_t) idx]).c_str(), r.first == 0 ? "bit-identical" : "MISMATCH");
                if (r.first)
                    std::printf(" (%llu values; first at vector %llu, index %llu)", r.first, r.second >> 32,
                                r.second & 0xffffffffull);
                std::printf("\n");
                if (r.first) ++g_fail;
            }
        }
    }

    // ---- part 6: is cudaMemcpyPeerAsync capturable? -------------------------------------------------------
    {
        cudaStream_t cs = nullptr;
        CK(cudaSetDevice(0));
        CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
        const cudaError_t e = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
        std::printf("\npart 6: cudaMemcpyPeerAsync inside a stream capture: ");
        if (e != cudaSuccess) {
            std::printf("capture refused to start (%s)\n", cudaGetErrorString(e));
        } else {
            const cudaError_t m = cudaMemcpyPeerAsync(c[1].inbox, 1, c[0].upd, 0, (size_t) N * sizeof(float), cs);
            cudaGraph_t g = nullptr;
            const cudaError_t en = cudaStreamEndCapture(cs, &g);
            std::printf("%s (copy: %s, end: %s)\n", (m == cudaSuccess && en == cudaSuccess) ? "accepted" : "REFUSED",
                        cudaGetErrorString(m), cudaGetErrorString(en));
            if (g) cudaGraphDestroy(g);
            cudaGetLastError();
        }
        CK(cudaStreamDestroy(cs));
    }

    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(k));
        for (float* p : {c[k].upd, c[k].updr, c[k].send, c[k].sendr, c[k].inbox}) CK(cudaFree(p));
        for (unsigned* p : {c[k].flag, c[k].flagr, c[k].cnt, c[k].tagw}) CK(cudaFree(p));
        CK(cudaStreamDestroy(c[k].s));
        CK(cudaStreamDestroy(c[k].sr));
        cudaDeviceDisablePeerAccess(1 - k);
        cudaGetLastError();
    }
    CK(cudaFree(miss));
    CK(cudaFree(first));
    if (g_fail != 0) {
        std::printf("\n%d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("\nall bit-identity checks passed\n");
    return 0;
}
