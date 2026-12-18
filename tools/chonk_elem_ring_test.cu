// Bit-identity and per-sum cost of the ring add fused into its consumers (src/chonk_elem_ring.cuh).
//
// The reference is chonk_forward.cu's pair: k_ring_sum (publish, signal, spin, add the peer's slot) followed by
// elem_hc_write / elem_rms_norm.  k_ring_sum lives in an anonymous namespace there, so a verbatim copy is below.
// Every result is compared bit-for-bit (memcmp of the f32 bits), on random data, on one device (GPU0):
// random x/mix/wr/upd, a random peer send slot, and the peer's tag pre-set so the spin completes immediately (a
// single-card test cannot make the peer's store, and a real cross-card spin would need the second card).
//
// Timings: 500 launches per variant between two events on one stream, min of 9 interleaved rounds (GPU0 is shared,
// so interleaved min-of-N; another agent's burst inflates every variant in that window, and the minimum is the
// clean one).  The fused consumer needs no extra state beyond the existing ring flags.
//
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src \
//       -o /tmp/chonk_elem_ring_test tools/chonk_elem_ring_test.cu
//   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_elem_ring_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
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
                worst = std::max(worst, (double) std::abs((double) a[i] - (double) b[i]));
            }
        }
        std::printf(" (%zu of %zu differ, max %.3g)", bad, a.size(), worst);
    }
    std::printf("\n");
    if (!ok) std::exit(1);
}

template <class Prep, class Run>
static double us_per(Prep prep, Run run) {
    prep();
    for (int i = 0; i < 8; ++i) run(i);   // warmup
    CK(cudaStreamSynchronize(nullptr));
    prep();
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
    return (double) ms * 1000.0 / ITERS;   // us per sum
}

int main() {
    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    const unsigned tag = 1;
    const float eps = ELEM_EPS;

    // ---- N-wide hyper-connection sum: k_ring_sum + elem_hc_write vs the fused/barrier consumers ----
    float * x = dalloc(3 * N);
    float * mix = dalloc(ELEM_HC * ELEM_HC);
    float * wr = dalloc(ELEM_HC);
    float * peer = dalloc(N);            // the peer's send slot, as this card reads it
    float * upd_ref = dalloc(N);
    float * upd_f = dalloc(N);
    float * upd_b = dalloc(N);
    float * send_ref = dalloc(N);
    float * send_f = dalloc(N);
    float * send_b = dalloc(N);
    float * y_ref = dalloc(3 * N);
    float * y_f = dalloc(3 * N);
    float * y_b = dalloc(3 * N);
    unsigned * my_ref = ualloc(1);
    unsigned * my_f = ualloc(1);
    unsigned * my_b = ualloc(1);
    unsigned * peer_f = ualloc(1);

    std::vector<float> hx(3 * N), hmix(ELEM_HC * ELEM_HC), hwr(ELEM_HC), hpeer(N), hupd(N);
    fill(hx, 11);
    fill(hmix, 12);
    fill(hwr, 13);
    fill(hpeer, 14);
    fill(hupd, 15);
    CK(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mix, hmix.data(), hmix.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(wr, hwr.data(), hwr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(peer, hpeer.data(), hpeer.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(upd_ref, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(upd_f, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(upd_b, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(peer_f, &tag, sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemset(my_ref, 0, sizeof(unsigned)));
    CK(cudaMemset(my_f, 0, sizeof(unsigned)));
    CK(cudaMemset(my_b, 0, sizeof(unsigned)));

    // the reference path: one k_ring_sum and then the old consumer, both on this stream
    k_ring_sum_ref<<<1, 1024>>>(upd_ref, send_ref, peer, my_ref, peer_f, N, tag);
    elem_hc_write(x, mix, wr, upd_ref, y_ref, N);
    // (a) publish + wait + write, one launch
    elem_hc_write_ring(x, mix, wr, upd_f, send_f, peer, my_f, peer_f, y_f, N, tag);
    // (b) barrier only, consumer reads both buffers (here with the second consumer kernel)
    ring_barrier(upd_b, send_b, my_b, peer_f, N, tag);
    elem_hc_write_2buf(x, mix, wr, upd_b, peer, y_b, N);
    CK(cudaStreamSynchronize(nullptr));

    const std::vector<float> hu_ref = to_host(upd_ref, N), hu_f = to_host(upd_f, N), hu_b = to_host(upd_b, N);
    const std::vector<float> hs_ref = to_host(send_ref, N), hs_f = to_host(send_f, N), hs_b = to_host(send_b, N);
    const std::vector<float> hy_ref = to_host(y_ref, 3 * N), hy_f = to_host(y_f, 3 * N),
                            hy_b = to_host(y_b, 3 * N);
    std::vector<float> htotal = hupd;   // the sum k_ring_sum should have produced
    for (int i = 0; i < N; ++i) htotal[(size_t) i] += hpeer[(size_t) i];

    std::printf("bit-identity, N = %d (hc write):\n", N);
    report("fused upd total vs host upd+peer", hu_ref, htotal);
    report("fused publishes the partial", hs_ref, hupd);
    report("fused elem_hc_write_ring y", hy_f, hy_ref);
    report("fused leaves upd the partial", hu_f, hupd);
    report("fused send slot after the call", hs_f, hupd);
    report("barrier: publish only, no add", hs_b, hupd);
    report("barrier leaves upd partial", hu_b, hupd);
    report("elem_hc_write_2buf y", hy_b, hy_ref);

    // ---- the 768-wide routed latent: k_ring_sum + elem_rms_norm vs the fused norm ----
    float * w768 = dalloc(LAT);
    float * lpeer = dalloc(LAT);
    float * lupd_ref = dalloc(LAT);
    float * lupd_f = dalloc(LAT);
    float * lsend_ref = dalloc(LAT);
    float * lsend_f = dalloc(LAT);
    float * ly_ref = dalloc(LAT);
    float * ly_f = dalloc(LAT);
    unsigned * lmy_ref = ualloc(1);
    unsigned * lmy_f = ualloc(1);
    unsigned * lpeer_f = ualloc(1);

    std::vector<float> hw768(LAT), hlpeer(LAT), hlupd(LAT);
    fill(hw768, 21);
    fill(hlpeer, 22);
    fill(hlupd, 23);
    CK(cudaMemcpy(w768, hw768.data(), hw768.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(lpeer, hlpeer.data(), hlpeer.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(lupd_ref, hlupd.data(), hlupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(lupd_f, hlupd.data(), hlupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(lpeer_f, &tag, sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemset(lmy_ref, 0, sizeof(unsigned)));
    CK(cudaMemset(lmy_f, 0, sizeof(unsigned)));

    k_ring_sum_ref<<<1, 1024>>>(lupd_ref, lsend_ref, lpeer, lmy_ref, lpeer_f, LAT, tag);
    elem_rms_norm(lupd_ref, w768, ly_ref, 1, LAT, eps);
    elem_rms_norm_ring(lupd_f, lsend_f, lpeer, w768, ly_f, lmy_f, lpeer_f, LAT, eps, tag);
    CK(cudaStreamSynchronize(nullptr));

    const std::vector<float> hlu_ref = to_host(lupd_ref, LAT), hlu_f = to_host(lupd_f, LAT);
    const std::vector<float> hls_f = to_host(lsend_f, LAT);
    const std::vector<float> hly_ref = to_host(ly_ref, LAT), hly_f = to_host(ly_f, LAT);

    std::printf("bit-identity, n = %d (routed norm):\n", LAT);
    report("fused norm-y", hly_f, hly_ref);
    std::vector<float> hlsum = hlupd;
    for (int i = 0; i < LAT; ++i) hlsum[(size_t) i] += hlpeer[(size_t) i];
    report("summed latent vs host upd+peer", hlu_ref, hlsum);
    report("fused latent publishes the partial", hls_f, hlupd);
    report("fused leaves the latent partial", hlu_f, hlupd);

    // the real call site updates the streams in place (x == y); each thread reads its three x values before it
    // writes its three y values, so the fused prefetch and the old per-thread read/write see the same inputs
    float * xi_ref = dalloc(3 * N);
    float * xi_f = dalloc(3 * N);
    CK(cudaMemcpy(xi_ref, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xi_f, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(upd_ref, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(upd_f, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    const unsigned tag2 = 2;
    CK(cudaMemcpy(peer_f, &tag2, sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(send_f, hupd.data(), hupd.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_ring_sum_ref<<<1, 1024>>>(upd_ref, send_ref, peer, my_ref, peer_f, N, tag2);
    elem_hc_write(xi_ref, mix, wr, upd_ref, xi_ref, N);
    elem_hc_write_ring(xi_f, mix, wr, upd_f, send_f, peer, my_f, peer_f, xi_f, N, tag2);
    CK(cudaStreamSynchronize(nullptr));
    report("in-place x == y streams", to_host(xi_f, 3 * N), to_host(xi_ref, 3 * N));
    CK(cudaMemcpy(peer_f, &tag, sizeof(unsigned), cudaMemcpyHostToDevice));   // back to the bench's tag

    // ---- cost: one stream, both cards' work shapes, min of interleaved rounds ----
    const size_t blocks = (N + 255) / 256;
    auto prep_none = [] {};

    double best_cur = 1e9, best_sum = 1e9, best_cons = 1e9, best_fus = 1e9, best_bar = 1e9,
           best_cons2 = 1e9, best_lat_cur = 1e9, best_lat_fus = 1e9, best_norm = 1e9;
    for (int r = 0; r < ROUNDS; ++r) {
        best_cur = std::min(best_cur, us_per(prep_none, [&](int) {
                                k_ring_sum_ref<<<1, 1024>>>(upd_ref, send_ref, peer, my_ref, peer_f, N, tag);
                                elem_hc_write(x, mix, wr, upd_ref, y_ref, N);
                            }));
        best_sum = std::min(best_sum, us_per(prep_none, [&](int) {
                                k_ring_sum_ref<<<1, 1024>>>(upd_ref, send_ref, peer, my_ref, peer_f, N, tag);
                            }));
        best_cons = std::min(best_cons, us_per(prep_none, [&](int) {
                                 elem_hc_write(x, mix, wr, upd_ref, y_ref, N);
                             }));
        best_fus = std::min(best_fus, us_per(prep_none, [&](int) {
                                elem_hc_write_ring(x, mix, wr, upd_f, send_f, peer, my_f, peer_f, y_f, N, tag);
                            }));
        best_bar = std::min(best_bar, us_per(prep_none, [&](int) {
                                ring_barrier(upd_b, send_b, my_b, peer_f, N, tag);
                            }));
        best_cons2 = std::min(best_cons2, us_per(prep_none, [&](int) {
                                  elem_hc_write_2buf(x, mix, wr, upd_b, peer, y_b, N);
                              }));
        best_lat_cur = std::min(best_lat_cur, us_per(prep_none, [&](int) {
                                    k_ring_sum_ref<<<1, 1024>>>(lupd_ref, lsend_ref, lpeer, lmy_ref, lpeer_f, LAT,
                                                                tag);
                                    elem_rms_norm(lupd_ref, w768, ly_ref, 1, LAT, eps);
                                }));
        best_lat_fus = std::min(best_lat_fus, us_per(prep_none, [&](int) {
                                    elem_rms_norm_ring(lupd_f, lsend_f, lpeer, w768, ly_f, lmy_f, lpeer_f, LAT,
                                                       eps, tag);
                                }));
        best_norm = std::min(best_norm, us_per(prep_none, [&](int) {
                                 elem_rms_norm(lupd_ref, w768, ly_ref, 1, LAT, eps);
                             }));
    }

    std::printf("\nper-sum cost on one stream, min of %d interleaved rounds of %d launches (us):\n", ROUNDS, ITERS);
    std::printf("  N = %d, grid %zu x 256\n", N, blocks);
    std::printf("    current  k_ring_sum + elem_hc_write      %7.3f\n", best_cur);
    std::printf("      of which k_ring_sum alone              %7.3f\n", best_sum);
    std::printf("      of which elem_hc_write alone           %7.3f\n", best_cons);
    std::printf("    fused    elem_hc_write_ring (1 launch)   %7.3f   saving %+7.3f (%.1f%%)\n", best_fus,
                best_cur - best_fus, 100.0 * (best_cur - best_fus) / best_cur);
    std::printf("    barrier  ring_barrier + elem_hc_write_2buf %5.3f   saving %+7.3f (%.1f%%)\n",
                best_bar + best_cons2, best_cur - (best_bar + best_cons2),
                100.0 * (best_cur - (best_bar + best_cons2)) / best_cur);
    std::printf("      of which ring_barrier alone            %7.3f\n", best_bar);
    std::printf("      of which elem_hc_write_2buf alone      %7.3f\n", best_cons2);
    std::printf("    n = %d, routed norm\n", LAT);
    std::printf("    current  k_ring_sum + elem_rms_norm      %7.3f\n", best_lat_cur);
    std::printf("      of which elem_rms_norm alone           %7.3f\n", best_norm);
    std::printf("    fused    elem_rms_norm_ring (1 launch)   %7.3f   saving %+7.3f (%.1f%%)\n", best_lat_fus,
                best_lat_cur - best_lat_fus, 100.0 * (best_lat_cur - best_lat_fus) / best_lat_cur);
    std::printf("    extrapolated per token (68 N sums + %d latent sums), saving of fused: %.1f us\n",
                24, (best_cur - best_fus) * 68.0 + (best_lat_cur - best_lat_fus) * 24.0);

    // release
    for (float * p : {x, mix, wr, peer, upd_ref, upd_f, upd_b, send_ref, send_f, send_b, y_ref, y_f, y_b,
                      w768, lpeer, lupd_ref, lupd_f, lsend_ref, lsend_f, ly_ref, ly_f, xi_ref, xi_f})
        CK(cudaFree(p));
    for (unsigned * p : {my_ref, my_f, my_b, peer_f, lmy_ref, lmy_f, lpeer_f})
        CK(cudaFree(p));
    std::printf("\nall bit-identity checks passed\n");
    return 0;
}
