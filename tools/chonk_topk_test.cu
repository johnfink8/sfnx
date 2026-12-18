// NemoChonk's device sampler (src/chonk_topk.cuh) against the host. Three parts:
//
// 1. The candidates and the greedy answer: 1e5 random vocabulary vectors (uniform, quantized so ties are everywhere,
//    with copies of the maximum, and all-equal) -- the top CHONK_TOPK_N the devices select, split over 1, 2 and 3
//    "cards", against std::partial_sort of the whole vector ordered (logit descending, id ascending), and the greedy
//    top-1 against std::max_element (which takes the first maximum: the lowest id).
// 2. The draw: src/session.cpp's make_dist/draw written out again here, over the host's candidates, against the
//    device's candidates through chonk_sample -- the same u from one seeded stream to both, 200 draws per case, for
//    temperature/top_p/top_k/min_p and greedy.
// 3. The cost: the device path (two slices' top 64, the merge, 512 B D2H) against what it replaces (the whole
//    vocabulary's D2H and a host partial_sort of 262144).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets -I src
//        tools/chonk_topk_test.cu -o /tmp/chonk_topk_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_topk_test [vocab] [vectors]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_topk.cuh"

namespace {

using fnx::chonk::CHONK_TOPK_N;

int g_fail = 0;
int g_printed = 0;   // failures printed (a broken selection would otherwise print per vector)

void failf(const char* fmt, ...) {
    ++g_fail;
    if (g_printed++ >= 20) return;
    va_list ap;
    va_start(ap, fmt);
    std::printf("FAIL: ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    failf("%s: %s", what, cudaGetErrorString(e));
    return false;
}

// ---- the host reference ---------------------------------------------------------------------------------------------

// the host's candidates: the top k of the whole vocabulary, logit descending and id ascending (the order the engine's
// head kernel returns them in, so a merged list of slices must equal this one exactly)
std::vector<int> host_top(const std::vector<float>& v, int k) {
    std::vector<int> idx(v.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        const float va = v[(size_t) a], vb = v[(size_t) b];
        return va > vb || (va == vb && a < b);
    });
    idx.resize((size_t) k);
    return idx;
}

// src/session.cpp's make_dist + draw (lines 40-134), a second copy of it: the reference is not the header's own code
int host_sample(const std::vector<float>& v, const std::vector<int>& cand, float temp, float top_p, int top_k,
                float min_p, double u) {
    if (!(temp > 0.f)) return cand[0];   // greedy: src/session.cpp does not enter make_dist at all
    const int k = (top_k <= 0 || top_k > (int) cand.size()) ? (int) cand.size() : top_k;
    int keep = k;
    const double mx = v[(size_t) cand[0]];
    if (top_p < 1.f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) v[(size_t) cand[(size_t) i]] - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) v[(size_t) cand[(size_t) i]] - mx) / sum;
            if (cum >= (double) top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (min_p > 0.f) {
        const float thresh = v[(size_t) cand[0]] + std::log(min_p);
        for (int i = 1; i < keep; ++i)
            if (v[(size_t) cand[(size_t) i]] < thresh) {
                keep = i;
                break;
            }
    }
    std::vector<double> p;
    const double inv_t = 1.0 / temp, smx = v[(size_t) cand[0]] * inv_t;
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        p.push_back(std::exp((double) v[(size_t) cand[(size_t) i]] * inv_t - smx));
        sum += p.back();
    }
    for (double& x : p) x /= sum;
    double cum = 0.0;
    for (int i = 0; i < keep; ++i) {
        cum += p[(size_t) i];
        if (u < cum) return cand[(size_t) i];
    }
    return cand[(size_t) keep - 1];
}

// ---- the device path ------------------------------------------------------------------------------------------------

struct Dev {
    int n = 0, ncard = 2;
    float* logits = nullptr;
    int nlists = 0;           // the lists the cards' chunks made (the merge's input count)
    float* part = nullptr;    // [ncard][CHONK_TOPK_MAX_CHUNKS][CHONK_TOPK_N] the cards' lists, contiguous for the merge
    int* parti = nullptr;
    float* outv = nullptr;    // [CHONK_TOPK_N] the merged list
    int* outi = nullptr;
    unsigned* err = nullptr;
    float* hv = nullptr;      // pinned: the 512 B the sampler brings back
    int* hi = nullptr;
    unsigned err_val = 0;

    Dev(int vocab, int cards) : n(vocab), ncard(cards) {
        ok(cudaMalloc((void**) &logits, (size_t) n * sizeof(float)), "cudaMalloc logits");
        ok(cudaMalloc((void**) &part, (size_t) ncard * fnx::chonk::CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N * sizeof(float)),
           "cudaMalloc part");
        ok(cudaMalloc((void**) &parti, (size_t) ncard * fnx::chonk::CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N * sizeof(int)),
           "cudaMalloc parti");
        ok(cudaMalloc((void**) &outv, CHONK_TOPK_N * sizeof(float)), "cudaMalloc outv");
        ok(cudaMalloc((void**) &outi, CHONK_TOPK_N * sizeof(int)), "cudaMalloc outi");
        ok(cudaMalloc((void**) &err, sizeof(unsigned)), "cudaMalloc err");
        ok(cudaHostAlloc((void**) &hv, CHONK_TOPK_N * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc hv");
        ok(cudaHostAlloc((void**) &hi, CHONK_TOPK_N * sizeof(int), cudaHostAllocDefault), "cudaHostAlloc hi");
    }
    ~Dev() {
        if (logits) cudaFree(logits);
        if (part) cudaFree(part);
        if (parti) cudaFree(parti);
        if (outv) cudaFree(outv);
        if (outi) cudaFree(outi);
        if (err) cudaFree(err);
        if (hv) cudaFreeHost(hv);
        if (hi) cudaFreeHost(hi);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;

    // the slices' top CHONK_TOPK_N and their merge; the logits are already on the card
    bool select_on_card() {
        nlists = 0;
        for (int c = 0; c < ncard; ++c) {
            const int lo = n * c / ncard, hi = n * (c + 1) / ncard;
            const int chunks = fnx::chonk::chonk_topk_chunks(hi - lo, ncard);
            if (!ok(fnx::chonk::chonk_topk_card(logits + lo, hi - lo, lo, chunks,
                                                part + (size_t) nlists * CHONK_TOPK_N,
                                                parti + (size_t) nlists * CHONK_TOPK_N, err, 0),
                    "chonk_topk_card"))
                return false;
            nlists += chunks;
        }
        if (!ok(fnx::chonk::chonk_topk_merge(part, parti, nlists, outv, outi, 0), "chonk_topk_merge")) return false;
        if (!ok(cudaMemcpy(hv, outv, CHONK_TOPK_N * sizeof(float), cudaMemcpyDeviceToHost), "top v")) return false;
        if (!ok(cudaMemcpy(hi, outi, CHONK_TOPK_N * sizeof(int), cudaMemcpyDeviceToHost), "top i")) return false;
        if (!ok(cudaMemcpy(&err_val, err, sizeof(unsigned), cudaMemcpyDeviceToHost), "err")) return false;
        return true;
    }

    bool select(const std::vector<float>& v) {
        if (!ok(cudaMemcpy(logits, v.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "logits H2D"))
            return false;
        return select_on_card();
    }
};

void fill(std::vector<float>& v, int mode, std::mt19937& rng) {
    std::uniform_real_distribution<float> U(-20.f, 20.f);
    const size_t n = v.size();
    switch (mode % 4) {
        case 0:   // uniform, then a second copy of the maximum: the greedy tie the lowest id settles
            for (float& x : v) x = U(rng);
            if (n > 2) v[(size_t) (rng() % n)] = *std::max_element(v.begin(), v.end());
            break;
        case 1:   // quantized: ties everywhere, including at the cut
            for (float& x : v) x = std::round(U(rng) * 4.f) * 0.25f;
            break;
        case 2:   // uniform with runs of equal values
            for (float& x : v) x = U(rng);
            for (size_t i = n / 3; i < n / 2 && i > 0; ++i) v[i] = v[i - 1];
            break;
        default:   // all equal: the top CHONK_TOPK_N are the lowest ids
            for (float& x : v) x = 1.5f;
            break;
    }
}

// the top CHONK_TOPK_N and the greedy answer, ncard slices against the host's sort of the whole vector
void test_select(int vocab, int vectors, int ncard, unsigned seed) {
    std::mt19937 rng(seed);
    Dev d(vocab, ncard);
    std::vector<float> v((size_t) vocab), ref((size_t) CHONK_TOPK_N);
    if (vocab < CHONK_TOPK_N) {
        failf("vocab %d below the candidate count", vocab);
        return;
    }
    for (int t = 0; t < vectors; ++t) {
        fill(v, t % 4, rng);
        if (!d.select(v)) return;
        if (d.err_val & fnx::chonk::CHONK_TOPK_ERR_NONFINITE) {
            failf("vector %d: err bit 16 on a finite vocabulary", t);
            return;
        }
        const std::vector<int> want = host_top(v, CHONK_TOPK_N);
        const int greedy = (int) (std::max_element(v.begin(), v.end()) - v.begin());
        if (d.hi[0] != greedy) failf("vector %d (%d cards): greedy %d, max_element %d", t, ncard, d.hi[0], greedy);
        for (int k = 0; k < CHONK_TOPK_N; ++k) {
            const size_t at = (size_t) want[(size_t) k];
            if (d.hi[k] != want[(size_t) k] || std::memcmp(&d.hv[k], &v[at], sizeof(float)) != 0) {
                failf("vector %d (%d cards): candidate %d is (%d, %.9g), the host's is (%d, %.9g)", t, ncard, k,
                      d.hi[k], (double) d.hv[k], want[(size_t) k], (double) v[at]);
                break;
            }
        }
    }
    std::printf("%d vectors x %d vocabulary over %d cards: top %d and greedy vs the host\n", vectors, vocab, ncard,
                CHONK_TOPK_N);
}

struct Case {
    float temp, top_p, min_p;
    int top_k;
    const char* name;
};

// the same u to the host's sampler and to the device's, 200 draws per vocabulary vector
void test_draws(int vocab, int vectors, unsigned seed) {
    std::mt19937 rng(seed);
    std::mt19937_64 stream(2024);   // one seeded stream, both paths draw the same u from it
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::normal_distribution<float> N(0.f, 4.f);
    Dev d(vocab, 2);
    std::vector<float> v((size_t) vocab);
    const Case cases[] = {
        {0.8f, 0.9f, 0.f, 0, "temp 0.8 top_p 0.9 top_k 0"},
        {1.0f, 1.0f, 0.f, 0, "temp 1.0 top_p 1.0 top_k 0"},
        {0.5f, 0.95f, 0.f, 3, "temp 0.5 top_p 0.95 top_k 3"},
        {0.7f, 0.98f, 0.05f, 0, "temp 0.7 top_p 0.98 min_p 0.05"},
        {0.f, 1.0f, 0.f, 0, "greedy"},
    };
    const int DRAWS = 200;
    for (const Case& cs : cases) {
        int draws = 0, bad = 0;
        int first_host[10], first_dev[10], n_first = 0;
        for (int t = 0; t < vectors; ++t) {
            for (float& x : v) x = N(rng);
            if (!d.select(v)) return;
            const std::vector<int> want = host_top(v, CHONK_TOPK_N);
            for (int k = 0; k < CHONK_TOPK_N; ++k) {
                const size_t at = (size_t) want[(size_t) k];
                if (d.hi[k] != want[(size_t) k] || std::memcmp(&d.hv[k], &v[at], sizeof(float)) != 0) {
                    failf("%s: candidate %d of vector %d differs from the host's", cs.name, k, t);
                    return;
                }
            }
            for (int s = 0; s < DRAWS; ++s) {
                const double u = unif(stream);
                const int a = fnx::chonk::chonk_sample(d.hv, d.hi, CHONK_TOPK_N, cs.temp, cs.top_p, cs.top_k, cs.min_p,
                                                       u);
                const int b = host_sample(v, want, cs.temp, cs.top_p, cs.top_k, cs.min_p, u);
                if (n_first < 10) {
                    first_dev[n_first] = a;
                    first_host[n_first] = b;
                    ++n_first;
                }
                ++draws;
                if (a != b) {
                    if (bad++ == 0) failf("%s: vector %d draw %d (u %.17g): device %d, host %d", cs.name, t, s, u, a, b);
                }
            }
        }
        std::printf("%s: %d draws, %d differ; first 10 device:", cs.name, draws, bad);
        for (int i = 0; i < n_first && i < 10; ++i) std::printf(" %d", first_dev[i]);
        std::printf(" host:");
        for (int i = 0; i < n_first && i < 10; ++i) std::printf(" %d", first_host[i]);
        std::printf("\n");
    }
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// what a token costs now (two slices' top 64, the merge, 512 B) and what it cost (the whole vocabulary to the host and
// a partial_sort of it). One device here, so the two slices share the link: the D2H half is a floor, not the real sum.
void test_cost(int vocab, int iters) {
    std::mt19937 rng(7);
    std::normal_distribution<float> N(0.f, 4.f);
    Dev d(vocab, 2);
    std::vector<float> v((size_t) vocab);
    for (float& x : v) x = N(rng);
    if (!d.select(v)) return;
    float* host_v = nullptr;
    if (!ok(cudaHostAlloc((void**) &host_v, (size_t) vocab * sizeof(float), cudaHostAllocDefault), "host_v")) return;
    std::vector<int> idx((size_t) vocab);
    // the device path: the logits are where a token leaves them
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        if (!d.select_on_card()) {
            cudaFreeHost(host_v);
            return;
        }
    const double dev_ms = ms_since(t0) / iters;
    // the host path: every card's slice to the host, then the candidates by partial_sort
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        for (int c = 0; c < d.ncard; ++c) {
            const int lo = d.n * c / d.ncard, hi = d.n * (c + 1) / d.ncard;
            if (!ok(cudaMemcpy(host_v + lo, d.logits + lo, (size_t) (hi - lo) * sizeof(float), cudaMemcpyDeviceToHost),
                    "vocab D2H"))
                break;
        }
        for (size_t k = 0; k < idx.size(); ++k) idx[k] = (int) k;
        std::partial_sort(idx.begin(), idx.begin() + CHONK_TOPK_N, idx.end(),
                          [&](int a, int b) { return host_v[a] > host_v[b]; });
    }
    const double host_ms = ms_since(t0) / iters;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        for (int c = 0; c < d.ncard; ++c) {
            const int lo = d.n * c / d.ncard, hi = d.n * (c + 1) / d.ncard;
            ok(cudaMemcpy(host_v + lo, d.logits + lo, (size_t) (hi - lo) * sizeof(float), cudaMemcpyDeviceToHost),
               "vocab D2H");
        }
    const double d2h_ms = ms_since(t0) / iters;
    std::printf("vocabulary %d: device sampler (top %d per slice, merge, 512 B D2H) %.3f ms; the host path (%.1f MB "
                "D2H + partial_sort) %.3f ms (its D2H alone %.3f ms): %.3f ms saved per token\n",
                vocab, CHONK_TOPK_N, dev_ms, (double) vocab * (double) d.ncard * 4.0 / 1e6, host_ms, d2h_ms,
                host_ms - dev_ms);
    cudaFreeHost(host_v);
}

}  // namespace

int main(int argc, char** argv) {
    int vocab = argc > 1 ? std::atoi(argv[1]) : 1024;
    int vectors = argc > 2 ? std::atoi(argv[2]) : 100000;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) {
        std::printf("FAIL: no device 0\n");
        return 1;
    }
    std::printf("device 0: %s\n", p.name);

    test_select(vocab, vectors, 1, 11u);
    test_select(vocab, vectors, 2, 12u);
    test_select(vocab, vectors, 3, 13u);
    test_select(4097, vectors / 10, 2, 14u);   // an odd split
    test_select(65536, vectors / 200, 2, 15u);   // a slice's radix select over more than a block of logits
    test_select(262144, vectors / 500, 2, 16u);   // the real vocabulary

    test_draws(262144, 10, 21u);
    test_draws(4096, 50, 22u);

    test_cost(262144, 20);
    std::printf("%s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
