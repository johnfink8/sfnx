// Benchmark and exactness test for src/chonk_dsa_topk_fast.cuh against chonk_dsa.cuh's topk_kernel:
// same inputs, same k, and the fast path's n_kept, ids (order included) and mask must be the
// reference's, bit for bit.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -o /tmp/chonk_dsa_topk_fast_test tools/chonk_dsa_topk_fast_test.cu
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_dsa_topk_fast_test
//
// Timing is interleaved min-of-N (the two paths alternate inside each repeat) because the card is
// shared, so the minimum is the least-contended sample of each.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_dsa.cuh"
#include "../src/chonk_dsa_topk_fast.cuh"

namespace {

constexpr int K = fnx::CHONK_DSA_TOPK;

void check_cuda(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct dist {
    const char * name;
    int kind;
};

// The score distributions the indexer produces, plus the shapes that stress ties and the key map.
float score_at(int kind, int i, std::mt19937 & rng) {
    auto u01 = [&rng]() { return (float) (rng() & 0xFFFFFFu) / (float) 0x1000000u; };
    switch (kind) {
    case 0:  // uniform over [0, 100): several exponent buckets, one of them holds most of the top
        return 100.0f * u01();
    case 1:  // smooth tail, 100 * u^8: the top 0.8% spans a wide value range
        return 100.0f * std::pow(u01(), 8.0f);
    case 2: {  // indexer-like: sum_h relu(dot_h) * w_h over four heads, so exact zeros tie
        static thread_local float d[4];
        float s = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const float g = std::sqrt(-2.0f * std::log(u01() + 1e-7f)) * std::cos(6.2831853f * u01());
            d[h] = g * (h % 2 ? -0.7f : 1.3f);
            s += std::max(d[h], 0.0f);
        }
        return s * 3.0f;
    }
    case 3:  // 1/64 plateaus: the k-th key sits inside a large exact tie
        return std::floor(100.0f * u01() * 64.0f) / 64.0f;
    case 4:  // every score identical: the whole array is one tie at the k-th key
        return 42.0f;
    case 5:  // the ends of the key map: -inf, +-0 and a negative tail
        if (i % 7 == 0) return -INFINITY;
        if (i % 7 == 1) return 0.0f;
        if (i % 7 == 2) return -0.0f;
        return -50.0f * u01() + 3.0f;
    default:  // positive NaN: the largest keys of the sort_key map
        return (i % 5 == 0) ? (float) NAN : 100.0f * u01();
    }
}

struct case_buf {
    int n = 0;
    float * score = nullptr;
    float * mask_ref = nullptr, * mask_fast = nullptr;
    int * ids_ref = nullptr, * ids_fast = nullptr;
    int * nk_ref = nullptr, * nk_fast = nullptr;
    int * ws = nullptr;
    std::vector<float> h_score, h_mask_ref, h_mask_fast;
    std::vector<int> h_ids_ref, h_ids_fast;
};

void alloc(case_buf & b, int n) {
    b.n = n;
    check_cuda(cudaMalloc(&b.score, (size_t) n * sizeof(float)), "malloc score");
    check_cuda(cudaMalloc(&b.mask_ref, (size_t) n * sizeof(float)), "malloc mask_ref");
    check_cuda(cudaMalloc(&b.mask_fast, (size_t) n * sizeof(float)), "malloc mask_fast");
    check_cuda(cudaMalloc(&b.ids_ref, (size_t) n * sizeof(int)), "malloc ids_ref");
    check_cuda(cudaMalloc(&b.ids_fast, (size_t) n * sizeof(int)), "malloc ids_fast");
    check_cuda(cudaMalloc(&b.nk_ref, sizeof(int)), "malloc nk_ref");
    check_cuda(cudaMalloc(&b.nk_fast, sizeof(int)), "malloc nk_fast");
    check_cuda(cudaMalloc(&b.ws, (size_t) fnx::chonk_dsa_topk_fast_workspace_ints(n) * sizeof(int)),
               "malloc ws");
    b.h_score.resize((size_t) n);
    b.h_mask_ref.resize((size_t) n);
    b.h_mask_fast.resize((size_t) n);
    b.h_ids_ref.resize((size_t) n);
    b.h_ids_fast.resize((size_t) n);
}

void free_buf(case_buf & b) {
    cudaFree(b.score);
    cudaFree(b.mask_ref);
    cudaFree(b.mask_fast);
    cudaFree(b.ids_ref);
    cudaFree(b.ids_fast);
    cudaFree(b.nk_ref);
    cudaFree(b.nk_fast);
    cudaFree(b.ws);
}

void fill(case_buf & b, int kind, unsigned seed) {
    std::mt19937 rng(seed);
    for (int i = 0; i < b.n; ++i) {
        b.h_score[(size_t) i] = score_at(kind, i, rng);
    }
    check_cuda(cudaMemcpy(b.score, b.h_score.data(), (size_t) b.n * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D score");
}

struct match {
    int ids = 0, ids_want = 0, mask = 0, mask_want = 0;
    bool ok() const { return ids == ids_want && mask == mask_want; }
};

match run_both(case_buf & b, int k, int * ncand) {
    fnx::chonk_dsa_topk(b.score, b.n, k, b.mask_ref, b.ids_ref, b.nk_ref);
    fnx::chonk_dsa_topk_fast(b.score, b.n, k, b.ws, b.mask_fast, b.ids_fast, b.nk_fast);
    check_cuda(cudaDeviceSynchronize(), "sync");
    int nr = 0, nf = 0;
    check_cuda(cudaMemcpy(&nr, b.nk_ref, sizeof(int), cudaMemcpyDeviceToHost), "D2H nk_ref");
    check_cuda(cudaMemcpy(&nf, b.nk_fast, sizeof(int), cudaMemcpyDeviceToHost), "D2H nk_fast");
    check_cuda(cudaMemcpy(b.h_mask_ref.data(), b.mask_ref, (size_t) b.n * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H mask_ref");
    check_cuda(cudaMemcpy(b.h_mask_fast.data(), b.mask_fast, (size_t) b.n * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H mask_fast");
    check_cuda(cudaMemcpy(b.h_ids_ref.data(), b.ids_ref, (size_t) nr * sizeof(int),
                          cudaMemcpyDeviceToHost),
               "D2H ids_ref");
    check_cuda(cudaMemcpy(b.h_ids_fast.data(), b.ids_fast, (size_t) nf * sizeof(int),
                          cudaMemcpyDeviceToHost),
               "D2H ids_fast");
    if (ncand) {
        check_cuda(cudaMemcpy(ncand, b.ws + fnx::tf_detail::TF_S_CNT2, sizeof(int),
                              cudaMemcpyDeviceToHost),
                   "D2H candidates");
    }

    match m;
    bool ok = nr == nf;
    if (!ok) {
        std::printf("  n_kept %d vs %d\n", nr, nf);
    }
    int bad_id = 0, bad_mask = 0;
    const int cmpn = std::min(nr, nf);
    for (int i = 0; i < cmpn; ++i) {
        if (b.h_ids_ref[(size_t) i] != b.h_ids_fast[(size_t) i]) {
            if (bad_id++ < 4) {
                std::printf("  ids[%d] %d vs %d\n", i, b.h_ids_ref[(size_t) i], b.h_ids_fast[(size_t) i]);
            }
        }
    }
    for (int i = 0; i < b.n; ++i) {
        uint32_t ra = 0, fa = 0;
        std::memcpy(&ra, &b.h_mask_ref[(size_t) i], sizeof(ra));
        std::memcpy(&fa, &b.h_mask_fast[(size_t) i], sizeof(fa));
        if (ra != fa) {
            if (bad_mask++ < 4) {
                std::printf("  mask[%d] %08x vs %08x\n", i, ra, fa);
            }
        }
    }
    if (bad_id || bad_mask) {
        std::printf("  %d id mismatches, %d mask mismatches\n", bad_id, bad_mask);
    }
    m.ids = cmpn - bad_id;
    m.ids_want = cmpn;
    m.mask = b.n - bad_mask;
    m.mask_want = b.n;
    return m;
}


// Interleaved min-of-N: the two paths alternate within a repeat, so both sample the same card load.
void bench(case_buf & b, int k, float & ref_us, float & fast_us) {
    fnx::chonk_dsa_topk(b.score, b.n, k, b.mask_ref, b.ids_ref, b.nk_ref);
    fnx::chonk_dsa_topk_fast(b.score, b.n, k, b.ws, b.mask_fast, b.ids_fast, b.nk_fast);
    check_cuda(cudaDeviceSynchronize(), "warm sync");
    ref_us = 1e9f;
    fast_us = 1e9f;
    const int reps = b.n >= 262144 ? 20 : 40;
    cudaEvent_t a, e;
    cudaEventCreate(&a);
    cudaEventCreate(&e);
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(a);
        fnx::chonk_dsa_topk(b.score, b.n, k, b.mask_ref, b.ids_ref, b.nk_ref);
        cudaEventRecord(e);
        cudaEventSynchronize(e);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, e);
        ref_us = std::min(ref_us, ms * 1000.0f);

        cudaEventRecord(a);
        fnx::chonk_dsa_topk_fast(b.score, b.n, k, b.ws, b.mask_fast, b.ids_fast, b.nk_fast);
        cudaEventRecord(e);
        cudaEventSynchronize(e);
        cudaEventElapsedTime(&ms, a, e);
        fast_us = std::min(fast_us, ms * 1000.0f);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(e);
}

// Per-kernel breakdown of the fast path, for the integration note. Marginal cost from cumulative
// runs: the final pass appends to the gather counter, so only the full deterministic sequence is
// safe to repeat. 16 launches inside one event pair, because a lone launch on an idle card is
// inflated by its wake-up and would not add up to the pipeline total.
void breakdown(case_buf & b, int k) {
    using namespace fnx::tf_detail;
    int * gh1 = b.ws + TF_S_BASE;
    int * gh2 = gh1 + TF_GRID * TF_BINS;
    unsigned * ck = (unsigned *) (gh2 + TF_GRID * TF_BINS);
    int * cid = (int *) (ck + (size_t) b.n);
    unsigned * bits = (unsigned *) (cid + (size_t) b.n);
    constexpr int R = 16;
    auto t = [&](const char * name, auto && fn) {
        cudaEvent_t a, e;
        cudaEventCreate(&a);
        cudaEventCreate(&e);
        float best = 1e9f;
        check_cuda(cudaDeviceSynchronize(), "bd warm");
        for (int r = 0; r < 12; ++r) {
            cudaEventRecord(a);
            for (int i = 0; i < R; ++i) {
                fn();
            }
            cudaEventRecord(e);
            cudaEventSynchronize(e);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, e);
            best = std::min(best, ms);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(e);
        return best * 1000.0f / R;
    };
    fnx::chonk_dsa_topk_fast(b.score, b.n, k, b.ws, b.mask_fast, b.ids_fast, b.nk_fast);
    check_cuda(cudaDeviceSynchronize(), "bd primes ws");
    const float k1 = t("hist1", [&] { tf_hist1_kernel<<<TF_GRID, TF_THREADS>>>(b.score, b.n, gh1); });
    const float k12 = t("hist1+2", [&] {
        tf_hist1_kernel<<<TF_GRID, TF_THREADS>>>(b.score, b.n, gh1);
        tf_hist2_kernel<<<TF_GRID, TF_THREADS>>>(b.score, b.n, k, gh1, gh2, b.ws);
    });
    const float k123 = t("hist1+2+3", [&] {
        tf_hist1_kernel<<<TF_GRID, TF_THREADS>>>(b.score, b.n, gh1);
        tf_hist2_kernel<<<TF_GRID, TF_THREADS>>>(b.score, b.n, k, gh1, gh2, b.ws);
        tf_final_kernel<<<TF_GRID, TF_THREADS>>>(b.score, b.n, gh2, b.ws, ck, cid, bits,
                                                 b.mask_fast);
    });
    const float all = t("pipeline", [&] {
        fnx::chonk_dsa_topk_fast(b.score, b.n, k, b.ws, b.mask_fast, b.ids_fast, b.nk_fast);
    });
    std::printf("    hist1 %6.3f  hist2 %6.3f  final %6.3f  resolve %6.3f  = %6.3f us\n", k1,
                k12 - k1, k123 - k12, all - k123, all);
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, dev), "props");
    check_cuda(cudaSetDevice(dev), "set device");
    std::printf("dev %d %s, SMs %d, L2 %d KB\n", dev, prop.name, prop.multiProcessorCount,
                prop.l2CacheSize / 1024);

    const dist dists[] = {
            {"uniform", 0}, {"tail", 1}, {"indexer", 2}, {"plateaus", 3},
            {"equal", 4},   {"edges", 5}, {"nan", 6},
    };
    const int sizes[] = {2048, 32768, 262144};

    int failures = 0;
    for (int si = 0; si < 3; ++si) {
        const int n = sizes[si];
        case_buf b;
        alloc(b, n);
        const int k = n < K ? n : K;
        std::printf("\nn = %d, k = %d, workspace %zu KB\n", n, k,
                    fnx::chonk_dsa_topk_fast_workspace_ints(n) * sizeof(int) / 1024);
        for (int d = 0; d < (int) (sizeof(dists) / sizeof(dists[0])); ++d) {
            fill(b, dists[d].kind, 1234u + (unsigned) d * 7919u + (unsigned) n);
            int ncand = -1;
            const match m = run_both(b, k, &ncand);
            if (!m.ok()) {
                ++failures;
            }
            float ref_us = 0.0f, fast_us = 0.0f;
            bench(b, k, ref_us, fast_us);
            std::printf("  %-9s %s ids %d/%d mask %d/%d  ref %9.2f us  fast %7.3f us  %6.1fx"
                        "  candidates %d\n",
                        dists[d].name, m.ok() ? "exact" : "MISMATCH", m.ids, m.ids_want, m.mask,
                        m.mask_want, ref_us, fast_us, ref_us / fast_us, ncand);
        }
        if (k < n) {  // k == n takes the all-kept path, where the four passes never run
            std::printf("  breakdown, uniform:\n");
            fill(b, 0, 999u);
            breakdown(b, k);
        }
        free_buf(b);
    }

    // Correctness only: small n, other k, chunk boundaries.
    const int edge_n[] = {1, 2, 31, 32, 33, 2047, 2049, 4096, 8192, 8193, 100000};
    const int edge_k[] = {1, 2, 17, K};
    std::printf("\nedge cases\n");
    for (int i = 0; i < (int) (sizeof(edge_n) / sizeof(edge_n[0])); ++i) {
        case_buf b;
        alloc(b, edge_n[i]);
        for (int d = 0; d < 7; ++d) {
            fill(b, d, 555u + (unsigned) i * 31u + (unsigned) d);
            for (int ki = 0; ki < 4; ++ki) {
                const int k = edge_k[ki];
                if (k > b.n) {
                    continue;
                }
                int ncand = -1;
                if (!run_both(b, k, &ncand).ok()) {
                    ++failures;
                    std::printf("  FAIL n=%d k=%d dist=%s\n", b.n, k, dists[d].name);
                }
            }
        }
        free_buf(b);
        std::printf("  n=%d done\n", edge_n[i]);
    }

    // Sweep: every n leaves a different last-block remainder, which is where the float4 step hands
    // over to the 32-score tail.
    std::printf("\nn sweep\n");
    {
        case_buf b;
        alloc(b, 4200);
        for (int n = 2049; n <= 4200; n += 7) {
            b.n = n;
            for (int d = 0; d < 4; ++d) {
                fill(b, d, 91u + (unsigned) n * 13u + (unsigned) d);
                int ncand = -1;
                if (!run_both(b, 2048, &ncand).ok()) {
                    ++failures;
                    std::printf("  FAIL n=%d dist=%s\n", n, dists[d].name);
                }
            }
        }
        free_buf(b);
    }

    std::printf("\n%s: %d failing cases\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
