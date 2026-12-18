// Test for src/chonk_dsa.cuh: the NemoChonk DSA lightning indexer, against a double-precision CPU
// reference.
//
// Per layer the reference computes, all in double:
//   k_idx = LayerNorm_128(Wk*x; gamma_k, beta_k, eps=1e-6)      (biased variance, double sums)
//   qn    = LayerNorm_3072(x; gamma_q, beta_q, eps=1e-6)
//   q     = Wq_b*qn                                (4 heads x 128)
//   w     = (Wproj*x) * 1/sqrt(512)
//   score[j] = sum_h relu(q[h] . key[j]) * w[h]
// and ranks by score desc with ties broken by the smaller position index, keeping
// min(n_pos, 2048). The GPU's compacted ids (as a set), its 0/-inf mask, its n_kept, the appended
// key cache row, q, w and the scores are all checked.
//
// Cases: total cached positions 1, 2048, 2049 (first one dropped), 4096, and 4097 (4096 existing +
// the appended key, the n_kv = 4096 case). The 4096 case is repeated tie-heavy: 1500 keys with
// strictly increasing scores built along a query direction, then zero keys -- all scoring exactly
// 0 -- so the top-2048 boundary sits inside a large exact tie and the index tie-break decides.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_dsa_test.cu -o /tmp/chonk_dsa_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_dsa_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "../src/chonk_dsa.cuh"

namespace {

constexpr int N = fnx::CHONK_DSA_NEMBD;
constexpr int KD = fnx::CHONK_DSA_KEYDIM;
constexpr int QH = fnx::CHONK_DSA_QHEADS;
constexpr int QD = fnx::CHONK_DSA_QDIM;
constexpr int TOPK = fnx::CHONK_DSA_TOPK;
constexpr double EPS = (double) fnx::CHONK_DSA_EPS;

int g_fail = 0;

void fail(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::printf("FAIL: ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
    ++g_fail;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    template <typename T>
    T * get() const { return (T *) p; }
};

struct host_set {
    std::vector<float> x;      // [3072]
    std::vector<float> wk;     // [128][3072]
    std::vector<float> wqb;    // [512][3072]
    std::vector<float> wproj;  // [4][3072]
    std::vector<float> gk, bk, gq, bq;
};

struct ref_layer {
    std::vector<double> k_idx;  // [128]
    std::vector<double> q;      // [512]
    std::vector<double> w;      // [4]
};

std::vector<double> to_double(const std::vector<float> & v) {
    return std::vector<double>(v.begin(), v.end());
}

std::vector<double> matvec_ref(const std::vector<float> & w, const std::vector<double> & x, int n_out) {
    const int n_in = (int) x.size();
    std::vector<double> y((size_t) n_out);
    for (int o = 0; o < n_out; ++o) {
        double s = 0.0;
        const float * row = w.data() + (size_t) o * n_in;
        for (int i = 0; i < n_in; ++i) {
            s += (double) row[i] * x[(size_t) i];
        }
        y[(size_t) o] = s;
    }
    return y;
}

// Affine LayerNorm, double sums: z = (x - mean) * 1/sqrt(var + eps); y = z * gamma + beta.
std::vector<double> ln_ref(const std::vector<double> & x, const std::vector<float> & g,
                           const std::vector<float> & b) {
    const int n = (int) x.size();
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += x[(size_t) i];
    }
    const double mean = sum / n;
    double vs = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = x[(size_t) i] - mean;
        vs += d * d;
    }
    const double inv = 1.0 / std::sqrt(vs / n + EPS);
    std::vector<double> y((size_t) n);
    for (int i = 0; i < n; ++i) {
        y[(size_t) i] = (x[(size_t) i] - mean) * inv * (double) g[(size_t) i] + (double) b[(size_t) i];
    }
    return y;
}

double score_one(const std::vector<double> & q, const std::vector<double> & w, const float * key) {
    double s = 0.0;
    for (int h = 0; h < QH; ++h) {
        double d = 0.0;
        for (int k = 0; k < KD; ++k) {
            d += q[(size_t) h * KD + k] * (double) key[k];
        }
        s += std::max(d, 0.0) * w[(size_t) h];
    }
    return s;
}

std::vector<double> scores_ref(const std::vector<float> & cache, int n, const ref_layer & r) {
    std::vector<double> s((size_t) n);
    for (int j = 0; j < n; ++j) {
        s[(size_t) j] = score_one(r.q, r.w, cache.data() + (size_t) j * KD);
    }
    return s;
}

host_set make_host(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    host_set hs;
    auto fill = [&](std::vector<float> & v, size_t n, float scale) {
        v.resize(n);
        for (auto & e : v) {
            e = scale * nd(rng);
        }
    };
    fill(hs.x, N, 1.0f);
    fill(hs.wk, (size_t) KD * N, 1.0f / std::sqrt((float) N));
    fill(hs.wqb, (size_t) QD * N, 1.0f / std::sqrt((float) N));
    fill(hs.wproj, (size_t) QH * N, 1.0f / std::sqrt((float) N));
    auto fill_affine = [&](std::vector<float> & g, std::vector<float> & b, size_t n) {
        g.resize(n);
        b.resize(n);
        for (size_t i = 0; i < n; ++i) {
            g[i] = 1.0f + 0.05f * nd(rng);
            b[i] = 0.05f * nd(rng);
        }
    };
    fill_affine(hs.gk, hs.bk, KD);
    fill_affine(hs.gq, hs.bq, N);
    return hs;
}

ref_layer make_ref(const host_set & hs) {
    ref_layer r;
    const std::vector<double> x = to_double(hs.x);
    r.k_idx = ln_ref(matvec_ref(hs.wk, x, KD), hs.gk, hs.bk);
    r.q = matvec_ref(hs.wqb, ln_ref(x, hs.gq, hs.bq), QD);
    r.w.resize(QH);
    for (int h = 0; h < QH; ++h) {
        std::vector<float> row(hs.wproj.begin() + (size_t) h * N, hs.wproj.begin() + (size_t) (h + 1) * N);
        r.w[(size_t) h] = matvec_ref(row, x, 1)[0] * (double) fnx::CHONK_DSA_SCALE;
    }
    return r;
}

bool close_enough(double got, double want, double atol, double rtol) {
    return std::fabs(got - want) <= atol + rtol * std::fabs(want);
}

struct worst {
    double err = 0.0;
    int64_t at = 0;
};

void note(worst & w, double err, int64_t i) {
    if (err > w.err) {
        w.err = err;
        w.at = i;
    }
}

// cache holds the n - 1 already-cached keys; chonk_dsa_step appends the n-th.
void run_case(const char * name, const host_set & hs, const ref_layer & rl,
              const std::vector<float> & cache, bool require_tie_boundary) {
    const int n = (int) (cache.size() / KD) + 1;
    const int k = std::min(n, TOPK);
    const bool all_kept = k >= n;
    const int fail0 = g_fail;

    std::vector<float> full(cache);
    for (int d = 0; d < KD; ++d) {
        full.push_back((float) rl.k_idx[(size_t) d]);
    }
    const std::vector<double> ref_score = scores_ref(full, n, rl);

    std::vector<int> order((size_t) n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return ref_score[(size_t) a] > ref_score[(size_t) b]; });
    std::vector<int> want(order.begin(), order.begin() + k);
    std::sort(want.begin(), want.end());

    const bool tie_ok = !require_tie_boundary || !all_kept;
    if (require_tie_boundary && !all_kept) {
        const double b = ref_score[(size_t) order[(size_t) k - 1]];
        const double c = ref_score[(size_t) order[(size_t) k]];
        int ties = 0;
        for (int j = 0; j < n; ++j) {
            ties += ref_score[(size_t) j] == b ? 1 : 0;
        }
        std::printf("      tie case: boundary score %.6g has %d exact ties (next %.6g)\n", b, ties, c);
        if (!(b == c) || ties < 100) {
            fail("%s: reference boundary is not a large exact tie", name);
        }
    }
    if (!tie_ok) {
        fail("%s: tie case must exceed the top-k", name);
    }

    device_buffer dkc((size_t) n * KD * sizeof(float));
    device_buffer dwork(fnx::chonk_dsa_workspace_floats(n) * sizeof(float));
    device_buffer dmask((size_t) n * sizeof(float));
    device_buffer dids((size_t) TOPK * sizeof(int));
    device_buffer dnkept(sizeof(int));
    device_buffer dkout((size_t) KD * sizeof(float));
    device_buffer dkraw((size_t) KD * sizeof(float));
    device_buffer dqn((size_t) N * sizeof(float));
    device_buffer dqout((size_t) QD * sizeof(float));
    device_buffer dwout((size_t) QH * sizeof(float));
    device_buffer dscore((size_t) n * sizeof(float));
    device_buffer dx((size_t) N * sizeof(float));
    device_buffer dwk((size_t) KD * N * sizeof(float));
    device_buffer dwqb((size_t) QD * N * sizeof(float));
    device_buffer dwproj((size_t) QH * N * sizeof(float));
    device_buffer dgk((size_t) KD * sizeof(float)), dbk((size_t) KD * sizeof(float));
    device_buffer dgq((size_t) N * sizeof(float)), dbq((size_t) N * sizeof(float));

    check_cuda(cudaMemcpy(dkc.p, cache.data(), cache.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D cache");
    check_cuda(cudaMemcpy(dx.p, hs.x.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(dwk.p, hs.wk.data(), (size_t) KD * N * sizeof(float), cudaMemcpyHostToDevice), "H2D wk");
    check_cuda(cudaMemcpy(dwqb.p, hs.wqb.data(), (size_t) QD * N * sizeof(float), cudaMemcpyHostToDevice), "H2D wqb");
    check_cuda(cudaMemcpy(dwproj.p, hs.wproj.data(), (size_t) QH * N * sizeof(float), cudaMemcpyHostToDevice),
               "H2D wproj");
    check_cuda(cudaMemcpy(dgk.p, hs.gk.data(), (size_t) KD * sizeof(float), cudaMemcpyHostToDevice), "H2D gk");
    check_cuda(cudaMemcpy(dbk.p, hs.bk.data(), (size_t) KD * sizeof(float), cudaMemcpyHostToDevice), "H2D bk");
    check_cuda(cudaMemcpy(dgq.p, hs.gq.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice), "H2D gq");
    check_cuda(cudaMemcpy(dbq.p, hs.bq.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice), "H2D bq");

    fnx::chonk_dsa_weights wt;
    wt.wk = (const float *) dwk.p;
    wt.gk = (const float *) dgk.p;
    wt.bk = (const float *) dbk.p;
    wt.wq_b = (const float *) dwqb.p;
    wt.gq = (const float *) dgq.p;
    wt.bq = (const float *) dbq.p;
    wt.wproj = (const float *) dwproj.p;

    // 1. Key projection + LayerNorm_128.
    fnx::chonk_dsa_key((const float *) dx.p, wt, (float *) dkout.p, (float *) dkraw.p);
    check_cuda(cudaGetLastError(), "key launch");
    check_cuda(cudaDeviceSynchronize(), "key sync");
    std::vector<float> got_key((size_t) KD);
    check_cuda(cudaMemcpy(got_key.data(), dkout.p, (size_t) KD * sizeof(float), cudaMemcpyDeviceToHost), "D2H key");
    worst kw;
    for (int i = 0; i < KD; ++i) {
        note(kw, std::fabs((double) got_key[(size_t) i] - rl.k_idx[(size_t) i]), i);
    }
    if (!close_enough(got_key[(size_t) kw.at], rl.k_idx[(size_t) kw.at], 1e-4, 1e-4)) {
        fail("%s: k_idx max abs err %.3e at %lld", name, kw.err, (long long) kw.at);
    }

    // 2. Query norm -> Wq_b, and Wproj * x * 1/sqrt(512).
    fnx::chonk_dsa_query((const float *) dx.p, wt, (float *) dqout.p, (float *) dwout.p, (float *) dqn.p);
    check_cuda(cudaGetLastError(), "query launch");
    check_cuda(cudaDeviceSynchronize(), "query sync");
    std::vector<float> got_q((size_t) QD), got_w((size_t) QH);
    check_cuda(cudaMemcpy(got_q.data(), dqout.p, (size_t) QD * sizeof(float), cudaMemcpyDeviceToHost), "D2H q");
    check_cuda(cudaMemcpy(got_w.data(), dwout.p, (size_t) QH * sizeof(float), cudaMemcpyDeviceToHost), "D2H w");
    worst qw, ww;
    for (int i = 0; i < QD; ++i) {
        note(qw, std::fabs((double) got_q[(size_t) i] - rl.q[(size_t) i]), i);
    }
    for (int i = 0; i < QH; ++i) {
        note(ww, std::fabs((double) got_w[(size_t) i] - rl.w[(size_t) i]), i);
    }
    if (!close_enough(got_q[(size_t) qw.at], rl.q[(size_t) qw.at], 1e-4, 1e-4)) {
        fail("%s: q max abs err %.3e at %lld", name, qw.err, (long long) qw.at);
    }
    if (!close_enough(got_w[(size_t) ww.at], rl.w[(size_t) ww.at], 1e-5, 1e-4)) {
        fail("%s: w max abs err %.3e at %lld", name, ww.err, (long long) ww.at);
    }

    // 3. Scores over the already-cached rows (the appended row does not exist on the device yet).
    if (n > 1) {
        fnx::chonk_dsa_scores((const float *) dqout.p, (const float *) dwout.p, (const float *) dkc.p, n - 1,
                              (float *) dscore.p);
        check_cuda(cudaGetLastError(), "scores launch");
        check_cuda(cudaDeviceSynchronize(), "scores sync");
        std::vector<float> got_s((size_t) (n - 1));
        check_cuda(cudaMemcpy(got_s.data(), dscore.p, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2H score");
        worst sw;
        for (int i = 0; i < n - 1; ++i) {
            note(sw, std::fabs((double) got_s[(size_t) i] - ref_score[(size_t) i]), i);
        }
        if (!close_enough(got_s[(size_t) sw.at], ref_score[(size_t) sw.at], 1e-4, 1e-4)) {
            fail("%s: score max abs err %.3e at %lld", name, sw.err, (long long) sw.at);
        }
    }

    // 4. Full step: append the key at n - 1, score n positions, select the top k.
    fnx::chonk_dsa_step((const float *) dx.p, (float *) dkc.p, n, n - 1, wt, (float *) dmask.p,
                        (int *) dids.p, (int *) dnkept.p, (float *) dwork.p);
    check_cuda(cudaGetLastError(), "step launch");
    check_cuda(cudaDeviceSynchronize(), "step sync");

    int got_kept = -1;
    check_cuda(cudaMemcpy(&got_kept, dnkept.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H n_kept");
    std::vector<float> got_mask((size_t) n);
    std::vector<int> got_ids((size_t) k);
    check_cuda(cudaMemcpy(got_mask.data(), dmask.p, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "D2H mask");
    check_cuda(cudaMemcpy(got_ids.data(), dids.p, (size_t) k * sizeof(int), cudaMemcpyDeviceToHost), "D2H ids");
    std::vector<float> got_cache((size_t) n * KD);
    check_cuda(cudaMemcpy(got_cache.data(), dkc.p, (size_t) n * KD * sizeof(float), cudaMemcpyDeviceToHost),
               "D2H cache");

    if (got_kept != k) {
        fail("%s: n_kept %d, want %d", name, got_kept, k);
    }

    // The appended cache row is this token's key; older rows are untouched.
    worst cw;
    for (int d = 0; d < KD; ++d) {
        note(cw, std::fabs((double) got_cache[(size_t) (n - 1) * KD + d] - rl.k_idx[(size_t) d]), d);
    }
    if (!close_enough(got_cache[(size_t) (n - 1) * KD + cw.at], rl.k_idx[(size_t) cw.at], 1e-4, 1e-4)) {
        fail("%s: appended key max abs err %.3e at %lld", name, cw.err, (long long) cw.at);
    }
    int changed = 0;
    for (size_t i = 0; i < (size_t) (n - 1) * KD; ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got_cache[i], 4);
        std::memcpy(&b, &cache[i], 4);
        changed += a != b ? 1 : 0;
    }
    if (changed) {
        fail("%s: %d pre-existing cache values changed", name, changed);
    }

    // The mask is exactly 0 for kept and -inf for dropped.
    std::vector<char> kept((size_t) n, 0);
    int mask_bad = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &got_mask[(size_t) i], 4);
        const bool is_keep = bits == 0x00000000u;
        const bool is_drop = bits == 0xFF800000u;
        if (!is_keep && !is_drop) {
            if (mask_bad < 4) {
                fail("%s: mask[%d] = %08x, not 0 or -inf", name, i, bits);
            }
            ++mask_bad;
        }
        kept[(size_t) i] = is_keep ? 1 : 0;
    }
    if (all_kept) {
        for (int i = 0; i < n; ++i) {
            if (!kept[(size_t) i]) {
                fail("%s: position %d dropped although n = %d <= top-k", name, i, n);
                break;
            }
        }
    }

    // ids: k distinct kept positions, equal as a set to the reference's top k.
    std::vector<char> seen((size_t) n, 0);
    int ids_bad = 0;
    std::vector<int> got_sorted(got_ids);
    for (int i = 0; i < k; ++i) {
        const int id = got_ids[(size_t) i];
        if (id < 0 || id >= n || seen[(size_t) id] || !kept[(size_t) id]) {
            if (ids_bad++ < 4) {
                fail("%s: bad id %d (n %d)", name, id, n);
            }
        } else {
            seen[(size_t) id] = 1;
        }
    }
    std::sort(got_sorted.begin(), got_sorted.end());
    if (got_sorted != want) {
        int miss = 0, extra = 0;
        for (int i = 0; i < k; ++i) {
            if (!std::binary_search(want.begin(), want.end(), got_sorted[(size_t) i])) {
                ++extra;
            }
            if (!std::binary_search(got_sorted.begin(), got_sorted.end(), want[(size_t) i])) {
                ++miss;
            }
        }
        fail("%s: id set differs: %d reference ids missing, %d unexpected", name, miss, extra);
    }

    if (g_fail == fail0) {
        std::printf("PASS: %s: %d positions, %d kept, key/q/w/score within tolerance, ids and mask exact\n",
                    name, n, k);
    }
}

}  // namespace

int main() {
    const host_set hs = make_host(0x5eed1234u);
    const ref_layer rl = make_ref(hs);

    std::mt19937 rng(0xc0ffeeu);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto random_cache = [&](int rows) {
        std::vector<float> c((size_t) rows * KD);
        for (auto & e : c) {
            e = nd(rng);
        }
        return c;
    };

    run_case("random, n=1", hs, rl, random_cache(0), false);
    run_case("random, n=2048", hs, rl, random_cache(2047), false);
    run_case("random, n=2049", hs, rl, random_cache(2048), false);
    run_case("random, n=4096", hs, rl, random_cache(4095), false);
    run_case("random, n=4097 (4096 cached keys)", hs, rl, random_cache(4096), false);
    run_case("random, n=6000", hs, rl, random_cache(5999), false);

    // Tie-heavy: 1500 keys along a query direction with strictly increasing scores, then 2595 zero
    // keys (score exactly 0) and the appended random key. The top-2048 boundary lands inside the
    // zero-key tie and the smaller-index rule decides it.
    {
        std::vector<float> v;
        double best = 0.0;
        for (int h = 0; h < QH; ++h) {
            std::vector<float> cand((size_t) KD);
            for (int d = 0; d < KD; ++d) {
                cand[(size_t) d] = (float) rl.q[(size_t) h * KD + d];
            }
            const double g = score_one(rl.q, rl.w, cand.data());
            if (g > best) {
                best = g;
                v = cand;
            }
        }
        if (!(best > 1e-3)) {
            fail("tie setup: no query direction gives a positive indexer score (best %g)", best);
        } else {
            const int high = 1500;
            const int zeros = 4095 - high;
            std::vector<float> cache((size_t) (high + zeros) * KD, 0.0f);
            for (int j = 0; j < high; ++j) {
                const float a = 1.0f + 0.01f * (float) j;
                for (int d = 0; d < KD; ++d) {
                    cache[(size_t) j * KD + d] = a * v[(size_t) d];
                }
            }
            std::printf("      tie case: %d keys along a query direction (score %.3f at a=1), %d zero keys\n",
                        high, best, zeros);
            run_case("tie-heavy, n=4096", hs, rl, cache, true);
        }
    }

    if (g_fail) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("all DSA indexer cases pass\n");
    return 0;
}
