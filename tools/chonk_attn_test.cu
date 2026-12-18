// Exactness test for src/chonk_attn.cuh against a double-precision CPU reference of NemoChonk's MQA
// decode attention: 16 query heads x 256, one KV head x 256, f16 K/V cache, no RoPE, no q/k norm, no
// DSA (contexts up to 2048 positions).
//
// The cache the reference reads is the one the kernel writes: position max_pos-1 (the appended one)
// is produced by chonk_attn_append and its f16 bits are compared against the host's __float2half_rn
// rounding, so the reference and the kernel see identical f16 inputs.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_test.cu -o /tmp/chonk_attn_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_attn_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_attn.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::CHONK_ATTN_MAXPOS;
constexpr double TOL = 1e-5;

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

// f16 bit patterns, so the reference reads exactly the bytes the kernel reads.
uint16_t to_h(float x) {
    return __half_raw(__float2half_rn(x)).x;
}

float from_h(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

// Double-precision causal reference over the f16 cache, laid out [dim][max_pos].
// score_max reports the largest |score| the reference saw, which bounds how well an f32 score storage
// can represent the logits.
void ref_attn(const std::vector<float> & q, int n_tok, const std::vector<uint16_t> & kc,
              const std::vector<uint16_t> & vc, int max_pos, int pos0, int n_pos, std::vector<double> & out,
              double & score_max) {
    out.assign((size_t) n_tok * HEADS * HD, 0.0);
    score_max = 0.0;
    std::vector<double> score(MAXPOS);
    for (int t = 0; t < n_tok; ++t) {
        const int pos = pos0 + t;
        const int nvalid = std::min(pos + 1, n_pos);
        for (int h = 0; h < HEADS; ++h) {
            const float * qh = q.data() + ((size_t) t * HEADS + h) * HD;
            double mx = -INFINITY;
            for (int p = 0; p < nvalid; ++p) {
                double s = 0.0;
                for (int d = 0; d < HD; ++d) {
                    s += (double) qh[d] * (double) from_h(kc[(size_t) d * max_pos + p]);
                }
                score[p] = s / 16.0;
                mx = std::max(mx, score[p]);
                score_max = std::max(score_max, std::fabs(score[p]));
            }
            double sum = 0.0;
            for (int p = 0; p < nvalid; ++p) {
                score[p] = std::exp(score[p] - mx);
                sum += score[p];
            }
            double * o = out.data() + ((size_t) t * HEADS + h) * HD;
            for (int d = 0; d < HD; ++d) {
                double a = 0.0;
                for (int p = 0; p < nvalid; ++p) {
                    a += score[p] * (double) from_h(vc[(size_t) d * max_pos + p]);
                }
                o[d] = a / sum;
            }
        }
    }
}

// mode 0: random q/k/v, scores of order qscale * kscale; mode 1: every score equal (constant q and k)
//         so the softmax is exactly uniform; mode 2: large random logits, so the softmax saturates.
//
// The scale of mode 2 is limited on purpose: the kernel keeps the logits in f32 like every f32
// attention implementation, so a logit of magnitude L carries an absolute error of up to 2^-24 * L
// (3e-5 at L = 500), which no accumulation order can avoid and which the 1e-5 output tolerance cannot
// absorb once two near-tied logits cancel in the weighted sum. Scores of +-16 (probabilities spanning
// e^32, i.e. a thoroughly saturated softmax) stay well inside the tolerance.
void run_case(const char * name, int n_tok, int n_pos, int max_pos, int mode, float qs, float ks, float vs) {
    const int pos0 = n_pos - n_tok;
    std::mt19937 rng(0x5eedu + (unsigned) (n_pos * 131 + mode * 17 + n_tok));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto draw = [&](float s) {
        if (mode == 1) return s;
        return s * nd(rng);
    };

    std::vector<float> q((size_t) n_tok * HEADS * HD);
    for (auto & x : q) x = draw(qs);
    std::vector<float> k((size_t) n_pos * HD), v((size_t) n_pos * HD);
    for (auto & x : k) x = draw(ks);
    for (auto & x : v) x = draw(vs);

    // Host cache with the canonical f16 rounding, up to the last position: that one is written by
    // chonk_attn_append and compared bit for bit against the host rounding.
    const int last = n_pos - 1;
    std::vector<uint16_t> kc(fnx::chonk_attn_cache_elems(max_pos)), vc(fnx::chonk_attn_cache_elems(max_pos));
    for (int p = 0; p < last; ++p) {
        for (int d = 0; d < HD; ++d) {
            kc[(size_t) d * max_pos + p] = to_h(k[(size_t) p * HD + d]);
            vc[(size_t) d * max_pos + p] = to_h(v[(size_t) p * HD + d]);
        }
    }

    const size_t cache_bytes = kc.size() * sizeof(uint16_t);
    device_buffer dq(q.size() * sizeof(float)), dk(cache_bytes), dv(cache_bytes),
            dknew(HD * sizeof(float)), dvnew(HD * sizeof(float)),
            dout((size_t) n_tok * HEADS * HD * sizeof(float));
    check_cuda(cudaMemcpy(dq.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(dk.p, kc.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D kc");
    check_cuda(cudaMemcpy(dv.p, vc.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D vc");
    check_cuda(cudaMemcpy(dknew.p, k.data() + (size_t) last * HD, HD * sizeof(float), cudaMemcpyHostToDevice),
               "H2D k new");
    check_cuda(cudaMemcpy(dvnew.p, v.data() + (size_t) last * HD, HD * sizeof(float), cudaMemcpyHostToDevice),
               "H2D v new");

    // Append the final position through the kernel (all earlier ones came from the host copy).
    {
        fnx::chonk_attn_append((__half *) dk.p, (__half *) dv.p, (const float *) dknew.p, (const float *) dvnew.p,
                               last, max_pos);
        check_cuda(cudaGetLastError(), "append launch");
        check_cuda(cudaDeviceSynchronize(), "append sync");
        check_cuda(cudaMemcpy(kc.data(), dk.p, cache_bytes, cudaMemcpyDeviceToHost), "D2H kc");
        check_cuda(cudaMemcpy(vc.data(), dv.p, cache_bytes, cudaMemcpyDeviceToHost), "D2H vc");
        int bad = 0;
        for (int d = 0; d < HD; ++d) {
            if (kc[(size_t) d * max_pos + last] != to_h(k[(size_t) last * HD + d]) ||
                    vc[(size_t) d * max_pos + last] != to_h(v[(size_t) last * HD + d])) {
                ++bad;
            }
        }
        if (bad) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "%s: appended position %d differs from __float2half_rn in %d of %d values", name, last,
                          bad, HD);
            fail(msg);
        }
    }

    fnx::chonk_attn((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, pos0, n_pos, max_pos, n_tok,
                    (float *) dout.p);
    check_cuda(cudaGetLastError(), "attn launch");
    check_cuda(cudaDeviceSynchronize(), "attn sync");
    std::vector<float> got((size_t) n_tok * HEADS * HD);
    check_cuda(cudaMemcpy(got.data(), dout.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    std::vector<double> want;
    double score_max = 0.0;
    ref_attn(q, n_tok, kc, vc, max_pos, pos0, n_pos, want, score_max);
    double max_err = 0.0, max_mag = 0.0;
    int64_t worst = -1;
    for (size_t i = 0; i < want.size(); ++i) {
        const double err = std::fabs((double) got[i] - want[i]);
        max_mag = std::max(max_mag, std::fabs(want[i]));
        if (err > max_err) {
            max_err = err;
            worst = (int64_t) i;
        }
    }
    char label[192];
    std::snprintf(label, sizeof(label), "%s (tokens %d at positions %d..%d, cache %d of max_pos %d)", name, n_tok,
                  pos0, n_pos - 1, n_pos, max_pos);
    if (max_err > TOL) {
        char msg[384];
        std::snprintf(msg, sizeof(msg), "%s: max abs err %.3e > %.0e at element %lld (gpu %.9g ref %.17g)", label,
                      max_err, TOL, (long long) worst, (double) got[(size_t) worst], want[(size_t) worst]);
        fail(msg);
    } else {
        std::printf("PASS: %s: max abs err %.3e (scores within +-%.1f, max |ref| %.3f)\n", label, max_err,
                    score_max, max_mag);
    }

    // The uniform-softmax case has a closed form: the mean of the cache's v rows.
    if (mode == 1) {
        double worst_u = 0.0;
        for (int t = 0; t < n_tok; ++t) {
            const int nvalid = std::min(pos0 + t + 1, n_pos);
            for (int h = 0; h < HEADS; ++h) {
                for (int d = 0; d < HD; ++d) {
                    double m = 0.0;
                    for (int p = 0; p < nvalid; ++p) m += (double) from_h(vc[(size_t) d * max_pos + p]);
                    m /= nvalid;
                    worst_u = std::max(worst_u, std::fabs(m - (double) got[((size_t) t * HEADS + h) * HD + d]));
                }
            }
        }
        if (worst_u > TOL) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: uniform softmax output differs from the v mean by %.3e", label,
                          worst_u);
            fail(msg);
        } else {
            std::printf("      uniform softmax: output is the v mean within %.3e\n", worst_u);
        }
    }
}

}  // namespace

int main() {
    for (int len : {1, 8, 2048}) {
        const int max_pos = len == 1 ? 1 : (len == 8 ? 32 : MAXPOS);
        char name[64];
        std::snprintf(name, sizeof(name), "random scores, %d positions", len);
        run_case(name, 1, len, max_pos, 0, 1.0f, 1.0f, 1.0f);
        std::snprintf(name, sizeof(name), "all-equal scores, %d positions", len);
        run_case(name, 1, len, max_pos, 1, 0.75f, -1.25f, 1.0f);
        std::snprintf(name, sizeof(name), "large logits, %d positions", len);
        run_case(name, 1, len, max_pos, 2, 2.0f, 2.0f, 1.0f);
    }

    // Small batch: four tokens at positions 0..3 and four at the end of a full 2048-position context;
    // each attends only positions 0..its own, so the causal mask is exercised per token.
    run_case("causal batch of 4 from position 0", 4, 4, 8, 0, 1.0f, 1.0f, 1.0f);
    run_case("causal batch of 4 at the context end", 4, 2048, MAXPOS, 2, 2.0f, 2.0f, 1.0f);

    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
