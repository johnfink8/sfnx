// Exactness and speed of src/chonk_attn_mma.cuh, the tensor-core dense attention, against a
// double-precision CPU reference of NemoChonk's MQA decode attention (16 query heads x 256, one KV head
// x 256, f16 K/V cache, no RoPE, no q/k norm, no DSA mask) and against the half2/scalar kernel in
// chonk_attn.cuh that it replaces.
//
// The reference reads the same f16 cache the kernel reads -- the host fills it with __float2half_rn
// exactly like chonk_attn_append does -- and computes in double, so the reported error is the kernel's
// own: the bar is 5e-4 absolute (the HMMA's f16 operands are split into hi + lo pairs to stay under it).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_mma_test.cu -o /tmp/chonk_attn_mma_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_attn_mma_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_mma.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::CHONK_ATTN_MAXPOS;
constexpr double TOL = 5e-4;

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

uint16_t to_h(float x) {
    return __half_raw(__float2half_rn(x)).x;
}

float from_h(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

// Double-precision causal reference over the f16 cache, laid out [dim][max_pos]:
//   score = (1/16) sum_d q[h][d] k[d][p],  p = softmax(score),  out[h][d] = sum_p p[p] v[d][p].
void ref_attn(const std::vector<float> & q, int n_tok, const std::vector<uint16_t> & kc,
              const std::vector<uint16_t> & vc, int max_pos, int pos0, int n_pos, std::vector<double> & out,
              double & score_max) {
    out.assign((size_t) n_tok * HEADS * HD, 0.0);
    score_max = 0.0;
    std::vector<double> score(MAXPOS);
    for (int t = 0; t < n_tok; ++t) {
        const int nvalid = std::min(pos0 + t + 1, n_pos);
        for (int h = 0; h < HEADS; ++h) {
            const float * qh = q.data() + ((size_t) t * HEADS + h) * HD;
            double mx = -INFINITY;
            for (int p = 0; p < nvalid; ++p) {
                double s = 0.0;
                for (int d = 0; d < HD; ++d) s += (double) qh[d] * (double) from_h(kc[(size_t) d * max_pos + p]);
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
                for (int p = 0; p < nvalid; ++p) a += score[p] * (double) from_h(vc[(size_t) d * max_pos + p]);
                o[d] = a / sum;
            }
        }
    }
}

// mode 0: random q/k/v; mode 1: every score equal (constant q and k), so the softmax is exactly uniform;
// mode 2: large random logits, so the softmax saturates.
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

    std::vector<uint16_t> kc(fnx::chonk_attn_cache_elems(max_pos)), vc(fnx::chonk_attn_cache_elems(max_pos));
    for (int p = 0; p < n_pos; ++p) {
        for (int d = 0; d < HD; ++d) {
            kc[(size_t) d * max_pos + p] = to_h(k[(size_t) p * HD + d]);
            vc[(size_t) d * max_pos + p] = to_h(v[(size_t) p * HD + d]);
        }
    }

    const size_t cache_bytes = kc.size() * sizeof(uint16_t);
    const int nsplit = fnx::chonk_attn_mma_splits(pos0, n_pos, n_tok);
    device_buffer dq(q.size() * sizeof(float)), dk(cache_bytes), dv(cache_bytes),
            dout((size_t) n_tok * HEADS * HD * sizeof(float)),
            dref((size_t) n_tok * HEADS * HD * sizeof(float)),
            dws(fnx::chonk_attn_mma_workspace(n_tok, nsplit) + 1);
    check_cuda(cudaMemcpy(dq.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(dk.p, kc.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D kc");
    check_cuda(cudaMemcpy(dv.p, vc.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D vc");

    fnx::chonk_attn_mma((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, pos0, n_pos, max_pos, n_tok,
                        (float *) dout.p, (float *) dws.p);
    check_cuda(cudaGetLastError(), "mma attn launch");
    check_cuda(cudaDeviceSynchronize(), "mma attn sync");
    std::vector<float> got((size_t) n_tok * HEADS * HD);
    check_cuda(cudaMemcpy(got.data(), dout.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    // The half2/scalar kernel on the same inputs, so the two implementations are also compared to each other.
    fnx::chonk_attn((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, pos0, n_pos, max_pos, n_tok,
                    (float *) dref.p);
    check_cuda(cudaGetLastError(), "ref attn launch");
    check_cuda(cudaDeviceSynchronize(), "ref attn sync");
    std::vector<float> old((size_t) n_tok * HEADS * HD);
    check_cuda(cudaMemcpy(old.data(), dref.p, old.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H old");

    std::vector<double> want;
    double score_max = 0.0;
    ref_attn(q, n_tok, kc, vc, max_pos, pos0, n_pos, want, score_max);
    double max_err = 0.0, max_mag = 0.0, max_vs_old = 0.0;
    int64_t worst = -1;
    for (size_t i = 0; i < want.size(); ++i) {
        const double err = std::fabs((double) got[i] - want[i]);
        max_mag = std::max(max_mag, std::fabs(want[i]));
        max_vs_old = std::max(max_vs_old, std::fabs((double) got[i] - (double) old[i]));
        if (err > max_err) {
            max_err = err;
            worst = (int64_t) i;
        }
    }
    char label[224];
    std::snprintf(label, sizeof(label), "%s (tokens %d at positions %d..%d, cache %d of max_pos %d, %d split%s)", name,
                  n_tok, pos0, n_pos - 1, n_pos, max_pos, nsplit, nsplit == 1 ? "" : "s");
    if (max_err > TOL) {
        char msg[448];
        std::snprintf(msg, sizeof(msg), "%s: max abs err %.3e > %.0e at element %lld (gpu %.9g ref %.17g)", label,
                      max_err, TOL, (long long) worst, (double) got[(size_t) worst], want[(size_t) worst]);
        fail(msg);
    } else {
        std::printf("PASS: %s: max abs err %.3e (scores within +-%.1f, max |ref| %.3f, vs half2 kernel %.3e)\n",
                    label, max_err, score_max, max_mag, max_vs_old);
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
            char msg[448];
            std::snprintf(msg, sizeof(msg), "%s: uniform softmax output differs from the v mean by %.3e", label,
                          worst_u);
            fail(msg);
        } else {
            std::printf("      uniform softmax: output is the v mean within %.3e\n", worst_u);
        }
    }
}

// Decode-shaped timing at a full 2048-position cache: the existing half2/scalar kernel against the
// tensor-core one, interleaved (the box's GPU0 is shared, so each kernel's best of many runs is taken).
void bench(int n_tok, int n_pos, int max_pos, const std::vector<uint16_t> & kc, const std::vector<uint16_t> & vc) {
    const int pos0 = n_pos - n_tok;
    const size_t ob = (size_t) n_tok * HEADS * HD * sizeof(float);
    device_buffer dq((size_t) n_tok * HEADS * HD * sizeof(float)), dk(kc.size() * sizeof(uint16_t)),
            dv(vc.size() * sizeof(uint16_t)), dout(ob), dref(ob);
    std::mt19937 rng(0xbeefu + (unsigned) n_tok);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) n_tok * HEADS * HD);
    for (auto & x : q) x = nd(rng);
    check_cuda(cudaMemcpy(dq.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(dk.p, kc.data(), kc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D kc");
    check_cuda(cudaMemcpy(dv.p, vc.data(), vc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D vc");
    const int nsplit = fnx::chonk_attn_mma_splits(pos0, n_pos, n_tok);
    device_buffer dws(fnx::chonk_attn_mma_workspace(n_tok, nsplit) + 1);
    check_cuda(fnx::chonk_attn_mma_init(), "smem opt-in");

    for (int w = 0; w < 5; ++w) {
        fnx::chonk_attn((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, pos0, n_pos, max_pos, n_tok,
                        (float *) dref.p);
        fnx::chonk_attn_mma((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, pos0, n_pos, max_pos,
                            n_tok, (float *) dout.p, (float *) dws.p);
    }
    check_cuda(cudaDeviceSynchronize(), "bench warmup");
    auto time_old = [&]() {
        return fnx::chonk_attn((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, pos0, n_pos, max_pos,
                               n_tok, (float *) dref.p);
    };
    auto time_new = [&]() {
        return fnx::chonk_attn_mma((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, pos0, n_pos,
                                   max_pos, n_tok, (float *) dout.p, (float *) dws.p);
    };
    cudaEvent_t ea, eb;
    cudaEventCreate(&ea);
    cudaEventCreate(&eb);
    auto timed = [&](auto &&fn) {
        cudaEventRecord(ea);
        fn();
        cudaEventRecord(eb);
        cudaEventSynchronize(eb);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ea, eb);
        return ms;
    };
    // Interleaved: the half2 kernel reads 32 MB of cache per call, so it evicts the two the tensor-core one
    // wants.  Both numbers are therefore reported: interleaved (worst case for the small kernel) and
    // back-to-back with the data it just used still resident.
    float best_old = 1e9f, best_new = 1e9f;
    for (int r = 0; r < 40; ++r) {
        best_old = std::min(best_old, timed(time_old));
        best_new = std::min(best_new, timed(time_new));
    }
    float warm_old = 1e9f, warm_new = 1e9f;
    for (int r = 0; r < 40; ++r) warm_old = std::min(warm_old, timed(time_old));
    for (int r = 0; r < 40; ++r) warm_new = std::min(warm_new, timed(time_new));
    check_cuda(cudaGetLastError(), "bench launch");

    std::vector<float> a(ob / sizeof(float)), b(ob / sizeof(float));
    check_cuda(cudaMemcpy(a.data(), dref.p, ob, cudaMemcpyDeviceToHost), "D2H old");
    check_cuda(cudaMemcpy(b.data(), dout.p, ob, cudaMemcpyDeviceToHost), "D2H new");
    double diff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) diff = std::max(diff, std::fabs((double) a[i] - (double) b[i]));
    std::printf("BENCH n_pos %d, %d token%s, %d split%s\n", n_pos, n_tok, n_tok == 1 ? "" : "s", nsplit,
                nsplit == 1 ? "" : "s");
    std::printf("      interleaved: half2 %7.2f us | mma %6.2f us | %5.1fx\n", best_old * 1000.0, best_new * 1000.0,
                (double) best_old / best_new);
    std::printf("      back-to-back: half2 %6.2f us | mma %6.2f us | %5.1fx   (outputs differ by %.1e)\n",
                warm_old * 1000.0, warm_new * 1000.0, (double) warm_old / warm_new, diff);
}

// The card-owned head range and the opt-in decode fast path, on the real cache shapes.  The exact head-range call
// (fast=false, the default) must be bit-identical to the 16-head kernel for the heads it computes; the fast path
// changes the dim-split accumulation and split width, so it is checked against the 16-head kernel and the double
// reference within the same 5e-4 bar (its measured difference is ~1e-6, and it must stay below the 2e-5 half2 bar).
void heads_case(const char * name, int max_pos, int pos0, int n_pos, int n_tok) {
    std::mt19937 rng(0x51eeu + (unsigned) (max_pos * 7 + pos0 * 13 + n_tok));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) n_tok * HEADS * HD);
    for (auto & x : q) x = nd(rng);
    std::vector<uint16_t> kc(fnx::chonk_attn_cache_elems(max_pos)), vc(kc.size());
    for (int p = 0; p < n_pos; ++p)
        for (int d = 0; d < HD; ++d) {
            kc[(size_t) d * max_pos + p] = to_h(nd(rng));
            vc[(size_t) d * max_pos + p] = to_h(nd(rng));
        }
    const size_t ob = q.size() * sizeof(float);
    const size_t wb = fnx::chonk_attn_mma_workspace(n_tok, fnx::ATTN_MMA_MAXSPLIT);   // covers fast 32 compact splits
    device_buffer dq(ob), dk(kc.size() * 2), dv(vc.size() * 2), dref(ob), dex8(ob), dfast(ob), dws(wb);
    check_cuda(cudaMemcpy(dq.p, q.data(), ob, cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(dk.p, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "H2D kc");
    check_cuda(cudaMemcpy(dv.p, vc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "H2D vc");
    const float * qp = (const float *) dq.p;
    const __half * kp = (const __half *) dk.p, *vp = (const __half *) dv.p;
    fnx::chonk_attn_mma(qp, kp, vp, pos0, n_pos, max_pos, n_tok, (float *) dref.p, (float *) dws.p);
    check_cuda(cudaDeviceSynchronize(), "ref");
    std::vector<float> ref(q.size());
    check_cuda(cudaMemcpy(ref.data(), dref.p, ob, cudaMemcpyDeviceToHost), "D2H ref");

    // Exact head range: both cards' halves (and a 4-head slice) bit-identical to the 16-head kernel.
    const int slices[][2] = {{0, 8}, {8, 8}, {0, 4}, {4, 4}};
    for (const auto & s : slices) {
        check_cuda(cudaMemset(dex8.p, 0, ob), "zero");
        fnx::chonk_attn_mma_heads(qp, kp, vp, pos0, n_pos, max_pos, n_tok, s[0], s[1], (float *) dex8.p, (float *) dws.p);
        check_cuda(cudaDeviceSynchronize(), "exact heads");
        std::vector<float> got(q.size());
        check_cuda(cudaMemcpy(got.data(), dex8.p, ob, cudaMemcpyDeviceToHost), "D2H exact");
        bool same = true;
        for (int t = 0; t < n_tok && same; ++t)
            for (int h = s[0]; h < s[0] + s[1] && same; ++h)
                if (std::memcmp(&got[((size_t) t * HEADS + h) * HD], &ref[((size_t) t * HEADS + h) * HD], HD * 4) != 0)
                    same = false;
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: exact heads %d..%d bit-identical to the 16-head kernel", name, s[0],
                      s[0] + s[1] - 1);
        if (!same) fail(msg); else std::printf("PASS: %s\n", msg);
    }

    // Fast path: both 8-head halves (the decode call's range) and an all-16 call (which must fall back to the exact
    // 16-head kernel); compare against the 16-head kernel and the double reference.
    for (int h0 : {0, 8}) {
        check_cuda(cudaMemset(dfast.p, 0, ob), "zero");
        fnx::chonk_attn_mma_heads(qp, kp, vp, pos0, n_pos, max_pos, n_tok, h0, 8, (float *) dfast.p, (float *) dws.p,
                                  nullptr, true);
        check_cuda(cudaDeviceSynchronize(), "fast heads");
        std::vector<float> got(q.size());
        check_cuda(cudaMemcpy(got.data(), dfast.p, ob, cudaMemcpyDeviceToHost), "D2H fast");
        double max_old = 0.0, max_ref = 0.0, max_ref_old = 0.0;
        for (int t = 0; t < n_tok; ++t)
            for (int h = h0; h < h0 + 8; ++h)
                for (int d = 0; d < HD; ++d) {
                    const size_t i = ((size_t) t * HEADS + h) * HD + d;
                    max_old = std::max(max_old, std::fabs((double) got[i] - (double) ref[i]));
                }
        // Double reference for the owned heads.
        std::vector<double> want;
        double smax = 0.0;
        ref_attn(q, n_tok, kc, vc, max_pos, pos0, n_pos, want, smax);
        for (int t = 0; t < n_tok; ++t)
            for (int h = h0; h < h0 + 8; ++h)
                for (int d = 0; d < HD; ++d) {
                    const size_t i = ((size_t) t * HEADS + h) * HD + d;
                    max_ref = std::max(max_ref, std::fabs((double) got[i] - want[i]));
                    max_ref_old = std::max(max_ref_old, std::fabs((double) ref[i] - want[i]));
                }
        char msg[320];
        std::snprintf(msg, sizeof(msg),
                      "%s: fast heads %d..%d vs 16-head max %.3e, vs fp64 %.3e (16-head %.3e)", name, h0, h0 + 7,
                      max_old, max_ref, max_ref_old);
        if (max_old > 2e-5 || max_ref > TOL) {
            fail(msg);
        } else {
            std::printf("PASS: %s (fast split width %d)\n", msg,
                        fnx::chonk_attn_mma_heads_fast_ch(std::min(pos0 + n_tok, n_pos)));
        }
    }
    {
        check_cuda(cudaMemset(dfast.p, 0, ob), "zero");
        fnx::chonk_attn_mma_heads(qp, kp, vp, pos0, n_pos, max_pos, n_tok, 0, 16, (float *) dfast.p, (float *) dws.p,
                                  nullptr, true);
        check_cuda(cudaDeviceSynchronize(), "full fast fallback");
        std::vector<float> got(q.size());
        check_cuda(cudaMemcpy(got.data(), dfast.p, ob, cudaMemcpyDeviceToHost), "D2H fallback");
        if (std::memcmp(got.data(), ref.data(), ob) != 0) fail("all-16 fast call is not the exact 16-head kernel");
        else std::printf("PASS: %s: all-16 call is the exact 16-head kernel\n", name);
    }
    // Graph (device-position) form: CH64 always; at >1024 positions it matches the host fast call bit for bit, at
    // shorter ranges the split width differs (CH64 dev vs CH32 host) so it is held to the same 5e-4 / 2e-5 bar.
    if (n_tok == 1 && n_pos > 1024) {
        device_buffer dpos(sizeof(int2));
        const int2 pv = make_int2(pos0, n_pos);
        check_cuda(cudaMemcpy(dpos.p, &pv, sizeof(int2), cudaMemcpyHostToDevice), "H2D pos");
        const int nsplit = fnx::chonk_attn_mma_heads_fast_splits(pos0, n_pos, 1);
        device_buffer dhost(ob), ddev(ob), dws2(wb);
        fnx::chonk_attn_mma_heads(qp, kp, vp, pos0, n_pos, max_pos, 1, 8, 8, (float *) dhost.p, (float *) dws2.p,
                                  nullptr, true);
        fnx::chonk_attn_mma_dev_heads(qp, kp, vp, (const int2 *) dpos.p, max_pos, 1, nsplit, 8, 8,
                                      (float *) ddev.p, (float *) dws2.p, nullptr, true);
        check_cuda(cudaDeviceSynchronize(), "dev fast");
        std::vector<float> a(8 * HD), b(8 * HD);
        check_cuda(cudaMemcpy(a.data(), (float *) dhost.p + 8 * HD, a.size() * 4, cudaMemcpyDeviceToHost), "a");
        check_cuda(cudaMemcpy(b.data(), (float *) ddev.p + 8 * HD, b.size() * 4, cudaMemcpyDeviceToHost), "b");
        double dmax = 0.0;
        for (size_t i = 0; i < a.size(); ++i) dmax = std::max(dmax, std::fabs((double) a[i] - (double) b[i]));
        if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
            char m[160];
            std::snprintf(m, sizeof(m), "dev fast vs host fast (pos > 1024): max diff %.3e", dmax);
            fail(m);
        } else {
            std::printf("PASS: %s: dev-position fast form matches the host fast call\n", name);
        }
    } else if (n_tok == 1) {
        device_buffer dpos(sizeof(int2)), ddev(ob), dws2(wb);
        const int2 pv = make_int2(pos0, n_pos);
        check_cuda(cudaMemcpy(dpos.p, &pv, sizeof(int2), cudaMemcpyHostToDevice), "H2D pos");
        const int nsplit = fnx::chonk_attn_mma_heads_fast_splits(pos0, n_pos, 1);
        fnx::chonk_attn_mma_dev_heads(qp, kp, vp, (const int2 *) dpos.p, max_pos, 1, nsplit, 8, 8,
                                      (float *) ddev.p, (float *) dws2.p, nullptr, true);
        check_cuda(cudaDeviceSynchronize(), "dev fast short");
        std::vector<float> b(q.size());
        check_cuda(cudaMemcpy(b.data(), ddev.p, ob, cudaMemcpyDeviceToHost), "D2H dev fast");
        double dmax = 0.0;
        for (int h = 8; h < 16; ++h)
            for (int d = 0; d < HD; ++d) {
                const size_t i = (size_t) h * HD + d;
                dmax = std::max(dmax, std::fabs((double) b[i] - (double) ref[i]));
            }
        char m[192];
        std::snprintf(m, sizeof(m), "%s: dev fast (CH64, %d splits) vs 16-head max %.3e", name, nsplit, dmax);
        if (dmax > 2e-5) fail(m);
        else std::printf("PASS: %s\n", m);
    }
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, dev), "device properties");
    std::printf("GPU %d: %s, %d SMs, %.2f GHz, sm_%d%d\n", dev, prop.name, prop.multiProcessorCount,
                prop.clockRate / 1e6, prop.major, prop.minor);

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
    // Split boundaries: a context that ends mid-tile, and a cache whose max_pos is not a multiple of 8 (the
    // staging then takes its per-element path).
    run_case("random scores, 129 positions", 1, 129, 129, 0, 1.0f, 1.0f, 1.0f);
    run_case("large logits, 130 positions", 1, 130, 130, 2, 2.0f, 2.0f, 1.0f);
    run_case("random scores, 257 positions", 1, 257, 257, 0, 1.0f, 1.0f, 1.0f);
    run_case("causal batch of 3 at 131", 3, 131, 131, 0, 1.0f, 1.0f, 1.0f);

    // Causal batch: four tokens at positions 0..3, and four at the end of a full context (the last 4 splits
    // end mid-range, which exercises the masked tail of the scores).
    run_case("causal batch of 4 from position 0", 4, 4, 8, 0, 1.0f, 1.0f, 1.0f);
    run_case("causal batch of 4 at the context end", 4, 2048, MAXPOS, 0, 1.0f, 1.0f, 1.0f);
    run_case("causal batch of 4, large logits, at the context end", 4, 2048, MAXPOS, 2, 2.0f, 2.0f, 1.0f);
    // 200 positions: the second split holds only 72 of its 128, and a token's causal range ends inside it.
    run_case("causal batch of 3 at position 200", 3, 200, 256, 0, 1.0f, 1.0f, 1.0f);

    // Real cache shapes: both cards' head ranges, bit-identical exact path and the gated fast path.
    heads_case("pos 64, n_tok 1, cache 2048", MAXPOS, 63, 64, 1);
    heads_case("pos 512, n_tok 1, cache 2048", MAXPOS, 511, 512, 1);
    heads_case("pos 2048, n_tok 1, cache 2048", MAXPOS, 2047, MAXPOS, 1);
    heads_case("pos 2048, n_tok 1, cache 4096", 4096, 2047, MAXPOS, 1);
    heads_case("pos 2048, n_tok 4, cache 2048", MAXPOS, 2044, MAXPOS, 4);
    heads_case("pos 2048, n_tok 4, cache 4096", 4096, 2044, MAXPOS, 4);
    heads_case("pos 131, n_tok 3, cache 131", 131, 128, 131, 3);
    heads_case("split-boundary batch with empty tail splits", 131, 63, 67, 4);

    // A full 2048-position cache for the timings.
    {
        const int max_pos = MAXPOS;
        std::mt19937 rng(0x1234u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> kc(fnx::chonk_attn_cache_elems(max_pos)), vc(fnx::chonk_attn_cache_elems(max_pos));
        for (int p = 0; p < max_pos; ++p) {
            for (int d = 0; d < HD; ++d) {
                kc[(size_t) d * max_pos + p] = to_h(nd(rng));
                vc[(size_t) d * max_pos + p] = to_h(nd(rng));
            }
        }
        for (int n_tok : {1, 4, 8}) bench(n_tok, max_pos, max_pos, kc, vc);
    }

    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
