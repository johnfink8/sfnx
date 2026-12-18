// Exactness and speed test for src/chonk_attn_int8.cuh -- NemoChonk's MQA decode attention over a
// symmetric int8 K/V cache with f32 per-token scales -- against (a) a double-precision CPU reference
// over the dequantized int8 cache and (b) src/chonk_attn.cuh's f16 cache path, whose semantics the int8
// path must reproduce.
//
// (a) fixes the kernel's arithmetic: the reference reads exactly the int8 codes and f32 scales the
//     device holds, so any difference is the kernel's f32 accumulation order.
// (b) is the quantization error itself. The report asks max abs <= 1e-3 against the f16 path at 2048
//     positions; shorter contexts and saturating logits are printed too, since int8's error is set by
//     how many positions the softmax averages over and how peaked it is.
//
// Both caches are written the way the engine writes them: the append kernel produces position
// max_pos-1 and its codes and scales are compared bit for bit against the host's own quantization, so
// reference, f16 path and int8 path all see identical inputs. Same q/k/v for every path.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_int8_test.cu -o /tmp/chonk_attn_int8_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_attn_int8_test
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
#include "../src/chonk_attn_int8.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::CHONK_ATTN_MAXPOS;
constexpr int G32 = 32;
constexpr int G256 = 256;
constexpr double TOL_REF = 2e-5;   // kernel vs double reference over the same int8 cache
constexpr double TOL_F16 = 1e-3;   // int8 path vs f16 path, the report's criterion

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

// Host quantization, the kernel's exact contract: scale = amax / 127 (1.0 when the group is all zero),
// code = clamp(lrint(x / scale), -127, 127) -- __float2int_rn rounds to nearest even, as lrintf does.
template <int GROUP>
void host_quantize(const std::vector<float> & x, int n_pos, int max_pos, std::vector<int8_t> & codes,
                   std::vector<float> & scales) {
    constexpr int NG = HD / GROUP;
    codes.assign((size_t) HD * max_pos, 0);
    scales.assign((size_t) NG * max_pos, 0.0f);
    for (int p = 0; p < n_pos; ++p) {
        for (int g = 0; g < NG; ++g) {
            float amax = 0.0f;
            for (int d = g * GROUP; d < (g + 1) * GROUP; ++d) amax = std::max(amax, std::fabs(x[(size_t) p * HD + d]));
            const float scale = (amax > 0.0f ? amax : 127.0f) / 127.0f;
            scales[(size_t) g * max_pos + p] = scale;
            for (int d = g * GROUP; d < (g + 1) * GROUP; ++d) {
                long q = std::lrint((double) x[(size_t) p * HD + d] / (double) scale);
                q = std::max(-127L, std::min(127L, q));
                codes[(size_t) d * max_pos + p] = (int8_t) q;
            }
        }
    }
}

// Double-precision causal attention over the dequantized int8 cache, [dim][max_pos] codes and
// [NG][max_pos] scales.
template <int GROUP>
void ref_attn_int8(const std::vector<float> & q, int n_tok, const std::vector<int8_t> & kc,
                   const std::vector<int8_t> & vc, const std::vector<float> & ks, const std::vector<float> & vs,
                   int max_pos, int pos0, int n_pos, std::vector<double> & out) {
    constexpr int NG = HD / GROUP;
    out.assign((size_t) n_tok * HEADS * HD, 0.0);
    std::vector<double> score(MAXPOS);
    for (int t = 0; t < n_tok; ++t) {
        const int pos = pos0 + t;
        const int nvalid = std::min(pos + 1, n_pos);
        for (int h = 0; h < HEADS; ++h) {
            const float * qh = q.data() + ((size_t) t * HEADS + h) * HD;
            double mx = -INFINITY;
            for (int p = 0; p < nvalid; ++p) {
                double s = 0.0;
                for (int g = 0; g < NG; ++g) {
                    const double sg = (double) ks[(size_t) g * max_pos + p];
                    for (int d = g * GROUP; d < (g + 1) * GROUP; ++d) {
                        s += (double) qh[d] * ((double) kc[(size_t) d * max_pos + p] * sg);
                    }
                }
                score[p] = s / 16.0;
                mx = std::max(mx, score[p]);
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
                    a += score[p] * ((double) vc[(size_t) d * max_pos + p] *
                                     (double) vs[(size_t) (d / GROUP) * max_pos + p]);
                }
                o[d] = a / sum;
            }
        }
    }
}

struct case_data {
    std::vector<float> q;
    std::vector<uint16_t> kcf, vcf;  // f16 caches, [HD][max_pos]
    std::vector<int8_t> kc8, vc8;    // int8 codes, [HD][max_pos]
    std::vector<float> ks8, vs8;     // int8 scales, [NG][max_pos]
    std::vector<float> k, v;         // f32 projections, [n_pos][HD]
};

// mode 0: random N(0,1)-scaled q/k/v; mode 1: constant q and k (uniform softmax); mode 2: saturated.
void make_case(case_data & c, int n_pos, int max_pos, int mode, float qs, float ks, float vs) {
    std::mt19937 rng(0xc0ffeeu + (unsigned) (n_pos * 131 + mode * 17));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto draw = [&](float s) {
        if (mode == 1) return s;
        return s * nd(rng);
    };
    c.q.resize((size_t) HEADS * HD);
    for (auto & x : c.q) x = draw(qs);
    c.k.resize((size_t) n_pos * HD);
    c.v.resize((size_t) n_pos * HD);
    for (auto & x : c.k) x = draw(ks);
    for (auto & x : c.v) x = draw(vs);

    c.kcf.assign(fnx::chonk_attn_cache_elems(max_pos), 0);
    c.vcf.assign(fnx::chonk_attn_cache_elems(max_pos), 0);
    for (int p = 0; p < n_pos; ++p) {
        for (int d = 0; d < HD; ++d) {
            c.kcf[(size_t) d * max_pos + p] = to_h(c.k[(size_t) p * HD + d]);
            c.vcf[(size_t) d * max_pos + p] = to_h(c.v[(size_t) p * HD + d]);
        }
    }
}

// Device buffers for a MAXPOS cache pair in both precisions, plus the compact DSA pair and scratch.
struct cache_dev {
    device_buffer q, knew, vnew;
    device_buffer out16, out8;
    device_buffer kcf, vcf, kc8, vc8, ks8, vs8;
    device_buffer gk8, gv8, gks, gvs, ids;
    int max_pos;

    explicit cache_dev(int max_pos_)
        : q((size_t) HEADS * HD * sizeof(float)), knew(HD * sizeof(float)), vnew(HD * sizeof(float)),
          out16((size_t) HEADS * HD * sizeof(float)), out8((size_t) HEADS * HD * sizeof(float)),
          kcf(fnx::chonk_attn_cache_elems(max_pos_) * sizeof(uint16_t)),
          vcf(fnx::chonk_attn_cache_elems(max_pos_) * sizeof(uint16_t)),
          kc8((size_t) HD * max_pos_ * sizeof(int8_t)), vc8((size_t) HD * max_pos_ * sizeof(int8_t)),
          ks8((size_t) 8 * max_pos_ * sizeof(float)), vs8((size_t) 8 * max_pos_ * sizeof(float)),
          gk8((size_t) HD * max_pos_ * sizeof(int8_t)), gv8((size_t) HD * max_pos_ * sizeof(int8_t)),
          gks((size_t) 8 * max_pos_ * sizeof(float)), gvs((size_t) 8 * max_pos_ * sizeof(float)),
          ids((size_t) max_pos_ * sizeof(int)),
          max_pos(max_pos_) {}
};

// Upload q, the f16 caches and one group size's int8 caches; append the last position through the
// kernel and verify the written codes and scales against the host quantization (bit for bit).
template <int GROUP>
void prepare(cache_dev & d, case_data & c, int n_pos) {
    constexpr int NG = HD / GROUP;
    const int last = n_pos - 1;
    const size_t q_bytes = (size_t) HEADS * HD * sizeof(float);
    const size_t f16_bytes = c.kcf.size() * sizeof(uint16_t);
    const size_t c_bytes = (size_t) HD * d.max_pos * sizeof(int8_t);
    const size_t s_bytes = (size_t) NG * d.max_pos * sizeof(float);

    check_cuda(cudaMemcpy(d.q.p, c.q.data(), q_bytes, cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(d.kcf.p, c.kcf.data(), f16_bytes, cudaMemcpyHostToDevice), "H2D kc f16");
    check_cuda(cudaMemcpy(d.vcf.p, c.vcf.data(), f16_bytes, cudaMemcpyHostToDevice), "H2D vc f16");
    check_cuda(cudaMemcpy(d.knew.p, c.k.data() + (size_t) last * HD, HD * sizeof(float), cudaMemcpyHostToDevice),
               "H2D k new");
    check_cuda(cudaMemcpy(d.vnew.p, c.v.data() + (size_t) last * HD, HD * sizeof(float), cudaMemcpyHostToDevice),
               "H2D v new");

    host_quantize<GROUP>(c.k, n_pos, d.max_pos, c.kc8, c.ks8);
    host_quantize<GROUP>(c.v, n_pos, d.max_pos, c.vc8, c.vs8);
    std::vector<int8_t> kch = c.kc8, vch = c.vc8;
    std::vector<float> ksh = c.ks8, vsh = c.vs8;

    check_cuda(cudaMemcpy(d.kc8.p, c.kc8.data(), c_bytes, cudaMemcpyHostToDevice), "H2D kc8");
    check_cuda(cudaMemcpy(d.vc8.p, c.vc8.data(), c_bytes, cudaMemcpyHostToDevice), "H2D vc8");
    check_cuda(cudaMemcpy(d.ks8.p, c.ks8.data(), s_bytes, cudaMemcpyHostToDevice), "H2D ks8");
    check_cuda(cudaMemcpy(d.vs8.p, c.vs8.data(), s_bytes, cudaMemcpyHostToDevice), "H2D vs8");

    fnx::chonk_attn_int8_append<GROUP>((int8_t *) d.kc8.p, (int8_t *) d.vc8.p, (float *) d.ks8.p,
                                       (float *) d.vs8.p, (const float *) d.knew.p, (const float *) d.vnew.p,
                                       last, d.max_pos);
    check_cuda(cudaGetLastError(), "append int8 launch");
    check_cuda(cudaDeviceSynchronize(), "append int8 sync");
    check_cuda(cudaMemcpy(c.kc8.data(), d.kc8.p, c_bytes, cudaMemcpyDeviceToHost), "D2H kc8");
    check_cuda(cudaMemcpy(c.vc8.data(), d.vc8.p, c_bytes, cudaMemcpyDeviceToHost), "D2H vc8");
    check_cuda(cudaMemcpy(c.ks8.data(), d.ks8.p, s_bytes, cudaMemcpyDeviceToHost), "D2H ks8");
    check_cuda(cudaMemcpy(c.vs8.data(), d.vs8.p, s_bytes, cudaMemcpyDeviceToHost), "D2H vs8");

    int bad_code = 0, bad_scale = 0;
    for (int i = 0; i < HD; ++i) {
        if (c.kc8[(size_t) i * d.max_pos + last] != kch[(size_t) i * d.max_pos + last]) ++bad_code;
        if (c.vc8[(size_t) i * d.max_pos + last] != vch[(size_t) i * d.max_pos + last]) ++bad_code;
    }
    for (int g = 0; g < NG; ++g) {
        if (c.ks8[(size_t) g * d.max_pos + last] != ksh[(size_t) g * d.max_pos + last]) ++bad_scale;
        if (c.vs8[(size_t) g * d.max_pos + last] != vsh[(size_t) g * d.max_pos + last]) ++bad_scale;
    }
    if (bad_code || bad_scale) {
        char msg[192];
        std::snprintf(msg, sizeof(msg), "int8 append (group %d) position %d: %d codes, %d scales differ from host",
                      GROUP, last, bad_code, bad_scale);
        fail(msg);
    }
}

void run_f16(cache_dev & d, int pos, int n_pos, std::vector<float> & out) {
    const size_t q_bytes = (size_t) HEADS * HD * sizeof(float);
    fnx::chonk_attn((const float *) d.q.p, (const __half *) d.kcf.p, (const __half *) d.vcf.p, pos, n_pos, d.max_pos,
                    1, (float *) d.out16.p);
    check_cuda(cudaGetLastError(), "f16 attn launch");
    check_cuda(cudaDeviceSynchronize(), "f16 attn sync");
    out.resize((size_t) HEADS * HD);
    check_cuda(cudaMemcpy(out.data(), d.out16.p, q_bytes, cudaMemcpyDeviceToHost), "D2H f16 out");
}

template <int GROUP>
void run_int8(cache_dev & d, int pos, int n_pos, std::vector<float> & out) {
    const size_t q_bytes = (size_t) HEADS * HD * sizeof(float);
    fnx::chonk_attn_int8<GROUP>((const float *) d.q.p, (const int8_t *) d.kc8.p, (const int8_t *) d.vc8.p,
                                (const float *) d.ks8.p, (const float *) d.vs8.p, pos, n_pos, d.max_pos, 1,
                                (float *) d.out8.p);
    check_cuda(cudaGetLastError(), "int8 attn launch");
    check_cuda(cudaDeviceSynchronize(), "int8 attn sync");
    out.resize((size_t) HEADS * HD);
    check_cuda(cudaMemcpy(out.data(), d.out8.p, q_bytes, cudaMemcpyDeviceToHost), "D2H int8 out");
}

double max_abs_diff(const std::vector<float> & a, const std::vector<double> & b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs((double) a[i] - b[i]));
    return worst;
}

double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs((double) a[i] - (double) b[i]));
    return worst;
}

void report(const char * what, int n_pos, int group, double ref_err, double f16_err, bool enforce_f16) {
    std::printf("%-44s %4d  group %3d: kernel vs ref %.2e, vs f16 path %.2e\n", what, n_pos, group, ref_err, f16_err);
    if (ref_err > TOL_REF) {
        char msg[224];
        std::snprintf(msg, sizeof(msg), "%s (group %d): kernel vs reference %.2e > %.0e", what, group, ref_err, TOL_REF);
        fail(msg);
    }
    if (enforce_f16 && f16_err > TOL_F16) {
        char msg[224];
        std::snprintf(msg, sizeof(msg), "%s (group %d): int8 vs f16 path %.2e > %.0e", what, group, f16_err, TOL_F16);
        fail(msg);
    }
}

// Full comparison for one case: f16 path, then each int8 group size against both the double reference
// and the f16 path.
void run_case(cache_dev & d, const char * what, int n_pos, int mode, float qs, float ks, float vs, bool enforce_f16) {
    const int pos = n_pos - 1;
    case_data c;
    make_case(c, n_pos, d.max_pos, mode, qs, ks, vs);

    // prepare() uploads q and the f16 caches too, so run it before either path.
    std::vector<float> out16;
    prepare<G32>(d, c, n_pos);
    run_f16(d, pos, n_pos, out16);

    {
        std::vector<float> got;
        run_int8<G32>(d, pos, n_pos, got);
        std::vector<double> want;
        ref_attn_int8<G32>(c.q, 1, c.kc8, c.vc8, c.ks8, c.vs8, d.max_pos, pos, n_pos, want);
        report(what, n_pos, G32, max_abs_diff(got, want), max_abs_diff(got, out16), enforce_f16);
    }
    {
        prepare<G256>(d, c, n_pos);
        std::vector<float> got;
        run_int8<G256>(d, pos, n_pos, got);
        std::vector<double> want;
        ref_attn_int8<G256>(c.q, 1, c.kc8, c.vc8, c.ks8, c.vs8, d.max_pos, pos, n_pos, want);
        report(what, n_pos, G256, max_abs_diff(got, want), max_abs_diff(got, out16), enforce_f16);
    }
}

// The gather + selected path: an identity gather of 2048 positions must reproduce the causal output
// bit for bit, since the compact [dim][n] layout is the causal [dim][max_pos] layout when n == max_pos.
void selected_case(cache_dev & d, int n_pos) {
    case_data c;
    make_case(c, n_pos, d.max_pos, 0, 1.0f, 1.0f, 1.0f);
    prepare<G32>(d, c, n_pos);

    std::vector<int> ids(n_pos);
    for (int i = 0; i < n_pos; ++i) ids[i] = i;
    check_cuda(cudaMemcpy(d.ids.p, ids.data(), (size_t) n_pos * sizeof(int), cudaMemcpyHostToDevice), "H2D ids");

    fnx::chonk_attn_int8_gather<G32>((const int8_t *) d.kc8.p, (const int8_t *) d.vc8.p, (const float *) d.ks8.p,
                                     (const float *) d.vs8.p, d.max_pos, (const int *) d.ids.p, n_pos,
                                     (int8_t *) d.gk8.p, (int8_t *) d.gv8.p, (float *) d.gks.p, (float *) d.gvs.p);
    fnx::chonk_attn_int8_selected<G32>((const float *) d.q.p, (const int8_t *) d.gk8.p, (const int8_t *) d.gv8.p,
                                       (const float *) d.gks.p, (const float *) d.gvs.p, n_pos,
                                       (float *) d.out8.p);
    check_cuda(cudaGetLastError(), "selected launch");
    check_cuda(cudaDeviceSynchronize(), "selected sync");

    std::vector<float> sel((size_t) HEADS * HD), causal;
    const size_t q_bytes = sel.size() * sizeof(float);
    check_cuda(cudaMemcpy(sel.data(), d.out8.p, q_bytes, cudaMemcpyDeviceToHost), "D2H selected");
    run_int8<G32>(d, n_pos - 1, n_pos, causal);
    const double diff = max_abs_diff(sel, causal);
    std::printf("selected + gather over %d positions vs causal: max abs %.2e%s\n", n_pos, diff,
                diff <= 1e-6 ? "" : "  (expected 0: identical layout)");
    if (diff > 1e-6) fail("selected path differs from the causal path");
}

// ---- timing -------------------------------------------------------------------------------------

void bench(cache_dev & d, int n_pos) {
    case_data c;
    make_case(c, n_pos, d.max_pos, 0, 1.0f, 1.0f, 1.0f);
    prepare<G32>(d, c, n_pos);  // valid group-32 cache; group 256 reads the same allocations (timing only)

    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "event create");
    check_cuda(cudaEventCreate(&b), "event create");
    const int pos = n_pos - 1, rounds = 40;
    float best[3] = {1e30f, 1e30f, 1e30f};
    for (int r = 0; r < rounds + 3; ++r) {
        for (int v = 0; v < 3; ++v) {
            check_cuda(cudaEventRecord(a), "event a");
            if (v == 0) {
                fnx::chonk_attn((const float *) d.q.p, (const __half *) d.kcf.p, (const __half *) d.vcf.p, pos, n_pos,
                                d.max_pos, 1, (float *) d.out16.p);
            } else if (v == 1) {
                fnx::chonk_attn_int8<G32>((const float *) d.q.p, (const int8_t *) d.kc8.p,
                                          (const int8_t *) d.vc8.p, (const float *) d.ks8.p,
                                          (const float *) d.vs8.p, pos, n_pos, d.max_pos, 1, (float *) d.out8.p);
            } else {
                fnx::chonk_attn_int8<G256>((const float *) d.q.p, (const int8_t *) d.kc8.p,
                                           (const int8_t *) d.vc8.p, (const float *) d.ks8.p,
                                           (const float *) d.vs8.p, pos, n_pos, d.max_pos, 1, (float *) d.out8.p);
            }
            check_cuda(cudaEventRecord(b), "event b");
            check_cuda(cudaEventSynchronize(b), "event sync");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
            if (r >= 3) best[v] = std::min(best[v], ms);
        }
    }
    check_cuda(cudaEventDestroy(a), "event destroy");
    check_cuda(cudaEventDestroy(b), "event destroy");

    // Traffic each launch asks of the cache: 16 blocks, each sweeping the whole context.
    const double f16_bpt = fnx::chonk_attn_f16_bytes_per_token();
    const double g32_bpt = fnx::chonk_attn_int8_bytes_per_token<G32>();
    const double g256_bpt = fnx::chonk_attn_int8_bytes_per_token<G256>();
    const double sweep = 16.0 * (double) n_pos;
    std::printf("bench %d positions, 1 token, min of %d interleaved rounds:\n", n_pos, rounds);
    std::printf("  f16          %.3f ms  (%6.1f GB/s over %.2f MiB/step)\n", best[0], sweep * f16_bpt / best[0] / 1e6,
                sweep * f16_bpt / 1048576.0);
    std::printf("  int8 g32     %.3f ms  (%6.1f GB/s over %.2f MiB/step)  %.2fx vs f16\n", best[1],
                sweep * g32_bpt / best[1] / 1e6, sweep * g32_bpt / 1048576.0, best[0] / best[1]);
    std::printf("  int8 g256    %.3f ms  (%6.1f GB/s over %.2f MiB/step)  %.2fx vs f16\n", best[2],
                sweep * g256_bpt / best[2] / 1e6, sweep * g256_bpt / 1048576.0, best[0] / best[2]);
}

void bytes_report() {
    const double f16 = fnx::chonk_attn_f16_bytes_per_token();
    const double g32 = fnx::chonk_attn_int8_bytes_per_token<G32>();
    const double g256 = fnx::chonk_attn_int8_bytes_per_token<G256>();
    std::printf("bytes per token (K and V): f16 %.0f, int8 group32 %.0f (%.2f%% saved), group256 %.0f (%.2f%% saved)\n",
                f16, g32, 100.0 * (1.0 - g32 / f16), g256, 100.0 * (1.0 - g256 / f16));
    for (int n : {2048, 262144}) {
        std::printf("  %6d positions: f16 %.2f MiB, int8 g32 %.2f MiB (saved %.2f MiB), g256 %.2f MiB "
                    "(saved %.2f MiB)\n",
                    n, (double) n * f16 / 1048576.0, (double) n * g32 / 1048576.0,
                    (double) n * (f16 - g32) / 1048576.0, (double) n * g256 / 1048576.0,
                    (double) n * (f16 - g256) / 1048576.0);
    }
}

}  // namespace

int main() {
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "get device");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "device props");
    std::printf("device %d: %s, %.0f GB/s peak HBM\n", dev, prop.name,
                2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8.0) / 1e6);
    std::printf("int8 groups: %d (group 32), %d (group 256); f16 tolerance %.0e\n\n",
                fnx::chonk_attn_int8_groups<G32>(), fnx::chonk_attn_int8_groups<G256>(), TOL_F16);

    cache_dev d(MAXPOS);

    run_case(d, "random scores", 2048, 0, 1.0f, 1.0f, 1.0f, true);
    run_case(d, "random scores, small context", 8, 0, 1.0f, 1.0f, 1.0f, false);
    run_case(d, "large logits", 2048, 2, 2.0f, 2.0f, 1.0f, false);
    run_case(d, "all-equal scores", 2048, 1, 0.75f, -1.25f, 1.0f, false);

    selected_case(d, MAXPOS);
    bytes_report();
    bench(d, MAXPOS);

    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
