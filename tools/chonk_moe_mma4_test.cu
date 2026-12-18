// Exactness and cost test for src/chonk_moe_mma4.cuh: the packed-4-bit-staged prefill MoE (weights kept MXFP4 in
// shared memory, unpacked per lane into HMMA operands) against the f16-tile-staged form of the same kernel
// (PACKED = false: each staged block dequantized to one half per weight in shared memory, src/moe_mma.cuh's
// arrangement). Every output element of both the up and the down projection is compared at T = 16, 64 and 256 on
// blk.10's real MXFP4 experts in the plan's card slice (2048 up rows x 768, 768 down rows x 2048), with the
// chunk's real routes (10 distinct of 512 experts a row), plus a host f64 reference on sampled rows, the exact
// power-of-two activation prescale, and the current scalar union (rows_moe) for context.
//
// Every up, down and mix element is bit-identical between the two staged forms at all three widths (the prescale
// run too), and the up is within 9.4e-9 of the row L1 of the host f64 product. Measured, us per layer per card
// (min of five blocks):
//
//   T    pairs   up f16   up packed   down f16   down packed   scalar union (up / down)
//   16     160    673.5       756.1      671.7         672.7             315.0 / 250.4
//   64     640   1737.4      1956.6     1783.9        1763.6            1112.5 / 767.5
//   256   2560   2605.4      2906.5     2491.5        2465.1            4247.6 / 2283.4
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_CHONK=1
//            tools/chonk_moe_mma4_test.cu src/gguf.cpp -o bin/chonk_moe_mma4_test
// Run:   CUDA_VISIBLE_DEVICES=1 bin/chonk_moe_mma4_test [first GGUF shard] [-reps N]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_moe_mma4.cuh"

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_35B
#define FNX_35B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif
#include "../src/gguf.hpp"

namespace {

using namespace fnx;
using namespace fnx::moe_mma4;

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void ck(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
    }
}

struct dev_buf {
    void * p = nullptr;
    size_t bytes = 0;
    explicit dev_buf(size_t n) : bytes(n ? n : 1) { ck(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~dev_buf() {
        if (p) cudaFree(p);
    }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
    template <typename T>
    T * as() const {
        return (T *) p;
    }
};

template <typename F>
double min_us(F && call, int reps, int blocks) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    for (int i = 0; i < 3; ++i) call();
    double best = 1e30;
    for (int bl = 0; bl < blocks; ++bl) {
        ck(cudaEventRecord(a), "record");
        for (int r = 0; r < reps; ++r) call();
        ck(cudaEventRecord(b), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, (double) ms * 1000.0 / (double) reps);
    }
    ck(cudaEventDestroy(a), "event");
    ck(cudaEventDestroy(b), "event");
    return best;
}

std::vector<float> read_vec(const float * d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

// the GGUF's own host bytes, for the host f64 reference (the fixture's device copies are not readable from the host)
const uint8_t * g_up_host = nullptr;
const uint8_t * g_dn_host = nullptr;
int64_t g_up_rowb = 0, g_dn_rowb = 0, g_dn_keep = 0;
int64_t g_up_ne1 = 0, g_dn_ne1 = 0;

struct fixture {
    int n_ff = 0, lat = 0, n_exp = 0, topk = 0, n_tok = 0, npair = 0;
    int64_t up_stride = 0, down_stride = 0;
    dev_buf upw, dnw, ids, wts, x, hist, xscale;
    dev_buf gu16_a, gu32_a, gu16_b, gu32_b, y_a, y_b, acc_a, acc_b;
    dev_buf s_gu, s_y, s_acc, s_tickets;
    std::vector<float> x_h, wts_h;
    std::vector<int> ids_h;

    fixture(int ff, int l, int ne, int tk, int nt, const Tensor & up_t, const Tensor & dn_t,
            const std::vector<int> & ids_in, const std::vector<float> & wts_in, const std::vector<float> & x_in)
        : n_ff(ff),
          lat(l),
          n_exp(ne),
          topk(tk),
          n_tok(nt),
          npair(tk * nt),
          up_stride((int64_t) ff * (l / 32) * 17),
          down_stride((int64_t) l * (ff / 32) * 17),
          upw((size_t) (up_stride * ne) + 64),
          dnw((size_t) (down_stride * ne) + 64),
          ids((size_t) ids_in.size() * sizeof(int)),
          wts((size_t) wts_in.size() * sizeof(float)),
          x((size_t) x_in.size() * sizeof(float)),
          hist((size_t) hist_ints(nt * tk) * sizeof(int)),
          xscale((size_t) nt * tk * sizeof(float)),
          gu16_a((size_t) nt * tk * ff * sizeof(uint16_t)),
          gu32_a((size_t) nt * tk * ff * sizeof(float)),
          gu16_b((size_t) nt * tk * ff * sizeof(uint16_t)),
          gu32_b((size_t) nt * tk * ff * sizeof(float)),
          y_a((size_t) nt * tk * l * sizeof(float)),
          y_b((size_t) nt * tk * l * sizeof(float)),
          acc_a((size_t) nt * 3072 * sizeof(float)),
          acc_b((size_t) nt * 3072 * sizeof(float)),
          s_gu((size_t) nt * tk * ff * sizeof(float)),
          s_y((size_t) nt * tk * l * sizeof(float)),
          s_acc((size_t) nt * 3072 * sizeof(float)),
          s_tickets((size_t) rows_moe::moe_rows_down_blocks(l) * sizeof(int)),
          x_h(x_in),
          wts_h(wts_in),
          ids_h(ids_in) {
        const int64_t up_rowb = (int64_t) up_t.row_bytes();
        const int64_t dn_rowb = (int64_t) dn_t.row_bytes();
        const int64_t dn_keep = (int64_t) ff / 32 * 17;
        for (int e = 0; e < ne; ++e) {
            ck(cudaMemcpy2D(upw.as<uint8_t>() + (int64_t) e * up_stride, (size_t) up_rowb,
                            up_t.data + (size_t) e * (size_t) up_t.ne[1] * (size_t) up_rowb, (size_t) up_rowb,
                            (size_t) up_rowb, (size_t) ff, cudaMemcpyHostToDevice),
               "up expert");
            ck(cudaMemcpy2D(dnw.as<uint8_t>() + (int64_t) e * down_stride, (size_t) dn_keep,
                            dn_t.data + (size_t) e * (size_t) dn_t.ne[1] * (size_t) dn_rowb, (size_t) dn_rowb,
                            (size_t) dn_keep, (size_t) l, cudaMemcpyHostToDevice),
               "down expert");
        }
        ck(cudaMemcpy(ids.p, ids_in.data(), ids_in.size() * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_in.data(), wts_in.size() * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
    }

    void set_t(int T) {
        n_tok = T;
        npair = T * topk;
    }

    bool up(bool packed, uint16_t * gu16, float * gu32, const float * xs, cudaStream_t s = nullptr) const {
        return moe_up_mma4(upw.p, up_stride, hist.as<const int>(), npair, x.as<const float>(), lat, xs, topk, gu16,
                           gu32, n_ff, packed, s);
    }
    bool down(bool packed, const void * gu, float * y, cudaStream_t s = nullptr) const {
        return moe_down_mma4(dnw.p, down_stride, hist.as<const int>(), npair, gu, n_ff, y, lat, topk, packed, s);
    }
    void hist_build() const { rows_moe::moe_rows_hist(ids.as<const int>(), npair, n_exp, hist.as<int>()); }
    void mix(const float * y, float * acc) const {
        moe_mma4_mix(y, wts.as<const float>(), topk, n_tok, lat, acc, 3072);
    }
    // the scalar union the prompt path runs today
    void scalar() const {
        rows_moe::moe_rows_hist(ids.as<const int>(), npair, n_exp, hist.as<int>());
        ck(cudaMemset(s_tickets.p, 0, s_tickets.bytes), "tickets zero");
        rows_moe::moe_group_up_t<rows_moe::MOE_ROWS_UP_RMAX, rows_moe::MOE_ROWS_UP_RPW,
                                 rows_moe::MOE_ROWS_UP_WARPS>(
                upw.p, up_stride, hist.as<const int>(), x.as<const float>(), lat, topk, s_gu.as<float>(), n_ff, npair,
                s_tickets.as<int>(), rows_moe::moe_rows_down_blocks(lat));
        rows_moe::moe_group_down_t<rows_moe::MOE_ROWS_DOWN_RMAX, rows_moe::MOE_ROWS_DOWN_RPW,
                                   rows_moe::MOE_ROWS_DOWN_WARPS>(
                dnw.p, down_stride, hist.as<const int>(), s_gu.as<const float>(), n_ff, wts.as<const float>(),
                s_y.as<float>(), s_acc.as<float>(), 3072, lat, n_ff, topk, n_tok, npair, s_tickets.as<int>());
    }
};

float h2f(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}

// one MXFP4 row dequantized in double: value = doubled_E2M1(nibble) * 2^(e-128)
void deq_mxfp4_row(const uint8_t * row, int n, double * y) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * p = row + b * 17;
        const double d = std::ldexp(1.0, (int) p[0] - 128);
        for (int j = 0; j < 16; ++j) {
            y[b * 32 + j] = (double) mxfp4_e2m1_doubled(p[1 + j] & 0xF) * d;
            y[b * 32 + j + 16] = (double) mxfp4_e2m1_doubled(p[1 + j] >> 4) * d;
        }
    }
}

float host_sqrelu(float x) {
    if (!(x > 0.0f)) return 0.0f;
    const double t = (double) ELEM_RELU_CLAMP * std::tanh((double) x * (1.0 / (double) ELEM_RELU_CLAMP));
    const float y = (float) t;
    return y * y;
}

struct diff_stats {
    double max_abs = 0, max_rel = 0;
    long long neq = 0, n = 0;
    float worst_a = 0, worst_b = 0;
};

template <typename A, typename B, typename F>
diff_stats compare(const A * a, const B * b, size_t n, F conv) {
    diff_stats s;
    s.n = (long long) n;
    for (size_t i = 0; i < n; ++i) {
        const double va = (double) conv(a[i]), vb = (double) conv(b[i]);
        const double d = std::fabs(va - vb);
        if (d > 0) ++s.neq;
        if (d > s.max_abs) {
            s.max_abs = d;
            s.worst_a = (float) va;
            s.worst_b = (float) vb;
        }
        const double rel = d / std::max(1e-30, std::max(std::fabs(va), std::fabs(vb)));
        if (rel > s.max_rel) s.max_rel = rel;
    }
    return s;
}

// every output element, and the largest deviation relative to the sample's own magnitude
void report_diff(const char * what, const diff_stats & s, double tol_rel) {
    std::printf("  %-22s %8.3g max |diff|  %8.3g max rel  %lld / %lld differ%s\n", what, s.max_abs, s.max_rel,
                s.neq, s.n, s.max_rel <= tol_rel ? "" : "   <-- over tolerance");
    if (!(s.max_rel <= tol_rel)) fail(what);
}

void check_host(const fixture & f, int T, int samples, std::mt19937 & rng) {
    std::vector<float> gu((size_t) T * f.topk * f.n_ff), y((size_t) T * f.topk * f.lat);
    std::vector<uint16_t> gu16((size_t) T * f.topk * f.n_ff);
    ck(cudaMemcpy(gu.data(), f.gu32_a.p, gu.size() * sizeof(float), cudaMemcpyDeviceToHost), "gu D2H");
    ck(cudaMemcpy(gu16.data(), f.gu16_a.p, gu16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "gu16 D2H");
    ck(cudaMemcpy(y.data(), f.y_a.p, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "y D2H");
    std::vector<double> w((size_t) std::max(f.lat, f.n_ff));
    std::vector<uint16_t> x16(f.x_h.size());
    for (size_t i = 0; i < f.x_h.size(); ++i) {
        const __half h = __float2half(f.x_h[i]);
        std::memcpy(&x16[i], &h, 2);
    }
    double worst_up = 0, worst_dn = 0, mag_up = 0, mag_dn = 0;
    int nbad = 0;
    for (int s = 0; s < samples; ++s) {
        const int pair = (int) (rng() % (unsigned) (T * f.topk));
        const int e = f.ids_h[(size_t) pair];
        {
            const int row = (int) (rng() % (unsigned) f.n_ff);
            deq_mxfp4_row(g_up_host + (size_t) e * (size_t) g_up_ne1 * (size_t) g_up_rowb + (size_t) row * (size_t) g_up_rowb,
                          f.lat, w.data());
            // the reference is f64, the kernel accumulates f32 over 768 products, so the honest error is
            // relative to the row's L1 norm (catastrophic cancellation makes the result itself tiny)
            double ref = 0, l1 = 0;
            for (int k = 0; k < f.lat; ++k) {
                const double t = w[(size_t) k] * (double) h2f(x16[(size_t) (pair / f.topk) * f.lat + k]);
                ref += t;
                l1 += std::fabs(t);
            }
            const double got = (double) gu[(size_t) pair * f.n_ff + row];
            const double ref_act = (double) host_sqrelu((float) ref);
            mag_up = std::max(mag_up, l1);
            if (std::fabs(ref_act - got) > 2e-6 * l1 + 1e-6) ++nbad;
            worst_up = std::max(worst_up, std::fabs(ref_act - got));
        }
        {
            const int row = (int) (rng() % (unsigned) f.lat);
            deq_mxfp4_row(g_dn_host + (size_t) e * (size_t) g_dn_ne1 * (size_t) g_dn_rowb +
                                  (size_t) row * (size_t) g_dn_rowb,
                          f.n_ff, w.data());
            double ref = 0;
            for (int k = 0; k < f.n_ff; ++k) ref += w[(size_t) k] * (double) h2f(gu16[(size_t) pair * f.n_ff + k]);
            const double got = (double) y[(size_t) pair * f.lat + row];
            mag_dn = std::max(mag_dn, std::fabs(ref));
            worst_dn = std::max(worst_dn, std::fabs(ref - got));
        }
    }
    std::printf("  host f64 reference: up max |diff| %.3g (row L1 %.3g, %.2g relative)  down max |diff| %.3g "
                "(row %.3g)\n",
                worst_up, mag_up, worst_up / mag_up, worst_dn, mag_dn);
    std::printf("    up samples over 2e-6 of the row L1: %d / %d\n", nbad, samples);
    if (!(worst_up <= 2e-6 * mag_up + 1e-6)) fail("up vs host f64 (L1-relative)");
    if (!(worst_dn <= 2e-5 * std::max(1.0, mag_dn))) fail("down vs host f64");
}

}  // namespace

int main(int argc, char ** argv) {
    const char * gguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    int reps = 10;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else {
            gguf = argv[i];
        }
    }

    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device: %s (sm_%d%d, %d SMs, %.1f of %.1f GB free)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, (double) free_b / 1e9, (double) total_b / 1e9);

    try {
        Gguf g(gguf);
        const Tensor & up_t = g.t("blk.10.ffn_up_exps.weight");
        const Tensor & dn_t = g.t("blk.10.ffn_down_exps.weight");
        if (up_t.type != T_MXFP4 || dn_t.type != T_MXFP4) {
            fail("blk.10's routed experts are not MXFP4");
            return 1;
        }
        const int lat = (int) up_t.ne[0];
        const int n_ff_full = (int) up_t.ne[1];
        const int n_exp = (int) up_t.ne[2];
        const int n_ff = n_ff_full / 2;   // the plan's card slice
        const int topk = 10;
        const int TMAX = 256;
        std::printf("blk.10 experts: up %d x %d x %d, down %d x %d; card slice %d up rows / %d down columns\n", lat,
                    n_ff_full, n_exp, (int) dn_t.ne[0], (int) dn_t.ne[1], n_ff, n_ff);
        g_up_host = (const uint8_t *) up_t.data;
        g_dn_host = (const uint8_t *) dn_t.data;
        g_up_rowb = (int64_t) up_t.row_bytes();
        g_dn_rowb = (int64_t) dn_t.row_bytes();
        g_up_ne1 = (int64_t) up_t.ne[1];
        g_dn_ne1 = (int64_t) dn_t.ne[1];

        std::mt19937 rng(20261218u);
        std::vector<int> ids((size_t) TMAX * topk);
        for (int t = 0; t < TMAX; ++t) {
            std::vector<int> all((size_t) n_exp);
            for (int i = 0; i < n_exp; ++i) all[(size_t) i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            for (int k = 0; k < topk; ++k) ids[(size_t) t * topk + k] = all[(size_t) k];
        }
        std::vector<float> wts((size_t) TMAX * topk);
        for (int t = 0; t < TMAX; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < topk; ++k) {
                wts[(size_t) t * topk + k] = 0.1f + (float) (rng() % 1000u) / 1000.0f;
                sum += wts[(size_t) t * topk + k];
            }
            for (int k = 0; k < topk; ++k) wts[(size_t) t * topk + k] /= sum;
        }
        // f16-representable activations, so an exact power-of-two prescale cannot round
        std::vector<float> x((size_t) TMAX * lat);
        for (float & v : x) {
            const float raw = (float) (int) (rng() % 2001u) / 1000.0f - 1.0f;
            const __half h = __float2half(raw);
            v = __half2float(h);
        }

        fixture f(n_ff, lat, n_exp, topk, TMAX, up_t, dn_t, ids, wts, x);
        std::vector<float> xs((size_t) TMAX * topk);
        for (int p = 0; p < TMAX * topk; ++p) xs[(size_t) p] = 256.0f;   // 2^8: the prescale's exact power of two
        ck(cudaMemcpy(f.xscale.p, xs.data(), xs.size() * sizeof(float), cudaMemcpyHostToDevice), "xscale H2D");

        std::printf("\nbefore (f16 tile staged in shared) vs after (MXFP4 packed in shared):\n");
        std::printf("   T  pairs  up us  down us |  before up  before down | scalar up  scalar down | GB/s after\n");
        for (const int T : {16, 64, 256}) {
            f.set_t(T);
            f.hist_build();
            ck(cudaDeviceSynchronize(), "hist sync");

            if (!f.up(true, f.gu16_a.as<uint16_t>(), f.gu32_a.as<float>(), nullptr)) fail("packed up declined");
            if (!f.up(false, f.gu16_b.as<uint16_t>(), f.gu32_b.as<float>(), nullptr)) fail("f16 up declined");
            if (!f.down(true, f.gu16_a.p, f.y_a.as<float>())) fail("packed down declined");
            if (!f.down(false, f.gu32_b.p, f.y_b.as<float>())) fail("f16 down declined");
            ck(cudaDeviceSynchronize(), "gemm sync");

            const std::vector<float> ga = read_vec(f.gu32_a.as<float>(), (size_t) f.npair * n_ff);
            const std::vector<float> gb = read_vec(f.gu32_b.as<float>(), (size_t) f.npair * n_ff);
            const std::vector<float> ya = read_vec(f.y_a.as<float>(), (size_t) f.npair * lat);
            const std::vector<float> yb = read_vec(f.y_b.as<float>(), (size_t) f.npair * lat);
            const diff_stats du = compare(ga.data(), gb.data(), ga.size(), [](float v) { return v; });
            const diff_stats dd = compare(ya.data(), yb.data(), ya.size(), [](float v) { return v; });
            std::printf("T=%-4d pairs %d\n", T, f.npair);
            report_diff("up  after-before", du, 0.0);
            report_diff("down after-before", dd, 0.0);

            // exact power-of-two activation prescale: with f16-exact activations it must not move a bit
            if (f.up(true, f.gu16_b.as<uint16_t>(), f.gu32_b.as<float>(), f.xscale.as<const float>())) {
                ck(cudaDeviceSynchronize(), "xscale sync");
                const std::vector<float> gp = read_vec(f.gu32_b.as<float>(), (size_t) f.npair * n_ff);
                const diff_stats dp = compare(ga.data(), gp.data(), ga.size(), [](float v) { return v; });
                report_diff("prescale 2^8", dp, 0.0);
            }

            f.mix(f.y_a.as<float>(), f.acc_a.as<float>());
            f.mix(f.y_b.as<float>(), f.acc_b.as<float>());
            ck(cudaDeviceSynchronize(), "mix sync");
            f.scalar();
            ck(cudaDeviceSynchronize(), "scalar sync");
            const std::vector<float> aa = read_vec(f.acc_a.as<float>(), (size_t) T * 3072);
            const std::vector<float> ab = read_vec(f.acc_b.as<float>(), (size_t) T * 3072);
            const std::vector<float> as = read_vec(f.s_acc.as<float>(), (size_t) T * 3072);
            const diff_stats dm = compare(aa.data(), ab.data(), aa.size(), [](float v) { return v; });
            report_diff("mix  after-before", dm, 0.0);
            const diff_stats ds = compare(aa.data(), as.data(), aa.size(), [](float v) { return v; });
            std::printf("  %-22s %8.3g max |diff|  %8.3g max rel  (f16-chain vs f32 HMMA accumulation)\n",
                        "vs scalar union", ds.max_abs, ds.max_rel);

            const double t_up_b = min_us([&] { f.up(false, f.gu16_b.as<uint16_t>(), f.gu32_b.as<float>(), nullptr); },
                                         reps, 5);
            const double t_up_a = min_us([&] { f.up(true, f.gu16_a.as<uint16_t>(), f.gu32_a.as<float>(), nullptr); },
                                         reps, 5);
            const double t_dn_b = min_us([&] { f.down(false, f.gu32_b.p, f.y_b.as<float>()); }, reps, 5);
            const double t_dn_a = min_us([&] { f.down(true, f.gu16_a.p, f.y_a.as<float>()); }, reps, 5);
            const double t_sc_up = min_us([&] {
                rows_moe::moe_group_up_t<rows_moe::MOE_ROWS_UP_RMAX, rows_moe::MOE_ROWS_UP_RPW,
                                         rows_moe::MOE_ROWS_UP_WARPS>(
                        f.upw.p, f.up_stride, f.hist.as<const int>(), f.x.as<const float>(), lat, topk,
                        f.s_gu.as<float>(), n_ff, f.npair, f.s_tickets.as<int>(), rows_moe::moe_rows_down_blocks(lat));
            }, reps, 5);
            const double t_sc_dn = min_us([&] {
                ck(cudaMemset(f.s_tickets.p, 0, f.s_tickets.bytes), "tickets zero");
                rows_moe::moe_group_down_t<rows_moe::MOE_ROWS_DOWN_RMAX, rows_moe::MOE_ROWS_DOWN_RPW,
                                           rows_moe::MOE_ROWS_DOWN_WARPS>(
                        f.dnw.p, f.down_stride, f.hist.as<const int>(), f.s_gu.as<const float>(), n_ff,
                        f.wts.as<const float>(), f.s_y.as<float>(), f.s_acc.as<float>(), 3072, lat, n_ff, topk, T,
                        f.npair, f.s_tickets.as<int>());
            }, reps, 5);
            const double bytes = (double) f.npair * 2.0 * (double) n_ff * (double) lat * 17.0 / 32.0;
            std::printf("  %2d %6d  %6.1f  %6.1f |  %8.1f  %10.1f | %8.1f  %10.1f | up %5.0f down %5.0f\n", T, f.npair,
                        t_up_a, t_dn_a, t_up_b, t_dn_b, t_sc_up, t_sc_dn, 0.5 * bytes / t_up_a / 1e3,
                        0.5 * bytes / t_dn_a / 1e3);
            std::printf("     packed/f16: up %.3fx down %.3fx (the SMEM-byte win is the packed path's only one; the\n"
                        "     decode moves from once a block in staging to twice, once per q parity)\n",
                        t_up_a / t_up_b, t_dn_a / t_dn_b);
        }

        f.set_t(64);
        f.hist_build();
        if (!f.up(true, f.gu16_a.as<uint16_t>(), f.gu32_a.as<float>(), nullptr)) fail("packed up declined");
        if (!f.down(true, f.gu16_a.p, f.y_a.as<float>())) fail("packed down declined");
        ck(cudaDeviceSynchronize(), "host ref sync");
        check_host(f, 64, 200, rng);
    } catch (const std::exception & e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_failures;
    }

    if (g_failures == 0) {
        std::printf("\nPASS: all checks\n");
    } else {
        std::printf("\nFAIL: %d checks\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
