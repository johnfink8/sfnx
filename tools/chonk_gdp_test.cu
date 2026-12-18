// CPU reference vs GPU for one NemoChonk mixer step: one group, one token, f32.
//
// The reference is a transcription of llama.cpp 80ca635's CPU op (ggml/src/ggml-cpu/ops.cpp
// ggml_compute_forward_gated_delta_net_one_chunk) plus ggml_ssm_conv, ggml_silu, build_gdn_l2_norm and the group output
// of src/models/nemochonk.cpp build_gdp. It writes the same GdpStepArgs outputs the kernel writes, so the two run on the
// same inputs and the same layout. Sums: the dots and the conv accumulate with fma in ascending order (ggml's vec_dot /
// vec_mad / ssm_conv), the norm sums in double (ggml's rms_norm). exp / log1p differ by 1-2 ulp between host and
// device; nothing else should.
//
// Build (no Makefile target):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src tools/chonk_gdp_test.cu -o /tmp/chonk_gdp_test
// Run on GPU 1:
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_gdp_test

#include "chonk_gdp.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace fnx::chonk;

#define CUDA_TRY(x)                                                                          \
    do {                                                                                     \
        const cudaError_t err_ = (x);                                                        \
        if (err_ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "%s: %s\n", cudaGetErrorName(err_), cudaGetErrorString(err_)); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// ---- the reference -------------------------------------------------------------------------------------------------

static void gdp_reference(const GdpStepArgs& args) {
    const GdpChannels& ch = args.ch;
    std::vector<float> q(kGdpS), k(kGdpR * kGdpS), v(kGdpR * kGdpV);
    std::vector<float> m(args.state_in, args.state_in + (std::size_t) kGdpS * kGdpS);

    // conv + silu over the group's channels, and the history the token leaves behind
    for (int e = 0; e < kGdpCh; ++e) {
        const int c = gdp_channel(ch, e);
        float acc = 0.0f;
        for (int t = 0; t < kGdpConv; ++t) {
            acc = std::fma(args.conv_win[(std::size_t) t * ch.ld + c], args.conv_w[(std::size_t) t * args.ldw + c], acc);
        }
        const float y = acc / (1.0f + std::exp(-acc));
        if (e < kGdpS) {
            q[e] = y;
        } else if (e < kGdpS + kGdpR * kGdpS) {
            k[e - kGdpS] = y;
        } else {
            v[e - kGdpS - kGdpR * kGdpS] = y;
        }
        if (args.mixed) {
            args.mixed[e] = y;
        }
        args.hist_out[(std::size_t) 0 * ch.ld + c] = args.conv_win[(std::size_t) 1 * ch.ld + c];
        args.hist_out[(std::size_t) 1 * ch.ld + c] = args.conv_win[(std::size_t) 2 * ch.ld + c];
        args.hist_out[(std::size_t) 2 * ch.ld + c] = args.conv_win[(std::size_t) 3 * ch.ld + c];
    }

    // q/k L2 norm: rms_norm with eps/n, then 1/sqrt(n) (build_gdn_l2_norm, n = 128)
    const float eps = kGdpL2Eps / (float) kGdpS;
    const float qk = gdp_inv_sqrt_s();
    {
        double ss = 0.0;
        for (int i = 0; i < kGdpS; ++i) {
            ss += (double) q[i] * q[i];
        }
        const float s = 1.0f / std::sqrt((float) (ss / kGdpS) + eps);
        for (int i = 0; i < kGdpS; ++i) {
            q[i] = (q[i] * s) * qk;
        }
    }
    for (int r = 0; r < kGdpR; ++r) {
        double ss = 0.0;
        for (int i = 0; i < kGdpS; ++i) {
            ss += (double) k[r * kGdpS + i] * k[r * kGdpS + i];
        }
        const float s = 1.0f / std::sqrt((float) (ss / kGdpS) + eps);
        for (int i = 0; i < kGdpS; ++i) {
            k[r * kGdpS + i] = (k[r * kGdpS + i] * s) * qk;
        }
    }

    // gates
    const float x = args.alpha + args.dt;
    const float g_log = (x > 20.0f ? x : std::log1p(std::exp(x))) * args.a;
    float beta[kGdpR];
    for (int r = 0; r < kGdpR; ++r) {
        beta[r] = 1.0f / (1.0f + std::exp(-args.beta[r]));
    }

    // the three updates, column j of the transposed state m[j*128 + i]
    const float g0 = std::exp(g_log);
    float o[kGdpV] = {};
    for (int r = 0; r < kGdpR; ++r) {
        const float g = r == 0 ? g0 : 1.0f;
        for (int j = 0; j < kGdpS; ++j) {
            float* col = m.data() + (std::size_t) j * kGdpS;
            for (int i = 0; i < kGdpS; ++i) {
                col[i] = col[i] * g;
            }
            float kv = 0.0f;
            for (int i = 0; i < kGdpS; ++i) {
                kv = std::fma(col[i], k[r * kGdpS + i], kv);
            }
            const float vj = j < kGdpV ? v[r * kGdpV + j] : 0.0f;
            const float delta = (vj - kv) * beta[r];
            for (int i = 0; i < kGdpS; ++i) {
                col[i] = std::fma(k[r * kGdpS + i], delta, col[i]);
            }
            if (r == kGdpR - 1 && j < kGdpV) {
                float acc = 0.0f;
                for (int i = 0; i < kGdpS; ++i) {
                    acc = std::fma(col[i], q[i], acc);
                }
                o[j] = acc * gdp_inv_sqrt_s();
            }
        }
    }
    for (std::size_t i = 0; i < (std::size_t) kGdpS * kGdpS; ++i) {
        args.state_out[i] = m[i];
    }

    // the group output: u = o * silu(z), rms_norm over the 64 with f_norm_rms_eps, then ssm_norm
    float u[kGdpV];
    for (int j = 0; j < kGdpV; ++j) {
        const float z = args.z[j];
        u[j] = o[j] * (z / (1.0f + std::exp(-z)));
    }
    double ss = 0.0;
    for (int j = 0; j < kGdpV; ++j) {
        ss += (double) u[j] * u[j];
    }
    const float s = 1.0f / std::sqrt((float) (ss / kGdpV) + args.eps_norm);
    for (int j = 0; j < kGdpV; ++j) {
        args.y[j] = (u[j] * s) * args.nw[j];
    }
}

// ---- the test ------------------------------------------------------------------------------------------------------

namespace {

struct Buffers {
    std::vector<float> win, cw, beta, s0, z, nw;
    std::vector<float> s_ref, y_ref, h_ref, mixed_ref;
    std::vector<float> s_gpu, y_gpu, h_gpu, mixed_gpu;
    GdpChannels ch;
    float g_alpha = 0, g_dt = 0, g_a = 0;
    float eps_norm = 1e-5f;

    Buffers()
        : win(kGdpConv * kGdpCh), cw(kGdpConv * kGdpCh), beta(kGdpR), s0((std::size_t) kGdpS * kGdpS),
          z(kGdpV), nw(kGdpV), s_ref(s0.size()), y_ref(kGdpV), h_ref((std::size_t) 3 * kGdpCh), mixed_ref(kGdpCh),
          s_gpu(s0.size()), y_gpu(kGdpV), h_gpu(h_ref.size()), mixed_gpu(kGdpCh) {
        // one group of H = 1: its channels are contiguous, but keep the graph's offsets and strides so the kernel's
        // channel mapping is the one 24 groups use
        ch.q = 0;
        ch.k = kGdpS;
        ch.k_step = kGdpS;
        ch.v = kGdpS + kGdpR * kGdpS;
        ch.v_step = kGdpV;
        ch.ld = kGdpCh;
    }

    GdpStepArgs host_args() {
        GdpStepArgs a{};
        a.conv_win = win.data();
        a.conv_w = cw.data();
        a.ldw = kGdpCh;
        a.ch = ch;
        a.alpha = g_alpha;
        a.dt = g_dt;
        a.a = g_a;
        for (int r = 0; r < kGdpR; ++r) {
            a.beta[r] = beta[r];
        }
        a.state_in = s0.data();
        a.z = z.data();
        a.nw = nw.data();
        a.eps_norm = eps_norm;
        a.state_out = s_ref.data();
        a.y = y_ref.data();
        a.hist_out = h_ref.data();
        a.mixed = mixed_ref.data();
        return a;
    }
};

static bool run_case(const char* name, Buffers& b, unsigned seed, bool random_gates = true) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    for (float& x : b.win) x = nd(rng);
    for (float& x : b.cw) x = 0.5f * nd(rng);
    for (float& x : b.z) x = nd(rng);
    for (float& x : b.nw) x = 0.8f + 0.4f * ud(rng);
    for (float& x : b.beta) x = 2.0f * ud(rng);
    if (random_gates) {
        b.g_alpha = ud(rng);
        b.g_dt = ud(rng);
        b.g_a = -0.2f - 1.8f * std::fabs(ud(rng));
    }

    GdpStepArgs h = b.host_args();
    gdp_reference(h);

    float *dw = nullptr, *dcw = nullptr, *db = nullptr, *ds0 = nullptr, *dz = nullptr, *dnw = nullptr;
    float *dmixed = nullptr, *ds = nullptr, *dy = nullptr, *dh = nullptr;
    const auto up = [](const std::vector<float>& v) {
        float* p = nullptr;
        CUDA_TRY(cudaMalloc((void**) &p, v.size() * sizeof(float)));
        CUDA_TRY(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    };
    dw = up(b.win);
    dcw = up(b.cw);
    db = up(b.beta);
    ds0 = up(b.s0);
    dz = up(b.z);
    dnw = up(b.nw);
    CUDA_TRY(cudaMalloc((void**) &dmixed, b.mixed_gpu.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &ds, b.s_gpu.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dy, b.y_gpu.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dh, b.h_gpu.size() * sizeof(float)));

    GdpStepArgs d = h;
    d.conv_win = dw;
    d.conv_w = dcw;
    for (int r = 0; r < kGdpR; ++r) {
        d.beta[r] = b.beta[r];
    }
    d.state_in = ds0;
    d.z = dz;
    d.nw = dnw;
    d.state_out = ds;
    d.y = dy;
    d.hist_out = dh;
    d.mixed = dmixed;

    CUDA_TRY(gdp_group_step(d, nullptr));
    CUDA_TRY(cudaDeviceSynchronize());

    const auto down = [](float* p, std::vector<float>& v) {
        CUDA_TRY(cudaMemcpy(v.data(), p, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaFree(p));
    };
    down(ds, b.s_gpu);
    down(dy, b.y_gpu);
    down(dh, b.h_gpu);
    down(dmixed, b.mixed_gpu);
    CUDA_TRY(cudaFree(dw));
    CUDA_TRY(cudaFree(dcw));
    CUDA_TRY(cudaFree(db));
    CUDA_TRY(cudaFree(ds0));
    CUDA_TRY(cudaFree(dz));
    CUDA_TRY(cudaFree(dnw));

    const float x = b.g_alpha + b.g_dt;
    std::printf("  %-12s alpha %6.3f dt %6.3f a %6.3f -> g_log %8.3f\n", name, b.g_alpha, b.g_dt, b.g_a,
                (x > 20.0f ? x : std::log1p(std::exp(x))) * b.g_a);

    double worst = 0.0;
    const auto cmp = [&worst](const char* what, const std::vector<float>& ref, const std::vector<float>& gpu) {
        double dmax = 0.0, rmax = 0.0;
        int at = -1;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double) ref[i] - (double) gpu[i]);
            if (d > dmax) {
                dmax = d;
                at = (int) i;
            }
            rmax = std::max(rmax, std::fabs((double) ref[i]));
        }
        worst = std::max(worst, dmax);
        std::printf("    %-6s max|d| %.3e  max|ref| %.3e  at %d\n", what, dmax, rmax, at);
    };
    cmp("state", b.s_ref, b.s_gpu);
    cmp("y", b.y_ref, b.y_gpu);
    cmp("hist", b.h_ref, b.h_gpu);
    cmp("mixed", b.mixed_ref, b.mixed_gpu);

    const bool ok = worst <= 1e-5;
    std::printf("  %-12s %s (max|d| %.3e, bar 1e-5)\n", name, ok ? "PASS" : "FAIL", worst);
    return ok;
}

}  // namespace

int main() {
    int dev = 0;
    CUDA_TRY(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s, cc %d.%d, warp %d\n", dev, prop.name, prop.major, prop.minor, prop.warpSize);

    bool ok = true;
    {
        // zero state, ordinary gates
        Buffers b;
        ok &= run_case("zero-state", b, 11u);
    }
    {
        // negative alpha and a negative ssm_a: both gates cold, decay < 1
        Buffers b;
        std::fill(b.s0.begin(), b.s0.end(), 0.0f);
        b.g_alpha = -3.0f;
        b.g_dt = 0.25f;
        b.g_a = -2.0f;
        ok &= run_case("neg-alpha", b, 12u, false);
    }
    {
        // random state, the everyday case
        Buffers b;
        std::mt19937 r(13u);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        for (float& x : b.s0) x = nd(r);
        ok &= run_case("random-state", b, 13u);
    }
    {
        // alpha + dt > 20: softplus takes its linear branch, the decay is exp(a * (alpha + dt)) ~ 5e-5
        Buffers b;
        std::mt19937 r(14u);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        for (float& x : b.s0) x = nd(r);
        b.g_alpha = 24.0f;
        b.g_dt = 0.5f;
        b.g_a = -0.4f;
        ok &= run_case("big-alpha", b, 14u, false);
    }

    std::printf("%s\n", ok ? "all cases pass" : "FAILED");
    return ok ? 0 : 1;
}
