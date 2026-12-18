// chonk_gdp_dev.cuh vs chonk_gdp.cuh: the same step with the gate scalars read from device memory. Bit-identity is
// the only acceptable result -- the dev kernel exists to remove the host round trip, not to change arithmetic.
//
// Build (no Makefile target):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src tools/chonk_gdp_dev_test.cu
//       -o /tmp/chonk_gdp_dev_test
// Run on GPU 0 (a few MB):
//   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_gdp_dev_test

#include "chonk_gdp.cuh"
#include "chonk_gdp_dev.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace fnx::chonk;

#define CUDA_TRY(x)                                                                              \
    do {                                                                                         \
        const cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "%s: %s\n", cudaGetErrorName(err_), cudaGetErrorString(err_));   \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// the model's shapes, as the forward sees them: 24 ssm groups overall, beta stored [kGdpR][24]
constexpr int kGroups = 24;

namespace {

struct Case {
    std::vector<float> win, cw, alpha, beta, s0, z, nw;
    std::vector<float> s_old, y_old, h_old, mixed_old;
    std::vector<float> s_dev, y_dev, h_dev, mixed_dev;
    GdpChannels ch;
    float dt = 0, a = 0;
    float eps_norm = 1e-5f;

    Case()
        : win(kGdpConv * kGdpCh), cw(kGdpConv * kGdpCh), alpha(3 * kGroups), beta(3 * kGdpR * kGroups),
          s0((std::size_t) kGdpS * kGdpS), z(kGdpV), nw(kGdpV), s_old(s0.size()), y_old(kGdpV),
          h_old((std::size_t) 3 * kGdpCh), mixed_old(kGdpCh), s_dev(s0.size()), y_dev(kGdpV), h_dev(h_old.size()),
          mixed_dev(kGdpCh) {
        // one group of H = 1: contiguous channels, but with the graph's offsets and strides
        ch.q = 0;
        ch.k = kGdpS;
        ch.k_step = kGdpS;
        ch.v = kGdpS + kGdpR * kGdpS;
        ch.v_step = kGdpV;
        ch.ld = kGdpCh;
    }
};

template <class T>
T* up_dev(const std::vector<T>& v, int extra = 0) {
    T* p = nullptr;
    CUDA_TRY(cudaMalloc((void**) &p, (v.size() + extra) * sizeof(T)));
    CUDA_TRY(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, (double) std::fabs(a[i] - b[i]));
    }
    return d;
}

// run both kernels on the same device inputs; `group` is the global group index, alpha_dev / beta_dev are the
// buffers' bases (this case puts them 8 floats into larger allocations to catch base-offset mistakes)
static bool run_case(Case& c, int group, const float* alpha_dev, const float* beta_dev, int beta_stride,
                     bool with_mixed) {
    GdpStepArgs o{};  // the by-value path, as gdp_mix builds it today from ha/hb
    o.conv_win = c.win.data();
    o.conv_w = c.cw.data();
    o.ldw = kGdpCh;
    o.ch = c.ch;
    o.alpha = c.alpha[8 + group];
    o.dt = c.dt;
    o.a = c.a;
    for (int r = 0; r < kGdpR; ++r) {
        o.beta[r] = c.beta[8 + group + beta_stride * r];
    }
    o.state_in = c.s0.data();
    o.z = c.z.data();
    o.nw = c.nw.data();
    o.eps_norm = c.eps_norm;
    o.state_out = c.s_old.data();
    o.y = c.y_old.data();
    o.hist_out = c.h_old.data();
    o.mixed = with_mixed ? c.mixed_old.data() : nullptr;

    GdpDevStepArgs d{};
    d.conv_win = o.conv_win;
    d.conv_w = o.conv_w;
    d.ldw = o.ldw;
    d.ch = o.ch;
    d.alpha_dev = alpha_dev;  // [group]
    d.beta_dev = beta_dev;    // [group + beta_stride*r]
    d.group = group;
    d.beta_stride = beta_stride;
    d.dt = o.dt;
    d.a = o.a;
    d.state_in = o.state_in;
    d.z = o.z;
    d.nw = o.nw;
    d.eps_norm = o.eps_norm;
    d.state_out = c.s_dev.data();
    d.y = c.y_dev.data();
    d.hist_out = c.h_dev.data();
    d.mixed = with_mixed ? c.mixed_dev.data() : nullptr;

    GdpStepArgs dh = o;
    GdpDevStepArgs dd = d;
    float *dw = nullptr, *dcw = nullptr, *ds0 = nullptr, *dz = nullptr, *dnw = nullptr;
    float *ds_o = nullptr, *dy_o = nullptr, *dh_o = nullptr, *dm_o = nullptr;
    float *ds_d = nullptr, *dy_d = nullptr, *dh_d = nullptr, *dm_d = nullptr;
    CUDA_TRY(cudaMalloc((void**) &dw, c.win.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dcw, c.cw.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &ds0, c.s0.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dz, c.z.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dnw, c.nw.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &ds_o, c.s_old.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dy_o, c.y_old.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dh_o, c.h_old.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dm_o, c.mixed_old.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &ds_d, c.s_dev.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dy_d, c.y_dev.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dh_d, c.h_dev.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &dm_d, c.mixed_dev.size() * sizeof(float)));

    const auto copy_in = [](float* dst, const float* src, std::size_t n) {
        CUDA_TRY(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    };
    copy_in(dw, c.win.data(), c.win.size());
    copy_in(dcw, c.cw.data(), c.cw.size());
    copy_in(ds0, c.s0.data(), c.s0.size());
    copy_in(dz, c.z.data(), c.z.size());
    copy_in(dnw, c.nw.data(), c.nw.size());
    CUDA_TRY(cudaMemset(ds_o, 0, c.s_old.size() * sizeof(float)));
    CUDA_TRY(cudaMemset(ds_d, 0, c.s_dev.size() * sizeof(float)));
    CUDA_TRY(cudaMemset(dy_o, 0, c.y_old.size() * sizeof(float)));
    CUDA_TRY(cudaMemset(dy_d, 0, c.y_dev.size() * sizeof(float)));
    CUDA_TRY(cudaMemset(dh_o, 0, c.h_old.size() * sizeof(float)));
    CUDA_TRY(cudaMemset(dh_d, 0, c.h_dev.size() * sizeof(float)));
    CUDA_TRY(cudaMemset(dm_o, 0, c.mixed_old.size() * sizeof(float)));
    CUDA_TRY(cudaMemset(dm_d, 0, c.mixed_dev.size() * sizeof(float)));

    dh.conv_win = dw;
    dh.conv_w = dcw;
    dh.state_in = ds0;
    dh.z = dz;
    dh.nw = dnw;
    dh.state_out = ds_o;
    dh.y = dy_o;
    dh.hist_out = dh_o;
    dh.mixed = with_mixed ? dm_o : nullptr;

    dd.conv_win = dw;
    dd.conv_w = dcw;
    dd.state_in = ds0;
    dd.z = dz;
    dd.nw = dnw;
    dd.state_out = ds_d;
    dd.y = dy_d;
    dd.hist_out = dh_d;
    dd.mixed = with_mixed ? dm_d : nullptr;

    CUDA_TRY(gdp_group_step(dh, nullptr));
    CUDA_TRY(gdp_group_step_dev(dd, nullptr));
    CUDA_TRY(cudaDeviceSynchronize());

    const auto copy_out = [](std::vector<float>& v, float* src) {
        CUDA_TRY(cudaMemcpy(v.data(), src, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
    };
    copy_out(c.s_old, ds_o);
    copy_out(c.y_old, dy_o);
    copy_out(c.h_old, dh_o);
    if (with_mixed) {
        copy_out(c.mixed_old, dm_o);
    }
    copy_out(c.s_dev, ds_d);
    copy_out(c.y_dev, dy_d);
    copy_out(c.h_dev, dh_d);
    if (with_mixed) {
        copy_out(c.mixed_dev, dm_d);
    }

    cudaFree(dw);
    cudaFree(dcw);
    cudaFree(ds0);
    cudaFree(dz);
    cudaFree(dnw);
    cudaFree(ds_o);
    cudaFree(dy_o);
    cudaFree(dh_o);
    cudaFree(dm_o);
    cudaFree(ds_d);
    cudaFree(dy_d);
    cudaFree(dh_d);
    cudaFree(dm_d);

    const bool same = std::memcmp(c.s_old.data(), c.s_dev.data(), c.s_old.size() * sizeof(float)) == 0 &&
                      std::memcmp(c.y_old.data(), c.y_dev.data(), c.y_old.size() * sizeof(float)) == 0 &&
                      std::memcmp(c.h_old.data(), c.h_dev.data(), c.h_old.size() * sizeof(float)) == 0 &&
                      (!with_mixed || std::memcmp(c.mixed_old.data(), c.mixed_dev.data(),
                                                  c.mixed_old.size() * sizeof(float)) == 0);
    std::printf("group %2d%s: state %s (max|d| %.3g), y %s (max|d| %.3g), hist %s, mixed %s\n", group,
                with_mixed ? "" : " (mixed=null)",
                std::memcmp(c.s_old.data(), c.s_dev.data(), c.s_old.size() * sizeof(float)) == 0 ? "same" : "DIFF",
                max_abs_diff(c.s_old, c.s_dev),
                std::memcmp(c.y_old.data(), c.y_dev.data(), c.y_old.size() * sizeof(float)) == 0 ? "same" : "DIFF",
                max_abs_diff(c.y_old, c.y_dev),
                std::memcmp(c.h_old.data(), c.h_dev.data(), c.h_old.size() * sizeof(float)) == 0 ? "same" : "DIFF",
                !with_mixed ? "n/a" : std::memcmp(c.mixed_old.data(), c.mixed_dev.data(),
                                                  c.mixed_old.size() * sizeof(float)) == 0 ? "same" : "DIFF");
    return same;
}

}  // namespace

int main() {
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    Case c;
    for (float& x : c.win) x = nd(rng);
    for (float& x : c.cw) x = 0.5f * nd(rng);
    for (float& x : c.s0) x = 0.5f * nd(rng);
    for (float& x : c.z) x = nd(rng);
    for (float& x : c.nw) x = 0.8f + 0.4f * ud(rng);
    for (float& x : c.alpha) x = 2.0f * ud(rng);
    for (float& x : c.beta) x = 2.0f * ud(rng);
    c.dt = ud(rng);
    c.a = -0.2f - 1.8f * std::fabs(ud(rng));
    // group 12 takes the x > 20 softplus branch (the padded log-decay path)
    c.alpha[8 + 12] = 30.0f;

    // the two buffers at +8 floats inside bigger allocations, so a kernel that ignores the base or the index differs
    const float* d_alpha = up_dev(c.alpha);
    const float* d_beta = up_dev(c.beta);

    int fails = 0;
    for (int g : {0, 1, 5, 12, 23}) {
        if (!run_case(c, g, d_alpha + 8, d_beta + 8, kGroups, true)) {
            ++fails;
        }
    }
    if (!run_case(c, 7, d_alpha + 8, d_beta + 8, kGroups, false)) {
        ++fails;
    }

    // Per-launch cost, and what the removed host round trip costs today: two blocking 96/288-byte D2H copies per
    // group-step loop. Both are measured on one stream with events.
    {
        std::vector<float> hb(kGdpV);
        const int iters = 300;
        cudaEvent_t e0, e1;
        CUDA_TRY(cudaEventCreate(&e0));
        CUDA_TRY(cudaEventCreate(&e1));

        float *dw = nullptr, *dcw = nullptr, *ds0 = nullptr, *dz = nullptr, *dnw = nullptr;
        float *ds_o = nullptr, *dy_o = nullptr, *dh_o = nullptr, *dm_o = nullptr;
        CUDA_TRY(cudaMalloc((void**) &dw, c.win.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &dcw, c.cw.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &ds0, c.s0.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &dz, c.z.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &dnw, c.nw.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &ds_o, c.s_old.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &dy_o, c.y_old.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &dh_o, c.h_old.size() * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &dm_o, c.mixed_old.size() * sizeof(float)));
        CUDA_TRY(cudaMemcpy(ds0, c.s0.data(), c.s0.size() * sizeof(float), cudaMemcpyHostToDevice));

        GdpStepArgs dh{};
        dh.conv_win = dw;
        dh.conv_w = dcw;
        dh.ldw = kGdpCh;
        dh.ch = c.ch;
        dh.alpha = c.alpha[8];
        dh.dt = c.dt;
        dh.a = c.a;
        for (int r = 0; r < kGdpR; ++r) dh.beta[r] = c.beta[8 + kGroups * r];
        dh.state_in = ds0;
        dh.z = dz;
        dh.nw = dnw;
        dh.eps_norm = c.eps_norm;
        dh.state_out = ds_o;
        dh.y = dy_o;
        dh.hist_out = dh_o;
        dh.mixed = nullptr;

        GdpDevStepArgs dd{};
        dd.conv_win = dw;
        dd.conv_w = dcw;
        dd.ldw = kGdpCh;
        dd.ch = c.ch;
        dd.alpha_dev = d_alpha + 8;
        dd.beta_dev = d_beta + 8;
        dd.group = 0;
        dd.beta_stride = kGroups;
        dd.dt = c.dt;
        dd.a = c.a;
        dd.state_in = ds0;
        dd.z = dz;
        dd.nw = dnw;
        dd.eps_norm = c.eps_norm;
        dd.state_out = ds_o;
        dd.y = dy_o;
        dd.hist_out = dh_o;
        dd.mixed = nullptr;

        gdp_group_step(dh, nullptr);
        CUDA_TRY(cudaDeviceSynchronize());
        CUDA_TRY(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) gdp_group_step(dh, nullptr);
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        float ms_old = 0;
        CUDA_TRY(cudaEventElapsedTime(&ms_old, e0, e1));

        CUDA_TRY(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) gdp_group_step_dev(dd, nullptr);
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        float ms_new = 0;
        CUDA_TRY(cudaEventElapsedTime(&ms_new, e0, e1));

        // the host round trip the dev path deletes: 24 + 72 floats D2H, blocking, once per token per layer
        auto probe = [] {
            std::vector<float> h(96);
            float* dp = nullptr;
            CUDA_TRY(cudaMalloc((void**) &dp, 96 * sizeof(float)));
            return std::pair<std::vector<float>, float*>(h, dp);
        };
        auto [hcopy, dcopy] = probe();
        const int cop = 300;
        CUDA_TRY(cudaEventRecord(e0));
        for (int i = 0; i < cop; ++i) {
            CUDA_TRY(cudaMemcpy(hcopy.data(), dcopy, 24 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_TRY(cudaMemcpy(hcopy.data() + 24, dcopy, 72 * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        float ms_copy = 0;
        CUDA_TRY(cudaEventElapsedTime(&ms_copy, e0, e1));
        CUDA_TRY(cudaFree(dcopy));

        std::printf("per launch: by-value %.1f us, dev-gates %.1f us (delta %+.2f us); removed D2H pair %.1f us/token\n",
                    ms_old * 1000.0f / iters, ms_new * 1000.0f / iters, (ms_new - ms_old) * 1000.0f / iters,
                    ms_copy * 1000.0f / cop);
        CUDA_TRY(cudaEventDestroy(e0));
        CUDA_TRY(cudaEventDestroy(e1));
        CUDA_TRY(cudaFree(dw));
        CUDA_TRY(cudaFree(dcw));
        CUDA_TRY(cudaFree(ds0));
        CUDA_TRY(cudaFree(dz));
        CUDA_TRY(cudaFree(dnw));
        CUDA_TRY(cudaFree(ds_o));
        CUDA_TRY(cudaFree(dy_o));
        CUDA_TRY(cudaFree(dh_o));
        CUDA_TRY(cudaFree(dm_o));
    }

    CUDA_TRY(cudaFree((void*) d_alpha));
    CUDA_TRY(cudaFree((void*) d_beta));

    std::printf("%s\n", fails == 0 ? "PASS: dev-gates kernel is bit-identical to the by-value kernel"
                                    : "FAIL: results differ");
    return fails == 0 ? 0 : 1;
}
