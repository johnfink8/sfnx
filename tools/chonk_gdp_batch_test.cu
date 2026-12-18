// Batched GDN step vs the per-group kernel: the same layer's 12 groups in one launch (blockIdx.x = group) must give
// bit-identical state, y, history and mixed against 12 separate gdp_group_step calls, and the launch overhead must drop.
//
// Build (no Makefile target):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src tools/chonk_gdp_batch_test.cu -o /tmp/chonk_gdp_batch_test
// Run on GPU 0:
//   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_gdp_batch_test
//
// The layout is the forward pass's: ld = H * kGdpCh, a group's q at gl*128, k at kbase + gl*128 with step stride
// H*128, v at vbase + gl*64 with step stride H*64; the state is one [128*128] block per group.

#include "chonk_gdp_batch.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace fnx::chonk;

#define CUDA_TRY(x)                                                                             \
    do {                                                                                        \
        const cudaError_t err_ = (x);                                                           \
        if (err_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "%s: %s\n", cudaGetErrorName(err_), cudaGetErrorString(err_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

constexpr int kNg = 12;                          // groups in this layer
constexpr int kS = kGdpS;                        // 128
constexpr int kGS = kGdpS * kGdpS;
constexpr int kLd = kNg * kGdpCh;                // the layer's conv row width
constexpr int kKBase = kNg * kS;
constexpr int kVBase = kNg * kS + kGdpR * kNg * kS;

struct Host {
    std::vector<float> win, cw, state, beta, alpha, dt, a, z, nw;
    Host()
        : win((std::size_t) kGdpConv * kLd), cw((std::size_t) kGdpConv * kLd), state((std::size_t) kNg * kGS),
          beta((std::size_t) kGdpR * kNg), alpha(kNg), dt(kNg), a(kNg), z((std::size_t) kNg * kGdpV),
          nw((std::size_t) kNg * kGdpV) {}
};

struct Dev {
    float *win, *cw, *state, *beta, *alpha, *dt, *a, *z, *nw;
    float *state_out, *y, *hist, *mixed;
    float *state_ref, *y_ref, *hist_ref, *mixed_ref;
    Dev() {
        const auto alloc = [](std::size_t n) {
            float* p = nullptr;
            CUDA_TRY(cudaMalloc((void**) &p, n * sizeof(float)));
            return p;
        };
        win = alloc((std::size_t) kGdpConv * kLd);
        cw = alloc((std::size_t) kGdpConv * kLd);
        state = alloc((std::size_t) kNg * kGS);
        beta = alloc((std::size_t) kGdpR * kNg);
        alpha = alloc(kNg);
        dt = alloc(kNg);
        a = alloc(kNg);
        z = alloc((std::size_t) kNg * kGdpV);
        nw = alloc((std::size_t) kNg * kGdpV);
        state_out = alloc((std::size_t) kNg * kGS);
        y = alloc((std::size_t) kNg * kGdpV);
        hist = alloc((std::size_t) 3 * kLd);
        mixed = alloc((std::size_t) kNg * kGdpCh);
        state_ref = alloc((std::size_t) kNg * kGS);
        y_ref = alloc((std::size_t) kNg * kGdpV);
        hist_ref = alloc((std::size_t) 3 * kLd);
        mixed_ref = alloc((std::size_t) kNg * kGdpCh);
    }
};

// the per-group args of group gl, exactly as gdp_mix builds them
GdpStepArgs per_group_args(const Host& h, float* win, float* cw, float* beta, float* state, float* z, float* nw,
                           float* y, float* hist, float* mixed, int gl) {
    GdpStepArgs a{};
    a.conv_win = win;
    a.conv_w = cw;
    a.ldw = kLd;
    a.ch.q = gl * kS;
    a.ch.k = kKBase + gl * kS;
    a.ch.k_step = kNg * kS;
    a.ch.v = kVBase + gl * kGdpV;
    a.ch.v_step = kNg * kGdpV;
    a.ch.ld = kLd;
    a.alpha = h.alpha[gl];
    a.dt = h.dt[gl];
    a.a = h.a[gl];
    for (int r = 0; r < kGdpR; ++r) {
        a.beta[r] = h.beta[r * kNg + gl];
    }
    a.state_in = state + (std::size_t) gl * kGS;
    a.z = z + (std::size_t) gl * kGdpV;
    a.nw = nw + (std::size_t) gl * kGdpV;
    a.eps_norm = 1e-5f;
    a.state_out = state + (std::size_t) gl * kGS;
    a.y = y + (std::size_t) gl * kGdpV;
    a.hist_out = hist;
    a.mixed = mixed ? mixed + (std::size_t) gl * kGdpCh : nullptr;
    return a;
}

GdpGroupsArgs batch_args(Dev& d, float* state_out = nullptr) {
    GdpGroupsArgs a{};
    a.conv_win = d.win;
    a.conv_w = d.cw;
    a.ldw = kLd;
    a.ld = kLd;
    a.q = 0;
    a.q_stride = kS;
    a.k = kKBase;
    a.k_stride = kS;
    a.k_step = kNg * kS;
    a.v = kVBase;
    a.v_stride = kGdpV;
    a.v_step = kNg * kGdpV;
    a.alpha = d.alpha;
    a.alpha_stride = 1;
    a.dt = d.dt;
    a.dt_stride = 1;
    a.a = d.a;
    a.a_stride = 1;
    a.beta = d.beta;
    a.beta_stride = 1;
    a.beta_step = kNg;
    a.state = d.state;
    a.z = d.z;
    a.nw = d.nw;
    a.eps_norm = 1e-5f;
    a.state_out = state_out ? state_out : d.state_out;
    a.y = d.y;
    a.hist_out = d.hist;
    a.mixed = d.mixed;
    return a;
}

void upload(const std::vector<float>& v, float* p) {
    CUDA_TRY(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void fill_case(Host& h, unsigned seed, int state_mode, float alpha, float dt, float av, bool random_gates) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (float& x : h.win) x = nd(rng);
    for (float& x : h.cw) x = 0.5f * nd(rng);
    for (float& x : h.z) x = nd(rng);
    for (float& x : h.nw) x = 0.8f + 0.4f * ud(rng);
    for (float& x : h.beta) x = 2.0f * ud(rng);
    for (int gl = 0; gl < kNg; ++gl) {
        if (random_gates) {
            h.alpha[gl] = ud(rng);
            h.dt[gl] = ud(rng);
            h.a[gl] = -0.2f - 1.8f * std::fabs(ud(rng));
        } else {
            // per-group jitter around the requested gates, so the strides are exercised per group
            h.alpha[gl] = alpha + 0.05f * ud(rng);
            h.dt[gl] = dt + 0.05f * ud(rng);
            h.a[gl] = av;
        }
    }
    if (state_mode == 0) {
        std::fill(h.state.begin(), h.state.end(), 0.0f);
    } else {
        std::mt19937 r(seed + 1u);
        std::normal_distribution<float> nds(0.0f, 0.7f);
        for (float& x : h.state) x = nds(r);
    }
}

// max|d| over the whole buffer, and how many elements differ at all
void compare(const char* what, const std::vector<float>& ref, const std::vector<float>& got, double& worst, int& diff) {
    double dmax = 0.0;
    int at = -1;
    diff = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
            ++diff;
        }
        const double d = std::fabs((double) ref[i] - (double) got[i]);
        if (d > dmax) {
            dmax = d;
            at = (int) i;
        }
    }
    worst = std::max(worst, dmax);
    std::printf("    %-6s max|d| %.3e  differing %d/%zu  at %d\n", what, dmax, diff, ref.size(), at);
}

bool run_case(const char* name, Host& h, Dev& d, unsigned seed, int state_mode, float alpha, float dt, float av,
              bool random_gates = true) {
    fill_case(h, seed, state_mode, alpha, dt, av, random_gates);
    upload(h.win, d.win);
    upload(h.cw, d.cw);
    upload(h.state, d.state);
    upload(h.beta, d.beta);
    upload(h.alpha, d.alpha);
    upload(h.dt, d.dt);
    upload(h.a, d.a);
    upload(h.z, d.z);
    upload(h.nw, d.nw);
    CUDA_TRY(cudaMemset(d.hist, 0, (std::size_t) 3 * kLd * sizeof(float)));
    CUDA_TRY(cudaMemset(d.hist_ref, 0, (std::size_t) 3 * kLd * sizeof(float)));

    // the reference: 12 separate launches, each with its own column of the state, in place in its own copy
    CUDA_TRY(cudaMemcpy(d.state_ref, d.state, (std::size_t) kNg * kGS * sizeof(float), cudaMemcpyDeviceToDevice));
    for (int gl = 0; gl < kNg; ++gl) {
        const GdpStepArgs a =
            per_group_args(h, d.win, d.cw, d.beta, d.state_ref, d.z, d.nw, d.y_ref, d.hist_ref, d.mixed_ref, gl);
        CUDA_TRY(gdp_group_step(a, nullptr));
    }
    // the batch: one launch over all groups, from the same initial state
    CUDA_TRY(gdp_groups_step_batch(batch_args(d), kNg, nullptr));
    CUDA_TRY(cudaDeviceSynchronize());

    std::vector<float> state_ref((std::size_t) kNg * kGS), state_got(state_ref.size());
    std::vector<float> y_ref((std::size_t) kNg * kGdpV), y_got(y_ref.size());
    std::vector<float> hist_ref((std::size_t) 3 * kLd), hist_got(hist_ref.size());
    std::vector<float> mixed_ref((std::size_t) kNg * kGdpCh), mixed_got(mixed_ref.size());
    CUDA_TRY(cudaMemcpy(state_ref.data(), d.state_ref, state_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(state_got.data(), d.state_out, state_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(y_ref.data(), d.y_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(y_got.data(), d.y, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(hist_ref.data(), d.hist_ref, hist_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(hist_got.data(), d.hist, hist_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(mixed_ref.data(), d.mixed_ref, mixed_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(mixed_got.data(), d.mixed, mixed_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::printf("  %-12s\n", name);
    double worst = 0.0;
    int diff = 0, total = 0;
    compare("state", state_ref, state_got, worst, diff);
    total += diff;
    compare("y", y_ref, y_got, worst, diff);
    total += diff;
    compare("hist", hist_ref, hist_got, worst, diff);
    total += diff;
    compare("mixed", mixed_ref, mixed_got, worst, diff);
    total += diff;

    // the forward pass aliases state_in and state_out: the same launch, in place
    const GdpGroupsArgs alias = batch_args(d, d.state);  // d.state still holds the initial state
    CUDA_TRY(gdp_groups_step_batch(alias, kNg, nullptr));
    CUDA_TRY(cudaDeviceSynchronize());
    std::vector<float> state_alias(state_ref.size());
    CUDA_TRY(cudaMemcpy(state_alias.data(), d.state, state_alias.size() * sizeof(float), cudaMemcpyDeviceToHost));
    compare("state-al", state_ref, state_alias, worst, diff);
    total += diff;

    const bool ok = worst <= 1e-6 && total == 0;
    std::printf("  %-12s %s (max|d| %.3e, %d differing, bit-identical %s)\n", name, ok ? "PASS" : "FAIL", worst, total,
                total == 0 ? "yes" : "no");
    return ok;
}

// 12 per-group launches (what gdp_mix does today) vs one batch launch, state in place
void bench(Dev& d, int iters) {
    cudaEvent_t e0, e1;
    CUDA_TRY(cudaEventCreate(&e0));
    CUDA_TRY(cudaEventCreate(&e1));

    const GdpGroupsArgs ba = batch_args(d);
    GdpStepArgs pa[kNg];
    Host h;  // scalars only; the pointers are overridden below
    fill_case(h, 7u, 1, 0.5f, 0.1f, -1.0f, true);
    upload(h.beta, d.beta);
    upload(h.alpha, d.alpha);
    upload(h.dt, d.dt);
    upload(h.a, d.a);
    for (int gl = 0; gl < kNg; ++gl) {
        pa[gl] = per_group_args(h, d.win, d.cw, d.beta, d.state, d.z, d.nw, d.y, d.hist, d.mixed, gl);
    }

    const auto time_it = [&](const char* name, auto&& body) {
        for (int i = 0; i < 20; ++i) body();  // warm
        CUDA_TRY(cudaDeviceSynchronize());
        CUDA_TRY(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) body();
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("  %-24s %8.1f us/token  (%d iters)\n", name, ms * 1e3f / (float) iters, iters);
        return ms * 1e3 / (double) iters;
    };

    const double one = time_it("1 gdp_group_step", [&] { gdp_group_step(pa[0], nullptr); });
    const double per = time_it("12 gdp_group_step", [&] {
        for (int gl = 0; gl < kNg; ++gl) {
            gdp_group_step(pa[gl], nullptr);
        }
    });
    const double batch = time_it("1 gdp_groups_step_batch", [&] { gdp_groups_step_batch(ba, kNg, nullptr); });
    std::printf("  one group %.1f, 12 serial %.1f (= %.2f x one), 12 batched %.1f -> %.2fx per layer, %.1f us/token "
                "saved\n",
                one, per, per / one, batch, per / batch, per - batch);
    CUDA_TRY(cudaEventDestroy(e0));
    CUDA_TRY(cudaEventDestroy(e1));
}

}  // namespace

int main() {
    int dev = 0;
    CUDA_TRY(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s, cc %d.%d, smem/block %zu, smem/sm %zu\n", dev, prop.name, prop.major, prop.minor,
                (std::size_t) prop.sharedMemPerBlock, (std::size_t) prop.sharedMemPerMultiprocessor);

    Host h;
    Dev d;
    bool ok = true;
    // zero state, ordinary gates
    ok &= run_case("zero-state", h, d, 11u, 0, 0.0f, 0.0f, 0.0f);
    // random state, the everyday case
    ok &= run_case("random-state", h, d, 13u, 1, 0.0f, 0.0f, 0.0f);
    // negative alpha, negative ssm_a: cold gates, decay < 1
    ok &= run_case("neg-alpha", h, d, 12u, 1, -3.0f, 0.25f, -2.0f, false);
    // alpha + dt > 20 per group: the softplus linear branch
    ok &= run_case("big-alpha", h, d, 14u, 1, 24.0f, 0.5f, -0.4f, false);

    bench(d, 200);
    std::printf("%s\n", ok ? "all cases pass" : "FAILED");
    return ok ? 0 : 1;
}
