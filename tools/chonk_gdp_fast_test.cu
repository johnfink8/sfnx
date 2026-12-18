// 12-CTA GDP launch variants on the real shape (12 groups/card, state 128x128, conv 4, v 64):
//   current  gdp_groups_step_batch          12 CTAs x 128 thr, state [128][129] in smem
//   split2   gdp_groups_step_split2         24 CTAs x  64 thr, 64 state columns per CTA, 33 KB smem
//   reg<1>   gdp_groups_step_reg<1>         12 CTAs x 128 thr, state column in registers, float4 ld/st
//   reg<2>   gdp_groups_step_reg<2>          6 CTAs x 256 thr, 2 groups per CTA (packing probe)
//   reg<4>   gdp_groups_step_reg<4>          3 CTAs x 512 thr, 4 groups per CTA (packing probe)
//   reg4acc  gdp_groups_step_reg4acc        12 CTAs x 128 thr, 4 accumulators per delta dot (probe, reassociated)
//
// Correctness is against 12 separate gdp_group_step launches (src/chonk_gdp.cuh), bit-exact for every variant except
// reg4acc (which changes the summation order of the kv dot by design).
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src tools/chonk_gdp_fast_test.cu \
//       -o /tmp/chonk_gdp_fast_test
// Run:
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_gdp_fast_test [iters]

#include "chonk_gdp_fast.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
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

constexpr int kNg = 12;
constexpr int kS = kGdpS;
constexpr int kGS = kGdpS * kGdpS;
constexpr int kLd = kNg * kGdpCh;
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
        state_out = alloc((std::size_t) kNg * kGS);
        beta = alloc((std::size_t) kGdpR * kNg);
        alpha = alloc(kNg);
        dt = alloc(kNg);
        a = alloc(kNg);
        z = alloc((std::size_t) kNg * kGdpV);
        nw = alloc((std::size_t) kNg * kGdpV);
        y = alloc((std::size_t) kNg * kGdpV);
        hist = alloc((std::size_t) 3 * kLd);
        mixed = alloc((std::size_t) kNg * kGdpCh);
        state_ref = alloc((std::size_t) kNg * kGS);
        y_ref = alloc((std::size_t) kNg * kGdpV);
        hist_ref = alloc((std::size_t) 3 * kLd);
        mixed_ref = alloc((std::size_t) kNg * kGdpCh);
    }
};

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

void fill_case(Host& h, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::mt19937 r(seed + 1u);
    std::normal_distribution<float> nds(0.0f, 0.7f);
    for (float& x : h.win) x = nd(rng);
    for (float& x : h.cw) x = 0.5f * nd(rng);
    for (float& x : h.state) x = nds(r);
    for (float& x : h.z) x = nd(rng);
    for (float& x : h.nw) x = 0.8f + 0.4f * ud(rng);
    for (float& x : h.beta) x = 2.0f * ud(rng);
    for (int gl = 0; gl < kNg; ++gl) {
        h.alpha[gl] = ud(rng);
        h.dt[gl] = ud(rng);
        h.a[gl] = -0.2f - 1.8f * std::fabs(ud(rng));
    }
}

struct Cmp {
    double worst = 0.0;
    int diff = 0;
};

void compare(const std::vector<float>& ref, const std::vector<float>& got, Cmp& c) {
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
            ++c.diff;
        }
        const double d = std::fabs((double) ref[i] - (double) got[i]);
        if (d > c.worst) c.worst = d;
    }
}

using Launch = std::function<void()>;

// diagnostic copy of gdp_groups_fast_kernel with clock64() at the phase boundaries, block 0 lane 0 only.
// clk[]: prologue(conv+norms), state load, updates, state store, epilogue, total.
__global__ void __launch_bounds__(kGdpS) diag_fast_kernel(GdpGroupsArgs args, unsigned long long* clk) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;
    const unsigned long long t0 = clock64();
    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;
    __shared__ float s_q[kGdpS];
    __shared__ float s_k[kGdpR][kGdpS];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];
    const float* state_in = args.state + (std::size_t) gl * kGdpS * kGdpS;
    float* state_out = args.state_out + (std::size_t) gl * kGdpS * kGdpS;

    gdpfast::prologue<kGdpS>(args, gl, ch, lane, true, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta);
    const unsigned long long t1 = clock64();
    float m[kGdpS];
    {
        const float4* src = reinterpret_cast<const float4*>(state_in + (std::size_t) lane * kGdpS);
#pragma unroll
        for (int q4 = 0; q4 < kGdpS / 4; ++q4) {
            const float4 x = src[q4];
            m[4 * q4 + 0] = x.x;
            m[4 * q4 + 1] = x.y;
            m[4 * q4 + 2] = x.z;
            m[4 * q4 + 3] = x.w;
        }
    }
    const unsigned long long t2 = clock64();
    gdpfast::updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
    const unsigned long long t3 = clock64();
    {
        float4* dst = reinterpret_cast<float4*>(state_out + (std::size_t) lane * kGdpS);
#pragma unroll
        for (int q4 = 0; q4 < kGdpS / 4; ++q4) {
            float4 x;
            x.x = m[4 * q4 + 0];
            x.y = m[4 * q4 + 1];
            x.z = m[4 * q4 + 2];
            x.w = m[4 * q4 + 3];
            dst[q4] = x;
        }
    }
    const unsigned long long t4 = clock64();
    gdpfast::epilogue(args, gl, lane, s_u, s_z, s_nw);
    const unsigned long long t5 = clock64();
    if (lane == 0 && blockIdx.x == 0) {
        clk[0] = t1 - t0;
        clk[1] = t2 - t1;
        clk[2] = t3 - t2;
        clk[3] = t4 - t3;
        clk[4] = t5 - t4;
        clk[5] = t5 - t0;
    }
}

// runs `body` and compares state/y/hist/mixed to the reference buffers already on the device
Cmp check(Dev& d, const Launch& body, bool verbose = true) {
    CUDA_TRY(cudaMemset(d.hist, 0, (std::size_t) 3 * kLd * sizeof(float)));
    body();
    CUDA_TRY(cudaDeviceSynchronize());
    std::vector<float> s_ref((std::size_t) kNg * kGS), s_got(s_ref.size());
    std::vector<float> y_ref((std::size_t) kNg * kGdpV), y_got(y_ref.size());
    std::vector<float> h_ref((std::size_t) 3 * kLd), h_got(h_ref.size());
    std::vector<float> m_ref((std::size_t) kNg * kGdpCh), m_got(m_ref.size());
    CUDA_TRY(cudaMemcpy(s_ref.data(), d.state_ref, s_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(s_got.data(), d.state_out, s_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(y_ref.data(), d.y_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(y_got.data(), d.y, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(h_ref.data(), d.hist_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(h_got.data(), d.hist, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(m_ref.data(), d.mixed_ref, m_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(m_got.data(), d.mixed, m_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    Cmp c;
    compare(s_ref, s_got, c);
    compare(y_ref, y_got, c);
    compare(h_ref, h_got, c);
    compare(m_ref, m_got, c);
    if (verbose) {
        std::printf("    differing %6d  max|d| %.3e\n", c.diff, c.worst);
    }
    return c;
}

// min of `reps` interleaved repeats of `iters` launches each, so a shared/multi-tenant GPU cannot inflate one
// variant against another
double bench(const Launch& body, int iters, int reps = 5) {
    cudaEvent_t e0, e1;
    CUDA_TRY(cudaEventCreate(&e0));
    CUDA_TRY(cudaEventCreate(&e1));
    for (int i = 0; i < 20; ++i) body();
    CUDA_TRY(cudaDeviceSynchronize());
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        CUDA_TRY(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) body();
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, ms * 1e3 / (double) iters);
    }
    CUDA_TRY(cudaEventDestroy(e0));
    CUDA_TRY(cudaEventDestroy(e1));
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 300;
    int dev = 0;
    CUDA_TRY(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s, cc %d.%d, smem/block %zu, smem/sm %zu, regs/sm %d, sm %d, clock %.0f MHz\n", dev,
                prop.name, prop.major, prop.minor, (std::size_t) prop.sharedMemPerBlock,
                (std::size_t) prop.sharedMemPerMultiprocessor, prop.regsPerMultiprocessor,
                prop.multiProcessorCount, prop.clockRate * 1e-3);

    Host h;
    Dev d;
    fill_case(h, 13u);
    upload(h.win, d.win);
    upload(h.cw, d.cw);
    upload(h.state, d.state);
    upload(h.beta, d.beta);
    upload(h.alpha, d.alpha);
    upload(h.dt, d.dt);
    upload(h.a, d.a);
    upload(h.z, d.z);
    upload(h.nw, d.nw);
    CUDA_TRY(cudaMemset(d.hist_ref, 0, (std::size_t) 3 * kLd * sizeof(float)));

    // the reference: 12 separate launches on their own copy of the state
    CUDA_TRY(cudaMemcpy(d.state_ref, d.state, (std::size_t) kNg * kGS * sizeof(float), cudaMemcpyDeviceToDevice));
    for (int gl = 0; gl < kNg; ++gl) {
        CUDA_TRY(gdp_group_step(per_group_args(h, d.win, d.cw, d.beta, d.state_ref, d.z, d.nw, d.y_ref, d.hist_ref,
                                               d.mixed_ref, gl),
                                nullptr));
    }
    CUDA_TRY(cudaDeviceSynchronize());

    const GdpGroupsArgs ba = batch_args(d);

    struct Variant {
        const char* name;
        Launch body;
        bool exact;  // expected bit-identical to the reference
    };
    const Variant variants[] = {
        {"12 CTA  128thr smem  ", [&] { CUDA_TRY(gdp_groups_step_batch(ba, kNg, nullptr)); }, true},
        {"24 CTA   64thr smem  ", [&] { CUDA_TRY(gdpfast::gdp_groups_step_split2(ba, kNg, nullptr)); }, true},
        {"12 CTA  128thr reg   ", [&] { CUDA_TRY(gdpfast::gdp_groups_step_reg<1>(ba, kNg, nullptr)); }, true},
        {"12 CTA  fast (tuned) ", [&] { CUDA_TRY(gdpfast::gdp_groups_step_fast(ba, kNg, nullptr)); }, true},
        {"12 CTA  fast_staged  ", [&] { CUDA_TRY(gdpfast::gdp_groups_step_fast_st(ba, kNg, nullptr)); }, true},
        {" 6 CTA  256thr reg   ", [&] { CUDA_TRY(gdpfast::gdp_groups_step_reg<2>(ba, kNg, nullptr)); }, true},
        {" 3 CTA  512thr reg   ", [&] { CUDA_TRY(gdpfast::gdp_groups_step_reg<4>(ba, kNg, nullptr)); }, true},
        {"12 CTA  128thr reg4ac", [&] { CUDA_TRY(gdpfast::gdp_groups_step_reg4acc(ba, kNg, nullptr)); }, false},
    };

    bool ok = true;
    double t_base = 0.0;
    for (const Variant& v : variants) {
        std::printf("  %s\n", v.name);
        const Cmp c = check(d, v.body);
        const bool pass = v.exact ? (c.diff == 0) : true;
        ok &= pass;
        std::printf("    %s\n", pass ? "PASS" : "FAIL");
        const double us = bench(v.body, iters);
        if (t_base == 0.0) t_base = us;
        std::printf("    %8.3f us/layer   %.2fx vs the 12-CTA launch\n", us, t_base / us);
    }
    // phase breakdown of the register kernel on one launch
    {
        unsigned long long* dclk = nullptr;
        CUDA_TRY(cudaMalloc((void**) &dclk, 8 * sizeof(unsigned long long)));
        CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
        for (int i = 0; i < 20; ++i) diag_fast_kernel<<<kNg, kGdpS, 0>>>(ba, dclk);
        CUDA_TRY(cudaDeviceSynchronize());
        unsigned long long clk[8] = {};
        CUDA_TRY(cudaMemcpy(clk, dclk, sizeof(clk), cudaMemcpyDeviceToHost));
        const double mhz = prop.clockRate * 1e-3;
        std::printf("fast kernel phases (cycles, block 0 lane 0, %.0f MHz): conv+norms %llu  load %llu  "
                    "updates %llu  store %llu  epilogue %llu  total %llu = %.3f us\n",
                    mhz, clk[0], clk[1], clk[2], clk[3], clk[4], clk[5], (double) clk[5] / (mhz * 1e3));
        CUDA_TRY(cudaFree(dclk));
    }
    std::printf("%s\n", ok ? "all bit-identical checks pass" : "FAILED");
    return ok ? 0 : 1;
}
