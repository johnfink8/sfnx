// The decode-shape GDN step: the two-launch pipe (src/chonk_gdp_pipe.cuh) and the one-launch ticket split at T = 1,
// against the production subwarp kernel, on the real shape: 32 GDN layers, 12 groups a card, conv 4, v 64.
//
// Checks, all bitwise (memcmp over every float):
//   - every one of 32 layers x 4 positions, with the conv window advanced between positions exactly as the
//     forward's arena advances it, against gdpfast::gdp_groups_step_fast (the production decode dispatch) and
//     against gdp_groups_step_fast_st3: state, y, hist, mixed;
//   - NaN canaries past every buffer (state, y, hist, mixed): an unguarded index is the plausible bug here;
//   - the same comparison with mixed == nullptr, the path a decode run takes when no dump is armed.
//
// Timings are cudaEvents around a loop of 32 launches (one token's worth of layers), min of interleaved repeats, so a
// shared card's drift cannot favour one variant. The pipe's two kernels are also timed alone, and one layer's
// prep+chain is reported as us/layer and ms/token for the whole gdn stage.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 --use_fast_math -std=c++17 -arch=sm_70 -ccbin g++-14 -I src \
//       tools/chonk_gdp_decode_test.cu -o /tmp/chonk_gdp_decode_test
// Run (a GPU lock is the caller's business; the timings want an idle card):
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_gdp_decode_test [iters] [positions]

#include "chonk_gdp_chunk.cuh"
#include "chonk_gdp_subwarp.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

constexpr int kNg = 12;              // groups a card
constexpr int kL = 32;               // GDN layers a token
constexpr int kLd = kNg * kGdpCh;    // the card's conv row
constexpr int kKBase = kNg * kGdpS;
constexpr int kVBase = kNg * kGdpS + kGdpR * kNg * kGdpS;
constexpr int kTail = 4096;
constexpr std::uint32_t kQuietNan = 0x7f800001u;  // signalling payload: distinguishable and sticks

float nan_value() {
    static const float f = [] {
        float x;
        std::memcpy(&x, &kQuietNan, sizeof(float));
        return x;
    }();
    return f;
}

struct Host {
    std::vector<float> win, cw, state, beta, alpha, dt, a, z, nw, fresh;
    Host()
        : win((std::size_t) kL * kGdpConv * kLd), cw((std::size_t) kL * kGdpConv * kLd),
          state((std::size_t) kL * kNg * kGdpState), beta((std::size_t) kL * kGdpR * kNg),
          alpha((std::size_t) kL * kNg), dt((std::size_t) kL * kNg), a((std::size_t) kL * kNg),
          z((std::size_t) kL * kNg * kGdpV), nw((std::size_t) kL * kNg * kGdpV), fresh((std::size_t) kL * kLd) {}
};

struct Dev {
    float *win, *cw, *state, *state_ref, *state_snap, *beta, *alpha, *dt, *a, *z, *nw;
    float *y, *y_ref, *hist, *hist_ref, *mixed, *mixed_ref;
    float *state_tail, *y_tail, *hist_tail, *mixed_tail;
    Dev() {
        const auto alloc = [](std::size_t n) {
            float* p = nullptr;
            CUDA_TRY(cudaMalloc((void**) &p, n * sizeof(float)));
            return p;
        };
        win = alloc((std::size_t) kL * kGdpConv * kLd);
        cw = alloc((std::size_t) kL * kGdpConv * kLd);
        state = alloc((std::size_t) kL * kNg * kGdpState + kTail);
        state_ref = alloc((std::size_t) kL * kNg * kGdpState + kTail);
        state_snap = alloc((std::size_t) kL * kNg * kGdpState);
        state_tail = state + (std::size_t) kL * kNg * kGdpState;
        beta = alloc((std::size_t) kL * kGdpR * kNg);
        alpha = alloc((std::size_t) kL * kNg);
        dt = alloc((std::size_t) kL * kNg);
        a = alloc((std::size_t) kL * kNg);
        z = alloc((std::size_t) kL * kNg * kGdpV);
        nw = alloc((std::size_t) kL * kNg * kGdpV);
        y = alloc((std::size_t) kL * kNg * kGdpV + kTail);
        y_ref = alloc((std::size_t) kL * kNg * kGdpV);
        y_tail = y + (std::size_t) kL * kNg * kGdpV;
        hist = alloc((std::size_t) kL * 3 * kLd + kTail);
        hist_ref = alloc((std::size_t) kL * 3 * kLd);
        hist_tail = hist + (std::size_t) kL * 3 * kLd;
        mixed = alloc((std::size_t) kL * kNg * kGdpCh + kTail);
        mixed_ref = alloc((std::size_t) kL * kNg * kGdpCh);
        mixed_tail = mixed + (std::size_t) kL * kNg * kGdpCh;
    }
};

GdpGroupsArgs layer_args(const Dev& d, int l, float* state, float* y, float* hist, float* mixed) {
    const std::size_t lo = (std::size_t) l;
    GdpGroupsArgs a{};
    a.conv_win = d.win + lo * kGdpConv * kLd;
    a.conv_w = d.cw + lo * kGdpConv * kLd;
    a.ldw = kLd;
    a.ld = kLd;
    a.q = 0;
    a.q_stride = kGdpS;
    a.k = kKBase;
    a.k_stride = kGdpS;
    a.k_step = kNg * kGdpS;
    a.v = kVBase;
    a.v_stride = kGdpV;
    a.v_step = kNg * kGdpV;
    a.alpha = d.alpha + lo * kNg;
    a.alpha_stride = 1;
    a.dt = d.dt + lo * kNg;
    a.dt_stride = 1;
    a.a = d.a + lo * kNg;
    a.a_stride = 1;
    a.beta = d.beta + lo * kGdpR * kNg;
    a.beta_stride = 1;
    a.beta_step = kNg;
    a.state = state + lo * kNg * kGdpState;
    a.z = d.z + lo * kNg * kGdpV;
    a.nw = d.nw + lo * kNg * kGdpV;
    a.eps_norm = 1e-5f;
    a.state_out = const_cast<float*>(a.state);
    a.y = y + lo * kNg * kGdpV;
    a.hist_out = hist + lo * 3 * kLd;
    a.mixed = mixed != nullptr ? mixed + lo * kNg * kGdpCh : nullptr;
    return a;
}

gdpchunk::GdpRowsArgs rows_args(const GdpGroupsArgs& a) {
    gdpchunk::GdpRowsArgs ra{};
    ra.row = a;
    ra.T = 1;
    ra.conv_row = kLd;
    ra.alpha_row = 24;
    ra.beta_row = 72;
    ra.z_row = kNg * kGdpV;
    ra.y_row = kNg * kGdpV;
    return ra;
}

gdppipe::GdpPipeArgs pipe_args(const GdpGroupsArgs& a, float* scr) {
    gdppipe::GdpPipeArgs p{};
    p.row = a;
    p.T = 1;
    p.ng = kNg;
    p.conv_row = kLd;
    p.alpha_row = 24;
    p.beta_row = 72;
    p.z_row = kNg * kGdpV;
    p.y_row = kNg * kGdpV;
    p.scr = scr;
    return p;
}

void upload(const std::vector<float>& v, float* p) {
    CUDA_TRY(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
}

std::vector<float> pull(const float* p, std::size_t n) {
    std::vector<float> v(n);
    CUDA_TRY(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

void poison_tail(float* tail) {
    std::vector<float> p((std::size_t) kTail, nan_value());
    CUDA_TRY(cudaMemcpy(tail, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
}

int memdiff(const std::vector<float>& a, const std::vector<float>& b) {
    int n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
    }
    return n;
}

struct Cmp {
    int diff = 0;
    int canary = 0;
    void add(const char* what, int n) {
        if (n) std::printf("    %-8s differs in %d floats\n", what, n);
        diff += n;
    }
};

void check_canary(const float* tail, Cmp& c) {
    const std::vector<float> got = pull(tail, (std::size_t) kTail);
    const float poison = nan_value();
    for (int i = 0; i < kTail; ++i) {
        if (std::memcmp(&got[i], &poison, sizeof(float)) != 0) ++c.canary;
    }
}

using Launch = std::function<cudaError_t()>;

Cmp compare_all(const Dev& d, const Launch& mine, bool with_mixed = true) {
    Cmp c;
    CUDA_TRY(mine());
    CUDA_TRY(cudaDeviceSynchronize());
    check_canary(d.state_tail, c);
    check_canary(d.y_tail, c);
    check_canary(d.hist_tail, c);
    if (with_mixed) check_canary(d.mixed_tail, c);
    for (int l = 0; l < kL; ++l) {
        const std::size_t lo = (std::size_t) l;
        c.add("state", memdiff(pull(d.state_ref + lo * kNg * kGdpState, (std::size_t) kNg * kGdpState),
                               pull(d.state + lo * kNg * kGdpState, (std::size_t) kNg * kGdpState)));
        c.add("y", memdiff(pull(d.y_ref + lo * kNg * kGdpV, (std::size_t) kNg * kGdpV),
                           pull(d.y + lo * kNg * kGdpV, (std::size_t) kNg * kGdpV)));
        c.add("hist", memdiff(pull(d.hist_ref + lo * 3 * kLd, (std::size_t) 3 * kLd),
                              pull(d.hist + lo * 3 * kLd, (std::size_t) 3 * kLd)));
        if (with_mixed) {
            c.add("mixed", memdiff(pull(d.mixed_ref + lo * kNg * kGdpCh, (std::size_t) kNg * kGdpCh),
                                   pull(d.mixed + lo * kNg * kGdpCh, (std::size_t) kNg * kGdpCh)));
        }
    }
    return c;
}

double time_layers(const Launch& fn, int iters, cudaEvent_t e0, cudaEvent_t e1) {
    CUDA_TRY(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) CUDA_TRY(fn());
    CUDA_TRY(cudaEventRecord(e1));
    CUDA_TRY(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
    return ms * 1e3 / (double) (iters * kL);
}

void print_load() {
    std::FILE* f = std::fopen("/proc/loadavg", "r");
    if (f == nullptr) return;
    char buf[128] = {};
    if (std::fgets(buf, sizeof buf, f) != nullptr) std::printf("box load (1/5/15 min): %s", buf);
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const int positions = argc > 2 ? std::atoi(argv[2]) : 4;
    int dev = 0;
    CUDA_TRY(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s, cc %d.%d, sm %d, clock %.0f MHz\n", dev, prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.clockRate * 1e-3);
    print_load();

    Host h;
    Dev d;
    {
        std::mt19937 rng(31u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::mt19937 r(32u);
        std::normal_distribution<float> nds(0.0f, 0.7f);
        for (float& x : h.win) x = nd(rng);
        for (float& x : h.cw) x = 0.5f * nd(rng);
        for (float& x : h.fresh) x = nd(rng);
        for (float& x : h.state) x = nds(r);
        for (float& x : h.z) x = nd(rng);
        for (float& x : h.nw) x = 0.8f + 0.4f * ud(rng);
        for (float& x : h.beta) x = 2.0f * ud(rng);
        for (std::size_t i = 0; i < h.alpha.size(); ++i) {
            h.alpha[i] = ud(rng);
            h.dt[i] = ud(rng);
            h.a[i] = -0.2f - 1.8f * std::fabs(ud(rng));
        }
    }
    upload(h.win, d.win);
    upload(h.cw, d.cw);
    upload(h.beta, d.beta);
    upload(h.alpha, d.alpha);
    upload(h.dt, d.dt);
    upload(h.a, d.a);
    upload(h.z, d.z);
    upload(h.nw, d.nw);
    upload(h.state, d.state);
    upload(h.state, d.state_ref);
    poison_tail(d.state_tail);
    poison_tail(d.y_tail);
    poison_tail(d.hist_tail);
    poison_tail(d.mixed_tail);

    float* scr = gdppipe::gdp_pipe_scratch(dev, kNg, 1, kLd);
    if (scr == nullptr) {
        std::printf("pipe scratch allocation failed\n");
        return 1;
    }

    const Launch ref_prod = [&d]() {
        for (int l = 0; l < kL; ++l) {
            CUDA_TRY(gdpfast::gdp_groups_step_fast(layer_args(d, l, d.state_ref, d.y_ref, d.hist_ref, d.mixed_ref),
                                                    kNg, nullptr));
        }
        return cudaSuccess;
    };
    const Launch ref_st3 = [&d]() {
        for (int l = 0; l < kL; ++l) {
            CUDA_TRY(gdpfast::gdp_groups_step_fast_st3<true>(layer_args(d, l, d.state, d.y, d.hist, d.mixed), kNg,
                                                             nullptr));
        }
        return cudaSuccess;
    };
    const Launch pipe2 = [&d]() {
        for (int l = 0; l < kL; ++l) {
            CUDA_TRY(gdpchunk::gdp_groups_rows_pipe(
                rows_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed)), kNg, nullptr));
        }
        return cudaSuccess;
    };
    const Launch fused1 = [&d]() {
        for (int l = 0; l < kL; ++l) {
            CUDA_TRY(gdpchunk::gdp_groups_step_decode_pipe(
                layer_args(d, l, d.state, d.y, d.hist, d.mixed), kNg, nullptr));
        }
        return cudaSuccess;
    };
    const Launch ticket256 = [&d, scr]() {
        for (int l = 0; l < kL; ++l) {
            CUDA_TRY(gdppipe::gdp_pipe_ticket_run<256>(
                pipe_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed), scr), nullptr));
        }
        return cudaSuccess;
    };
    const Launch ticket128 = [&d, scr]() {
        for (int l = 0; l < kL; ++l) {
            CUDA_TRY(gdppipe::gdp_pipe_ticket_run<128>(
                pipe_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed), scr), nullptr));
        }
        return cudaSuccess;
    };
    const Launch ticket512 = [&d, scr]() {
        for (int l = 0; l < kL; ++l) {
            CUDA_TRY(gdppipe::gdp_pipe_ticket_run<512>(
                pipe_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed), scr), nullptr));
        }
        return cudaSuccess;
    };
    const Launch prep_only = [&d, scr]() {
        for (int l = 0; l < kL; ++l) {
            gdppipe::gdp_pipe_prep_kernel<<<dim3(1u, (unsigned) kNg), kGdpS, 0, nullptr>>>(
                pipe_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed), scr));
        }
        return cudaGetLastError();
    };
    const Launch chain_only = [&d, scr]() {
        for (int l = 0; l < kL; ++l) {
            gdppipe::gdp_pipe_chain1_kernel<false><<<kNg, kGdpS, 0, nullptr>>>(
                pipe_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed), scr), nullptr);
        }
        return cudaGetLastError();
    };

    // ---- correctness: 32 layers x `positions` positions, the conv window advanced as the forward's arena does ----
    {
        upload(h.state, d.state);
        upload(h.state, d.state_ref);
        std::vector<float> newrow((std::size_t) kL * kLd);
        std::vector<std::pair<const char*, Launch>> variants = {
            {"fast_st3", ref_st3},
            {"pipe2", pipe2},
            {"fused1", fused1},
            {"ticket256", ticket256},
            {"ticket512", ticket512},
            {"ticket128", ticket128},
        };
        int bad = 0;
        for (int p = 0; p < positions; ++p) {
            if (p > 0) {
                for (int l = 0; l < kL; ++l) {
                    CUDA_TRY(cudaMemcpy(d.win + (std::size_t) l * kGdpConv * kLd,
                                        d.hist + (std::size_t) l * 3 * kLd, 3 * (std::size_t) kLd * sizeof(float),
                                        cudaMemcpyDeviceToDevice));
                    std::memcpy(&newrow[(std::size_t) l * kLd], &h.fresh[((std::size_t) (l + p) % kL) * kLd],
                                (std::size_t) kLd * sizeof(float));
                }
                for (int l = 0; l < kL; ++l) {
                    CUDA_TRY(cudaMemcpy(d.win + (std::size_t) l * kGdpConv * kLd + 3 * (std::size_t) kLd,
                                        &newrow[(std::size_t) l * kLd], (std::size_t) kLd * sizeof(float),
                                        cudaMemcpyHostToDevice));
                }
            }
            CUDA_TRY(cudaMemset(d.hist_ref, 0, (std::size_t) kL * 3 * kLd * sizeof(float)));
            CUDA_TRY(cudaMemset(d.hist, 0, (std::size_t) kL * 3 * kLd * sizeof(float)));
            CUDA_TRY(cudaMemcpy(d.state_snap, d.state, (std::size_t) kL * kNg * kGdpState * sizeof(float),
                                cudaMemcpyDeviceToDevice));
            CUDA_TRY(ref_prod());
            CUDA_TRY(cudaDeviceSynchronize());
            for (auto& v : variants) {
                CUDA_TRY(cudaMemcpy(d.state, d.state_snap, (std::size_t) kL * kNg * kGdpState * sizeof(float),
                                    cudaMemcpyDeviceToDevice));
                const Cmp c = compare_all(d, v.second);
                const bool pass = c.diff == 0 && c.canary == 0;
                bad += pass ? 0 : 1;
                std::printf("position %d, %-8s vs gdp_groups_step_fast: %s\n", p, v.first,
                            pass ? "bit-identical" : "DIVERGED");
            }
        }
        // the same, mixed null (the decode path with no dump armed): only state/y/hist are compared
        {
            CUDA_TRY(cudaMemcpy(d.state, d.state_snap, (std::size_t) kL * kNg * kGdpState * sizeof(float),
                                cudaMemcpyDeviceToDevice));
            CUDA_TRY(cudaMemcpy(d.state_ref, d.state_snap, (std::size_t) kL * kNg * kGdpState * sizeof(float),
                                cudaMemcpyDeviceToDevice));
            const auto ref_null = [&d]() {
                for (int l = 0; l < kL; ++l) {
                    CUDA_TRY(gdpfast::gdp_groups_step_fast(
                        layer_args(d, l, d.state_ref, d.y_ref, d.hist_ref, nullptr), kNg, nullptr));
                }
                return cudaSuccess;
            };
            CUDA_TRY(ref_null());
            CUDA_TRY(cudaDeviceSynchronize());
            CUDA_TRY(cudaMemcpy(d.state, d.state_snap, (std::size_t) kL * kNg * kGdpState * sizeof(float),
                                cudaMemcpyDeviceToDevice));
            const auto pipe_null = [&d]() {
                for (int l = 0; l < kL; ++l) {
                    CUDA_TRY(gdpchunk::gdp_groups_rows_pipe(
                        rows_args(layer_args(d, l, d.state, d.y, d.hist, nullptr)), kNg, nullptr));
                }
                return cudaSuccess;
            };
            const Cmp c = compare_all(d, pipe_null, false);
            const int diff = c.diff;
            const bool pass = diff == 0 && c.canary == 0;
            bad += pass ? 0 : 1;
            std::printf("mixed=null, pipe2 vs gdp_groups_step_fast: %s\n", pass ? "bit-identical" : "DIVERGED");
        }
        if (bad) {
            std::printf("FAILED: %d comparisons diverged\n", bad);
            return 1;
        }
        std::printf("all positions bit-identical (state, y, hist, mixed; canaries clean)\n");
    }

    // ---- timing: one token's 32 layers, interleaved repeats ----------------------------------------
    {
        upload(h.state, d.state);
        upload(h.state, d.state_ref);
        cudaEvent_t e0, e1;
        CUDA_TRY(cudaEventCreate(&e0));
        CUDA_TRY(cudaEventCreate(&e1));
        struct Var {
            const char* name;
            Launch fn;
        };
        const Launch prep256_only = [&d, scr]() {
            for (int l = 0; l < kL; ++l) {
                gdppipe::gdp_pipe_prep1_kernel<256, true><<<dim3(1u, (unsigned) kNg), 256, 0, nullptr>>>(
                    pipe_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed), scr));
            }
            return cudaGetLastError();
        };
        const Launch prep512_only = [&d, scr]() {
            for (int l = 0; l < kL; ++l) {
                gdppipe::gdp_pipe_prep1_kernel<512, true><<<dim3(1u, (unsigned) kNg), 512, 0, nullptr>>>(
                    pipe_args(layer_args(d, l, d.state, d.y, d.hist, d.mixed), scr));
            }
            return cudaGetLastError();
        };
        const Var vars[] = {
            {"fast_st3", ref_st3},     {"fast_subwarp", ref_prod}, {"pipe2", pipe2},
            {"fused1", fused1},        {"ticket256", ticket256},   {"ticket512", ticket512},
            {"ticket128", ticket128},  {"prep512", prep512_only},  {"chain1", chain_only},
        };
        constexpr int kNV = (int) (sizeof(vars) / sizeof(vars[0]));
        double best[kNV];
        for (double& x : best) x = 1e30;
        for (int w = 0; w < 8; ++w) {
            for (int i = 0; i < kNV; ++i) CUDA_TRY(vars[i].fn());
        }
        CUDA_TRY(cudaDeviceSynchronize());
        for (int r = 0; r < 7; ++r) {
            for (int i = 0; i < kNV; ++i) {
                best[i] = std::min(best[i], time_layers(vars[i].fn, iters, e0, e1));
            }
        }
        CUDA_TRY(cudaEventDestroy(e0));
        CUDA_TRY(cudaEventDestroy(e1));
        std::printf("\nus/layer at T=1, %d groups, 32 layers a repeat (min of 7 interleaved repeats of %d)\n", kNg,
                    iters);
        std::printf("  %-14s %10s %10s %10s\n", "variant", "us/layer", "us/token", "vs subwarp");
        for (int i = 0; i < kNV; ++i) {
            std::printf("  %-14s %10.3f %10.3f %9.2fx\n", vars[i].name, best[i], best[i] * kL,
                        best[1] / best[i]);
        }
        std::printf("  gdn stage, 32 layers: subwarp %.3f ms   pipe2 %.3f ms   fused1 %.3f ms   ticket512 %.3f ms\n",
                    best[1] * kL / 1000.0, best[2] * kL / 1000.0, best[3] * kL / 1000.0, best[5] * kL / 1000.0);
    }

    // ---- one layer's launches, event apart, to show what a launch costs at this size ------------------
    {
        cudaEvent_t e0, e1;
        CUDA_TRY(cudaEventCreate(&e0));
        CUDA_TRY(cudaEventCreate(&e1));
        const auto one = [&](const Launch& f) {
            double best = 1e30;
            for (int r = 0; r < 50; ++r) {
                CUDA_TRY(cudaEventRecord(e0));
                CUDA_TRY(f());
                CUDA_TRY(cudaEventRecord(e1));
                CUDA_TRY(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
                best = std::min(best, (double) ms * 1000.0);
            }
            return best;
        };
        const auto one_sub = [&]() {
            GdpGroupsArgs a = layer_args(d, 0, d.state, d.y, d.hist, d.mixed);
            return gdpfast::gdp_groups_step_fast(a, kNg, nullptr);
        };
        const auto one_pipe = [&]() {
            return gdpchunk::gdp_groups_rows_pipe(rows_args(layer_args(d, 0, d.state, d.y, d.hist, d.mixed)), kNg,
                                                  nullptr);
        };
        const auto one_tick = [&]() {
            return gdppipe::gdp_pipe_ticket_run<512>(pipe_args(layer_args(d, 0, d.state, d.y, d.hist, d.mixed), scr),
                                                     nullptr);
        };
        const auto one_tick1 = [&]() {
            return gdpchunk::gdp_groups_step_decode_pipe(layer_args(d, 0, d.state, d.y, d.hist, d.mixed), kNg,
                                                         nullptr);
        };
        const auto one_prep = [&]() {
            gdppipe::gdp_pipe_prep_kernel<<<dim3(1u, (unsigned) kNg), kGdpS, 0, nullptr>>>(
                pipe_args(layer_args(d, 0, d.state, d.y, d.hist, d.mixed), scr));
            return cudaGetLastError();
        };
        const auto one_chain = [&]() {
            gdppipe::gdp_pipe_chain1_kernel<false><<<kNg, kGdpS, 0, nullptr>>>(
                pipe_args(layer_args(d, 0, d.state, d.y, d.hist, d.mixed), scr), nullptr);
            return cudaGetLastError();
        };
        std::printf("\none layer, event time (us):  subwarp %.3f   two-launch %.3f   ticket512 %.3f   "
                    "fused1 %.3f   (prep128 %.3f + chain1 %.3f)\n",
                    one(one_sub), one(one_pipe), one(one_tick), one(one_tick1), one(one_prep), one(one_chain));
        CUDA_TRY(cudaEventDestroy(e0));
        CUDA_TRY(cudaEventDestroy(e1));
    }
    {
        unsigned long long* dclk = nullptr;
        CUDA_TRY(cudaMalloc((void**) &dclk, 4 * sizeof(unsigned long long)));
        CUDA_TRY(cudaMemset(dclk, 0, 4 * sizeof(unsigned long long)));
        const auto p0 = pipe_args(layer_args(d, 0, d.state, d.y, d.hist, d.mixed), scr);
        for (int i = 0; i < 40; ++i) {
            gdppipe::gdp_pipe_prep1_kernel<512, true><<<dim3(1u, (unsigned) kNg), 512, 0, nullptr>>>(p0);
            gdppipe::gdp_pipe_chain1_kernel<true><<<kNg, kGdpS, 0, nullptr>>>(p0, dclk);
        }
        CUDA_TRY(cudaDeviceSynchronize());
        unsigned long long c[4] = {};
        CUDA_TRY(cudaMemcpy(c, dclk, sizeof(c), cudaMemcpyDeviceToHost));
        const double mhz = prop.clockRate * 1e-3;
        std::printf("  chain1 block 0 lane 0 cycles: load %llu  updates %llu  norm+y+drain %llu  total %llu "
                    "(%.3f us)\n", c[0], c[1], c[2], c[3], (double) c[3] / mhz);
        CUDA_TRY(cudaFree(dclk));
    }
    {
        unsigned long long* dclk = nullptr;
        CUDA_TRY(cudaMalloc((void**) &dclk, 32 * sizeof(unsigned long long)));
        CUDA_TRY(cudaMemset(dclk, 0, 32 * sizeof(unsigned long long)));
        const GdpGroupsArgs a0 = layer_args(d, 0, d.state, d.y, d.hist, d.mixed);
        for (int i = 0; i < 40; ++i) {
            gdppipe::gdp_pipe_fused1_kernel<true><<<kNg, 4 * kGdpS, 0, nullptr>>>(a0, dclk);
        }
        CUDA_TRY(cudaDeviceSynchronize());
        unsigned long long c[32] = {};
        CUDA_TRY(cudaMemcpy(c, dclk, sizeof(c), cudaMemcpyDeviceToHost));
        const double mhz = prop.clockRate * 1e-3;
        std::printf("  fused1 block 0 lane 0 cycles: state-load %llu  prologue %llu  chain %llu  norm+y %llu  "
                    "drain %llu  total %llu (%.3f us)\n",
                    c[0], c[1], c[2], c[3], c[4], c[0] + c[1] + c[2] + c[3] + c[4],
                    (double) (c[0] + c[1] + c[2] + c[3] + c[4]) / mhz);
        std::printf("  fused1 per-block body cycles:");
        for (int g = 0; g < kNg; ++g) std::printf(" %llu", c[8 + g]);
        std::printf("  (max %.3f us)\n", (double) *std::max_element(c + 8, c + 8 + kNg) / mhz);
        CUDA_TRY(cudaFree(dclk));
    }
    return 0;
}
