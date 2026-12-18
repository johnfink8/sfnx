// The column-split per-row GDN step of src/chonk_gdp_colsplit.cuh against the production per-row kernel
// gdp_groups_step_fast_st_kernel (src/chonk_gdp_fast.cuh), on the real shape: 32 GDN layers, 12 groups a card,
// conv 4, v 64.
//
// Checks, all bitwise (memcmp over every float):
//   - one position against the true oracle, gdp_group_step (src/chonk_gdp.cuh), whose 128 state columns 64..127 are
//     prefilled with NaN: no output may read them, and the live columns, y, hist and mixed have to match each split
//     the same way;
//   - every position against gdp_groups_step_fast_st_kernel on identical per-layer conv windows. The window is
//     shifted forward after each position (hist_out rows 1,2,3 become rows 0,1,2) and row 3 is refilled, so the
//     state and the conv history both advance;
//   - NaN canaries past every state buffer: an unguarded column index is the plausible bug here (blockIdx.x /
//     SPLIT and part * KC are the new indexing).
//
// Timings are cudaEvents around a loop of 32 launches (one token's worth of layers), min of interleaved repeats, and
// are quoted per launch, which for this one-launch-a-layer kernel is the per-layer number.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src \
//       tools/chonk_gdp_colsplit_test.cu -o /tmp/chonk_gdp_colsplit_test
// Run (a GPU lock is the caller's business; the timings want an idle card):
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_gdp_colsplit_test [iters] [positions]

#include "chonk_gdp_fast.cuh"  // first: it includes chonk_gdp_colsplit.cuh at its end
#include "chonk_gdp_colsplit.cuh"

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

constexpr int kNg = 12;             // groups a card
constexpr int kL = 32;              // GDN layers a token
constexpr int kGS = kGdpS * kGdpS;  // the oracle's per-group state, all 128 columns
constexpr int kState = kGdpState;   // a compact kernel's per-group state, columns 0..kGdpV-1
constexpr int kTail = 4096;
constexpr int kLd = kNg * kGdpCh;
constexpr int kKBase = kNg * kGdpS;
constexpr int kVBase = kNg * kGdpS + kGdpR * kNg * kGdpS;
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
          state((std::size_t) kL * kNg * kState), beta((std::size_t) kL * kGdpR * kNg),
          alpha((std::size_t) kL * kNg), dt((std::size_t) kL * kNg), a((std::size_t) kL * kNg),
          z((std::size_t) kL * kNg * kGdpV), nw((std::size_t) kL * kNg * kGdpV),
          fresh((std::size_t) kL * kLd) {}
};

struct Dev {
    float *win, *cw, *state, *state_ref, *state_snap, *state_full, *beta, *alpha, *dt, *a, *z, *nw;
    float *y, *y_ref, *hist, *hist_ref, *mixed, *mixed_ref;
    float *state_tail, *state_ref_tail, *full_tail;
    Dev() {
        const auto alloc = [](std::size_t n) {
            float* p = nullptr;
            CUDA_TRY(cudaMalloc((void**) &p, n * sizeof(float)));
            return p;
        };
        win = alloc((std::size_t) kL * kGdpConv * kLd);
        cw = alloc((std::size_t) kL * kGdpConv * kLd);
        state = alloc((std::size_t) kL * kNg * kState + kTail);
        state_ref = alloc((std::size_t) kL * kNg * kState + kTail);
        state_snap = alloc((std::size_t) kL * kNg * kState);
        state_full = alloc((std::size_t) kL * kNg * kGS + kTail);
        state_tail = state + (std::size_t) kL * kNg * kState;
        state_ref_tail = state_ref + (std::size_t) kL * kNg * kState;
        full_tail = state_full + (std::size_t) kL * kNg * kGS;
        beta = alloc((std::size_t) kL * kGdpR * kNg);
        alpha = alloc((std::size_t) kL * kNg);
        dt = alloc((std::size_t) kL * kNg);
        a = alloc((std::size_t) kL * kNg);
        z = alloc((std::size_t) kL * kNg * kGdpV);
        nw = alloc((std::size_t) kL * kNg * kGdpV);
        y = alloc((std::size_t) kL * kNg * kGdpV);
        y_ref = alloc((std::size_t) kL * kNg * kGdpV);
        hist = alloc((std::size_t) kL * 3 * kLd);
        hist_ref = alloc((std::size_t) kL * 3 * kLd);
        mixed = alloc((std::size_t) kL * kNg * kGdpCh);
        mixed_ref = alloc((std::size_t) kL * kNg * kGdpCh);
    }
};

GdpGroupsArgs layer_args(const Dev& d, int L, float* state, float* y, float* hist, float* mixed) {
    const std::size_t lo = (std::size_t) L;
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
    a.state = state + lo * kNg * kState;
    a.z = d.z + lo * kNg * kGdpV;
    a.nw = d.nw + lo * kNg * kGdpV;
    a.eps_norm = 1e-5f;
    a.state_out = const_cast<float*>(a.state);
    a.y = y + lo * kNg * kGdpV;
    a.hist_out = hist + lo * 3 * kLd;
    a.mixed = mixed + lo * kNg * kGdpCh;
    return a;
}

GdpStepArgs per_group_args(const Dev& d, const Host& h, int L, int gl) {
    const std::size_t lo = (std::size_t) L;
    GdpStepArgs a{};
    a.conv_win = d.win + lo * kGdpConv * kLd;
    a.conv_w = d.cw + lo * kGdpConv * kLd;
    a.ldw = kLd;
    a.ch.q = gl * kGdpS;
    a.ch.k = kKBase + gl * kGdpS;
    a.ch.k_step = kNg * kGdpS;
    a.ch.v = kVBase + gl * kGdpV;
    a.ch.v_step = kNg * kGdpV;
    a.ch.ld = kLd;
    a.alpha = h.alpha[lo * kNg + gl];
    a.dt = h.dt[lo * kNg + gl];
    a.a = h.a[lo * kNg + gl];
    for (int r = 0; r < kGdpR; ++r) {
        a.beta[r] = h.beta[lo * kGdpR * kNg + (std::size_t) r * kNg + gl];
    }
    a.state_in = d.state_full + lo * kNg * kGS + (std::size_t) gl * kGS;
    a.z = d.z + lo * kNg * kGdpV + (std::size_t) gl * kGdpV;
    a.nw = d.nw + lo * kNg * kGdpV + (std::size_t) gl * kGdpV;
    a.eps_norm = 1e-5f;
    a.state_out = const_cast<float*>(a.state_in);
    a.y = d.y_ref + lo * kNg * kGdpV + (std::size_t) gl * kGdpV;
    a.hist_out = d.hist_ref + lo * 3 * kLd;
    a.mixed = d.mixed_ref + lo * kNg * kGdpCh + (std::size_t) gl * kGdpCh;
    return a;
}

void poison_tail(float* tail) {
    std::vector<float> p((std::size_t) kTail, nan_value());
    CUDA_TRY(cudaMemcpy(tail, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void upload(const std::vector<float>& v, float* p) {
    CUDA_TRY(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
}

std::vector<float> pull(const float* p, std::size_t n) {
    std::vector<float> v(n);
    CUDA_TRY(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

void fill_case(Host& h, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::mt19937 r(seed + 1u);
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

struct Cmp {
    int diff = 0;
    int canary = 0;
    void add(const char* what, int n) {
        if (n) std::printf("    %-8s differs in %d floats\n", what, n);
        diff += n;
    }
};

int memdiff(const std::vector<float>& a, const std::vector<float>& b) {
    int n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
    }
    return n;
}

void check_canary(float* tail, Cmp& c) {
    const std::vector<float> got = pull(tail, (std::size_t) kTail);
    const float poison = nan_value();
    for (int i = 0; i < kTail; ++i) {
        if (std::memcmp(&got[i], &poison, sizeof(float)) != 0) ++c.canary;
    }
}

using Launch = std::function<cudaError_t(int L)>;

// one position, all 32 layers: mine against the reference kernel's buffers
Cmp compare_all(const Host& h, Dev& d, Launch mine) {
    Cmp c;
    CUDA_TRY(mine(kL));
    CUDA_TRY(cudaDeviceSynchronize());
    check_canary(d.state_tail, c);
    for (int L = 0; L < kL; ++L) {
        const std::size_t lo = (std::size_t) L;
        c.add("state", memdiff(pull(d.state_ref + lo * kNg * kState, (std::size_t) kNg * kState),
                               pull(d.state + lo * kNg * kState, (std::size_t) kNg * kState)));
        c.add("y", memdiff(pull(d.y_ref + lo * kNg * kGdpV, (std::size_t) kNg * kGdpV),
                           pull(d.y + lo * kNg * kGdpV, (std::size_t) kNg * kGdpV)));
        c.add("hist", memdiff(pull(d.hist_ref + lo * 3 * kLd, (std::size_t) 3 * kLd),
                              pull(d.hist + lo * 3 * kLd, (std::size_t) 3 * kLd)));
        c.add("mixed", memdiff(pull(d.mixed_ref + lo * kNg * kGdpCh, (std::size_t) kNg * kGdpCh),
                               pull(d.mixed + lo * kNg * kGdpCh, (std::size_t) kNg * kGdpCh)));
    }
    (void) h;
    return c;
}

double time_layers(const Launch& fn, int iters, cudaEvent_t e0, cudaEvent_t e1) {
    CUDA_TRY(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) fn(kL);
    CUDA_TRY(cudaEventRecord(e1));
    CUDA_TRY(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
    return ms * 1e3 / (double) (iters * kL);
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

    Host h;
    Dev d;
    fill_case(h, 31u);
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
    poison_tail(d.state_ref_tail);
    poison_tail(d.full_tail);

    // the oracle's own copy: the compact state in columns 0..63, NaN in the dead ones (no launch may read them)
    {
        std::vector<float> full((std::size_t) kL * kNg * kGS);
        for (std::size_t i = 0; i < full.size(); ++i) full[i] = nan_value();
        for (int L = 0; L < kL; ++L) {
            for (int gl = 0; gl < kNg; ++gl) {
                for (int j = 0; j < kGdpV; ++j) {
                    const float* src = &h.state[((std::size_t) L * kNg + gl) * kState + (std::size_t) j * kGdpS];
                    float* dst = &full[((std::size_t) L * kNg + gl) * kGS + (std::size_t) j * kGdpS];
                    std::memcpy(dst, src, (std::size_t) kGdpS * sizeof(float));
                }
            }
        }
        upload(full, d.state_full);
    }

    const Launch ref_st = [&d](int L) {
        for (int l = 0; l < L; ++l) {
            CUDA_TRY(gdpfast::gdp_groups_step_fast_st(layer_args(d, l, d.state_ref, d.y_ref, d.hist_ref,
                                                                 d.mixed_ref),
                                                      kNg, nullptr));
        }
        return cudaSuccess;
    };
    struct Variant {
        const char* name;
        Launch fn;
    };
    const Variant variants[] = {
        // the two kernels the split is measured against: the production dispatch (src/chonk_gdp_subwarp.cuh) and the
        // 128-thread staged kernel it replaced, in the same window as the splits
        {"subwarp",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpsub::gdp_groups_step_subwarp(layer_args(d, l, d.state, d.y, d.hist, d.mixed), kNg,
                                                          nullptr));
             }
             return cudaSuccess;
         }},
        {"st3",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpfast::gdp_groups_step_fast_st3<true>(layer_args(d, l, d.state, d.y, d.hist, d.mixed),
                                                                  kNg, nullptr));
             }
             return cudaSuccess;
         }},
        {"cols2",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpcol::gdp_groups_step_colsplit<2>(layer_args(d, l, d.state, d.y, d.hist, d.mixed), kNg,
                                                              nullptr));
             }
             return cudaSuccess;
         }},
        {"cols4",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpcol::gdp_groups_step_colsplit<4>(layer_args(d, l, d.state, d.y, d.hist, d.mixed), kNg,
                                                              nullptr));
             }
             return cudaSuccess;
         }},
        {"cols8",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpcol::gdp_groups_step_colsplit<8>(layer_args(d, l, d.state, d.y, d.hist, d.mixed), kNg,
                                                              nullptr));
             }
             return cudaSuccess;
         }},
        {"cols16",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpcol::gdp_groups_step_colsplit<16>(layer_args(d, l, d.state, d.y, d.hist, d.mixed), kNg,
                                                               nullptr));
             }
             return cudaSuccess;
         }},
        {"cols2e",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpcol::gdp_groups_step_colsplit_epi<2>(layer_args(d, l, d.state, d.y, d.hist, d.mixed),
                                                                  kNg, nullptr));
             }
             return cudaSuccess;
         }},
        {"cols4e",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpcol::gdp_groups_step_colsplit_epi<4>(layer_args(d, l, d.state, d.y, d.hist, d.mixed),
                                                                  kNg, nullptr));
             }
             return cudaSuccess;
         }},
        {"cols8e",
         [&d](int L) {
             for (int l = 0; l < L; ++l) {
                 CUDA_TRY(gdpcol::gdp_groups_step_colsplit_epi<8>(layer_args(d, l, d.state, d.y, d.hist, d.mixed),
                                                                  kNg, nullptr));
             }
             return cudaSuccess;
         }},
    };
    constexpr int kNV = (int) (sizeof(variants) / sizeof(variants[0]));

    // ---- position 0: the true oracle (128-column state, dead columns NaN) ----------------------------
    {
        upload(h.state, d.state_ref);
        for (int L = 0; L < kL; ++L) {
            for (int gl = 0; gl < kNg; ++gl) {
                CUDA_TRY(gdp_group_step(per_group_args(d, h, L, gl), nullptr));
            }
        }
        CUDA_TRY(cudaDeviceSynchronize());
        {
            Cmp c;
            check_canary(d.full_tail, c);
            const std::vector<float> sr = pull(d.state_full, (std::size_t) kL * kNg * kGS);
            int bad = 0;
            for (int L = 0; L < kL; ++L) {
                for (int gl = 0; gl < kNg; ++gl) {
                    for (int j = 0; j < kGdpV; ++j) {
                        for (int i = 0; i < kGdpS; ++i) {
                            if (!std::isfinite(sr[((std::size_t) L * kNg + gl) * kGS + (std::size_t) j * kGdpS + i])) {
                                ++bad;
                            }
                        }
                    }
                }
            }
            std::printf("oracle (gdp_group_step, 128 columns, dead columns NaN): canary %d non-finite %d\n",
                        c.canary, bad);
            if (c.canary || bad) {
                std::printf("FAILED: the oracle harness is not clean\n");
                return 1;
            }
        }
        // the oracle's live columns, gathered once; every split has to reproduce them
        const std::vector<float> sr = pull(d.state_full, (std::size_t) kL * kNg * kGS);
        std::vector<float> sr_keep((std::size_t) kL * kNg * kState);
        for (int L = 0; L < kL; ++L) {
            for (int gl = 0; gl < kNg; ++gl) {
                for (int j = 0; j < kGdpV; ++j) {
                    for (int i = 0; i < kGdpS; ++i) {
                        sr_keep[((std::size_t) L * kNg + gl) * kState + (std::size_t) j * kGdpS + i] =
                            sr[((std::size_t) L * kNg + gl) * kGS + (std::size_t) j * kGdpS + i];
                    }
                }
            }
        }
        for (int v = 0; v < kNV; ++v) {
            upload(h.state, d.state);  // the oracle stepped the reference's copy, not this one
            CUDA_TRY(variants[v].fn(kL));
            CUDA_TRY(cudaDeviceSynchronize());
            Cmp c;
            check_canary(d.state_tail, c);
            c.add("state", memdiff(sr_keep, pull(d.state, (std::size_t) kL * kNg * kState)));
            c.add("y", memdiff(pull(d.y_ref, (std::size_t) kL * kNg * kGdpV),
                               pull(d.y, (std::size_t) kL * kNg * kGdpV)));
            c.add("hist", memdiff(pull(d.hist_ref, (std::size_t) kL * 3 * kLd),
                                  pull(d.hist, (std::size_t) kL * 3 * kLd)));
            c.add("mixed", memdiff(pull(d.mixed_ref, (std::size_t) kL * kNg * kGdpCh),
                                   pull(d.mixed, (std::size_t) kL * kNg * kGdpCh)));
            const bool pass = c.diff == 0 && c.canary == 0;
            std::printf("position 0, %-8s vs gdp_group_step: %s\n", variants[v].name,
                        pass ? "bit-identical" : "DIVERGED");
            if (!pass) return 1;
        }
    }

    // ---- positions: mine vs gdp_groups_step_fast_st_kernel over a shifting conv window ---------------
    {
        upload(h.state, d.state);
        upload(h.state, d.state_ref);
        std::vector<float> newrow((std::size_t) kL * kLd);
        bool ok = true;
        for (int p = 0; p < positions; ++p) {
            if (p > 0) {
                // the window advances the way the forward's arena does: hist rows 1,2,3 -> rows 0,1,2
                for (int L = 0; L < kL; ++L) {
                    CUDA_TRY(cudaMemcpy(d.win + (std::size_t) L * kGdpConv * kLd,
                                        d.hist + (std::size_t) L * 3 * kLd,
                                        3 * (std::size_t) kLd * sizeof(float), cudaMemcpyDeviceToDevice));
                    std::memcpy(&newrow[(std::size_t) L * kLd], &h.fresh[((std::size_t) (L + p) % kL) * kLd],
                                (std::size_t) kLd * sizeof(float));
                }
                // row 3 is per layer (rows 0..2 came from the hist copy above)
                for (int L = 0; L < kL; ++L) {
                    CUDA_TRY(cudaMemcpy(d.win + (std::size_t) L * kGdpConv * kLd + 3 * (std::size_t) kLd,
                                        &newrow[(std::size_t) L * kLd],
                                        (std::size_t) kLd * sizeof(float), cudaMemcpyHostToDevice));
                }
                CUDA_TRY(cudaMemset(d.hist_ref, 0, (std::size_t) kL * 3 * kLd * sizeof(float)));
            }
            CUDA_TRY(cudaMemset(d.hist, 0, (std::size_t) kL * 3 * kLd * sizeof(float)));
            CUDA_TRY(cudaMemcpy(d.state_snap, d.state, (std::size_t) kL * kNg * kState * sizeof(float),
                                cudaMemcpyDeviceToDevice));
            CUDA_TRY(ref_st(kL));
            CUDA_TRY(cudaDeviceSynchronize());
            for (int v = 0; v < kNV; ++v) {
                // every variant advances its own copy from the same pre-position state the reference had
                CUDA_TRY(cudaMemcpy(d.state, d.state_snap, (std::size_t) kL * kNg * kState * sizeof(float),
                                    cudaMemcpyDeviceToDevice));
                const Cmp c = compare_all(h, d, variants[v].fn);
                const bool pass = c.diff == 0 && c.canary == 0;
                ok &= pass;
                std::printf("position %d, %-8s vs gdp_groups_step_fast_st: %s\n", p, variants[v].name,
                            pass ? "bit-identical" : "DIVERGED");
            }
        }
        if (!ok) std::printf("FAILED: a variant diverged\n");
        else std::printf("all positions bit-identical (state, y, hist, mixed; canaries clean)\n");
    }

    // ---- timing: one token's 32 layers, interleaved repeats -------------------------------------------
    {
        upload(h.state, d.state);
        upload(h.state, d.state_ref);
        cudaEvent_t e0, e1;
        CUDA_TRY(cudaEventCreate(&e0));
        CUDA_TRY(cudaEventCreate(&e1));
        const int nv = kNV + 1;
        std::vector<double> best((std::size_t) nv, 1e30);
        for (int i = 0; i < nv; ++i) {
            const Launch& f = i == 0 ? ref_st : variants[i - 1].fn;
            for (int w = 0; w < 8; ++w) f(kL);
        }
        CUDA_TRY(cudaDeviceSynchronize());
        for (int r = 0; r < 7; ++r) {
            for (int i = 0; i < nv; ++i) {
                const Launch& f = i == 0 ? ref_st : variants[i - 1].fn;
                best[(std::size_t) i] = std::min(best[(std::size_t) i], time_layers(f, iters, e0, e1));
            }
        }
        CUDA_TRY(cudaEventDestroy(e0));
        CUDA_TRY(cudaEventDestroy(e1));
        std::printf("  %-14s %12s %12s %10s\n", "variant", "us/launch", "us/token", "vs st");
        std::printf("  %-14s %12.3f %12.3f %10s\n", "fast_st (ref)", best[0], best[0] * kL, "-");
        for (int i = 0; i < kNV; ++i) {
            std::printf("  %-14s %12.3f %12.3f %9.2fx\n", variants[i].name, best[(std::size_t) i + 1],
                        best[(std::size_t) i + 1] * kL, best[0] / best[(std::size_t) i + 1]);
        }
    }

    // ---- phases: the last CTA of group 0 --------------------------------------------------------------
    {
        unsigned long long* dclk = nullptr;
        CUDA_TRY(cudaMalloc((void**) &dclk, 8 * sizeof(unsigned long long)));
        const double mhz = prop.clockRate * 1e-3;
        const char* const names[7] = {"ld", "prol", "upd", "st", "park", "ynorm", "total"};
        for (int v = 0; v < kNV; ++v) {
            CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
            const GdpGroupsArgs a = layer_args(d, 0, d.state, d.y, d.hist, d.mixed);
            for (int i = 0; i < 40; ++i) {
                switch (v) {
                    case 2: CUDA_TRY(gdpcol::gdp_groups_step_colsplit_clk<2>(a, kNg, dclk)); break;
                    case 3: CUDA_TRY(gdpcol::gdp_groups_step_colsplit_clk<4>(a, kNg, dclk)); break;
                    case 4: CUDA_TRY(gdpcol::gdp_groups_step_colsplit_clk<8>(a, kNg, dclk)); break;
                    case 5: CUDA_TRY(gdpcol::gdp_groups_step_colsplit_clk<16>(a, kNg, dclk)); break;
                    default: break;
                }
            }
            if (v < 2 || v >= 6) continue;
            CUDA_TRY(cudaDeviceSynchronize());
            unsigned long long c[8] = {};
            CUDA_TRY(cudaMemcpy(c, dclk, sizeof(c), cudaMemcpyDeviceToHost));
            std::printf("  %-14s", variants[v].name);
            for (int i = 0; i < 7; ++i) std::printf("  %s %llu", names[i], c[i]);
            std::printf("  = %.3f us\n", (double) c[6] / mhz);
        }
        CUDA_TRY(cudaFree(dclk));
    }
    return 0;
}
