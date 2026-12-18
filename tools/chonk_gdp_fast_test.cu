// 12-CTA GDP launch variants on the real shape (12 groups/card, conv 4, v 64), state per group [kGdpS][kGdpV]:
//   "12 CTA reg"      gdp_groups_step_reg<1>       12 CTAs x 128 thr, live state column in registers
//   "12 CTA fastreg"  gdp_groups_step_fast_reg     the same, prologue first (whole register file for the norms)
//   "12 CTA fast_st"  gdp_groups_step_fast_st      the same, state staged through a 33 KB smem stair: coalesced I/O
//   "12 CTA prod"     gdp_groups_step_fast         the production dispatch (gdp_fast_use_staged ? st3 : _reg)
//   "6 CTA reg"       gdp_groups_step_reg<2>       2 groups per CTA (packing probe)
//   "3 CTA reg"       gdp_groups_step_reg<4>       4 groups per CTA (packing probe)
//   "12 CTA reg4ac"   gdp_groups_step_reg4acc      4 accumulators per delta dot (probe, reassociated)
//
// second round, the column-split and layout probes (all bit-identical, see src/chonk_gdp_fast.cuh's note):
//   "12 CTA fast_st2" gdp_groups_step_fast_st2<false>  float4 stair load, block-wide q/k rescale + y store
//   "12 CTA st2c"     gdp_groups_step_fast_st2<true>   the same with the 8-wide norm prefetch
//   "12 CTA st3"      gdp_groups_step_fast_st3<true>   production: the state loaded into the column's registers,
//   "12 CTA st3i"     gdp_groups_step_fast_st3<false>  only the store staged (i: no norm prefetch)
//   "12 CTA st3b"     gdp_groups_step_fast_st3b<true>  the conv's loads issued unconditionally (clamped tail)
//   "24 CTA split2"   gdp_groups_step_fast_split<2>    one group over 2 CTAs by state column + a y-epilogue launch
//   "48 CTA split4"   gdp_groups_step_fast_split<4>    the same over 4 CTAs
//   "6 CTA pack2"     gdp_groups_step_pack2           two groups per CTA, two warps per group
//   "12 CTA warpc"    gdp_groups_step_fast_warp       one warp per two state columns
//
// The last block also times the isolated prologue, the isolated epilogue, and each staged kernel's phases.
//
// Every variant is checked bit-for-bit against 12 separate gdp_group_step launches (src/chonk_gdp.cuh), both with a
// separate output buffer and with state_in == state_out as the forward runs it. The oracle keeps all 128 state
// columns; a variant keeps the 64 live ones, so the comparison gathers the oracle's columns 0..63.
//
// Two properties are asserted beyond the values:
//   - the oracle's columns 64..127 are prefilled with NaN: no output may read them, so the live columns, y, hist and
//     mixed have to come out exactly as if the dead columns did not exist (this is what makes dropping them legal);
//   - every state buffer is followed by a NaN canary no launch may write: an unguarded lane >= kGdpV is the one
//     plausible bug here, and its stray store lands in the canary (last group) or in the next group's live state.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src tools/chonk_gdp_fast_test.cu \
//       -o /tmp/chonk_gdp_fast_test
// Run (idle card; the timings are the min of 7 interleaved repeats):
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_gdp_fast_test [iters]

#include "chonk_gdp_fast.cuh"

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

constexpr int kNg = 12;
constexpr int kS = kGdpS;
constexpr int kGS = kGdpS * kGdpS;  // the oracle's per-group state, all 128 columns
constexpr int kState = kGdpState;   // a group kernel's per-group state, columns 0..kGdpV-1
constexpr int kTail = 4096;         // canary floats past every state buffer
constexpr int kLd = kNg * kGdpCh;
constexpr int kKBase = kNg * kS;
constexpr int kVBase = kNg * kS + kGdpR * kNg * kS;

// 0x7f800001: a signalling NaN payload, so a stray store is bitwise distinguishable and poisons any later read
const std::vector<float>& poison_values() {
    static const std::vector<float> v = [] {
        std::vector<float> p(kTail);
        const std::uint32_t bits = 0x7f800001u;
        for (float& x : p) std::memcpy(&x, &bits, sizeof(float));
        return p;
    }();
    return v;
}

struct Host {
    std::vector<float> win, cw, state, state_keep, beta, alpha, dt, a, z, nw;
    Host()
        : win((std::size_t) kGdpConv * kLd), cw((std::size_t) kGdpConv * kLd), state((std::size_t) kNg * kGS),
          state_keep((std::size_t) kNg * kState), beta((std::size_t) kGdpR * kNg), alpha(kNg), dt(kNg), a(kNg),
          z((std::size_t) kNg * kGdpV), nw((std::size_t) kNg * kGdpV) {}
};

struct Dev {
    float *win, *cw, *state, *beta, *alpha, *dt, *a, *z, *nw;
    float *state_out, *y, *hist, *mixed;
    float *state_ref, *y_ref, *hist_ref, *mixed_ref;
    float *state_tail, *state_out_tail, *state_ref_tail;  // kTail floats each, right past the state blocks
    Dev() {
        const auto alloc = [](std::size_t n) {
            float* p = nullptr;
            CUDA_TRY(cudaMalloc((void**) &p, n * sizeof(float)));
            return p;
        };
        win = alloc((std::size_t) kGdpConv * kLd);
        cw = alloc((std::size_t) kGdpConv * kLd);
        state = alloc((std::size_t) kNg * kState + kTail);
        state_out = alloc((std::size_t) kNg * kState + kTail);
        state_ref = alloc((std::size_t) kNg * kGS + kTail);
        state_tail = state + (std::size_t) kNg * kState;
        state_out_tail = state_out + (std::size_t) kNg * kState;
        state_ref_tail = state_ref + (std::size_t) kNg * kGS;
        beta = alloc((std::size_t) kGdpR * kNg);
        alpha = alloc(kNg);
        dt = alloc(kNg);
        a = alloc(kNg);
        z = alloc((std::size_t) kNg * kGdpV);
        nw = alloc((std::size_t) kNg * kGdpV);
        y = alloc((std::size_t) kNg * kGdpV);
        hist = alloc((std::size_t) 3 * kLd);
        mixed = alloc((std::size_t) kNg * kGdpCh);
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
    for (int r = 0; r < kGdpR; ++r) a.beta[r] = h.beta[r * kNg + gl];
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

void poison_tail(float* tail) {
    upload(poison_values(), tail);
}

// the case's state; the oracle-only columns kGdpV..kGdpS-1 are NaN, so reading one anywhere shows up as a divergence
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
    // the compact state a group kernel sees, and the NaN-filled dead columns of the oracle's copy
    const std::uint32_t nan_bits = 0x7f800001u;
    for (int gl = 0; gl < kNg; ++gl) {
        for (int j = 0; j < kGdpS; ++j) {
            float* src = &h.state[(std::size_t) gl * kGS + (std::size_t) j * kGdpS];
            if (j < kGdpV) {
                std::memcpy(&h.state_keep[(std::size_t) gl * kState + (std::size_t) j * kGdpS], src,
                            (std::size_t) kGdpS * sizeof(float));
            } else {
                for (int i = 0; i < kGdpS; ++i) std::memcpy(&src[i], &nan_bits, sizeof(float));
            }
        }
    }
}

struct Cmp {
    double worst = 0.0;
    int diff = 0;
    int canary = 0;  // canary floats a launch wrote
};

void compare(const std::vector<float>& ref, const std::vector<float>& got, Cmp& c) {
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++c.diff;
        const double d = std::fabs((double) ref[i] - (double) got[i]);
        if (d > c.worst) c.worst = d;
    }
}

std::vector<float> pull(const float* p, std::size_t n) {
    std::vector<float> v(n);
    CUDA_TRY(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

void compare_canary(float* tail, Cmp& c) {
    const std::vector<float> got = pull(tail, (std::size_t) kTail);
    const std::vector<float>& want = poison_values();
    for (int i = 0; i < kTail; ++i) {
        if (std::memcmp(&want[i], &got[i], sizeof(float)) != 0) ++c.canary;
    }
}

using Launch = std::function<cudaError_t(const GdpGroupsArgs&)>;

// the four outputs of one launch vs the reference buffers, plus the same launch with state_in == state_out
Cmp check(Dev& d, const Host& h, const Launch& fn, bool verbose = true) {
    Cmp c;
    for (int alias = 0; alias < 2; ++alias) {
        CUDA_TRY(cudaMemset(d.hist, 0, (std::size_t) 3 * kLd * sizeof(float)));
        upload(h.state_keep, d.state);  // both runs start from the case's initial state
        upload(h.state_keep, d.state_out);
        poison_tail(d.state_tail);
        poison_tail(d.state_out_tail);
        if (alias) {  // what the forward does: the state updates in place
            CUDA_TRY(fn(batch_args(d, d.state)));
        } else {
            CUDA_TRY(fn(batch_args(d, d.state_out)));
        }
        CUDA_TRY(cudaDeviceSynchronize());
        compare_canary(d.state_tail, c);
        compare_canary(d.state_out_tail, c);
        const float* got = alias ? d.state : d.state_out;
        // state: the oracle's live columns 0..kGdpV-1 against the compact buffer
        const std::vector<float> sr = pull(d.state_ref, (std::size_t) kNg * kGS);
        const std::vector<float> sg = pull(got, (std::size_t) kNg * kState);
        std::vector<float> sr_keep((std::size_t) kNg * kState);
        for (int gl = 0; gl < kNg; ++gl) {
            for (int j = 0; j < kGdpV; ++j) {
                for (int i = 0; i < kGdpS; ++i) {
                    sr_keep[(std::size_t) gl * kState + (std::size_t) j * kGdpS + i] =
                        sr[(std::size_t) gl * kGS + (std::size_t) j * kGdpS + i];
                }
            }
        }
        compare(sr_keep, sg, c);
        if (!alias) {
            compare(pull(d.y_ref, (std::size_t) kNg * kGdpV), pull(d.y, (std::size_t) kNg * kGdpV), c);
            compare(pull(d.hist_ref, (std::size_t) 3 * kLd), pull(d.hist, (std::size_t) 3 * kLd), c);
            compare(pull(d.mixed_ref, (std::size_t) kNg * kGdpCh), pull(d.mixed, (std::size_t) kNg * kGdpCh), c);
        }
    }
    if (verbose) std::printf("    differing %6d  max|d| %.3e  canary %d\n", c.diff, c.worst, c.canary);
    return c;
}

// min over `reps` repeats, with the repeats interleaved across variants: a shared GPU drifting under load cannot
// favour one variant over another
double time_one(const GdpGroupsArgs& ba, const Launch& fn, int iters, cudaEvent_t e0, cudaEvent_t e1) {
    CUDA_TRY(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) fn(ba);
    CUDA_TRY(cudaEventRecord(e1));
    CUDA_TRY(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
    return ms * 1e3 / (double) iters;
}

// ---- phase breakdowns, block 0 lane 0 ----------------------------------------------------------------
// the register kernel: conv, norms+gates, state load, updates, state store, epilogue, total (clk[0..6])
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
    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;
    if (lane < kGdpV) {
        s_z[lane] = args.z[(std::size_t) gl * kGdpV + lane];
        s_nw[lane] = args.nw[(std::size_t) gl * kGdpV + lane];
    }
    float* mixed = args.mixed ? args.mixed + (std::size_t) gl * kGdpCh : nullptr;
#pragma unroll
    for (int it = 0; it < (kGdpCh + kGdpS - 1) / kGdpS; ++it) {
        const int e = lane + it * kGdpS;
        if (e < kGdpCh) {
            const int c = gdp_channel(ch, e);
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < kGdpConv; ++t) {
                acc = fmaf(args.conv_win[(std::size_t) t * ch.ld + c],
                           args.conv_w[(std::size_t) t * args.ldw + c], acc);
            }
            const float y = acc / (1.0f + expf(-acc));
            if (e < kGdpS) {
                s_q[e] = y;
            } else if (e < kGdpS + kGdpR * kGdpS) {
                s_k[(e - kGdpS) / kGdpS][(e - kGdpS) % kGdpS] = y;
            } else {
                s_v[(e - kGdpS - kGdpR * kGdpS) / kGdpV][(e - kGdpS - kGdpR * kGdpS) % kGdpV] = y;
            }
            if (mixed) mixed[e] = y;
            args.hist_out[(std::size_t) 0 * ch.ld + c] = args.conv_win[(std::size_t) 1 * ch.ld + c];
            args.hist_out[(std::size_t) 1 * ch.ld + c] = args.conv_win[(std::size_t) 2 * ch.ld + c];
            args.hist_out[(std::size_t) 2 * ch.ld + c] = args.conv_win[(std::size_t) 3 * ch.ld + c];
        }
    }
    const unsigned long long t1 = clock64();
    __syncthreads();
    const float eps = kGdpL2Eps / (float) kGdpS;
    const float qk = gdp_inv_sqrt_s();
    if (lane == 0) {
        double ss = 0.0;
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) ss += (double) s_q[i] * s_q[i];
        const float sq = 1.0f / sqrtf((float) (ss / kGdpS) + eps);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) s_q[i] = (s_q[i] * sq) * qk;
        s_beta[0] = 1.0f / (1.0f + expf(-args.beta[gl * args.beta_stride]));
        const float x = args.alpha[gl * args.alpha_stride] + args.dt[gl * args.dt_stride];
        s_g = (x > 20.0f ? x : log1pf(expf(x))) * args.a[gl * args.a_stride];
    } else if (lane <= kGdpR) {
        const int r = lane - 1;
        double sk = 0.0;
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) sk += (double) s_k[r][i] * s_k[r][i];
        const float s = 1.0f / sqrtf((float) (sk / kGdpS) + eps);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) s_k[r][i] = (s_k[r][i] * s) * qk;
        s_beta[r] = 1.0f / (1.0f + expf(-args.beta[(std::size_t) r * args.beta_step + gl * args.beta_stride]));
    }
    __syncthreads();
    const unsigned long long t2 = clock64();
    unsigned long long tl = 0, tu = 0, ts = 0;
    if (lane < kGdpV) {
        float m[kGdpS];
        const float4* src = reinterpret_cast<const float4*>(state_in + (std::size_t) lane * kGdpS);
#pragma unroll
        for (int q4 = 0; q4 < kGdpS / 4; ++q4) {
            const float4 x = src[q4];
            m[4 * q4 + 0] = x.x;
            m[4 * q4 + 1] = x.y;
            m[4 * q4 + 2] = x.z;
            m[4 * q4 + 3] = x.w;
        }
        tl = clock64();
        gdpfast::updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
        tu = clock64();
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
        ts = clock64();
    }
    gdpfast::epilogue(args, gl, lane, s_u, s_z, s_nw);
    const unsigned long long t6 = clock64();
    if (lane == 0 && blockIdx.x == 0) {
        clk[0] = t1 - t0;
        clk[1] = t2 - t1;
        clk[2] = tl - t2;
        clk[3] = tu - tl;
        clk[4] = ts - tu;
        clk[5] = t6 - ts;
        clk[6] = t6 - t0;
    }
}

// the staged kernel: global->smem, conv, norms+gates, smem->reg, updates, reg->smem+barrier, global store, epilogue
__global__ void __launch_bounds__(kGdpS) diag_fast_st_kernel(GdpGroupsArgs args, unsigned long long* clk) {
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
    extern __shared__ float s_state[];  // [kGdpV][kGdpS + 1]
    __shared__ float s_q[kGdpS];
    __shared__ float s_k[kGdpR][kGdpS];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];
    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;
    if (lane < kGdpV) {
        s_z[lane] = args.z[(std::size_t) gl * kGdpV + lane];
        s_nw[lane] = args.nw[(std::size_t) gl * kGdpV + lane];
    }
    float* mixed = args.mixed ? args.mixed + (std::size_t) gl * kGdpCh : nullptr;
#pragma unroll 8
    for (int row = 0; row < kGdpV; ++row) {
        s_state[(std::size_t) row * (kGdpS + 1) + lane] = state_in[(std::size_t) row * kGdpS + lane];
    }
    const unsigned long long t1 = clock64();
#pragma unroll
    for (int it = 0; it < (kGdpCh + kGdpS - 1) / kGdpS; ++it) {
        const int e = lane + it * kGdpS;
        if (e < kGdpCh) {
            const int c = gdp_channel(ch, e);
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < kGdpConv; ++t) {
                acc = fmaf(args.conv_win[(std::size_t) t * ch.ld + c],
                           args.conv_w[(std::size_t) t * args.ldw + c], acc);
            }
            const float y = acc / (1.0f + expf(-acc));
            if (e < kGdpS) {
                s_q[e] = y;
            } else if (e < kGdpS + kGdpR * kGdpS) {
                s_k[(e - kGdpS) / kGdpS][(e - kGdpS) % kGdpS] = y;
            } else {
                s_v[(e - kGdpS - kGdpR * kGdpS) / kGdpV][(e - kGdpS - kGdpR * kGdpS) % kGdpV] = y;
            }
            if (mixed) mixed[e] = y;
            args.hist_out[(std::size_t) 0 * ch.ld + c] = args.conv_win[(std::size_t) 1 * ch.ld + c];
            args.hist_out[(std::size_t) 1 * ch.ld + c] = args.conv_win[(std::size_t) 2 * ch.ld + c];
            args.hist_out[(std::size_t) 2 * ch.ld + c] = args.conv_win[(std::size_t) 3 * ch.ld + c];
        }
    }
    const unsigned long long t2 = clock64();
    __syncthreads();
    const float eps = kGdpL2Eps / (float) kGdpS;
    const float qk = gdp_inv_sqrt_s();
    if (lane == 0) {
        double ss = 0.0;
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) ss += (double) s_q[i] * s_q[i];
        const float sq = 1.0f / sqrtf((float) (ss / kGdpS) + eps);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) s_q[i] = (s_q[i] * sq) * qk;
        s_beta[0] = 1.0f / (1.0f + expf(-args.beta[gl * args.beta_stride]));
        const float x = args.alpha[gl * args.alpha_stride] + args.dt[gl * args.dt_stride];
        s_g = (x > 20.0f ? x : log1pf(expf(x))) * args.a[gl * args.a_stride];
    } else if (lane <= kGdpR) {
        const int r = lane - 1;
        double sk = 0.0;
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) sk += (double) s_k[r][i] * s_k[r][i];
        const float s = 1.0f / sqrtf((float) (sk / kGdpS) + eps);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) s_k[r][i] = (s_k[r][i] * s) * qk;
        s_beta[r] = 1.0f / (1.0f + expf(-args.beta[(std::size_t) r * args.beta_step + gl * args.beta_stride]));
    }
    __syncthreads();
    const unsigned long long t3 = clock64();
    unsigned long long tl = 0, tu = 0;
    if (lane < kGdpV) {
        float m[kGdpS];
        float* col = s_state + (std::size_t) lane * (kGdpS + 1);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) m[i] = col[i];
        tl = clock64();
        gdpfast::updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
        tu = clock64();
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) col[i] = m[i];
    }
    __syncthreads();
    const unsigned long long t4 = clock64();
#pragma unroll 8
    for (int row = 0; row < kGdpV; ++row) {
        state_out[(std::size_t) row * kGdpS + lane] = s_state[(std::size_t) row * (kGdpS + 1) + lane];
    }
    const unsigned long long t5 = clock64();
    gdpfast::epilogue(args, gl, lane, s_u, s_z, s_nw);
    const unsigned long long t6 = clock64();
    if (lane == 0 && blockIdx.x == 0) {
        clk[0] = t1 - t0;   // global -> smem
        clk[1] = t2 - t1;   // conv
        clk[2] = t3 - t2;   // norms + gates
        clk[3] = tl - t3;   // smem -> reg
        clk[4] = tu - tl;   // updates
        clk[5] = t4 - tu;   // reg -> smem + barrier
        clk[6] = t5 - t4;   // smem -> global
        clk[7] = t6 - t0;   // total
    }
}

// prologue only (the same conv + norms + gates, nothing else): is the single-lane scale rewrite the floor?
template <bool PAR>
__global__ void __launch_bounds__(kGdpS) diag_prologue_kernel(GdpGroupsArgs args, unsigned long long* clk) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;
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
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];
    __shared__ float s_scale[kGdpR + 1];
    const unsigned long long t0 = clock64();
    if (PAR) {
        gdpfast::prologue_par<kGdpS, true>(args, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);
    } else {
        gdpfast::prologue<kGdpS>(args, gl, ch, lane, true, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta);
    }
    const unsigned long long t1 = clock64();
    // keep the result live so nothing above is dead code
    if (lane == 0 && blockIdx.x == 0) {
        clk[0] = t1 - t0;
        clk[1] = (unsigned long long) (s_q[0] + s_k[0][0] + s_v[0][0] + s_z[0] + s_nw[0] + s_beta[0]);
    }
}

// epilogue only: lane-0 norm + the y store, on a prepared s_u. PAR spreads the 64 stores.
template <bool PAR>
__global__ void __launch_bounds__(kGdpS) diag_epilogue_kernel(GdpGroupsArgs args, unsigned long long* clk) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_scale[kGdpR + 1];
    if (lane < kGdpV) {
        s_u[lane] = args.z[(std::size_t) gl * kGdpV + lane];
        s_z[lane] = args.nw[(std::size_t) gl * kGdpV + lane];
        s_nw[lane] = 0.5f;
    }
    __syncthreads();
    const unsigned long long t0 = clock64();
    if (PAR) {
        gdpfast::epilogue_par<true>(args, gl, lane, s_u, s_z, s_nw, s_scale);
    } else {
        gdpfast::epilogue(args, gl, lane, s_u, s_z, s_nw);
    }
    const unsigned long long t1 = clock64();
    if (lane == 0 && blockIdx.x == 0) {
        clk[0] = t1 - t0;
        clk[1] = (unsigned long long) s_u[0];
    }
}

void report_clk(const char* what, unsigned long long* dclk, const char* const* names, int n, double mhz) {
    unsigned long long clk[8] = {};
    CUDA_TRY(cudaMemcpy(clk, dclk, sizeof(clk), cudaMemcpyDeviceToHost));
    std::printf("  %s (cycles; %.0f MHz):", what, mhz);
    for (int i = 0; i < n; ++i) std::printf("  %s %llu", names[i], clk[i]);
    std::printf("  = %.3f us\n", (double) clk[n] / mhz);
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
                (std::size_t) prop.sharedMemPerMultiprocessor, prop.regsPerMultiprocessor, prop.multiProcessorCount,
                prop.clockRate * 1e-3);
    std::printf("state per group: %d floats (%d B compact, %d B oracle); staged smem %zu B\n",
                kGdpState, kGdpState * (int) sizeof(float), (int) (kGS * sizeof(float)), gdpfast::kStagedSmem);

    Host h;
    Dev d;
    fill_case(h, 13u);
    upload(h.win, d.win);
    upload(h.cw, d.cw);
    upload(h.beta, d.beta);
    upload(h.alpha, d.alpha);
    upload(h.dt, d.dt);
    upload(h.a, d.a);
    upload(h.z, d.z);
    upload(h.nw, d.nw);
    CUDA_TRY(cudaMemset(d.hist_ref, 0, (std::size_t) 3 * kLd * sizeof(float)));

    // the reference: 12 separate launches on their own copy of the full 128-column state (dead columns NaN)
    poison_tail(d.state_ref_tail);
    CUDA_TRY(cudaMemcpy(d.state_ref, h.state.data(), (std::size_t) kNg * kGS * sizeof(float),
                        cudaMemcpyHostToDevice));
    for (int gl = 0; gl < kNg; ++gl) {
        CUDA_TRY(gdp_group_step(per_group_args(h, d.win, d.cw, d.beta, d.state_ref, d.z, d.nw, d.y_ref, d.hist_ref,
                                               d.mixed_ref, gl),
                                nullptr));
    }
    CUDA_TRY(cudaDeviceSynchronize());
    {
        Cmp c;  // the oracle itself writes exactly kNg*kGS floats, and NaN never reaches a live column
        compare_canary(d.state_ref_tail, c);
        const std::vector<float> sr = pull(d.state_ref, (std::size_t) kNg * kGS);
        int nan_live = 0;
        for (int gl = 0; gl < kNg; ++gl) {
            for (int j = 0; j < kGdpV; ++j) {
                for (int i = 0; i < kGdpS; ++i) {
                    if (!std::isfinite(sr[(std::size_t) gl * kGS + (std::size_t) j * kGdpS + i])) ++nan_live;
                }
            }
        }
        std::printf("reference (128-column oracle, dead columns NaN): canary %d, non-finite live values %d\n",
                    c.canary, nan_live);
        if (c.canary != 0 || nan_live != 0) {
            std::printf("FAILED: the reference harness is not clean\n");
            return 1;
        }
    }

    struct Variant {
        const char* name;
        Launch fn;
        bool exact;
    };
    const Variant variants[] = {
        {"12 CTA reg<1>", [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_reg<1>(a, kNg, nullptr); }, true},
        {"12 CTA fast_reg",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_reg(a, kNg, nullptr); }, true},
        {"12 CTA fast_st",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_st(a, kNg, nullptr); }, true},
        {"12 CTA prod",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast(a, kNg, nullptr); }, true},
        {"6 CTA reg<2>", [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_reg<2>(a, kNg, nullptr); }, true},
        {"3 CTA reg<4>", [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_reg<4>(a, kNg, nullptr); }, true},
        {"12 CTA reg4acc",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_reg4acc(a, kNg, nullptr); }, false},
        {"12 CTA fast_st2",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_st2<false>(a, kNg, nullptr); }, true},
        {"24 CTA split2",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_split<2>(a, kNg, nullptr); }, true},
        {"48 CTA split4",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_split<4>(a, kNg, nullptr); }, true},
        {"6 CTA pack2",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_pack2(a, kNg, nullptr); }, true},
        {"12 CTA warpc",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_warp(a, kNg, nullptr); }, true},
        {"12 CTA st2c",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_st2<true>(a, kNg, nullptr); }, true},
        {"12 CTA st3",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_st3<true>(a, kNg, nullptr); }, true},
        {"12 CTA st3i",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_st3<false>(a, kNg, nullptr); }, true},
        {"12 CTA st3b",
         [](const GdpGroupsArgs& a) { return gdpfast::gdp_groups_step_fast_st3b<true>(a, kNg, nullptr); }, true},
    };

    std::printf("production dispatch gdp_fast_use_staged = %s\n", gdpfast::gdp_fast_use_staged ? "true" : "false");
    bool ok = gdpfast::gdp_fast_use_staged;
    const GdpGroupsArgs ba = batch_args(d);
    constexpr int kNV = (int) (sizeof(variants) / sizeof(variants[0]));
    bool pass[kNV] = {};
    double best[kNV];
    for (int i = 0; i < kNV; ++i) best[i] = 1e30;
    for (int i = 0; i < kNV; ++i) {
        std::printf("  %-16s\n", variants[i].name);
        const Cmp c = check(d, h, variants[i].fn);
        pass[i] = variants[i].exact ? (c.diff == 0 && c.canary == 0) : true;
        ok &= pass[i];
        std::printf("    %s\n", pass[i] ? "PASS" : "FAIL");
    }
    cudaEvent_t e0, e1;
    CUDA_TRY(cudaEventCreate(&e0));
    CUDA_TRY(cudaEventCreate(&e1));
    for (int i = 0; i < kNV; ++i) {
        for (int w = 0; w < 20; ++w) variants[i].fn(ba);
    }
    CUDA_TRY(cudaDeviceSynchronize());
    const int reps = 7;
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < kNV; ++i) {
            best[i] = std::min(best[i], time_one(ba, variants[i].fn, iters, e0, e1));
        }
    }
    CUDA_TRY(cudaEventDestroy(e0));
    CUDA_TRY(cudaEventDestroy(e1));
    std::printf("  %-16s %10s\n", "variant", "us/layer");
    for (int i = 0; i < kNV; ++i) {
        std::printf("  %-16s %10.3f   %s\n", variants[i].name, best[i], pass[i] ? "" : "FAIL");
    }

    // phase breakdowns: the register kernel and the staged one on the same launch shape
    {
        unsigned long long* dclk = nullptr;
        CUDA_TRY(cudaMalloc((void**) &dclk, 8 * sizeof(unsigned long long)));
        const double mhz = prop.clockRate * 1e-3;
        const char* const reg_names[7] = {"conv", "norms", "load", "updates", "store", "epilogue", "total"};
        const char* const st_names[8] = {"ld_g2s", "conv", "norms", "s2r", "updates", "r2s+bar", "st_s2g", "total"};
        CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
        for (int i = 0; i < 20; ++i) diag_fast_kernel<<<kNg, kGdpS, 0>>>(ba, dclk);
        CUDA_TRY(cudaDeviceSynchronize());
        std::printf("phases, register kernel:\n");
        report_clk("fast_reg", dclk, reg_names, 6, mhz);
        CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
        for (int i = 0; i < 20; ++i) diag_fast_st_kernel<<<kNg, kGdpS, gdpfast::kStagedSmem>>>(ba, dclk);
        CUDA_TRY(cudaDeviceSynchronize());
        std::printf("phases, staged kernel:\n");
        report_clk("fast_st", dclk, st_names, 7, mhz);

        // the new staged kernels' own phases
        {
            const char* const n2[8] = {"ld_g2s", "prolog", "s2r", "upd", "r2s+bar", "st_s2g", "epi", "total"};
            CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
            for (int i = 0; i < 20; ++i)
                gdpfast::gdp_groups_fast_st2_kernel<true, true><<<kNg, kGdpS, gdpfast::kStagedSmem>>>(ba, dclk);
            CUDA_TRY(cudaDeviceSynchronize());
            report_clk("st2c", dclk, n2, 7, mhz);
            CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
            for (int i = 0; i < 20; ++i)
                gdpfast::gdp_groups_fast_st3_kernel<true, true><<<kNg, kGdpS, gdpfast::kStagedSmem>>>(ba, dclk);
            CUDA_TRY(cudaDeviceSynchronize());
            report_clk("st3", dclk, n2, 7, mhz);
            CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
            for (int i = 0; i < 20; ++i)
                gdpfast::gdp_groups_fast_st3_kernel<true, true, true><<<kNg, kGdpS, gdpfast::kStagedSmem>>>(ba, dclk);
            CUDA_TRY(cudaDeviceSynchronize());
            report_clk("st3b", dclk, n2, 7, mhz);
        }

        // the isolated halves: is the prologue (four single-lane double norm chains + four single-lane scale
        // rewrites) or the lane-0 epilogue the floor? PAR spreads only the elementwise rewrites/stores.
        std::printf("phases, isolated prologue/epilogue:\n");
        const struct {
            const char* name;
            bool par;
            bool epi;
        } iso[] = {{"prologue", false, false}, {"prologue_par", true, false},
                   {"epilogue", false, true},  {"epilogue_par", true, true}};
        for (const auto& v : iso) {
            CUDA_TRY(cudaMemset(dclk, 0, 8 * sizeof(unsigned long long)));
            for (int i = 0; i < 20; ++i) {
                if (v.epi) {
                    if (v.par) {
                        diag_epilogue_kernel<true><<<kNg, kGdpS, 0>>>(ba, dclk);
                    } else {
                        diag_epilogue_kernel<false><<<kNg, kGdpS, 0>>>(ba, dclk);
                    }
                } else {
                    if (v.par) {
                        diag_prologue_kernel<true><<<kNg, kGdpS, 0>>>(ba, dclk);
                    } else {
                        diag_prologue_kernel<false><<<kNg, kGdpS, 0>>>(ba, dclk);
                    }
                }
            }
            CUDA_TRY(cudaDeviceSynchronize());
            report_clk(v.name, dclk, nullptr, 0, mhz);
        }
        CUDA_TRY(cudaFree(dclk));
    }
    std::printf("%s\n", ok ? "all bit-identical checks pass (separate and in-place state, canary clean)"
                           : "FAILED");
    return ok ? 0 : 1;
}
