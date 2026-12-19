// The Gated Delta Product step of one GDN layer as a single launch: one CTA of kGdpS threads per group,
// blockIdx.x = the group. This is gdp_group_step_kernel (src/chonk_gdp.cuh) with the per-group arguments
// recomputed from base pointers and group strides inside the kernel, so the same arithmetic runs with one launch
// per layer instead of one per group (12 launches/token/layer -> 1).
//
// The arithmetic, the shared-memory use, the state layout and the ordering are copied verbatim from the per-group
// kernel; only the argument access changed. Group `gl` of the launch is:
//   channels   q: args.q + gl*args.q_stride                        k: args.k + gl*args.k_stride
//              v: args.v + gl*args.v_stride                        (k_step, v_step, ld shared)
//   gates      alpha = args.alpha[gl*alpha_stride], dt, a likewise
//              beta[r] = args.beta[r*beta_step + gl*beta_stride]
//   state      args.state + gl*kGdpS*kGdpS -> args.state_out + gl*kGdpS*kGdpS
//   z, nw, y   [kGdpV] at gl*kGdpV
//   mixed      [kGdpCh] at gl*kGdpCh
//   hist_out   the layer's [3][ld] rows; group gl writes its own channels, so every CTA writes disjoint columns
//
// Calling it from the forward pass: see Forward::gdp_mix. What it passes, and why each value is the group's:
//   a.conv_win = win;  a.conv_w = w.conv_w;  a.ldw = a.ld = (int) b.ld;   // the gathered [4][ld] arena
//   a.q = 0,  a.q_stride = S;                     // ch.q = gl*S (group 0's q starts the compact row)
//   a.k = (int) b.kbase, a.k_stride = S;
//   a.k_step = ng * S;
//   a.v = (int) b.vbase, a.v_stride = kGdpV;
//   a.v_step = ng * kGdpV;
//   a.alpha = b.alph + b.group0; a.alpha_stride = 1;     // alpha/beta rows hold every group of the model
//   a.beta = b.bet + b.group0; a.beta_stride = 1; a.beta_step = geo_.n_ssm_groups;
//   a.dt = gdp_gates + L*2*24, a.dt_stride = 1;    // the ctor's [layer][2][24]: dt, then a, at the local gl
//   a.a  = a.dt + 24, a.a_stride = 1;
//   a.state = a.state_out = state;  a.z = b.zg;  a.nw = w.ssm_norm;  a.eps_norm = geo_.eps;
//   a.y = b.gdp_y;  a.hist_out = hist;  a.mixed = dump_now_ ? b.gdp_mixed : nullptr;
//   ck(gdp_groups_step_batch(a, ng, b.stream), "gdp_groups_step_batch");
//
// Notes:
//  - alpha and the beta logits are the projections' outputs, device-resident in b.alph / b.bet, so the per-group
//    path's device->host copies go away.
//  - dt and a are load-time constants (host w.dt[gl], w.a[gl] per card); the forward's ctor writes each card's
//    [layer][2][24] rows into CardState::gdp_gates so the kernel reads them on the device.
//  - the shared-memory attribute is set in the forward's ctor on every device (the one-shot setup below covers only
//    the device current at its first call).

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_gdp.cuh"
#include "chonk_q8.cuh"

namespace fnx::chonk {

// one layer's groups; every pointer is the group-0 base, the strides walk to the other groups
struct GdpGroupsArgs {
    const float* conv_win;  // [4][ld]
    const float* conv_w;    // [4][ldw]
    int ldw;
    int ld;
    int q, q_stride;        // channel of group gl in the conv row
    int k, k_stride;
    int k_step;
    int v, v_stride;
    int v_step;
    const float* alpha;     // ssm_alpha x for the group
    int alpha_stride;
    const float* dt;        // ssm_dt bias
    int dt_stride;
    const float* a;         // ssm_a
    int a_stride;
    const float* beta;      // ssm_beta logits, [kGdpR] per group
    int beta_stride;
    int beta_step;
    const float* state;     // [kGdpS*kGdpS] per group
    const float* z;         // [kGdpV] per group, Wg x
    const float* nw;        // [kGdpV] per group, ssm_norm
    float eps_norm;         // f_norm_rms_eps
    float* state_out;       // [kGdpS*kGdpS] per group
    float* y;               // [kGdpV] per group
    float* hist_out;        // [3][ld]
    float* mixed;           // [kGdpCh] per group; null ok
    q8_1_block* y_q8;       // [kGdpV/32] per group, quantized y; null ok (only the subwarp kernel writes it)
};

// one CTA of kGdpS threads per group, blockIdx.x = the group
__global__ void __launch_bounds__(kGdpS) gdp_groups_step_kernel(GdpGroupsArgs args) {
    const int tid = threadIdx.x;
    const int gl = (int) blockIdx.x;

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    extern __shared__ float s_state[];        // [kGdpS][kGdpS + 1]: column j of the state, contiguous per thread
    __shared__ float s_q[kGdpS];              // q_hat
    __shared__ float s_k[kGdpR][kGdpS];       // k_hat per step
    __shared__ float s_v[kGdpR][kGdpV];       // v per step
    __shared__ float s_u[kGdpV];              // u = o * silu(z), then y
    __shared__ float s_g;                     // g_log
    __shared__ float s_beta[kGdpR];

    const float* state_in = args.state + (std::size_t) gl * kGdpS * kGdpS;
    float* state_out = args.state_out + (std::size_t) gl * kGdpS * kGdpS;
    float* mixed = args.mixed ? args.mixed + (std::size_t) gl * kGdpCh : nullptr;

    float* m = s_state + (std::size_t) tid * (kGdpS + 1);
    for (int i = 0; i < kGdpS; ++i) {
        m[i] = state_in[(std::size_t) tid * kGdpS + i];
    }

    // conv (kernel 4, causal: w[0] with the oldest row) + silu, and the history the token leaves behind
    for (int e = tid; e < kGdpCh; e += blockDim.x) {
        const int c = gdp_channel(ch, e);
        float acc = 0.0f;
        for (int t = 0; t < kGdpConv; ++t) {
            acc = fmaf(args.conv_win[(std::size_t) t * ch.ld + c], args.conv_w[(std::size_t) t * args.ldw + c], acc);
        }
        const float y = acc / (1.0f + expf(-acc));
        if (e < kGdpS) {
            s_q[e] = y;
        } else if (e < kGdpS + kGdpR * kGdpS) {
            s_k[(e - kGdpS) / kGdpS][(e - kGdpS) % kGdpS] = y;
        } else {
            s_v[(e - kGdpS - kGdpR * kGdpS) / kGdpV][(e - kGdpS - kGdpR * kGdpS) % kGdpV] = y;
        }
        if (mixed) {
            mixed[e] = y;
        }
        args.hist_out[(std::size_t) 0 * ch.ld + c] = args.conv_win[(std::size_t) 1 * ch.ld + c];
        args.hist_out[(std::size_t) 1 * ch.ld + c] = args.conv_win[(std::size_t) 2 * ch.ld + c];
        args.hist_out[(std::size_t) 2 * ch.ld + c] = args.conv_win[(std::size_t) 3 * ch.ld + c];
    }
    __syncthreads();

    // the per-token scalars: the q/k L2 norm scales and the two gates. One thread, so the double sums are in the
    // reference's ascending order (the ggml rms_norm accumulation).
    if (tid == 0) {
        const float eps = kGdpL2Eps / (float) kGdpS;
        const float qk = gdp_inv_sqrt_s();
        double ss = 0.0;
        for (int i = 0; i < kGdpS; ++i) {
            ss += (double) s_q[i] * s_q[i];
        }
        const float sq = 1.0f / sqrtf((float) (ss / kGdpS) + eps);
        for (int i = 0; i < kGdpS; ++i) {
            s_q[i] = (s_q[i] * sq) * qk;
        }
        for (int r = 0; r < kGdpR; ++r) {
            double sk = 0.0;
            for (int i = 0; i < kGdpS; ++i) {
                sk += (double) s_k[r][i] * s_k[r][i];
            }
            const float s = 1.0f / sqrtf((float) (sk / kGdpS) + eps);
            for (int i = 0; i < kGdpS; ++i) {
                s_k[r][i] = (s_k[r][i] * s) * qk;
            }
            s_beta[r] = 1.0f / (1.0f + expf(-args.beta[(std::size_t) r * args.beta_step + gl * args.beta_stride]));
        }
        const float x = args.alpha[gl * args.alpha_stride] + args.dt[gl * args.dt_stride];
        s_g = (x > 20.0f ? x : log1pf(expf(x))) * args.a[gl * args.a_stride];
    }
    __syncthreads();

    // the three updates, column j = tid; the attention only on the last one
    const float g0 = expf(s_g);
    for (int r = 0; r < kGdpR; ++r) {
        const float g = r == 0 ? g0 : 1.0f;
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = m[i] * g;
        }
        float kv = 0.0f;
        for (int i = 0; i < kGdpS; ++i) {
            kv = fmaf(m[i], s_k[r][i], kv);
        }
        const float vj = tid < kGdpV ? s_v[r][tid] : 0.0f;
        const float delta = (vj - kv) * s_beta[r];
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = fmaf(s_k[r][i], delta, m[i]);
        }
        if (r == kGdpR - 1 && tid < kGdpV) {
            float o = 0.0f;
            for (int i = 0; i < kGdpS; ++i) {
                o = fmaf(m[i], s_q[i], o);
            }
            s_u[tid] = o * gdp_inv_sqrt_s();
        }
    }
    __syncthreads();

    for (int i = 0; i < kGdpS; ++i) {
        state_out[(std::size_t) tid * kGdpS + i] = m[i];
    }
    const float* z = args.z + (std::size_t) gl * kGdpV;
    const float* nw = args.nw + (std::size_t) gl * kGdpV;
    float* y = args.y + (std::size_t) gl * kGdpV;
    if (tid < kGdpV) {
        const float zt = z[tid];
        s_u[tid] = s_u[tid] * (zt / (1.0f + expf(-zt)));
    }
    __syncthreads();

    if (tid == 0) {
        double ss = 0.0;
        for (int j = 0; j < kGdpV; ++j) {
            ss += (double) s_u[j] * s_u[j];
        }
        const float s = 1.0f / sqrtf((float) (ss / kGdpV) + args.eps_norm);
        for (int j = 0; j < kGdpV; ++j) {
            y[j] = (s_u[j] * s) * nw[j];
        }
    }
}

inline cudaError_t gdp_groups_step_batch(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    const std::size_t shmem = (std::size_t) kGdpS * (kGdpS + 1) * sizeof(float);
    static bool configured = [] {
        cudaFuncSetAttribute(gdp_groups_step_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) ((std::size_t) kGdpS * (kGdpS + 1) * sizeof(float)));
        return true;
    }();
    (void) configured;
    gdp_groups_step_kernel<<<ngroups, kGdpS, shmem, stream>>>(args);
    return cudaGetLastError();
}

}  // namespace fnx::chonk
