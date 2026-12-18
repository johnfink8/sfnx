// The GDN step of chonk_gdp.cuh with its two per-token gate scalars loaded from device memory instead of by value.
//
// Why: chonk_forward.cu's gdp_mix copies alph and bet to the host (two blocking cudaMemcpy after the alpha/beta
// matvecs) so that GdpStepArgs can carry alpha and the three beta logits as floats. A device-to-host copy in the
// middle of the token loop both stalls the host on the GPU and makes the step uncapturable in a CUDA graph. Here the
// values stay in the buffers the projections write, and the kernel reads them in the same place the host path reads
// its scalars (thread 0, right before the gates).
//
// Layout of the two buffers (the model's rows, all groups of the model, not just this card's):
//   alpha_dev[group]                    ssm_alpha x of global group `group` (b.alph, one float per group)
//   beta_dev[group + beta_stride * r]   step r's ssm_beta logit (b.bet, [kGdpR][n_ssm_groups]: the graph's row is
//                                       [H][R] per token, so one group's three logits are a stride apart, not
//                                       contiguous)
// A block per-card launch passes b.alph, b.bet, group = b.group0 + gl and beta_stride = n_ssm_groups.
//
// Everything else -- layouts, op order, accumulation order -- is chonk_gdp.cuh's, and the body below mirrors
// gdp_group_step_kernel line for line apart from the two gate reads, so the two kernels are bit-identical on the same
// inputs (tools/chonk_gdp_dev_test.cu checks that). Once the by-value path goes away these two collapse into one.

#pragma once

#include <cmath>
#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_gdp.cuh"

namespace fnx::chonk {

// gdp_group_step_kernel's arguments with the gate scalars read in the kernel. Same field semantics and order as
// GdpStepArgs; alpha and beta[] are replaced by their device sources.
struct GdpDevStepArgs {
    const float* conv_win;  // [4][ch.ld]
    const float* conv_w;    // [4][ldw]
    int ldw;
    GdpChannels ch;
    const float* alpha_dev;  // [group]: ssm_alpha x, pre-softplus
    const float* beta_dev;   // [group + beta_stride*r]: the ssm_beta logits
    int group;               // this group's index in the alpha / beta rows
    int beta_stride;         // the beta row's per-step stride (the model's n_ssm_groups)
    float dt;                // ssm_dt bias
    float a;                 // ssm_a
    const float* state_in;  // [kGdpS*kGdpS]
    const float* z;         // [kGdpV] gate projection
    const float* nw;        // [kGdpV] ssm_norm
    float eps_norm;         // f_norm_rms_eps, the output norm's epsilon
    float* state_out;       // [kGdpS*kGdpS]
    float* y;               // [kGdpV] the group's output (before W_o)
    float* hist_out;        // [3][ch.ld]: history rows 1, 2 and this token's row, at the group's channels
    float* mixed;           // [kGdpCh] conv+silu at the group's channels, in gdp_channel's e order; tests only, null ok
};

// one CTA of kGdpS threads per (group, token, sequence); gdp_group_step_kernel with gates.alpha = alpha_dev[group] and
// gates.beta[r] = beta_dev[group + beta_stride*r]
__global__ void __launch_bounds__(kGdpS) gdp_group_step_dev_kernel(GdpDevStepArgs args) {
    const int tid = threadIdx.x;
    const GdpChannels& ch = args.ch;

    extern __shared__ float s_state[];        // [kGdpS][kGdpS + 1]: column j of the state, contiguous per thread
    __shared__ float s_q[kGdpS];              // q_hat
    __shared__ float s_k[kGdpR][kGdpS];       // k_hat per step
    __shared__ float s_v[kGdpR][kGdpV];       // v per step
    __shared__ float s_u[kGdpV];              // u = o * silu(z), then y
    __shared__ float s_g;                     // g_log
    __shared__ float s_beta[kGdpR];

    // the gate scalars, read up front so their latency overlaps the conv below (they are only used by thread 0, and
    // nothing in between writes the gate buffers); the arithmetic that consumes them is unchanged
    float alpha_l = 0.0f;
    float beta_l[kGdpR] = {};
    if (tid == 0) {
        alpha_l = args.alpha_dev[args.group];
        for (int r = 0; r < kGdpR; ++r) {
            beta_l[r] = args.beta_dev[args.group + args.beta_stride * r];
        }
    }

    float* m = s_state + (std::size_t) tid * (kGdpS + 1);
    for (int i = 0; i < kGdpS; ++i) {
        m[i] = args.state_in[(std::size_t) tid * kGdpS + i];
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
        if (args.mixed) {
            args.mixed[e] = y;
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
            s_beta[r] = 1.0f / (1.0f + expf(-beta_l[r]));
        }
        const float x = alpha_l + args.dt;
        s_g = (x > 20.0f ? x : log1pf(expf(x))) * args.a;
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
        args.state_out[(std::size_t) tid * kGdpS + i] = m[i];
    }
    if (tid < kGdpV) {
        const float z = args.z[tid];
        s_u[tid] = s_u[tid] * (z / (1.0f + expf(-z)));
    }
    __syncthreads();

    if (tid == 0) {
        double ss = 0.0;
        for (int j = 0; j < kGdpV; ++j) {
            ss += (double) s_u[j] * s_u[j];
        }
        const float s = 1.0f / sqrtf((float) (ss / kGdpV) + args.eps_norm);
        for (int j = 0; j < kGdpV; ++j) {
            args.y[j] = (s_u[j] * s) * args.nw[j];
        }
    }
}

inline cudaError_t gdp_group_step_dev(const GdpDevStepArgs& args, cudaStream_t stream = nullptr) {
    const std::size_t shmem = (std::size_t) kGdpS * (kGdpS + 1) * sizeof(float);
    static bool configured = [] {
        cudaFuncSetAttribute(gdp_group_step_dev_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) ((std::size_t) kGdpS * (kGdpS + 1) * sizeof(float)));
        return true;
    }();
    (void) configured;
    gdp_group_step_dev_kernel<<<1, kGdpS, shmem, stream>>>(args);
    return cudaGetLastError();
}

}  // namespace fnx::chonk
