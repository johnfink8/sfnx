// NemoChonk's recurrent mixer, one step: the Gated Delta Product with R = 3 delta (Householder) updates per token, F32.
//
// Transcribed from llama.cpp 80ca635: src/models/nemochonk.cpp build_gdp (the op sequence and the tensor layout),
// ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_gated_delta_net_one_chunk (the arithmetic), ggml_ssm_conv (the conv)
// and build_gdn_l2_norm (src/models/models.h). The graph's q/k L2 norm is rms_norm(eps/n) followed by 1/sqrt(n), with
// n = 128, so q_hat = x * (1/sqrt(mean(x^2) + 1e-6/128)) * (1/sqrt(128)).
//
// Scope: one group (head), one token, one sequence. The projections (Wq, Wk, Wv, Walpha, Wbeta, Wg) and the W_o output
// projection are the caller's: this takes their outputs for the group plus the group's conv history.
//
// Layouts (all F32)
//   conv row     [ld] channels of the layer's conv input for one token. The graph's qkv is [q: H*128][k: R*(H*128)]
//                [v: R*(H*64)], H = ssm group count, so a group's channels sit at
//                    q: ch.q + i                     i in [0, 128)
//                    k: ch.k + step*ch.k_step + i    step in [0, 3), i in [0, 128)
//                    v: ch.v + step*ch.v_step + j    step in [0, 3), j in [0, 64)
//   conv_win     [4][ld]: the 3 rows of conv history (oldest first), then this token's row. y[c] = sum_t win[t][c]*w[t][c]
//   conv_w       [4][ldw]: ssm_conv1d, w[t][c]; t = 0 pairs with the oldest row of conv_win (ggml_ssm_conv's order)
//   state        [128][128] per group, stored transposed: state[j*128 + i] = S[i][j], i = key dim (contraction),
//                j = value dim, column j contiguous. This is the layout ggml's op writes per (seq, head):
//                state_out + (seq*H + head)*128*128. The model zero-pads v from 64 to 128 before the op, so state
//                columns 64..127 are updated every step but no output ever reads them.
//                GdpStepArgs / gdp_group_step (the bit-exactness oracle) keep all 128 columns. Every batched
//                GdpGroupsArgs kernel stores only the 64 live columns, packed: state[j*kGdpS + i], j < kGdpV.
//   beta[r]      the ssm_beta logit (pre-sigmoid) of step r of this token. The graph's W_beta row is [H*R] per token,
//                reshaped [1][H][R], so group g's step r sits at channel g + H*step of that row
//   alpha, dt, a ssm_alpha, the ssm_dt bias and ssm_a of the group; x = alpha + dt, g_log = softplus(x) * a
//   z, nw        Wg x for this token's 64 value dims, and ssm_norm (64 values)
//
// state_in may alias state_out: every thread copies its own column into shared memory before any store.
//
// Order per token, as the CPU reference rounds it
//   conv+silu     y[c] = silu(sum_{t=0..3} win[t][c] * w[t][c]), fma from acc = 0; the new history is win rows 1, 2, 3
//   norms         q_hat, k_hat[step]: sum of squares in double, ascending; scale = 1/sqrtf(ss/128 + 1e-6/128);
//                 q_hat[i] = (q[i]*scale)*qk, qk = 1/sqrtf(128)
//   gates         beta_r = 1/(1+exp(-beta[r])); g_log = (x > 20 ? x : log1p(exp(x))) * a
//   step r        g = (r == 0) ? exp(g_log) : 1, because the graph pads the log-decay with zeros at steps 1, 2
//                 S[i][j] = g * S[i][j]                        (whole state, before the delta)
//                 kv_j    = sum_i S[i][j] * k_hat[r][i]        float, i ascending, fma accumulation (ggml's vec_dot)
//                 delta_j = (v_r[j] - kv_j) * beta_r           v_r[j] = 0 for j >= 64 (the model's v padding)
//                 S[i][j] = fma(k_hat[r][i], delta_j, S[i][j])
//                 r == 2 only: o_j = (sum_i S[i][j] * q_hat[i]) * 1/sqrtf(128), j < 64, same fma accumulation
//                 (q is left-padded on the step axis, so only the third update reads q)
//   output        u_j = o_j * silu(z_j); y_j = (u_j * 1/sqrtf(mean(u^2) + eps_norm)) * nw_j, mean over the 64
//
// llama.cpp's CUDA kernel (gated_delta_net.cu:236-256) computes kv from the unscaled state and multiplies by g inside
// the dot and in the delta, which is the same formula with one rounding less; on sm_70 that SIMT kernel is what runs,
// since the chunked MMA path is gated to Ampere+ consumer parts. This file keeps the CPU op's scale-first order.

#pragma once

#include <cmath>
#include <cstddef>

#include <cuda_runtime.h>

namespace fnx::chonk {

constexpr int kGdpS = 128;   // key dim = state dim
constexpr int kGdpV = 64;    // value dim per group
constexpr int kGdpR = 3;     // delta updates per token (ssm householder count)
constexpr int kGdpConv = 4;  // conv kernel width
constexpr int kGdpCh = kGdpS + kGdpR * (kGdpS + kGdpV);  // 704 channels of conv input per group

// One group's state, surviving columns only: state[j*kGdpS + i] = S[i][j], j in [0, kGdpV), i in [0, kGdpS).
// The model zero-pads v from 64 to 128 (see the layout note above), so the reference's columns kGdpV..kGdpS-1 are
// written every step and read by nothing: every GdpGroupsArgs kernel stores kGdpV columns, gdp_group_step keeps 128.
// 8192 floats, 32768 B per group (the full [128][128] is 65536 B).
constexpr int kGdpState = kGdpS * kGdpV;

// the graph's q/k L2 norm epsilon, divided by 128 inside its rms_norm (build_gdn_l2_norm passes eps/n)
constexpr float kGdpL2Eps = 1e-6f;

// 1/sqrt(128): the q/k scale of the graph's L2 norm and the attention output scale of the gdn op
__host__ __device__ __forceinline__ float gdp_inv_sqrt_s() { return 1.0f / sqrtf((float) kGdpS); }

// channel offsets of one group inside a conv row of `ld` floats
struct GdpChannels {
    int q = 0, k = 0, k_step = 0, v = 0, v_step = 0, ld = 0;
};

// e in [0, kGdpCh) -> the channel of group `ch` in its conv row: [q kGdpS | k kGdpR*kGdpS | v kGdpR*kGdpV]
__host__ __device__ __forceinline__ int gdp_channel(const GdpChannels& ch, int e) {
    if (e < kGdpS) {
        return ch.q + e;
    }
    if (e < kGdpS + kGdpR * kGdpS) {
        const int r = e - kGdpS;
        return ch.k + (r / kGdpS) * ch.k_step + (r % kGdpS);
    }
    const int r = e - kGdpS - kGdpR * kGdpS;
    return ch.v + (r / kGdpV) * ch.v_step + (r % kGdpV);
}

struct GdpStepArgs {
    const float* conv_win;  // [4][ch.ld]
    const float* conv_w;    // [4][ldw]
    int ldw;
    GdpChannels ch;
    float alpha;            // ssm_alpha x, pre-softplus
    float dt;               // ssm_dt bias
    float a;                // ssm_a
    float beta[kGdpR];      // ssm_beta logits, one per step
    const float* state_in;  // [kGdpS*kGdpS]
    const float* z;         // [kGdpV] gate projection
    const float* nw;        // [kGdpV] ssm_norm
    float eps_norm;         // f_norm_rms_eps, the output norm's epsilon
    float* state_out;       // [kGdpS*kGdpS]
    float* y;               // [kGdpV] the group's output (before W_o)
    float* hist_out;        // [3][ch.ld]: history rows 1, 2 and this token's row, at the group's channels
    float* mixed;           // [kGdpCh] conv+silu at the group's channels, in gdp_channel's e order; tests only, null ok
};

// one CTA of kGdpS threads per (group, token, sequence)
__global__ void __launch_bounds__(kGdpS) gdp_group_step_kernel(GdpStepArgs args) {
    const int tid = threadIdx.x;
    const GdpChannels& ch = args.ch;

    extern __shared__ float s_state[];        // [kGdpS][kGdpS + 1]: column j of the state, contiguous per thread
    __shared__ float s_q[kGdpS];              // q_hat
    __shared__ float s_k[kGdpR][kGdpS];       // k_hat per step
    __shared__ float s_v[kGdpR][kGdpV];       // v per step
    __shared__ float s_u[kGdpV];              // u = o * silu(z), then y
    __shared__ float s_g;                     // g_log
    __shared__ float s_beta[kGdpR];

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
            s_beta[r] = 1.0f / (1.0f + expf(-args.beta[r]));
        }
        const float x = args.alpha + args.dt;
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

inline cudaError_t gdp_group_step(const GdpStepArgs& args, cudaStream_t stream = nullptr) {
    const std::size_t shmem = (std::size_t) kGdpS * (kGdpS + 1) * sizeof(float);
    static bool configured = [] {
        cudaFuncSetAttribute(gdp_group_step_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) ((std::size_t) kGdpS * (kGdpS + 1) * sizeof(float)));
        return true;
    }();
    (void) configured;
    gdp_group_step_kernel<<<1, kGdpS, shmem, stream>>>(args);
    return cudaGetLastError();
}

}  // namespace fnx::chonk
