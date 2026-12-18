// Variants of the 12-group GDP launch (src/chonk_gdp_batch.cuh). Same arithmetic, same layout, same args; only the
// number of CTAs, where the 128x128 state lives and the global memory pattern change.
//
//   gdp_groups_step_split2    24 CTAs, 2 per group, 64 state columns per CTA, 33 KB dynamic smem   (bit-identical)
//   gdp_groups_step_fast      12 CTAs x 128 thr, state column in registers, 3 KB smem, strided global access
//                                                                                                 (bit-identical)
//   gdp_groups_step_fast_st   the same, but the state is staged through 66 KB of smem so the global load and store
//                             are coalesced (the plain register path moves 16 B per 512 B stride)  (bit-identical)
//   gdp_groups_step_reg<G>    G groups per CTA, G*128 threads, state in registers: the packing probe (c).
//                             G = 4 cannot work: 4*128*128 floats is the whole 65536-register file before any
//                             temporaries, so ptxas spills 1496 B/thread and it measures 152 us/layer.
//   gdp_groups_step_reg4acc   the register kernel with 4 accumulators per delta dot (probe: reassociated, NOT
//                             bit-identical; it measures what the 128-deep dot chain costs)
//
// Everything except reg4acc computes the conv, the q/k L2 norms, the gates, the three delta updates (g multiply,
// kv dot ascending, fma) and the y norm in the reference's order, so state/y/hist/mixed stay bit-identical to
// gdp_group_step (src/chonk_gdp.cuh).
//
// The per-group kernel ran all four double-precision norm sums (q and the three k) on thread 0: a ~4 x 128 deep
// serial DFMA chain on one lane. These variants put q on lane 0 and k step r on lane r+1, the same ascending sum
// per vector (bit-identical) run four ways.

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_gdp_batch.cuh"

namespace fnx::chonk {

namespace gdpfast {

// conv + silu (+ history, + mixed), the four norm sums and the gates into the caller's shared arrays.
// NTHR = threads per group in this CTA (kGdpS, or kGdpS/2 in the split2 variant), lane = this group's thread index.
template <int NTHR>
__device__ __forceinline__ void prologue(const GdpGroupsArgs& args, int gl, const GdpChannels& ch, int lane,
                                         bool write_hist, float* s_q, float (*s_k)[kGdpS], float (*s_v)[kGdpV],
                                         float* s_z, float* s_nw, float* s_g, float* s_beta) {
    if (lane < kGdpV) {  // z and nw ride along here, so the epilogue never reads global memory
        s_z[lane] = args.z[(std::size_t) gl * kGdpV + lane];
        s_nw[lane] = args.nw[(std::size_t) gl * kGdpV + lane];
    }
    float* mixed = args.mixed ? args.mixed + (std::size_t) gl * kGdpCh : nullptr;
    constexpr int kRound = (kGdpCh + NTHR - 1) / NTHR;
#pragma unroll
    for (int it = 0; it < kRound; ++it) {
        const int e = lane + it * NTHR;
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
            if (mixed) {
                mixed[e] = y;
            }
            if (write_hist) {
                args.hist_out[(std::size_t) 0 * ch.ld + c] = args.conv_win[(std::size_t) 1 * ch.ld + c];
                args.hist_out[(std::size_t) 1 * ch.ld + c] = args.conv_win[(std::size_t) 2 * ch.ld + c];
                args.hist_out[(std::size_t) 2 * ch.ld + c] = args.conv_win[(std::size_t) 3 * ch.ld + c];
            }
        }
    }
    __syncthreads();

    // one norm vector per lane: q on lane 0, k step r on lane r+1 (same ascending double sums, four lanes at once)
    const float eps = kGdpL2Eps / (float) kGdpS;
    const float qk = gdp_inv_sqrt_s();
    if (lane == 0) {
        double ss = 0.0;
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            ss += (double) s_q[i] * s_q[i];
        }
        const float sq = 1.0f / sqrtf((float) (ss / kGdpS) + eps);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            s_q[i] = (s_q[i] * sq) * qk;
        }
        s_beta[0] = 1.0f / (1.0f + expf(-args.beta[gl * args.beta_stride]));
        const float x = args.alpha[gl * args.alpha_stride] + args.dt[gl * args.dt_stride];
        *s_g = (x > 20.0f ? x : log1pf(expf(x))) * args.a[gl * args.a_stride];
    } else if (lane <= kGdpR) {
        const int r = lane - 1;
        double sk = 0.0;
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            sk += (double) s_k[r][i] * s_k[r][i];
        }
        const float s = 1.0f / sqrtf((float) (sk / kGdpS) + eps);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            s_k[r][i] = (s_k[r][i] * s) * qk;
        }
        s_beta[r] = 1.0f / (1.0f + expf(-args.beta[(std::size_t) r * args.beta_step + gl * args.beta_stride]));
    }
    __syncthreads();
}

// u * silu(z), the y norm, the y store. s_u holds this group's attention output, written by lane < kGdpV.
__device__ __forceinline__ void epilogue(const GdpGroupsArgs& args, int gl, int lane, float* s_u, const float* s_z,
                                         const float* s_nw) {
    __syncthreads();
    if (lane < kGdpV) {
        const float zt = s_z[lane];
        s_u[lane] = s_u[lane] * (zt / (1.0f + expf(-zt)));
    }
    __syncthreads();
    if (lane == 0) {
        double ss = 0.0;
#pragma unroll
        for (int j = 0; j < kGdpV; ++j) {
            ss += (double) s_u[j] * s_u[j];
        }
        const float s = 1.0f / sqrtf((float) (ss / kGdpV) + args.eps_norm);
        float* y = args.y + (std::size_t) gl * kGdpV;
#pragma unroll
        for (int j = 0; j < kGdpV; ++j) {
            y[j] = (s_u[j] * s) * s_nw[j];
        }
    }
}

// ---- (b) 24 CTAs: 2 per group, 64 state columns each, state in shared memory -------------------------------

__global__ void __launch_bounds__(kGdpS / 2) gdp_groups_split2_kernel(GdpGroupsArgs args) {
    const int lane = (int) threadIdx.x;       // 0..63
    const int half = (int) (blockIdx.x & 1);  // which 64 columns of the group
    const int gl = (int) (blockIdx.x >> 1);
    const int col = half * (kGdpS / 2) + lane;

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    extern __shared__ float s_state2[];  // [64][kGdpS + 1]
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

    prologue<kGdpS / 2>(args, gl, ch, lane, half == 0, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta);

    float* m = s_state2 + (std::size_t) lane * (kGdpS + 1);
    for (int i = 0; i < kGdpS; ++i) {
        m[i] = state_in[(std::size_t) col * kGdpS + i];
    }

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
        const float vj = col < kGdpV ? s_v[r][col] : 0.0f;
        const float delta = (vj - kv) * s_beta[r];
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = fmaf(s_k[r][i], delta, m[i]);
        }
        if (r == kGdpR - 1 && col < kGdpV) {
            float o = 0.0f;
            for (int i = 0; i < kGdpS; ++i) {
                o = fmaf(m[i], s_q[i], o);
            }
            s_u[col] = o * gdp_inv_sqrt_s();
        }
    }
    __syncthreads();

    for (int i = 0; i < kGdpS; ++i) {
        state_out[(std::size_t) col * kGdpS + i] = m[i];
    }
    if (half == 0) {  // the columns 0..63 CTA owns the output; the 64..127 CTA writes neither y nor the norms
        epilogue(args, gl, lane, s_u, s_z, s_nw);
    }
}

// ---- the three updates of one column, in the reference's order ---------------------------------------------
// ACC = 1 keeps the reference's single ascending accumulator; ACC > 1 is the reassociated probe.
template <int ACC>
__device__ __forceinline__ void updates(const float* __restrict__ s_q, const float (*s_k)[kGdpS],
                                        const float (*s_v)[kGdpV], const float* s_beta, float g0, int lane,
                                        float* __restrict__ m, float* __restrict__ s_u) {
    for (int r = 0; r < kGdpR; ++r) {
        const float g = r == 0 ? g0 : 1.0f;
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = m[i] * g;
        }
        float kv = 0.0f;
        if (ACC == 1) {
#pragma unroll
            for (int i = 0; i < kGdpS; ++i) {
                kv = fmaf(m[i], s_k[r][i], kv);
            }
        } else {
            float a[ACC];
#pragma unroll
            for (int c = 0; c < ACC; ++c) a[c] = 0.0f;
#pragma unroll
            for (int i = 0; i < kGdpS; i += ACC) {
#pragma unroll
                for (int c = 0; c < ACC; ++c) a[c] = fmaf(m[i + c], s_k[r][i + c], a[c]);
            }
#pragma unroll
            for (int c = 0; c < ACC; ++c) kv += a[c];
        }
        const float vj = lane < kGdpV ? s_v[r][lane] : 0.0f;
        const float delta = (vj - kv) * s_beta[r];
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = fmaf(s_k[r][i], delta, m[i]);
        }
        if (r == kGdpR - 1 && lane < kGdpV) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < kGdpS; ++i) {
                o = fmaf(m[i], s_q[i], o);
            }
            s_u[lane] = o * gdp_inv_sqrt_s();
        }
    }
}

// ---- (a) 12 CTAs x 128 thr, state column in registers, float4 global load and store ------------------------

template <int G, int ACC>
__global__ void __launch_bounds__(kGdpS * G) gdp_groups_reg_kernel(GdpGroupsArgs args) {
    const int lane = (int) threadIdx.x & (kGdpS - 1);
    const int gi = (int) ((unsigned) threadIdx.x >> 7);
    const int gl = (int) blockIdx.x * G + gi;

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    __shared__ float s_q[G][kGdpS];
    __shared__ float s_k[G][kGdpR][kGdpS];
    __shared__ float s_v[G][kGdpR][kGdpV];
    __shared__ float s_u[G][kGdpV];
    __shared__ float s_z[G][kGdpV];
    __shared__ float s_nw[G][kGdpV];
    __shared__ float s_g[G];
    __shared__ float s_beta[G][kGdpR];

    const float* state_in = args.state + (std::size_t) gl * kGdpS * kGdpS;
    float* state_out = args.state_out + (std::size_t) gl * kGdpS * kGdpS;

    prologue<kGdpS>(args, gl, ch, lane, true, s_q[gi], s_k[gi], s_v[gi], s_z[gi], s_nw[gi], &s_g[gi], s_beta[gi]);

    // column `lane` of the state is contiguous in this layout ([j][i], j = lane): one float4 stream per thread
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
    updates<ACC>(s_q[gi], s_k[gi], s_v[gi], s_beta[gi], expf(s_g[gi]), lane, m, s_u[gi]);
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
    epilogue(args, gl, lane, s_u[gi], s_z[gi], s_nw[gi]);
}

// ---- (d) the tuned 12-CTA kernel: prologue first (the norms get the whole register file), then the state ---

__global__ void __launch_bounds__(kGdpS) gdp_groups_fast_kernel(GdpGroupsArgs args) {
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
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];

    const float* state_in = args.state + (std::size_t) gl * kGdpS * kGdpS;
    float* state_out = args.state_out + (std::size_t) gl * kGdpS * kGdpS;

    prologue<kGdpS>(args, gl, ch, lane, true, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta);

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
    updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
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
    epilogue(args, gl, lane, s_u, s_z, s_nw);
}

// ---- (d') the same, with the state staged through 66 KB of smem so the global access is coalesced ----------

__global__ void __launch_bounds__(kGdpS) gdp_groups_fast_st_kernel(GdpGroupsArgs args) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    extern __shared__ float s_state[];  // [kGdpS][kGdpS + 1]: a column stair-free for smem, rows in global order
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

    prologue<kGdpS>(args, gl, ch, lane, true, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta);

    // coalesced load: global row-major (row = k, i = lane) into the padded stair
#pragma unroll 8
    for (int row = 0; row < kGdpS; ++row) {
        s_state[(std::size_t) row * (kGdpS + 1) + lane] = state_in[(std::size_t) row * kGdpS + lane];
    }
    __syncthreads();
    float m[kGdpS];
    float* col = s_state + (std::size_t) lane * (kGdpS + 1);
#pragma unroll
    for (int i = 0; i < kGdpS; ++i) {
        m[i] = col[i];
    }
    updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
    // no barrier: every lane only ever touches its own row of the stair
#pragma unroll
    for (int i = 0; i < kGdpS; ++i) {
        col[i] = m[i];
    }
#pragma unroll 8
    for (int row = 0; row < kGdpS; ++row) {
        state_out[(std::size_t) row * kGdpS + lane] = s_state[(std::size_t) row * (kGdpS + 1) + lane];
    }
    epilogue(args, gl, lane, s_u, s_z, s_nw);
}

// ---- launchers ---------------------------------------------------------------------------------------------

inline constexpr std::size_t kStagedSmem = (std::size_t) kGdpS * (kGdpS + 1) * sizeof(float);

inline cudaError_t gdp_groups_step_split2(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    const std::size_t shmem = (std::size_t) (kGdpS / 2) * (kGdpS + 1) * sizeof(float);
    static bool configured = [] {
        cudaFuncSetAttribute(gdp_groups_split2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) ((std::size_t) (kGdpS / 2) * (kGdpS + 1) * sizeof(float)));
        return true;
    }();
    (void) configured;
    gdp_groups_split2_kernel<<<2 * ngroups, kGdpS / 2, shmem, stream>>>(args);
    return cudaGetLastError();
}

inline cudaError_t gdp_groups_step_fast(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_groups_fast_kernel<<<ngroups, kGdpS, 0, stream>>>(args);
    return cudaGetLastError();
}

inline cudaError_t gdp_groups_step_fast_st(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    static bool configured = [] {
        cudaFuncSetAttribute(gdp_groups_fast_st_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) kStagedSmem);
        return true;
    }();
    (void) configured;
    gdp_groups_fast_st_kernel<<<ngroups, kGdpS, kStagedSmem, stream>>>(args);
    return cudaGetLastError();
}

// groups per CTA: G = 1 is the register kernel on the real 12-CTA shape; G = 2, 4 are the packing probe
template <int G>
inline cudaError_t gdp_groups_step_reg(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_groups_reg_kernel<G, 1><<<ngroups / G, kGdpS * G, 0, stream>>>(args);
    return cudaGetLastError();
}

// probe only: 4 accumulators in the delta dot, so the sums are reassociated (not bit-identical)
inline cudaError_t gdp_groups_step_reg4acc(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_groups_reg_kernel<1, 4><<<ngroups, kGdpS, 0, stream>>>(args);
    return cudaGetLastError();
}

}  // namespace gdpfast

}  // namespace fnx::chonk
