// Variants of the 12-group GDP launch (src/chonk_gdp_batch.cuh). Same arithmetic, same layout, same args; only the
// number of CTAs, where the state lives and the global memory pattern change.
//
// The state is [kGdpS][kGdpV] per group (kGdpState): the model zero-pads v from 64 to 128, so the reference's state
// columns 64..127 are written every step and read by nothing (src/chonk_gdp.cuh's layout note). Every kernel here
// keeps only the 64 live columns, so its global state traffic is 32 KB per group per pass instead of 64 KB;
// gdp_group_step, the oracle, still writes all 128.
//
// Measured (V100-PCIE-32GB, 12 groups, conv 4, v 64; idle device, min of 7 interleaved repeats of 300 launches;
// tools/chonk_gdp_fast_test.cu). Left number: before this change, 128 state columns. Right number: 64 columns.
//
//   gdp_groups_step_batch        70.4  us/layer         12 CTAs, 66 KB smem, 4 warps (superseded, see below)
//   gdp_groups_step_fast_reg<1>  22.2 -> 17.9          12 CTAs, live state column in registers
//   gdp_groups_step_fast         23.0 -> 17.9  <- production dispatch: the staged kernel below
//   gdp_groups_step_fast_st      21.3 -> 18.0  best     _reg + a 33 KB (was 66 KB) staged stair, coalesced I/O
//   gdp_groups_step_reg<2>       34.2 -> 25.3          2 groups/CTA (packing)
//   gdp_groups_step_reg<4>      223.7 -> 163.6         4 groups/CTA (register file blown: 1496 B spill)
//   gdp_groups_step_reg4acc      22.4 -> 17.5          4 accumulators per delta dot (probe)
//
// 32 GDN layers a token, so the staged kernel's 3.3 us/layer is ~0.106 ms/token and 15.7 MB less state per card.
//
// What that says: the 12-CTA shape is not the problem, the 66 KB of smem holding the state is (removing it is the
// 3.2x). Packing groups into fewer CTAs is not available on V100 either way: 2 groups need 132 KB of smem (of the
// 96 KB per SM) and 2*128*64 floats of state are 2x the 65536-register file. Reassociating the delta dot buys
// nothing (reg4acc), so the 3-update chain is not the limit either; the tuned kernel's remaining ~21 us is spread
// over the conv gather, the four single-lane double norm chains, the three update passes and the state store. With
// 64 columns the register kernel's clock64 phases (block 0 lane 0, 1380 MHz, 23437 cycles = 17.0 us) are conv
// 5156, norms+gates 5669, state load 890, three updates 6022, state store 3688, epilogue 2012, and the staged one
// (16670 cycles = 16.3 us) ld_g2s 3722, conv 4585, norms+gates 5565, s2r 530, updates 4732, r2s+bar 568, st_s2g
// 968. Dropping the dead columns leaves the register count and the update chain untouched (the contraction dim is
// still 128); it halves the state bytes, which were 2038 + 6513 cycles of the register path.
//
// Integration: gdp_groups_step_fast is the production entry point (Forward::gdp_mix, rows_gdp). It dispatches on
// gdp_fast_use_staged: true (the default) runs gdp_groups_step_fast_st, false runs gdp_groups_step_fast_reg, the
// pre-compaction kernel, for an A/B on the real model. Both take the identical GdpGroupsArgs.
// The staged stair is 33024 B of dynamic smem, under sm_70's 49152 B default, so no opt-in is *required*; the
// launcher still sets it per device (cudaFuncSetAttribute records a per-(function, device) limit, so a one-shot
// static would authorise only the device current at its first call). Forward's ctor sets it per card as well:
//   cudaFuncSetAttribute((const void*) gdpfast::gdp_groups_fast_st_kernel,
//                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gdpfast::kStagedSmem);
// _reg / _reg4acc need no attribute at all (3088 B of static smem).
//
//   gdp_groups_step_fast_reg  12 CTAs x 128 thr, state column in registers, 3 KB smem, strided global access
//                                                                                                 (bit-identical)
//   gdp_groups_step_fast_st   the same, but the state is staged through 33 KB of smem so the global load and store
//                             are coalesced (the plain register path moves 16 B per 512 B stride)  (bit-identical)
//   gdp_groups_step_reg<G>    G groups per CTA, G*128 threads, state in registers: the packing probe (c).
//                             G = 4 cannot work: 4*128*128 floats is the whole 65536-register file before any
//                             temporaries, so ptxas spills 1496 B/thread and it measures 223 us/layer.
//   gdp_groups_step_reg4acc   the register kernel with 4 accumulators per delta dot (probe: reassociated, NOT
//                             bit-identical; it measures what the 128-deep dot chain costs)
//
// The superseded gdp_groups_step_batch (src/chonk_gdp_batch.cuh) still indexes args.state at gl*kGdpS*kGdpS, i.e.
// the full 128-column layout; it is off every production path and tools/chonk_gdp_fast_test.cu no longer runs it.
// Migrating it (or deleting it, and pointing tools/chonk_graph_test.cu at gdp_groups_step_fast_st) is the follow-up.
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

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    prologue<kGdpS>(args, gl, ch, lane, true, s_q[gi], s_k[gi], s_v[gi], s_z[gi], s_nw[gi], &s_g[gi], s_beta[gi]);

    // columns kGdpV..kGdpS-1 are dead (no output ever reads them), so lane >= kGdpV owns nothing at all
    if (lane < kGdpV) {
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

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    prologue<kGdpS>(args, gl, ch, lane, true, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta);

    // columns kGdpV..kGdpS-1 are dead (no output ever reads them), so lane >= kGdpV owns nothing at all
    if (lane < kGdpV) {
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

    extern __shared__ float s_state[];  // [kGdpV][kGdpS + 1]: live state columns, rows in global order (33024 B)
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

    // coalesced load first: global row-major (row = k, i = lane) into the padded stair, issued before the conv so
    // its latency overlaps the conv and the norm chains (the prologue's first barrier publishes the stores, and no
    // register is held while it is in flight). Only the kGdpV live rows exist.
#pragma unroll 8
    for (int row = 0; row < kGdpV; ++row) {
        s_state[(std::size_t) row * (kGdpS + 1) + lane] = state_in[(std::size_t) row * kGdpS + lane];
    }
    prologue<kGdpS>(args, gl, ch, lane, true, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta);

    // row = state column j, lane = key dim i: only j < kGdpV exists, so lane >= kGdpV owns no stair row
    if (lane < kGdpV) {
        float m[kGdpS];
        float* col = s_state + (std::size_t) lane * (kGdpS + 1);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = col[i];
        }
        updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            col[i] = m[i];
        }
    }
    __syncthreads();  // the coalesced store below reads the other lanes' rows: all threads reach this barrier
#pragma unroll 8
    for (int row = 0; row < kGdpV; ++row) {
        state_out[(std::size_t) row * kGdpS + lane] = s_state[(std::size_t) row * (kGdpS + 1) + lane];
    }
    epilogue(args, gl, lane, s_u, s_z, s_nw);
}

// ---- launchers ---------------------------------------------------------------------------------------------

// the staged stair is now 33024 B, under sm_70's 49152 B default, so the per-device opt-in below is insurance
inline constexpr std::size_t kStagedSmem = (std::size_t) kGdpV * (kGdpS + 1) * sizeof(float);
static_assert(kStagedSmem <= 48 * 1024, "sm_70's default dynamic smem covers the stair; a wider one needs the "
                                        "per-device opt-in that Forward's ctor sets");

inline cudaError_t gdp_groups_step_fast_reg(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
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
    // the opt-in is per device: a once-only static leaves the second card's launch unauthorised above 48 KB
    static int configured[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && configured[dev] == 0) {
        cudaFuncSetAttribute(gdp_groups_fast_st_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) kStagedSmem);
        configured[dev] = 1;
    }
    gdp_groups_fast_st_kernel<<<ngroups, kGdpS, kStagedSmem, stream>>>(args);
    return cudaGetLastError();
}

// What production calls (src/chonk_forward.cu's gdp_mix, src/chonk_rows.cu's rows_gdp). It runs the staged kernel,
// which is bit-identical to the register path and coalesces the state I/O; gdp_fast_use_staged = false falls back to
// the register kernel, the pre-compaction behaviour, for an A/B on the real model.
inline bool gdp_fast_use_staged = true;

inline cudaError_t gdp_groups_step_fast(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    return gdp_fast_use_staged ? gdp_groups_step_fast_st(args, ngroups, stream)
                               : gdp_groups_step_fast_reg(args, ngroups, stream);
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
