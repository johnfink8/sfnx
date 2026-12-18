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
// Second round (the 12-CTA shape leaves 68 of 80 SMs idle, so the question was whether the group can be spread):
// on the same harness and the same window (min of 7 interleaved repeats of 600 launches, one V100-PCIE-32GB):
//
//   gdp_groups_step_fast_st   17.93  us/layer   12 CTAs, the previous production kernel, untouched
//   gdp_groups_step_fast_st2  17.19               + float4 stair load, block-wide q/k rescale + y store, prefetched
//                                                 gate scalars, 8-wide norm prefetch (same values, fewer serial cycles)
//   gdp_groups_step_fast_st3  15.66  best single  + the state loaded straight into the column's registers (the
//                                                 staged global->smem phase is latency, not bandwidth) with only the
//                                                 *store* staged, and the drain kept scalar: 15.54 vs 16.80 when the
//                                                 drain was float4 (4 scalar LDS + 1 float4 STG loses to 1+1)
//
// End to end on the real model (chonk_bench --gen 192, same card pair, same window): 11.52 -> 11.40 ms/token
// (86.81 -> 87.69 tok/s), i.e. the ~13% of one kernel is ~1% of the token, matching this row's ~10% of GPU time.
//   gdp_groups_step_fast_split<2> 17.62   24 CTAs, 32 state columns each, prologue replicated, + 1 epilogue launch
//   gdp_groups_step_fast_split<4> 16.66   48 CTAs, 16 columns each, same
//   gdp_groups_step_pack2     22.94      2 groups/CTA, 2 warps each (6 CTAs): the packing probe
//   gdp_groups_step_fast_warp 39.03      32 warps, 2 columns per warp: the 128-deep dot must stay serial, so every
//                                        lane replays it and the arithmetic gets 8x more instructions
//
// So the group does not parallelize by columns: splitting the state over 2 or 4 CTAs only helps the state I/O (the
// update chain and the prologue are per-column / per-group and do not shrink), and the split's second launch costs
// more than the I/O it saves at 24 CTAs. What was left was the state load: the staged kernel paid 3722 cycles for
// 64 rounds of global load + shared store, while the register kernel's 32 float4 loads per thread cost 890. st3
// keeps the register load and stages only the store. Its phases (cycles, block 0 lane 0): ld 1308, prologue 9976,
// updates 4996, r2s+bar 573, st_s2g 1015, epilogue 1288 = 19156 = 13.9 us. The isolated prologue is 7.35 us and
// the isolated lane-0 epilogue 1.37 us, so the prologue is the floor now: its four norm sums have to stay in the
// reference's ascending-double order (that is what keeps the kernel bit-exact), and the conv's 704 channels are
// latency, not bandwidth. Spreading only the elementwise parts (the q/k rescales, the y store) is worth 0.6 us.
//
// Integration: gdp_groups_step_fast is the production entry point (Forward::gdp_mix, rows_gdp). It dispatches on
// gdp_fast_use_staged: true (the default) runs gdp_groups_step_fast_st3, false runs gdp_groups_step_fast_reg, the
// pre-compaction kernel, for an A/B on the real model. All take the identical GdpGroupsArgs.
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
//   gdp_groups_step_fast_st3  st with the load taken straight into the column's registers and only the store staged;
//                             block-wide prologue/epilogue, prefetched gates (the production kernel)   (bit-identical)
//   gdp_groups_step_fast_st2  st3 without the register load (the intermediate step, float4 stair)       (bit-identical)
//   gdp_groups_step_fast_split<SPLIT>  one group over SPLIT CTAs by state column + a y-epilogue launch  (bit-identical)
//   gdp_groups_step_pack2     two groups per CTA, two warps per group (the packing probe)                (bit-identical)
//   gdp_groups_step_fast_warp one warp per two state columns (the layout probe)                         (bit-identical)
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
#include <cstdlib>

#include <cuda_runtime.h>

#include "chonk_gdp_batch.cuh"
#include "chonk_gdp_subwarp.cuh"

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
// JCOL is the state column this thread owns; lane and jcol differ only in the column-split variants, where a CTA
// holds columns [col0, col0+KC) and thread `lane` owns global column col0 + lane.
template <int ACC>
__device__ __forceinline__ void updates_col(const float* __restrict__ s_q, const float (*s_k)[kGdpS],
                                            const float (*s_v)[kGdpV], const float* s_beta, float g0, int jcol,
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
        const float vj = jcol < kGdpV ? s_v[r][jcol] : 0.0f;
        const float delta = (vj - kv) * s_beta[r];
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = fmaf(s_k[r][i], delta, m[i]);
        }
        if (r == kGdpR - 1 && jcol < kGdpV) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < kGdpS; ++i) {
                o = fmaf(m[i], s_q[i], o);
            }
            s_u[jcol] = o * gdp_inv_sqrt_s();
        }
    }
}

template <int ACC>
__device__ __forceinline__ void updates(const float* __restrict__ s_q, const float (*s_k)[kGdpS],
                                        const float (*s_v)[kGdpV], const float* s_beta, float g0, int lane,
                                        float* __restrict__ m, float* __restrict__ s_u) {
    updates_col<ACC>(s_q, s_k, s_v, s_beta, g0, lane, m, s_u);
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

// ---- (e) prologue/epilogue with the elementwise scale work spread over the block ---------------------------
// The reference's q/k unit-norm rescale (`x[i] = (x[i] * s) * qk`) is elementwise, so it does not have to run on
// one lane. The two norm sums themselves stay on lanes 0..3 in the reference's ascending-double order; only the
// 128 elements per vector are then rewritten by the whole block. Same values, same result, fewer serial cycles.
// `s_scale[0..3]` carries sq, s0, s1, s2 between the two barriers.

// The 128-deep double sum is the same ascending chain either way; CHUNK only batches the shared-memory reads
// (8 at a time) so the LDS latency of the next group of 8 hides behind the previous group's DFMA chain.
template <int N, bool CHUNK>
__device__ __forceinline__ double norm_dd(const float* v) {
    double ss = 0.0;
    if (CHUNK) {
        constexpr int kCh = 8;
        float b[kCh];
#pragma unroll
        for (int i0 = 0; i0 < N; i0 += kCh) {
#pragma unroll
            for (int u = 0; u < kCh; ++u) b[u] = v[i0 + u];
#pragma unroll
            for (int u = 0; u < kCh; ++u) ss += (double) b[u] * b[u];
        }
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) ss += (double) v[i] * v[i];
    }
    return ss;
}

template <int NTHR, bool CHUNK, bool CONVB = false>
__device__ __forceinline__ void prologue_par(const GdpGroupsArgs& args, int gl, const GdpChannels& ch, int lane,
                                             float* s_q, float (*s_k)[kGdpS], float (*s_v)[kGdpV], float* s_z,
                                             float* s_nw, float* s_g, float* s_beta, float* s_scale) {
    if (lane < kGdpV) {
        s_z[lane] = args.z[(std::size_t) gl * kGdpV + lane];
        s_nw[lane] = args.nw[(std::size_t) gl * kGdpV + lane];
    }
    float* mixed = args.mixed ? args.mixed + (std::size_t) gl * kGdpCh : nullptr;
    constexpr int kRound = (kGdpCh + NTHR - 1) / NTHR;
    if (CONVB) {
        // every round's eight loads issue unconditionally; the tail round clamps to a live channel and only the
        // stores are predicated. Same values (the clamped lanes' results are discarded), all loads batched.
#pragma unroll
        for (int it = 0; it < kRound; ++it) {
            const int e0 = lane + it * NTHR;
            const bool live = e0 < kGdpCh;
            const int e = live ? e0 : kGdpCh - 1;
            const int c = gdp_channel(ch, e);
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < kGdpConv; ++t) {
                acc = fmaf(args.conv_win[(std::size_t) t * ch.ld + c],
                           args.conv_w[(std::size_t) t * args.ldw + c], acc);
            }
            const float y = acc / (1.0f + expf(-acc));
            if (live) {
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
        }
    } else {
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
                args.hist_out[(std::size_t) 0 * ch.ld + c] = args.conv_win[(std::size_t) 1 * ch.ld + c];
                args.hist_out[(std::size_t) 1 * ch.ld + c] = args.conv_win[(std::size_t) 2 * ch.ld + c];
                args.hist_out[(std::size_t) 2 * ch.ld + c] = args.conv_win[(std::size_t) 3 * ch.ld + c];
            }
        }
    }
    __syncthreads();

    // the gate scalars are four scalar global loads; issue them before the norm chains so their latency is covered
    const float g_beta = lane <= kGdpR ? args.beta[(std::size_t) (lane == 0 ? 0 : lane - 1) * args.beta_step +
                                                   gl * args.beta_stride]
                                       : 0.0f;
    const float g_x = lane == 0 ? args.alpha[gl * args.alpha_stride] + args.dt[gl * args.dt_stride] : 0.0f;
    const float g_a = lane == 0 ? args.a[gl * args.a_stride] : 0.0f;

    const float eps = kGdpL2Eps / (float) kGdpS;
    if (lane == 0) {
        const double ss = norm_dd<kGdpS, CHUNK>(s_q);
        s_scale[0] = 1.0f / sqrtf((float) (ss / kGdpS) + eps);
        s_beta[0] = 1.0f / (1.0f + expf(-g_beta));
        *s_g = (g_x > 20.0f ? g_x : log1pf(expf(g_x))) * g_a;
    } else if (lane <= kGdpR) {
        const int r = lane - 1;
        const double sk = norm_dd<kGdpS, CHUNK>(s_k[r]);
        s_scale[lane] = 1.0f / sqrtf((float) (sk / kGdpS) + eps);
        s_beta[r] = 1.0f / (1.0f + expf(-g_beta));
    }
    __syncthreads();

    const float qk = gdp_inv_sqrt_s();
    const float sq = s_scale[0];
    for (int i = lane; i < kGdpS; i += NTHR) {
        s_q[i] = (s_q[i] * sq) * qk;
    }
#pragma unroll
    for (int r = 0; r < kGdpR; ++r) {
        const float s = s_scale[r + 1];
        for (int i = lane; i < kGdpS; i += NTHR) {
            s_k[r][i] = (s_k[r][i] * s) * qk;
        }
    }
    __syncthreads();
}

// same y as `epilogue`; the 64-element norm stays on lane 0, the 64-element write is spread over the block
template <bool CHUNK>
__device__ __forceinline__ void epilogue_par(const GdpGroupsArgs& args, int gl, int lane, float* s_u,
                                             const float* s_z, const float* s_nw, float* s_scale) {
    __syncthreads();
    if (lane < kGdpV) {
        const float zt = s_z[lane];
        s_u[lane] = s_u[lane] * (zt / (1.0f + expf(-zt)));
    }
    __syncthreads();
    if (lane == 0) {
        const double ss = norm_dd<kGdpV, CHUNK>(s_u);
        s_scale[0] = 1.0f / sqrtf((float) (ss / kGdpV) + args.eps_norm);
    }
    __syncthreads();
    if (lane < kGdpV) {
        float* y = args.y + (std::size_t) gl * kGdpV;
        const float s = s_scale[0];
        y[lane] = (s_u[lane] * s) * s_nw[lane];
    }
}

// ---- coalesced stair traffic: float4 per thread, NROWS rows of the compact state -----------------------------
template <int NROWS, int NTHR>
__device__ __forceinline__ void stair_load_f4(const float* __restrict__ src, int row0, int lane, float* s_state) {
    constexpr int kF4 = kGdpS / 4;
    static_assert((NROWS * kF4) % NTHR == 0, "the stair is filled in whole NTHR-wide rounds");
    constexpr int kIter = (NROWS * kF4) / NTHR;
#pragma unroll
    for (int it = 0; it < kIter; ++it) {
        const int t = lane + it * NTHR;
        const int row = t / kF4;
        const int c4 = t % kF4;
        const float4 x = reinterpret_cast<const float4*>(src + (std::size_t) (row0 + row) * kGdpS)[c4];
        float* d = s_state + (std::size_t) row * (kGdpS + 1) + 4 * c4;
        d[0] = x.x;
        d[1] = x.y;
        d[2] = x.z;
        d[3] = x.w;
    }
}

template <int NROWS, int NTHR>
__device__ __forceinline__ void stair_store_f4(float* __restrict__ dst, int row0, int lane, const float* s_state) {
    constexpr int kF4 = kGdpS / 4;
    static_assert((NROWS * kF4) % NTHR == 0, "the stair is drained in whole NTHR-wide rounds");
    constexpr int kIter = (NROWS * kF4) / NTHR;
#pragma unroll
    for (int it = 0; it < kIter; ++it) {
        const int t = lane + it * NTHR;
        const int row = t / kF4;
        const int c4 = t % kF4;
        const float* s = s_state + (std::size_t) row * (kGdpS + 1) + 4 * c4;
        float4 x;
        x.x = s[0];
        x.y = s[1];
        x.z = s[2];
        x.w = s[3];
        reinterpret_cast<float4*>(dst + (std::size_t) (row0 + row) * kGdpS)[c4] = x;
    }
}

// ---- (f) the staged kernel with the block-wide prologue/epilogue above and float4 state traffic -----------
// CHUNK selects the prefetched norm sums; CLK fills the per-phase cycle stamps the test prints (block 0 lane 0).
template <bool CHUNK, bool CLK, bool CONVB = false>
__global__ void __launch_bounds__(kGdpS) gdp_groups_fast_st2_kernel(GdpGroupsArgs args,
                                                                   unsigned long long* clk) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;
    unsigned long long t[8] = {};
    if constexpr (CLK) t[0] = clock64();

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    extern __shared__ float s_state[];
    __shared__ float s_q[kGdpS];
    __shared__ float s_k[kGdpR][kGdpS];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];
    __shared__ float s_scale[kGdpR + 1];

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    stair_load_f4<kGdpV, kGdpS>(state_in, 0, lane, s_state);
    if constexpr (CLK) t[1] = clock64();
    prologue_par<kGdpS, CHUNK, CONVB>(args, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);
    if constexpr (CLK) t[2] = clock64();

    if (lane < kGdpV) {
        float m[kGdpS];
        float* col = s_state + (std::size_t) lane * (kGdpS + 1);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = col[i];
        }
        if constexpr (CLK) t[3] = clock64();
        updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
        if constexpr (CLK) t[4] = clock64();
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            col[i] = m[i];
        }
    }
    __syncthreads();
    if constexpr (CLK) t[5] = clock64();
    stair_store_f4<kGdpV, kGdpS>(state_out, 0, lane, s_state);
    if constexpr (CLK) t[6] = clock64();
    epilogue_par<CHUNK>(args, gl, lane, s_u, s_z, s_nw, s_scale);
    if constexpr (CLK) {
        t[7] = clock64();
        if (lane == 0 && blockIdx.x == 0) {
            for (int i = 0; i < 7; ++i) clk[i] = t[i + 1] - t[i];
            clk[7] = t[7] - t[0];
        }
    }
}

// (f') the same, but the state goes straight into the column's registers (the register kernel's 32 float4 loads,
// which is the cheap half of the state traffic) and only the *store* is staged through the smem stair. That drops
// the staged kernel's global->smem phase (64 rounds of load + shared store) to a plain register fill.
template <bool CHUNK, bool CLK, bool CONVB = false>
__global__ void __launch_bounds__(kGdpS) gdp_groups_fast_st3_kernel(GdpGroupsArgs args,
                                                                   unsigned long long* clk) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;
    unsigned long long t[8] = {};
    if constexpr (CLK) t[0] = clock64();

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    extern __shared__ float s_state[];  // [kGdpV][kGdpS + 1]: store staging only
    __shared__ float s_q[kGdpS];
    __shared__ float s_k[kGdpR][kGdpS];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];
    __shared__ float s_scale[kGdpR + 1];

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    // held across the prologue: 128 registers of column state, live only from here on
    float m[kGdpS];
    if (lane < kGdpV) {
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
    if constexpr (CLK) t[1] = clock64();
    prologue_par<kGdpS, CHUNK, CONVB>(args, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);
    if constexpr (CLK) t[2] = clock64();

    if (lane < kGdpV) {
        if constexpr (CLK) t[3] = t[2];
        updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
        if constexpr (CLK) t[4] = clock64();
        float* col = s_state + (std::size_t) lane * (kGdpS + 1);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            col[i] = m[i];
        }
    }
    __syncthreads();
    if constexpr (CLK) t[5] = clock64();
#pragma unroll 8
    for (int row = 0; row < kGdpV; ++row) {
        state_out[(std::size_t) row * kGdpS + lane] = s_state[(std::size_t) row * (kGdpS + 1) + lane];
    }
    if constexpr (CLK) t[6] = clock64();
    epilogue_par<CHUNK>(args, gl, lane, s_u, s_z, s_nw, s_scale);
    if constexpr (CLK) {
        t[7] = clock64();
        if (lane == 0 && blockIdx.x == 0) {
            for (int i = 0; i < 7; ++i) clk[i] = t[i + 1] - t[i];
            clk[7] = t[7] - t[0];
        }
    }
}

// ---- (g) one group over SPLIT CTAs, each owning kGdpV/SPLIT state columns ----------------------------------
// The state columns are independent, so the update arithmetic is untouched; the prologue is replicated in every
// CTA (same work, run concurrently on another SM). The y norm reads all kGdpV u values, which no single CTA of the
// split has, so u is parked in args.y and a second kernel finishes y (gdp_groups_split_epilogue_kernel).
template <int SPLIT>
__global__ void __launch_bounds__(kGdpS) gdp_groups_fast_split_kernel(GdpGroupsArgs args) {
    constexpr int KC = kGdpV / SPLIT;
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x / SPLIT;
    const int part = (int) blockIdx.x % SPLIT;
    const int col0 = part * KC;

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    extern __shared__ float s_state[];  // [KC][kGdpS + 1]
    __shared__ float s_q[kGdpS];
    __shared__ float s_k[kGdpR][kGdpS];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];
    __shared__ float s_scale[kGdpR + 1];

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    stair_load_f4<KC, kGdpS>(state_in, col0, lane, s_state);
    prologue_par<kGdpS, false>(args, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);

    if (lane < KC) {
        float m[kGdpS];
        float* col = s_state + (std::size_t) lane * (kGdpS + 1);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            m[i] = col[i];
        }
        updates_col<1>(s_q, s_k, s_v, s_beta, expf(s_g), col0 + lane, m, s_u);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            col[i] = m[i];
        }
        // u * silu(z) into the group's y row; the epilogue kernel turns it into y
        const float zt = s_z[col0 + lane];
        args.y[(std::size_t) gl * kGdpV + col0 + lane] = s_u[col0 + lane] * (zt / (1.0f + expf(-zt)));
    }
    __syncthreads();
    stair_store_f4<KC, kGdpS>(state_out, col0, lane, s_state);
}

__global__ void __launch_bounds__(kGdpV) gdp_groups_split_epilogue_kernel(GdpGroupsArgs args) {
    const int gl = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ float s_u[kGdpV];
    __shared__ float s_s;
    float* y = args.y + (std::size_t) gl * kGdpV;
    s_u[lane] = y[lane];
    __syncthreads();
    if (lane == 0) {
        double ss = 0.0;
#pragma unroll
        for (int j = 0; j < kGdpV; ++j) {
            ss += (double) s_u[j] * s_u[j];
        }
        s_s = 1.0f / sqrtf((float) (ss / kGdpV) + args.eps_norm);
    }
    __syncthreads();
    const float s = s_s;
    y[lane] = (s_u[lane] * s) * args.nw[(std::size_t) gl * kGdpV + lane];
}

// ---- (h) two groups per CTA, two warps per group, the column in registers -----------------------------------
template <int G>
__global__ void __launch_bounds__(kGdpV * G) gdp_groups_pack_kernel(GdpGroupsArgs args) {
    const int lane = (int) threadIdx.x % kGdpV;
    const int gi = (int) threadIdx.x / kGdpV;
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
    __shared__ float s_scale[G][kGdpR + 1];

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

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
    prologue_par<kGdpV, false>(args, gl, ch, lane, s_q[gi], s_k[gi], s_v[gi], s_z[gi], s_nw[gi], &s_g[gi], s_beta[gi],
                        s_scale[gi]);
    updates<1>(s_q[gi], s_k[gi], s_v[gi], s_beta[gi], expf(s_g[gi]), lane, m, s_u[gi]);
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
    epilogue_par<false>(args, gl, lane, s_u[gi], s_z[gi], s_nw[gi], s_scale[gi]);
}

// ---- (i) warp per column: 32 warps, two state columns each, lane l holds elements 4l..4l+3 -----------------
// The 128-deep delta dot has to stay in the reference's ascending order, so every lane replays it (the whole warp
// is redundant there); what this layout buys is the elementwise traffic (4 values per lane instead of 128 per
// thread) and a float4-per-lane coalesced state access with no smem stair at all.
__device__ __forceinline__ float4 shfl4(float4 v, int src) {
    float4 o;
    o.x = __shfl_sync(0xffffffffu, v.x, src);
    o.y = __shfl_sync(0xffffffffu, v.y, src);
    o.z = __shfl_sync(0xffffffffu, v.z, src);
    o.w = __shfl_sync(0xffffffffu, v.w, src);
    return o;
}

__global__ void __launch_bounds__(kGdpS * 8) gdp_groups_warp_kernel(GdpGroupsArgs args) {
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int gl = (int) blockIdx.x;
    const int c0 = 2 * warp;
    const int c1 = c0 + 1;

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
    __shared__ float s_scale[kGdpR + 1];

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    float4 m0 = reinterpret_cast<const float4*>(state_in + (std::size_t) c0 * kGdpS)[lane];
    float4 m1 = reinterpret_cast<const float4*>(state_in + (std::size_t) c1 * kGdpS)[lane];

    prologue_par<kGdpS * 8, false>(args, gl, ch, (int) threadIdx.x, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);

    const float g0 = expf(s_g);
    for (int r = 0; r < kGdpR; ++r) {
        if (r == 0) {
            m0.x *= g0;
            m0.y *= g0;
            m0.z *= g0;
            m0.w *= g0;
            m1.x *= g0;
            m1.y *= g0;
            m1.z *= g0;
            m1.w *= g0;
        }
        float kv0 = 0.0f;
        float kv1 = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float4 a = shfl4(m0, l);
            const float4 b = shfl4(m1, l);
            kv0 = fmaf(a.x, s_k[r][4 * l + 0], kv0);
            kv0 = fmaf(a.y, s_k[r][4 * l + 1], kv0);
            kv0 = fmaf(a.z, s_k[r][4 * l + 2], kv0);
            kv0 = fmaf(a.w, s_k[r][4 * l + 3], kv0);
            kv1 = fmaf(b.x, s_k[r][4 * l + 0], kv1);
            kv1 = fmaf(b.y, s_k[r][4 * l + 1], kv1);
            kv1 = fmaf(b.z, s_k[r][4 * l + 2], kv1);
            kv1 = fmaf(b.w, s_k[r][4 * l + 3], kv1);
        }
        const float d0 = (s_v[r][c0] - kv0) * s_beta[r];
        const float d1 = (s_v[r][c1] - kv1) * s_beta[r];
        const float k0 = s_k[r][4 * lane + 0];
        const float k1 = s_k[r][4 * lane + 1];
        const float k2 = s_k[r][4 * lane + 2];
        const float k3 = s_k[r][4 * lane + 3];
        m0.x = fmaf(k0, d0, m0.x);
        m0.y = fmaf(k1, d0, m0.y);
        m0.z = fmaf(k2, d0, m0.z);
        m0.w = fmaf(k3, d0, m0.w);
        m1.x = fmaf(k0, d1, m1.x);
        m1.y = fmaf(k1, d1, m1.y);
        m1.z = fmaf(k2, d1, m1.z);
        m1.w = fmaf(k3, d1, m1.w);
        if (r == kGdpR - 1) {
            float o0 = 0.0f;
            float o1 = 0.0f;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const float4 a = shfl4(m0, l);
                const float4 b = shfl4(m1, l);
                o0 = fmaf(a.x, s_q[4 * l + 0], o0);
                o0 = fmaf(a.y, s_q[4 * l + 1], o0);
                o0 = fmaf(a.z, s_q[4 * l + 2], o0);
                o0 = fmaf(a.w, s_q[4 * l + 3], o0);
                o1 = fmaf(b.x, s_q[4 * l + 0], o1);
                o1 = fmaf(b.y, s_q[4 * l + 1], o1);
                o1 = fmaf(b.z, s_q[4 * l + 2], o1);
                o1 = fmaf(b.w, s_q[4 * l + 3], o1);
            }
            if (lane == 0) {
                s_u[c0] = o0 * gdp_inv_sqrt_s();
                s_u[c1] = o1 * gdp_inv_sqrt_s();
            }
        }
    }
    __syncthreads();
    reinterpret_cast<float4*>(state_out + (std::size_t) c0 * kGdpS)[lane] = m0;
    reinterpret_cast<float4*>(state_out + (std::size_t) c1 * kGdpS)[lane] = m1;
    epilogue_par<false>(args, gl, (int) threadIdx.x, s_u, s_z, s_nw, s_scale);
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


// (f) the staged kernel with the block-wide prologue/epilogue and float4 state traffic
template <bool CHUNK>
inline cudaError_t gdp_groups_step_fast_st2(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    static int configured[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && configured[dev] == 0) {
        cudaFuncSetAttribute(gdp_groups_fast_st2_kernel<true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kStagedSmem);
        configured[dev] = 1;
    }
    gdp_groups_fast_st2_kernel<CHUNK, false><<<ngroups, kGdpS, kStagedSmem, stream>>>(args, nullptr);
    return cudaGetLastError();
}

// (f') register-resident load, smem-staged store
template <bool CHUNK>
inline cudaError_t gdp_groups_step_fast_st3(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    static int configured[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && configured[dev] == 0) {
        cudaFuncSetAttribute(gdp_groups_fast_st3_kernel<true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kStagedSmem);
        configured[dev] = 1;
    }
    gdp_groups_fast_st3_kernel<CHUNK, false><<<ngroups, kGdpS, kStagedSmem, stream>>>(args, nullptr);
    return cudaGetLastError();
}

// (f'') st3 with the conv's loads issued unconditionally (clamped tail)
template <bool CHUNK>
inline cudaError_t gdp_groups_step_fast_st3b(const GdpGroupsArgs& args, int ngroups,
                                            cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    static int configured[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && configured[dev] == 0) {
        cudaFuncSetAttribute(gdp_groups_fast_st3_kernel<true, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kStagedSmem);
        configured[dev] = 1;
    }
    gdp_groups_fast_st3_kernel<CHUNK, false, true><<<ngroups, kGdpS, kStagedSmem, stream>>>(args, nullptr);
    return cudaGetLastError();
}

// (g) ngroups*SPLIT CTAs, then a per-group epilogue pass over the parked u
template <int SPLIT>
inline cudaError_t gdp_groups_step_fast_split(const GdpGroupsArgs& args, int ngroups,
                                              cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    constexpr std::size_t kSmem = (std::size_t) (kGdpV / SPLIT) * (kGdpS + 1) * sizeof(float);
    gdp_groups_fast_split_kernel<SPLIT><<<ngroups * SPLIT, kGdpS, kSmem, stream>>>(args);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    gdp_groups_split_epilogue_kernel<<<ngroups, kGdpV, 0, stream>>>(args);
    return cudaGetLastError();
}

// What production calls (src/chonk_forward.cu's gdp_mix, src/chonk_rows.cu's rows_gdp).
//
// gdp_fast_use_subwarp (the default) runs src/chonk_gdp_subwarp.cuh: one 8-lane subwarp per state column with
// the state in registers, conv + silu + q/k norms + gates in the same launch, no dynamic shared memory and no
// cudaFuncSetAttribute: one CTA of 512 threads per group (12 CTAs on the real 12-group shape). It reproduces
// st3's arithmetic bit for bit -- the oracle's ascending fma chains are kept serial through a subwarp carry --
// and is the faster of the two: tools/chonk_gdp_fast_test.cu measures st3 at 15.95 us/layer and this
// dispatch at 12.83 (1.24x) in one interleaved run; its own harness (tools/chonk_gdp_subwarp_test.cu, 32
// layers x 4 positions) measures 17.97 -> 14.38 (1.25x) with 19100 -> 15203 cycles of phase stamps. Both
// kernels are bit-identical there; the --ref gate is 8/8 with this dispatch wired. Served decode on the current
// tree: 9.73 ms/token = 102.8 tok/s (400-token prompt, 160 greedy tokens, k=0, tools/chonk_serve); the served
// path with st3 measured 97.9 tok/s in the snapshot before the port landed, and the layer harness puts the step
// at 15.95 -> 12.83 us/layer (1.24x). The served pair is a between-tree comparison, not an A/B of this
// dispatch: 32 launches a token put 15.95 -> 12.83 us a layer at ~100 us of the ~410 us the step costs inside
// a 9.73 ms token (~1%), and the rest of the tok/s is other work that landed in the same window.
//
// gdp_fast_use_subwarp = false keeps the previous dispatch: gdp_fast_use_staged (default true) runs st3, the
// staged store of the original kernel with the state loaded straight into the column's registers, the
// block-wide prologue/epilogue and the gate scalars prefetched; false falls back to the register kernel, the
// pre-compaction behaviour. All three are bit-identical.
inline bool gdp_fast_use_subwarp = true;
inline bool gdp_fast_use_staged = true;

// The one switch for the subwarp kernel, env-driven so the server can A/B or bisect a fault without a rebuild
// (the same idiom as gdpchunk::gdp_rows_on and gdp_wy_on). It defaults ON: this dispatch is what the --ref gate
// and both harnesses validate (8/8; bit-identical to st3 over 32 layers x 4 positions), and it is 1.24x
// faster. CHONK_GDN_SUBWARP=0 or CHONK_GDP_ST3=1 keeps the previous dispatch (gdp_fast_use_staged ? st3 : the
// register kernel). If the subwarp launch ever fails, that is a bug in src/chonk_gdp_subwarp.cuh -- report it,
// do not leave this default flipped in the shared tree.
// 2026-12-18: this default was flipped to false twice against a stale bin/chonk_serve (built while
// src/chonk_rows.cu did not compile); both flips were reverted and the tree's own repro then passed. The env
// knob above is the intended A/B -- do not re-litigate the default from a stack trace; rebuild and check the
// gate (tools/chonk_gdp_subwarp_test.cu's 32-layer x 4-position bit-identity is the check that catches a real
// regression in the recurrence; --ref 8/8 alone would not).
inline bool gdp_fast_subwarp_on() {
    static const bool on = [] {
        const auto off = [](const char* name) {
            const char* v = std::getenv(name);
            return v != nullptr && *v != '\0' && *v != '0';
        };
        if (off("CHONK_GDP_ST3")) {
            return false;
        }
        const char* v = std::getenv("CHONK_GDN_SUBWARP");
        const bool forced_off = v != nullptr && *v == '0' && v[1] == '\0';
        return !forced_off;
    }();
    return on;
}

inline cudaError_t gdp_groups_step_fast(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    if (gdp_fast_use_subwarp && gdp_fast_subwarp_on()) {
        return gdpsub::gdp_groups_step_subwarp(args, ngroups, stream);
    }
    return gdp_fast_use_staged ? gdp_groups_step_fast_st3<true>(args, ngroups, stream)
                               : gdp_groups_step_fast_reg(args, ngroups, stream);
}

// (h) two groups per CTA, two warps per group
inline cudaError_t gdp_groups_step_pack2(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_groups_pack_kernel<2><<<ngroups / 2, kGdpV * 2, 0, stream>>>(args);
    return cudaGetLastError();
}

// (i) 32 warps per group, two state columns per warp
inline cudaError_t gdp_groups_step_fast_warp(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_groups_warp_kernel<<<ngroups, kGdpS * 8, 0, stream>>>(args);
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
