// The per-row GDN step spread over SPLIT CTAs a group, one CTA per slice of the kGdpV live state columns.
//
// Why: the step is one CTA a group (12 CTAs on the model's 12-group shape) of 128 or 512 threads, and the chunked
// prompt path issues one such launch per row, 64 a layer. The state's 64 live columns are independent -- column j's
// three delta updates read s_q, s_k[r], s_beta and the scalar g only -- so a column slice can be stepped by its own
// CTA on its own SM with no arithmetic change at all: every per-column op stays the oracle's expression in the
// oracle's order (gdpfast::updates_col<1>, which is gdp_group_step's chain, src/chonk_gdp.cuh), and the conv+silu
// prologue, the four ascending-double q/k norm sums and the gate scalars are the prologue_par the production kernel
// already runs, replicated whole in every CTA of the group (same work, another SM).
//
// The one thing a slice cannot do alone is y: its norm is a sum over all kGdpV u values, and a CTA holds only its
// own KC. So the CTAs of a group park their u in the group's y row (u * silu(z), the float the epilogue's ascending
// sum consumes) and the CTA that arrives last -- a __threadfence + one atomicAdd a CTA -- finishes y in the same
// launch. No second kernel, no grid sync, no spin: a CTA that is not last exits. The parked floats are exactly the
// ones the single-CTA epilogue would have summed, in the same ascending order, so y is bit-identical too.
//
// Everything is bit-identical to gdp_groups_step_fast_st_kernel: tools/chonk_gdp_colsplit_test.cu memcmps state, y,
// hist and mixed over 32 layers x 4 positions with the conv window advanced between positions, the state stepped in
// place, NaN canaries past every buffer and the oracle's dead columns (64..127) NaN-poisoned.
//
// The arrival counters are a device global (no argument carries scratch). Kernels on one stream serialize, and the
// last CTA of a group zeroes its own slot before it exits, so a launch always starts from zero. Two devices have
// separate address spaces; two *streams* on one device would need one counter set each, which nothing in the tree
// does (src/chonk_forward.cu's gdp_mix and src/chonk_rows.cu's rows_gdp are one stream a device).
//
// Measured, and why the split is not wired into the default dispatch (tools/chonk_gdp_colsplit_test.cu 50 4, one
// V100-SXM2-16GB at 1530 MHz, 12 groups, min of 7 interleaved repeats of 32 launches = one token, us per launch):
//
//   fast_st, 12 CTAs x 128 thr (the per-row kernel this was written against)      21.38
//   subwarp, 12 CTAs x 512 thr (the production dispatch, src/chonk_gdp_subwarp.cuh) 14.14
//   st3, 12 CTAs x 128 thr                                                         17.60
//   cols2  17.93   cols4  17.05   cols8  16.73   cols16  27.91        (one launch each)
//   cols2e 19.42   cols4e 18.47   cols8e 18.26                        (the second y-epilogue launch)
//
// The split is 1.25x the 128-thread kernel (cols4 17.05 against 21.38, cols8 16.73) and still 1.18x *slower* than the
// 512-thread subwarp kernel the tree dispatches today. Its own cycles (cols4, last CTA of group 0, 1530 MHz): ld 939,
// prologue 8675, updates 4883, store 751, park 450, y norm 2841 = 18539 (12.12 us) against the subwarp kernel's
// 15203 = 11.02 us at 1380 MHz, whose prologue is 5732 for the same work on 512 threads. So the 12-CTA shape was
// never the wall: the conv + the four serial norm chains are per (group, row) and every CTA of a split replays them,
// and the per-column delta chain is latency (one 128-deep fma chain a column), not throughput, so more CTAs cannot
// shorten it. What the split does buy is the 33 KB stair of st3 (16512 B at SPLIT=2 down to 2064 B at SPLIT=16) and
// the state's global traffic, which is why it beats that kernel by a fifth; the y rendezvous costs back ~2.8k cycles
// (the last CTA's volatile read of the other slices' u), and SPLIT=16 crosses 2 CTAs an SM (192 CTAs of 128 threads
// holding a 128-float column each) into a second wave, hence its 27.91.
//
// End to end on the real model (2 x V100-PCIE-32GB, bin/chonk_rows64, 2418 prompt tokens, chunk 64): 525.29 tok/s
// with the dispatch off, 497.49 with CHONK_GDP_COLSPLIT=4, 499.39 with 8, 491.99 with 2 -- a 5% regression, the
// per-row launches of the chunk path being what the split makes slower. Both bars that the kernel is *right* do
// pass with CHONK_GDP_COLSPLIT=4: --check 64/64 at max|dlogit| 0.000e+00 and --ref top-1 8/8. CHONK_GDP_COLSPLIT
// therefore defaults to 0: the split is the measured alternative, not the default.

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_gdp_fast.cuh"

namespace fnx::chonk {
namespace gdpcol {

// groups a single launch may cover with the arrival counters (the model has 12; a batch of sequences multiplies it)
constexpr int kMaxGroups = 1024;

__device__ unsigned int g_arrived[kMaxGroups];

// SPLIT CTAs a group, blockIdx.x = gl * SPLIT + part, CTA part owns columns [part*KC, part*KC + KC).
// LAST does the y epilogue here (the last arrival); without it the caller must run gdp_groups_split_epilogue_kernel.
// CLK stamps the phases of the last CTA of group 0 into clk[0..6]: state ld, prologue, updates, store, park+arrive,
// y epilogue, total.
template <int SPLIT, bool LAST, bool CLK>
__global__ void __launch_bounds__(kGdpS) gdp_groups_colsplit_kernel(GdpGroupsArgs args, unsigned long long* clk) {
    static_assert(SPLIT >= 1 && kGdpV % SPLIT == 0, "the live state columns split evenly");
    constexpr int KC = kGdpV / SPLIT;
    unsigned long long t[8] = {};
    if constexpr (CLK) t[0] = clock64();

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

    extern __shared__ float s_state[];  // [KC][kGdpS + 1]: this slice's columns, store staging only
    __shared__ float s_q[kGdpS];
    __shared__ float s_k[kGdpR][kGdpS];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_u[kGdpV];
    __shared__ float s_z[kGdpV];
    __shared__ float s_nw[kGdpV];
    __shared__ float s_g;
    __shared__ float s_beta[kGdpR];
    __shared__ float s_scale[kGdpR + 1];
    __shared__ int s_last;

    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    // straight into the column's registers, as st3 does: 32 float4 a thread, no global->shared round trip
    float m[kGdpS];
    if (lane < KC) {
        const float4* src = reinterpret_cast<const float4*>(state_in + (std::size_t) (col0 + lane) * kGdpS);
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

    gdpfast::prologue_par<kGdpS, true>(args, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);
    if constexpr (CLK) t[2] = clock64();

    if (lane < KC) {
        gdpfast::updates_col<1>(s_q, s_k, s_v, s_beta, expf(s_g), col0 + lane, m, s_u);
        if constexpr (CLK) t[3] = clock64();
        float* col = s_state + (std::size_t) lane * (kGdpS + 1);
#pragma unroll
        for (int i = 0; i < kGdpS; ++i) {
            col[i] = m[i];
        }
        // u * silu(z): the float the y epilogue sums, parked in the group's y row for the last arrival
        const float zt = s_z[col0 + lane];
        s_u[col0 + lane] = s_u[col0 + lane] * (zt / (1.0f + expf(-zt)));
        args.y[(std::size_t) gl * kGdpV + col0 + lane] = s_u[col0 + lane];
    }
    __syncthreads();
    if constexpr (CLK) t[4] = clock64();
    gdpfast::stair_store_f4<KC, kGdpS>(state_out, col0, lane, s_state);

    if constexpr (!LAST) {
        return;
    }
    if constexpr (CLK) t[5] = clock64();

    // arrive: every thread fences its own stores, then lane 0 counts this CTA in
    __threadfence();
    __syncthreads();
    if (lane == 0) {
        const unsigned int n = atomicAdd(&g_arrived[gl], 1u);
        s_last = (int) n == SPLIT - 1;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    // the arrival implies the other CTAs' fences; the reads below must not come from this SM's L1
    __threadfence();
    float* y = args.y + (std::size_t) gl * kGdpV;
    if (lane < kGdpV) {
        s_u[lane] = *((volatile const float*) (y + lane));
    }
    __syncthreads();
    if (lane == 0) {
        double ss = 0.0;
#pragma unroll
        for (int j = 0; j < kGdpV; ++j) {
            ss += (double) s_u[j] * s_u[j];
        }
        s_scale[0] = 1.0f / sqrtf((float) (ss / kGdpV) + args.eps_norm);
    }
    __syncthreads();
    if (lane < kGdpV) {
        const float s = s_scale[0];
        y[lane] = (s_u[lane] * s) * s_nw[lane];
    }
    if constexpr (CLK) t[6] = clock64();
    if (lane == 0) {
        g_arrived[gl] = 0u;  // the next launch on this stream starts clean
    }
    if constexpr (CLK) {
        if (lane == 0) {
            for (int i = 0; i < 5; ++i) clk[i] = t[i + 1] - t[i];
            clk[5] = t[6] - t[5];
            clk[6] = t[6] - t[0];
        }
    }
}

template <int SPLIT>
inline constexpr std::size_t kColsplitSmem = (std::size_t) (kGdpV / SPLIT) * (kGdpS + 1) * sizeof(float);

// ngroups * SPLIT CTAs, one launch: the last CTA of each group finishes y.
template <int SPLIT>
inline cudaError_t gdp_groups_step_colsplit(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    if (ngroups > kMaxGroups) {
        return cudaErrorInvalidValue;
    }
    gdp_groups_colsplit_kernel<SPLIT, true, false><<<ngroups * SPLIT, kGdpS, kColsplitSmem<SPLIT>, stream>>>(
        args, nullptr);
    return cudaGetLastError();
}

// the same kernel plus the per-group y epilogue launch (what the SPLIT=2 probe in chonk_gdp_fast.cuh does), for the
// A/B on what the arrival protocol is worth against one more launch
template <int SPLIT>
inline cudaError_t gdp_groups_step_colsplit_epi(const GdpGroupsArgs& args, int ngroups,
                                               cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    if (ngroups > kMaxGroups) {
        return cudaErrorInvalidValue;
    }
    gdp_groups_colsplit_kernel<SPLIT, false, false><<<ngroups * SPLIT, kGdpS, kColsplitSmem<SPLIT>, stream>>>(
        args, nullptr);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    gdpfast::gdp_groups_split_epilogue_kernel<<<ngroups, kGdpV, 0, stream>>>(args);
    return cudaGetLastError();
}

// phase stamps (the test's clock64 print)
template <int SPLIT>
inline cudaError_t gdp_groups_step_colsplit_clk(const GdpGroupsArgs& args, int ngroups, unsigned long long* clk,
                                                cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_groups_colsplit_kernel<SPLIT, true, true><<<ngroups * SPLIT, kGdpS, kColsplitSmem<SPLIT>, stream>>>(
        args, clk);
    return cudaGetLastError();
}

// ---- the dispatch the patch to src/chonk_gdp_fast.cuh installs ------------------------------------------------
// One A/B switch for the per-row step: 0 keeps the production dispatch, 2/4/8/16 runs that many column splits.
inline int gdp_colsplit_on() {
    static const int n = [] {
        const char* v = std::getenv("CHONK_GDP_COLSPLIT");
        const int k = v != nullptr ? std::atoi(v) : 0;
        return k == 2 || k == 4 || k == 8 || k == 16 ? k : 0;
    }();
    return n;
}

// the runtime form of the <SPLIT> templates, for src/chonk_gdp_fast.cuh's dispatch
inline cudaError_t gdp_groups_step_colsplit_n(const GdpGroupsArgs& args, int ngroups, int split,
                                              cudaStream_t stream) {
    switch (split) {
        case 2: return gdp_groups_step_colsplit<2>(args, ngroups, stream);
        case 4: return gdp_groups_step_colsplit<4>(args, ngroups, stream);
        case 8: return gdp_groups_step_colsplit<8>(args, ngroups, stream);
        case 16: return gdp_groups_step_colsplit<16>(args, ngroups, stream);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace gdpcol
}  // namespace fnx::chonk
