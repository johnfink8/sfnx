// Decode GDN recurrence with one 8-lane subwarp per state column, the state in registers, and the whole
// conv + silu + q/k norms + gate application fused into the same launch.
//
// Ported from ninfer-volta (drcain1/ninfer-volta, commit 9ef68b8, Apache-2.0):
//   src/ops/linear_attention/gated_delta_net/recurrence/v100/recurrent.cu
//     (one subwarp per state column, M = 1, __launch_bounds__(32*kNumWarps, 6))
//   src/ops/linear_attention/gated_delta_net/kernels/recurrent_subgroup.cuh
//     (the 8-lane subgroup: 128/8 contraction elements a lane, one state column a subgroup, registers)
//   src/ops/linear_attention/gated_delta_net/input_conv/v100/qpn_conv_control.cu
//     (conv + silu + the control packet in one launch)
// The arithmetic is chonk's own: it reproduces gdp_group_step (src/chonk_gdp.cuh) bit for bit.
//
// Shape: one CTA of 512 threads (64 subwarps) per group, blockIdx.x = the group -- the same 12 CTAs as the
// 128-thread kernel, each 4x wider. The conv, the norms and the state store all get the whole block. There
// is no *dynamic* shared memory and no cudaFuncSetAttribute (the 33 KB dynamic stair st3 needs is gone);
// of the 35.9 KB of static shared memory, 32 KB is the per-warp state store stage described under Layout.
//
// Bit-exactness. The oracle accumulates every dot with a single ascending fma chain over the 128-deep
// contraction, so a tree/subgroup reduction (what ninfer's kernel does) would round differently. Here
// lane l owns state elements [16l, 16l+16): every lane runs all eight 16-element segments of its own
// column from a carry shuffled out of the previous segment, and lane s's copy -- the exact continuation
// of the chain -- is what is taken. Same rounding, eight issue slots for the elementwise work. Verified
// bit for bit -- memcmp over state, y, hist and mixed -- against gdp_group_step (128-column oracle, dead
// columns poisoned with NaN) and against gdp_groups_step_fast_st3 for 32 layers x 4 positions with the
// conv window advanced between them.
//
// Layout:
//   state    lane l of subwarp c holds state[c*128 + 16l .. +16], four float4s (a subwarp's 8 lanes read
//            the column's 512 B, a warp four adjacent columns). The load is direct; the store goes out
//            through s_st, the warp's own stage, so each global store instruction writes one full 512 B
//            row instead of 16 scattered 128 B lines
//   q/k      staged transposed: element i at slot (i%16)*8 + i/16, so a subwarp's lanes read consecutive
//            floats for one contraction index (no bank conflict) and the single-lane norm chains walk the
//            same stage with only the eight-wide batching they need
// Everything the oracle rounds -- conv fma from 0 in tap order, silu, the ascending double norm sums,
// (x*s)*qk, the gates, the three delta updates, the y norm -- is in the same order, including skipping
// the m*g multiply at steps 1 and 2 (the oracle multiplies by exactly 1.0f there).
//
// Measured (V100-PCIE-32GB, 12 groups, min of 7 interleaved repeats in the same window as
// gdp_groups_step_fast_st3): tools/chonk_gdp_subwarp_test.cu 17.97 -> 14.38 us/layer (1.25x, 15 launches
// x 32 layers a repeat); the pre-existing tools/chonk_gdp_fast_test.cu 15.95 -> 12.83 (1.24x).
// Per-launch cycles (block 0, lane 0, 1380 MHz): state issue 1218, conv 2072, norms 2725, rescale 935,
// updates 6290, state store 845, y norm 1118 = 15203 (11.02 us). st3's same stamps: 1364 + 9851 + 5007 +
// 572 + 1013 + 1287 = 19100 (13.84 us), so the prologue (9851 -> 6950 with the conv on 512 threads) and
// the store (1585 -> 845) are the win and the updates are the loss: the eight-strand chain each lane runs
// makes the delta dots throughput-bound at 8x the oracle's arithmetic, which is why a 4-lane variant
// (half the strands) was measured too -- its updates are 3617 cycles but its store is 3090, a wash, so
// the 8-lane form with the staged store ships.
//
// Follow-up tuning on the same kernel (bit-identical; chonk_gdp_subwarp_test.cu 14.39 -> 13.37 us/layer):
// the two conv rounds issue their loads before either computes; the gate scalars and beta sigmoid run on
// warp 1 beside warp 0's four double-precision q/k norm chains; the q/k rescale gives each of the 512
// threads one element instead of four serial ones to the first 128 threads; and the epilogue writes the
// wo matvec's q8_1 blocks next to y when args.y_q8 is set (q8_1_quantize_kernel's exact math), which
// removes the separate activation-quantize launch from Forward::gdp_mix (profile: gdp_yq 0.15 ms/token).

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_gdp_batch.cuh"

namespace fnx::chonk {
namespace gdpsub {

constexpr int kSw = 8;              // lanes per state column
constexpr int kSeg = kGdpS / kSw;   // state elements per lane (16)
constexpr int kNThr = kSw * kGdpV;  // 512: one CTA per group
constexpr int kColWarp = 32 / kSw;  // state columns a warp owns (4)

// slot of element i of a q/k vector in its [kSeg][kSw] transposed stage
__host__ __device__ __forceinline__ int qk_slot(int i) { return (i % kSeg) * kSw + (i / kSeg); }

// The oracle's delta dot: kv = fma(m[i], k[i], kv) for i ascending. Lane l holds elements
// [kSeg*l, kSeg*l+kSeg); segment s continues from segment s-1's final accumulator, so every lane runs the
// eight-segment chain from the same shuffled carry and lane s's copy is the one taken.
// kbase points at this lane's segment in the transposed stage: element i of the segment is at kbase[i*kSw],
// read once per dot and reused by the eight passes.
__device__ __forceinline__ float chain(const float (&m)[kSeg], const float* kbase) {
    float k[kSeg];
#pragma unroll
    for (int i = 0; i < kSeg; ++i) {
        k[i] = kbase[i * kSw];
    }
    float carry = 0.0f;
#pragma unroll
    for (int s = 0; s < kSw; ++s) {
        float a = carry;
#pragma unroll
        for (int i = 0; i < kSeg; ++i) {
            a = fmaf(m[i], k[i], a);
        }
        carry = __shfl_sync(0xffffffffu, a, s, kSw);
    }
    return carry;
}

// CLK stamps the phases of block 0 (lane 0) into clk[0..6]: state issue, conv+barrier, norms+barrier,
// q/k rescale+barrier, updates, state store+barrier, y norm+store.
template <bool CLK>
__global__ void __launch_bounds__(kNThr, 1) gdp_groups_subwarp_kernel(GdpGroupsArgs args,
                                                                     unsigned long long* clk) {
    unsigned long long t[8] = {};
    if constexpr (CLK) t[0] = clock64();
    const int tid = (int) threadIdx.x;
    const int sw = tid / kSw;  // this thread's column
    const int lane = tid % kSw;
    const int gl = (int) blockIdx.x;
    const int col = sw;

    GdpChannels ch;
    ch.q = args.q + gl * args.q_stride;
    ch.k = args.k + gl * args.k_stride;
    ch.k_step = args.k_step;
    ch.v = args.v + gl * args.v_stride;
    ch.v_step = args.v_step;
    ch.ld = args.ld;

    const float* __restrict__ win = args.conv_win;
    const float* __restrict__ cw = args.conv_w;
    float* __restrict__ hist = args.hist_out;
    float* __restrict__ mixed = args.mixed ? args.mixed + (std::size_t) gl * kGdpCh : nullptr;
    const float* state_in = args.state + (std::size_t) gl * kGdpState;
    float* state_out = args.state_out + (std::size_t) gl * kGdpState;

    // the group's state as a per-warp store stage: kColWarp columns of 512 B each, 32 KB for the CTA. A
    // lane's column is contiguous here, but the *global* store walks it column by column with all 32 lanes
    // of the warp on one 512 B row, so the state leaves as 4-line transactions instead of 16 scattered
    // 128 B lines an instruction. No barrier: a warp only touches its own slice, __syncwarp orders it.
    __shared__ float s_st[kNThr / 32][kColWarp][kGdpS];
    __shared__ float s_qk[4][kGdpS + 1];  // q, k[0], k[1], k[2], element i at qk_slot(i)
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_u[kGdpV];
    __shared__ float s_scale[kGdpR + 1];  // q, then k[r]; later the y norm scale
    __shared__ float s_beta[kGdpR];
    __shared__ float s_g;

    // this lane's kSeg state elements, issued first so the global latency overlaps the whole prologue
    // (the staging slice below is only for the store: staging the load puts a shared-memory round trip
    // in front of the conv for no gain)
    const int warp = tid / 32;
    const int wlane = tid % 32;
    float* const stage = &s_st[warp][0][0];              // this warp's columns
    float* const scol = stage + (sw % kColWarp) * kGdpS;  // this subwarp's column
    float m[kSeg];
    {
        const float4* src = reinterpret_cast<const float4*>(state_in + (std::size_t) col * kGdpS + lane * kSeg);
#pragma unroll
        for (int q4 = 0; q4 < kSeg / 4; ++q4) {
            const float4 x = src[q4];
            m[4 * q4 + 0] = x.x;
            m[4 * q4 + 1] = x.y;
            m[4 * q4 + 2] = x.z;
            m[4 * q4 + 3] = x.w;
        }
    }
    // this column's z gate, also consumed late (at the last update), so its latency is covered too
    const float zt = args.z[(std::size_t) gl * kGdpV + col];

    // the gate scalars: issued before the conv, consumed after it, on warp 1 so they run beside warp 0's norm chains
    float gb = 0.0f;
    if (tid >= 32 && tid < 32 + kGdpR) {
        gb = args.beta[(std::size_t) (tid - 32) * args.beta_step + gl * args.beta_stride];
    }
    float gx = 0.0f;
    float ga = 0.0f;
    if (tid == 32 + kGdpR) {
        gx = args.alpha[gl * args.alpha_stride] + args.dt[gl * args.dt_stride];
        ga = args.a[gl * args.a_stride];
    }
    if constexpr (CLK) t[1] = clock64();

    // conv (kernel 4, w[0] with the oldest row) + silu, the history rows and the mixed dump, exactly as the
    // oracle rounds them; the q/k results go to the transposed stage the subwarps read. Both rounds' loads are
    // issued before either round computes, so the second round's global latency overlaps the first's silu.
    {
        constexpr int kRounds = (kGdpCh + kNThr - 1) / kNThr;  // 2 rounds of 512
        float w[kRounds][kGdpConv];
        float wv[kRounds][kGdpConv];
        int cs[kRounds];
#pragma unroll
        for (int it = 0; it < kRounds; ++it) {
            const int e = tid + it * kNThr;
            if (e < kGdpCh) {
                const int c = gdp_channel(ch, e);
                cs[it] = c;
#pragma unroll
                for (int t = 0; t < kGdpConv; ++t) {
                    w[it][t] = win[(std::size_t) t * ch.ld + c];
                    wv[it][t] = cw[(std::size_t) t * args.ldw + c];
                }
            }
        }
#pragma unroll
        for (int it = 0; it < kRounds; ++it) {
            const int e = tid + it * kNThr;
            if (e < kGdpCh) {
                const int c = cs[it];
                float acc = 0.0f;
#pragma unroll
                for (int t = 0; t < kGdpConv; ++t) {
                    acc = fmaf(w[it][t], wv[it][t], acc);
                }
                const float y = acc / (1.0f + expf(-acc));
                if (e < kGdpS) {
                    s_qk[0][qk_slot(e)] = y;
                } else if (e < kGdpS + kGdpR * kGdpS) {
                    const int r = e - kGdpS;
                    s_qk[1 + r / kGdpS][qk_slot(r % kGdpS)] = y;
                } else {
                    const int r = e - kGdpS - kGdpR * kGdpS;
                    s_v[r / kGdpV][r % kGdpV] = y;
                }
                if (mixed) {
                    mixed[e] = y;
                }
                hist[(std::size_t) 0 * ch.ld + c] = w[it][1];
                hist[(std::size_t) 1 * ch.ld + c] = w[it][2];
                hist[(std::size_t) 2 * ch.ld + c] = w[it][3];
            }
        }
    }
    __syncthreads();
    if constexpr (CLK) t[2] = clock64();

    // one norm vector a thread: q on tid 0, k step r on tid r+1 -- the reference's ascending double sums,
    // eight staged reads batched ahead of each pair of adds
    const float eps = kGdpL2Eps / (float) kGdpS;
    const float qk = gdp_inv_sqrt_s();
    if (tid <= kGdpR) {
        const float* v = s_qk[tid];
        double ss = 0.0;
        constexpr int kBatch = 8;
#pragma unroll
        for (int i0 = 0; i0 < kGdpS; i0 += kBatch) {
            float b[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                b[u] = v[qk_slot(i0 + u)];
            }
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                ss += (double) b[u] * b[u];
            }
        }
        s_scale[tid] = 1.0f / sqrtf((float) (ss / (double) kGdpS) + eps);
    }
    if (tid >= 32 && tid < 32 + kGdpR) {
        s_beta[tid - 32] = 1.0f / (1.0f + expf(-gb));
    }
    if (tid == 32 + kGdpR) {
        s_g = (gx > 20.0f ? gx : log1pf(expf(gx))) * ga;
    }
    __syncthreads();
    if constexpr (CLK) t[3] = clock64();

    // the unit-norm rescale, block-wide: the reference's (x * s) * qk, once per element, one element a thread,
    // written back into the stage the dots read
    {
        const int u = tid >> 7;
        const int i = tid & (kGdpS - 1);
        const float s = s_scale[u];
        float* p = &s_qk[u][qk_slot(i)];
        *p = (*p * s) * qk;
    }
    __syncthreads();
    if constexpr (CLK) t[4] = clock64();

    {
        const float g0 = expf(s_g);
        const float vj[kGdpR] = {s_v[0][col], s_v[1][col], s_v[2][col]};
        const float beta[kGdpR] = {s_beta[0], s_beta[1], s_beta[2]};
#pragma unroll
        for (int r = 0; r < kGdpR; ++r) {
            if (r == 0) {  // the oracle's g is expf(s_g) at step 0 and exactly 1.0f at steps 1 and 2
                const float g = g0;
#pragma unroll
                for (int i = 0; i < kSeg; ++i) {
                    m[i] = m[i] * g;
                }
            }
            const float* const kr = &s_qk[r + 1][lane];
            const float kv = chain(m, kr);
            const float delta = (vj[r] - kv) * beta[r];
#pragma unroll
            for (int i = 0; i < kSeg; ++i) {
                m[i] = fmaf(kr[i * kSw], delta, m[i]);
            }
            if (r == kGdpR - 1) {
                const float o = chain(m, &s_qk[0][lane]);
                if (lane == 0) {
                    s_u[col] = (o * gdp_inv_sqrt_s()) * (zt / (1.0f + expf(-zt)));
                }
            }
        }
    }
    if constexpr (CLK) t[5] = clock64();
    {
#pragma unroll
        for (int q4 = 0; q4 < kSeg / 4; ++q4) {
            float4 x;
            x.x = m[4 * q4 + 0];
            x.y = m[4 * q4 + 1];
            x.z = m[4 * q4 + 2];
            x.w = m[4 * q4 + 3];
            reinterpret_cast<float4*>(scol)[(kSeg / 4) * lane + q4] = x;
        }
        __syncwarp();
        float* wd = state_out + (std::size_t) (col - sw % kColWarp) * kGdpS;
#pragma unroll
        for (int k = 0; k < kColWarp; ++k) {
            const float4 x = reinterpret_cast<const float4*>(stage + k * kGdpS)[wlane];
            reinterpret_cast<float4*>(wd + (std::size_t) k * kGdpS)[wlane] = x;
        }
    }
    __syncthreads();
    if constexpr (CLK) t[6] = clock64();

    // the y norm: the 64-deep ascending double sum on one lane, then the block-wide store
    if (tid == 0) {
        double ss = 0.0;
#pragma unroll
        for (int j = 0; j < kGdpV; ++j) {
            ss += (double) s_u[j] * s_u[j];
        }
        s_scale[0] = 1.0f / sqrtf((float) (ss / (double) kGdpV) + args.eps_norm);
    }
    __syncthreads();
    if (tid < kGdpV) {
        const float s = s_scale[0];
        const float yv = (s_u[tid] * s) * args.nw[(std::size_t) gl * kGdpV + tid];
        args.y[(std::size_t) gl * kGdpV + tid] = yv;
        if (args.y_q8 != nullptr) {
            // the wo projection's q8_1 activation, quantized here so the separate q8_1_quantize launch is gone;
            // the four values and the int8 rounding are q8_1_quantize_kernel's (src/chonk_q8.cuh), per 32-block
            const int l32 = tid & 31;
            float m = fabsf(yv);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            }
            const float d = m / 127.0f;
            q8_1_block* bq = args.y_q8 + (std::size_t) gl * (kGdpV / 32) + (tid >> 5);
            if (l32 == 0) {
                bq->d = d == 0.0f ? 1.0f : d;
            }
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            int q = (int) rintf(yv * inv);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            bq->qs[l32] = (int8_t) q;
        }
    }
    if constexpr (CLK) {
        t[7] = clock64();
        if (tid == 0 && blockIdx.x == 0) {
            for (int i = 0; i < 7; ++i) {
                clk[i] = t[i + 1] - t[i];
            }
            clk[7] = t[7] - t[0];
        }
    }
}

// one CTA of 512 threads per group
inline cudaError_t gdp_groups_step_subwarp(const GdpGroupsArgs& args, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_groups_subwarp_kernel<false><<<ngroups, kNThr, 0, stream>>>(args, nullptr);
    return cudaGetLastError();
}

// the same launch with the phase stamps on (tools/chonk_gdp_subwarp_test.cu)
inline cudaError_t gdp_groups_step_subwarp_clk(const GdpGroupsArgs& args, int ngroups, unsigned long long* clk,
                                               cudaStream_t stream = nullptr) {
    gdp_groups_subwarp_kernel<true><<<ngroups, kNThr, 0, stream>>>(args, clk);
    return cudaGetLastError();
}

}  // namespace gdpsub
}  // namespace fnx::chonk
