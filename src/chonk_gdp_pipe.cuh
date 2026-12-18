// The GDN step's prologue and its row recurrence, run as two launches a chunk instead of one launch a row
// (src/chonk_gdp_fast.cuh's gdp_groups_step_fast_st3 is the per-row production kernel; src/chonk_gdp_chunk.cuh's
// gdp_groups_rows steps the rows in one CTA but still replays the per-row prologue).
//
// The recurrence of a group is serial in rows, but nothing in the prologue is: every row's conv + silu, its four
// 128-deep double norm sums, its gates and its z/nw loads depend on that row only. Splitting them apart removes the
// prologue from the serial path and puts it on every SM at once:
//
//   gdp_pipe_prep_kernel   block (row, group): prologue_par for ONE row, unchanged -- the same function, so the
//                          values are the per-row kernel's bit for bit. Its result is 772 floats (q, k_hat[3], v[3],
//                          beta[3], exp(g_log), z) written to per-(row, group) scratch.
//   gdp_pipe_chain_kernel  block (group): the state in registers, the row chain in row order, and nothing else.
//                          Per row: the three delta updates (updates_pf, the reference's ascending FFMA chain with
//                          the shared k/q prefetched 8 at a time into registers so the LDS latency is off the
//                          dependency chain), the u*silu(z) multiply, and the u parked for the deferred epilogue.
//                          The y norm is 64 deep and depends on a whole row's u, so it cannot run inside the serial
//                          row: the 64 rows' u land in shared and one lane a row finishes all 64 norms after the
//                          chain, in ~1 norm's time instead of 64.
//
// Why this is exact: the arithmetic is the reference's, expression for expression. The prep kernel runs
// prologue_par itself (the same conv fmaf order, the same double sums, the same rescales), the chain runs the same
// updates (single ascending accumulator, 128 deep, one column a lane) and the same epilogue expressions, only at a
// different address and a different time in the block's life. A row's k, q, v, beta and g are the very floats the
// per-row kernel would have held in its shared arrays: float loads and stores are exact, and every nonlinearity
// (expf, log1pf, sqrtf) sees the same argument it saw there. tools/chonk_gdp_chunk_test.cu memcmps the state, y,
// hist and mixed of 32 layers x 4 positions against gdpfast::gdp_groups_step_fast; 0 differing bits.
//
// Measured (V100-PCIE-32GB under a load average of 6, 12 groups, T = 64, min of 15 interleaved repeats,
// tools/chonk_gdp_chunk_test.cu): the per-row loop 1016.8 us a layer (15.89 us a row, its own phases ld 1308,
// prologue 9976, updates 4996, store 1015, epilogue 1288 = 19156 cycles), the pipe 221.2 us a layer = prep 21.5 +
// chain 201.7 (3.45 us a row) -- 4.60x on the gdn stage, 32 layers 32.54 -> 7.08 ms.
//   prep   768 blocks x 128 threads, ~10 blocks an SM: the prologue's ~10 k cycles of latency are overlapped
//          across the chunk's rows, so 64 of them cost 21.5 us where the per-row loop paid 7.1 us for each
//          (64 x 9976 cycles = 456 us)
//   chain  12 blocks: per row the 4 dots (3 kv + 1 q) at 128 dependent FFMAs each, 3 update passes, the u*z
//          multiply = 4533 cycles (lane 0's own instruction stream: 4334), no prologue, no state traffic; the
//          deferred epilogue adds 7363 cycles for the whole chunk (all 64 rows' y norms), not per row
//
// T=1 (the decode shape) has no rows to spread the prologue over, so the chunk form is the wrong shape there, and it
// is measured so: tools/chonk_gdp_decode_test.cu, 32 layers x 4 positions, bit-identical to gdp_groups_step_fast on
// state/y/hist/mixed (canaries clean), min of 7 interleaved repeats on an idle V100 at 1380 MHz:
//
//   fast_subwarp, the production per-row step   14.72 us/layer   0.471 ms the gdn stage
//   two-launch pipe (wide prep + single chain) 18.72             0.599
//   ticket one launch (prep blocks + chain)     18.50            0.592
//   fused one launch (512-thread block a group) 16.30            0.522
//
// The fused form's body is the same 11.0 us as subwarp's (its clock: state load 1.8k cycles, prologue 6.3k, chain
// 4.7k, y norm 1.5k, drain 0.9k = 15.2k); what it cannot recover is launch/teardown, 5.3 us against 3.7. Decode end
// to end (chonk_bench --gen 128, 2 x V100): 116.88 tok/s per-row, 114.29 fused, 110.76 two-launch, 8/8 --ref in
// all three. So the decode dispatch stays the per-row step and the pipe is opt-in (CHONK_GDP_DECODE_PIPE=1 fused,
// =2 two launches), not the default. At T=64 the chunk form is unchanged: 3.49 us/row against the loop's 15.94.
//
// What is left is the dot itself, and it is the shared read, not the FMAs: a 128-deep ascending chain fed from
// shared measures 1190 cycles (9.3 a step) while the same chain with its k in registers measures 601 (4.7 a step;
// 4 independent accumulators 388). Four dots at that rate are the row: the chain's 4533 cycles a row (4943 on the
// test's synthetic fill) is four shared-fed dots plus the deltas, so the row is at the shared-fed floor. A form
// whose k vector is in registers costs 128 registers for k on top of the
// 128 the state column already holds; 2 lanes a column, each holding half of both and passing the accumulator on
// through a shuffle, would buy the 1190 -> 601 on paper -- measured, not built.
//
// Licence: nothing here is derived from another project; it is chonk's own per-row kernel, cut in two.
//
// Integration: gdp_groups_rows_pipe (src/chonk_gdp_chunk.cuh) takes the same GdpRowsArgs as gdp_groups_rows and
// slices T at kPipeT rows. CHONK_GDP_PIPE=1 selects it at rows_gdp_step (the dispatch is in src/chonk_rows.cu).

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "chonk_gdp_fast.cuh"

namespace fnx::chonk {
namespace gdppipe {

constexpr int kS = kGdpS;
constexpr int kV = kGdpV;
constexpr int kR = kGdpR;
constexpr int kPipeT = 64;   // rows a chain CTA holds (its u park is kPipeT * kV floats of shared)

// one row's prologue, per (row, group), in the order the chain reads it
constexpr int kOffQ = 0;                                                    // [kS]
constexpr int kOffK = kOffQ + kS;                                           // [kR][kS]
constexpr int kOffV = kOffK + kR * kS;                                      // [kR][kV]
constexpr int kOffB = kOffV + kR * kV;                                      // [kR]  beta (after sigmoid)
constexpr int kOffG = kOffB + kR;                                           // [1]   exp(g_log), the row's first decay
constexpr int kOffZ = kOffG + 1;                                            // [kV]  Wg x
constexpr int kRowFloats = kOffZ + kV;                                      // 772 live floats
constexpr int kRowStride = (kRowFloats + 3) & ~3;                           // 776: a 16-byte stride (float4 rows)

// T <= kPipeT: the chain parks a whole chunk's u in shared (kPipeT * kV floats), so a wider chunk is stepped as
// slices by the rows entry (each slice starting from the state the last one left).
struct GdpPipeArgs {
    GdpGroupsArgs row;      // row 0's args, as one per-row call takes them
    int T;                  // rows this chunk steps (<= kPipeT)
    int ng;                 // groups in the grid
    int conv_row;           // floats between one row's conv window and the next
    int alpha_row, beta_row, z_row, y_row;
    float* scr;             // T * ng * kRowStride floats, then 3 * conv_row of hist scratch
};

// ---- the whole chunk's prologue, a block a (row, group) ------------------------------------------------------
// NTHR is the block's thread count (the T=1 form uses more threads per group, since one launch has only a group's
// blocks to spread the 704-channel conv over); CONVB issues every conv load unconditionally and predicates only the
// stores. Neither changes the values: a channel's conv is the same tap-ordered fmaf chain whoever computes it.
template <int NTHR, bool CONVB = false>
__device__ __forceinline__ void gdp_pipe_prep_body(const GdpPipeArgs& a, int gl, int t) {
    const int lane = (int) threadIdx.x;

    GdpChannels ch;
    ch.q = a.row.q + gl * a.row.q_stride;
    ch.k = a.row.k + gl * a.row.k_stride;
    ch.k_step = a.row.k_step;
    ch.v = a.row.v + gl * a.row.v_stride;
    ch.v_step = a.row.v_step;
    ch.ld = a.row.ld;

    GdpGroupsArgs r = a.row;
    r.conv_win = a.row.conv_win + (std::size_t) t * a.conv_row;
    r.alpha = a.row.alpha + (std::size_t) t * a.alpha_row;
    r.beta = a.row.beta + (std::size_t) t * a.beta_row;
    r.z = a.row.z + (std::size_t) t * a.z_row;
    r.y = a.row.y + (std::size_t) t * a.y_row;
    // the per-row loop writes hist and mixed every row into the same buffers, so the last row's values are what
    // survive; T blocks run side by side here, so only the last row may write them (the rest divert to scratch)
    const bool last = t == a.T - 1;
    if (!last) {
        r.hist_out = a.scr + (std::size_t) a.T * a.ng * kRowStride;
        r.mixed = nullptr;
    }

    __shared__ float s_q[kS];
    __shared__ float s_k[kR][kS];
    __shared__ float s_v[kR][kV];
    __shared__ float s_z[kV];
    __shared__ float s_nw[kV];
    __shared__ float s_g;
    __shared__ float s_beta[kR];
    __shared__ float s_scale[kR + 1];

    gdpfast::prologue_par<NTHR, true, CONVB>(r, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);

    float* dst = a.scr + ((std::size_t) t * a.ng + gl) * kRowStride;
    for (int i = lane; i < kS; i += NTHR) {
        dst[kOffQ + i] = s_q[i];
    }
    for (int i = lane; i < kR * kS; i += NTHR) {
        dst[kOffK + i] = s_k[i / kS][i % kS];
    }
    for (int i = lane; i < kR * kV; i += NTHR) {
        dst[kOffV + i] = s_v[i / kV][i % kV];
    }
    if (lane < kV) {
        dst[kOffZ + lane] = s_z[lane];
    }
    if (lane < kR) {
        dst[kOffB + lane] = s_beta[lane];
    }
    if (lane == 0) {
        dst[kOffG] = expf(s_g);   // the per-row kernel's own `expf(s_g)` argument, evaluated once here
    }
}

__global__ __launch_bounds__(kS) void gdp_pipe_prep_kernel(GdpPipeArgs a) {
    gdp_pipe_prep_body<kS, false>(a, (int) blockIdx.y, (int) blockIdx.x);
}

// T=1's prologue: 12 blocks of 512 threads instead of 12 of 128, so the conv is two rounds a thread instead of six.
template <int NTHR, bool CONVB>
__global__ __launch_bounds__(NTHR) void gdp_pipe_prep1_kernel(GdpPipeArgs a) {
    gdp_pipe_prep_body<NTHR, CONVB>(a, (int) blockIdx.y, 0);
}

// ---- the row chain, one CTA a group: only the deltas and the state ---------------------------------------------
// updates_col's exact arithmetic, one shared-read batch at a time: the dot stays a single ascending accumulator 128
// FFMAs deep (the reference's own order), but the PF shared loads of a batch are issued before the batch's FFMAs
// instead of one per step. The state is in registers, so a step is one LDS + one FFMA.
template <int PF>
__device__ __forceinline__ void updates_pf(const float* __restrict__ s_q, const float (*s_k)[kS],
                                           const float (*s_v)[kV], const float* s_beta, float g0, int jcol,
                                           float* __restrict__ m, float* __restrict__ out_u) {
    for (int r = 0; r < kR; ++r) {
        const float g = r == 0 ? g0 : 1.0f;
#pragma unroll
        for (int i = 0; i < kS; ++i) {
            m[i] = m[i] * g;
        }
        float kv = 0.0f;
#pragma unroll
        for (int i0 = 0; i0 < kS; i0 += PF) {
            float kb[PF];
#pragma unroll
            for (int u = 0; u < PF; ++u) kb[u] = s_k[r][i0 + u];
#pragma unroll
            for (int u = 0; u < PF; ++u) kv = fmaf(m[i0 + u], kb[u], kv);
        }
        const float vj = jcol < kV ? s_v[r][jcol] : 0.0f;
        const float delta = (vj - kv) * s_beta[r];
#pragma unroll
        for (int i0 = 0; i0 < kS; i0 += PF) {
            float kb[PF];
#pragma unroll
            for (int u = 0; u < PF; ++u) kb[u] = s_k[r][i0 + u];
#pragma unroll
            for (int u = 0; u < PF; ++u) m[i0 + u] = fmaf(kb[u], delta, m[i0 + u]);
        }
        if (r == kR - 1 && jcol < kV) {
            float o = 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < kS; i0 += PF) {
                float qb[PF];
#pragma unroll
                for (int u = 0; u < PF; ++u) qb[u] = s_q[i0 + u];
#pragma unroll
                for (int u = 0; u < PF; ++u) o = fmaf(m[i0 + u], qb[u], o);
            }
            out_u[jcol] = o * gdp_inv_sqrt_s();
        }
    }
}

// Two lanes a column: even lane owns elements 0..63, odd lane 64..127. The kv and q dots stay the reference's single
// ascending 128-deep fma chain -- the even lane runs 0..63 and the odd lane continues from the shuffle of its final
// accumulator -- so the rounding is the same; what the split buys is half the state registers a lane, which is what
// kept the one-lane form at 255 registers and 224 bytes of spill. col = lane >> 1, half = lane & 1.
template <int PF>
__device__ __forceinline__ void updates2_pf(const float* __restrict__ s_q, const float (*s_k)[kS],
                                            const float (*s_v)[kV], const float* s_beta, float g0, int col, int half,
                                            float* __restrict__ m, float* __restrict__ out_u, unsigned mask) {
    const int lane = (int) threadIdx.x;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float g = r == 0 ? g0 : 1.0f;
#pragma unroll
        for (int i = 0; i < kV; ++i) {
            m[i] = m[i] * g;
        }
        float kv = 0.0f;
        if (half == 0) {
#pragma unroll
            for (int i0 = 0; i0 < kV; i0 += PF) {
                float kb[PF];
#pragma unroll
                for (int u = 0; u < PF; ++u) kb[u] = s_k[r][i0 + u];
#pragma unroll
                for (int u = 0; u < PF; ++u) kv = fmaf(m[i0 + u], kb[u], kv);
            }
        }
        const float carry = __shfl_sync(mask, kv, lane & ~1);
        if (half == 1) {
            kv = carry;
#pragma unroll
            for (int i0 = 0; i0 < kV; i0 += PF) {
                float kb[PF];
#pragma unroll
                for (int u = 0; u < PF; ++u) kb[u] = s_k[r][kV + i0 + u];
#pragma unroll
                for (int u = 0; u < PF; ++u) kv = fmaf(m[i0 + u], kb[u], kv);
            }
        }
        float delta = 0.0f;
        if (half == 1) {
            delta = (s_v[r][col] - kv) * s_beta[r];
        }
        delta = __shfl_sync(mask, delta, lane | 1);
#pragma unroll
        for (int i0 = 0; i0 < kV; i0 += PF) {
            float kb[PF];
#pragma unroll
            for (int u = 0; u < PF; ++u) kb[u] = s_k[r][half * kV + i0 + u];
#pragma unroll
            for (int u = 0; u < PF; ++u) m[i0 + u] = fmaf(kb[u], delta, m[i0 + u]);
        }
        if (r == kR - 1) {
            float o = 0.0f;
            if (half == 0) {
#pragma unroll
                for (int i0 = 0; i0 < kV; i0 += PF) {
                    float qb[PF];
#pragma unroll
                    for (int u = 0; u < PF; ++u) qb[u] = s_q[i0 + u];
#pragma unroll
                    for (int u = 0; u < PF; ++u) o = fmaf(m[i0 + u], qb[u], o);
                }
            }
            const float qc = __shfl_sync(mask, o, lane & ~1);
            if (half == 1) {
                o = qc;
#pragma unroll
                for (int i0 = 0; i0 < kV; i0 += PF) {
                    float qb[PF];
#pragma unroll
                    for (int u = 0; u < PF; ++u) qb[u] = s_q[kV + i0 + u];
#pragma unroll
                    for (int u = 0; u < PF; ++u) o = fmaf(m[i0 + u], qb[u], o);
                }
                out_u[col] = o * gdp_inv_sqrt_s();
            }
        }
    }
}

// The chain is warps 0..1 (lanes < kV own the state columns). Warps 2..3 do the next row's prologue fetch, and after
// the chain they finish every row's y norm at once. CLK stamps the phases for the test (block 0, lane 0).
template <bool CLK, int PF>
__global__ __launch_bounds__(kS) void gdp_pipe_chain_kernel(GdpPipeArgs a, unsigned long long* clk) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;
    const int T = a.T;
    unsigned long long t0 = 0, t1 = 0;

    __shared__ float s_row[2][kRowStride];
    __shared__ float s_u[kPipeT][kV];   // every row's u * silu(z), for the deferred epilogue
    __shared__ float s_yn[kPipeT];
    __shared__ float s_nw[kV];
    __shared__ float s_uo[kV];

    if (lane < kV) {
        s_nw[lane] = a.row.nw[(std::size_t) gl * kV + lane];
    }
    const float* state_in = a.row.state + (std::size_t) gl * kGdpState;
    float* state_out = a.row.state_out + (std::size_t) gl * kGdpState;
    float m[kS];
    if (lane < kV) {
        const float4* src = reinterpret_cast<const float4*>(state_in + (std::size_t) lane * kS);
#pragma unroll
        for (int q4 = 0; q4 < kS / 4; ++q4) {
            const float4 x = src[q4];
            m[4 * q4 + 0] = x.x;
            m[4 * q4 + 1] = x.y;
            m[4 * q4 + 2] = x.z;
            m[4 * q4 + 3] = x.w;
        }
    }
    // row 0 into buffer 0 while the block is still gathering
    {
        const float4* src = reinterpret_cast<const float4*>(a.scr + (std::size_t) gl * kRowStride);
        float4* dst = reinterpret_cast<float4*>(s_row[0]);
        for (int i = lane; i < kRowStride / 4; i += kS) {
            dst[i] = src[i];
        }
    }
    __syncthreads();
    if constexpr (CLK) t0 = clock64();

    unsigned long long tsum = 0, tc = 0;
    for (int t = 0; t < T; ++t) {
        if constexpr (CLK) {
            if (lane == 0) tc = clock64();
        }
        const float* cur = s_row[t & 1];
        if (lane < kV) {
            updates_pf<PF>(cur + kOffQ, reinterpret_cast<const float (*)[kS]>(cur + kOffK),
                           reinterpret_cast<const float (*)[kV]>(cur + kOffV), cur + kOffB, cur[kOffG], lane, m,
                           s_uo);
            const float zt = cur[kOffZ + lane];
            s_u[t][lane] = s_uo[lane] * (zt / (1.0f + expf(-zt)));
        } else if (t + 1 < T) {
            // warps 2..3: the next row's prologue, straight into the other buffer
            const float4* src = reinterpret_cast<const float4*>(a.scr + ((std::size_t) (t + 1) * a.ng + gl) * kRowStride);
            float4* dst = reinterpret_cast<float4*>(s_row[(t + 1) & 1]);
            for (int i = lane - kV; i < kRowStride / 4; i += kS - kV) {
                dst[i] = src[i];
            }
        }
        if constexpr (CLK) {
            if (lane == 0) tsum += clock64() - tc;
        }
        __syncthreads();   // next row's stores land, and this row's k/q reads are done before the buffer is refilled
    }
    if constexpr (CLK) {
        t1 = clock64();
    }

    // one lane a row: the 64-deep double norm of all kPipeT rows at once instead of one after the other
    __syncthreads();
    if (lane < T) {
        const double ss = gdpfast::norm_dd<kV, true>(s_u[lane]);
        s_yn[lane] = 1.0f / sqrtf((float) (ss / kV) + a.row.eps_norm);
    }
    __syncthreads();
    for (int i = lane; i < T * kV; i += kS) {
        const int t = i >> 6;
        const int j = i & (kV - 1);
        float* y = a.row.y + (std::size_t) t * a.y_row + (std::size_t) gl * kV;
        y[j] = (s_u[t][j] * s_yn[t]) * s_nw[j];
    }
    if (lane < kV) {
        float4* dst = reinterpret_cast<float4*>(state_out + (std::size_t) lane * kS);
#pragma unroll
        for (int q4 = 0; q4 < kS / 4; ++q4) {
            float4 x;
            x.x = m[4 * q4 + 0];
            x.y = m[4 * q4 + 1];
            x.z = m[4 * q4 + 2];
            x.w = m[4 * q4 + 3];
            dst[q4] = x;
        }
    }
    if constexpr (CLK) {
        if (lane == 0 && blockIdx.x == 0) {
            clk[0] = t0;      // absolute: cycles from the block's first stamp to the end of the row chain
            clk[1] = t1;
            clk[2] = clock64();
            clk[3] = tsum;    // lane 0's own compute over all rows (the rest of the loop is waiting on the loader)
        }
    }
}

// ---- T=1: the single-row chain, with the state store staged through shared so it is coalesced -------------------
// The T=64 chain's store is one float4 per column, 512 B apart: at 64 rows the one state pass is amortized, at one
// row it is a whole kernel's traffic. st3's staged store costs 573 + 1015 cycles against the register kernel's
// 3688; this is the same stair (64 rows of 128 floats through a 129-wide shared row), sized for one row's u.
// VOL makes the scratch row's loads volatile: the ticket form reads a row another block wrote in the same launch.
template <bool CLK, bool VOL>
__device__ __forceinline__ void gdp_pipe_chain1_body(const GdpPipeArgs& a, int gl, unsigned long long* clk) {
    const int lane = (int) threadIdx.x;
    const int col = lane >> 1;
    const int half = lane & 1;
    unsigned long long ts = 0, t0 = 0, t1 = 0;
    if constexpr (CLK) ts = clock64();

    __shared__ float s_row[kRowStride];
    __shared__ float s_u[kV];
    __shared__ float s_nw[kV];
    __shared__ float s_yn;
    __shared__ float s_uo[kV];
    __shared__ float s_state[kV * (kS + 1)];   // the store stair: column j at j*(kS+1)

    if (lane < kV) {
        s_nw[lane] = a.row.nw[(std::size_t) gl * kV + lane];
    }
    const float* state_in = a.row.state + (std::size_t) gl * kGdpState;
    float* state_out = a.row.state_out + (std::size_t) gl * kGdpState;
    float m[kV];   // this lane's half of its column: elements [half*kV, half*kV + kV)
    if (lane < 2 * kV) {
        const float4* src =
            reinterpret_cast<const float4*>(state_in + (std::size_t) col * kS + (std::size_t) half * kV);
#pragma unroll
        for (int q4 = 0; q4 < kV / 4; ++q4) {
            const float4 x = src[q4];
            m[4 * q4 + 0] = x.x;
            m[4 * q4 + 1] = x.y;
            m[4 * q4 + 2] = x.z;
            m[4 * q4 + 3] = x.w;
        }
    }
    {
        const float* src = a.scr + (std::size_t) gl * kRowStride;
        float* dst = s_row;
        if constexpr (VOL) {
            const volatile float* vsrc = src;
            for (int i = lane; i < kRowStride; i += (int) blockDim.x) {
                dst[i] = vsrc[i];
            }
        } else {
            for (int i4 = lane; i4 < kRowStride / 4; i4 += (int) blockDim.x) {
                reinterpret_cast<float4*>(dst)[i4] = reinterpret_cast<const float4*>(src)[i4];
            }
        }
    }
    __syncthreads();
    if constexpr (CLK) t0 = clock64();

    if (lane < 2 * kV) {
        updates2_pf<8>(s_row + kOffQ, reinterpret_cast<const float (*)[kS]>(s_row + kOffK),
                       reinterpret_cast<const float (*)[kV]>(s_row + kOffV), s_row + kOffB, s_row[kOffG], col, half,
                       m, s_uo, 0xffffffffu);
        if (half == 1) {
            const float zt = s_row[kOffZ + col];
            s_u[col] = s_uo[col] * (zt / (1.0f + expf(-zt)));
        }
        float* d = s_state + (std::size_t) col * (kS + 1) + half * kV;
#pragma unroll
        for (int i = 0; i < kV; ++i) {
            d[i] = m[i];
        }
    }
    __syncthreads();
    if constexpr (CLK) t1 = clock64();
    if (lane == 0) {
        s_yn = 1.0f / sqrtf((float) (gdpfast::norm_dd<kV, true>(s_u) / kV) + a.row.eps_norm);
    }
    __syncthreads();
    if (lane < kV) {
        float* y = a.row.y + (std::size_t) gl * kV;
        y[lane] = (s_u[lane] * s_yn) * s_nw[lane];
    }
    // the coalesced drain: one thread a float4 of the stair, row-major, every 512 B line full
    for (int i = lane; i < kV * (kS / 4); i += (int) blockDim.x) {
        const int row = i / (kS / 4);
        const int c4 = i % (kS / 4);
        const float* s = s_state + (std::size_t) row * (kS + 1) + 4 * c4;
        float4 x;
        x.x = s[0];
        x.y = s[1];
        x.z = s[2];
        x.w = s[3];
        reinterpret_cast<float4*>(state_out + (std::size_t) row * kS)[c4] = x;
    }
    if constexpr (CLK) {
        if (lane == 0 && blockIdx.x == 0) {
            const unsigned long long te = clock64();
            clk[0] = t0 - ts;   // the state + scratch-row load
            clk[1] = t1 - t0;   // the updates, u*silu(z), and the state copy into the stair
            clk[2] = te - t1;   // the y norm, the y store and the coalesced state drain
            clk[3] = te - ts;   // the whole body
        }
    }
}

template <bool CLK>
__global__ __launch_bounds__(kS) void gdp_pipe_chain1_kernel(GdpPipeArgs a, unsigned long long* clk) {
    gdp_pipe_chain1_body<CLK, false>(a, (int) blockIdx.x, clk);
}

// ---- T=1 in one launch and one block a group: the 512-thread prologue, then the two-lane chain ----------------
// The one-lane chain's 128 state registers could not live in a 512-thread block; halving them (two lanes a column)
// does, so the prologue can use all 512 threads and the chain reads its q/k/v out of the same block's shared arrays
// -- no scratch row, no second launch, no ticket. The state goes through the shared stair in both directions
// (coalesced global load and store, a column a lane pair reading and writing its own halves), which is also cheaper
// than the strided register load. Everything the prologue computes is prologue_par's own arithmetic, and the chain
// is updates2_pf's exact ascending split, so state/y/hist/mixed are the production step's bit for bit.
constexpr int kStair = kS + 4;   // 132 floats a row: 16-byte aligned, four pad floats

// The T=1 prologue with the conv's four loads batched before its fma chain (prologue_par issues them inside the
// chain, which the subwarp kernel's own copy does not): every channel's arithmetic is prologue_par's, expression for
// expression, including the four double norm sums and the (x*s)*qk rescales; only the load scheduling differs.
template <int NTHR>
__device__ __forceinline__ void prologue_t1(const GdpGroupsArgs& args, int gl, const GdpChannels& ch, int lane,
                                           float* s_q, float (*s_k)[kS], float (*s_v)[kV], float* s_z, float* s_nw,
                                           float* s_g, float* s_beta, float* s_scale) {
    if (lane < kV) {
        s_z[lane] = args.z[(std::size_t) gl * kV + lane];
        s_nw[lane] = args.nw[(std::size_t) gl * kV + lane];
    }
    float* mixed = args.mixed ? args.mixed + (std::size_t) gl * kGdpCh : nullptr;
    constexpr int kRound = (kGdpCh + NTHR - 1) / NTHR;
#pragma unroll
    for (int it = 0; it < kRound; ++it) {
        const int e = lane + it * NTHR;
        if (e < kGdpCh) {
            const int c = gdp_channel(ch, e);
            float w[kGdpConv];
            float wv[kGdpConv];
#pragma unroll
            for (int t = 0; t < kGdpConv; ++t) {
                w[t] = args.conv_win[(std::size_t) t * ch.ld + c];
                wv[t] = args.conv_w[(std::size_t) t * args.ldw + c];
            }
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < kGdpConv; ++t) {
                acc = fmaf(w[t], wv[t], acc);
            }
            const float y = acc / (1.0f + expf(-acc));
            if (e < kS) {
                s_q[e] = y;
            } else if (e < kS + kR * kS) {
                s_k[(e - kS) / kS][(e - kS) % kS] = y;
            } else {
                s_v[(e - kS - kR * kS) / kV][(e - kS - kR * kS) % kV] = y;
            }
            if (mixed) {
                mixed[e] = y;
            }
            args.hist_out[(std::size_t) 0 * ch.ld + c] = w[1];
            args.hist_out[(std::size_t) 1 * ch.ld + c] = w[2];
            args.hist_out[(std::size_t) 2 * ch.ld + c] = w[3];
        }
    }
    __syncthreads();

    const float g_beta = lane <= kR ? args.beta[(std::size_t) (lane == 0 ? 0 : lane - 1) * args.beta_step +
                                                   gl * args.beta_stride]
                                    : 0.0f;
    const float g_x = lane == 0 ? args.alpha[gl * args.alpha_stride] + args.dt[gl * args.dt_stride] : 0.0f;
    const float g_a = lane == 0 ? args.a[gl * args.a_stride] : 0.0f;
    const float eps = kGdpL2Eps / (float) kS;
    if (lane == 0) {
        const double ss = gdpfast::norm_dd<kS, true>(s_q);
        s_scale[0] = 1.0f / sqrtf((float) (ss / kS) + eps);
        s_beta[0] = 1.0f / (1.0f + expf(-g_beta));
        *s_g = (g_x > 20.0f ? g_x : log1pf(expf(g_x))) * g_a;
    } else if (lane <= kR) {
        const int r = lane - 1;
        const double sk = gdpfast::norm_dd<kS, true>(s_k[r]);
        s_scale[lane] = 1.0f / sqrtf((float) (sk / kS) + eps);
        s_beta[r] = 1.0f / (1.0f + expf(-g_beta));
    }
    __syncthreads();

    const float qk = gdp_inv_sqrt_s();
    const float sq = s_scale[0];
    for (int i = lane; i < kS; i += NTHR) {
        s_q[i] = (s_q[i] * sq) * qk;
    }
#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float s = s_scale[r + 1];
        for (int i = lane; i < kS; i += NTHR) {
            s_k[r][i] = (s_k[r][i] * s) * qk;
        }
    }
    __syncthreads();
}

template <bool CLK>
__global__ __launch_bounds__(4 * kS) void gdp_pipe_fused1_kernel(GdpGroupsArgs a, unsigned long long* clk) {
    const int tid = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;
    unsigned long long t[6] = {};
    if constexpr (CLK) t[0] = clock64();

    GdpChannels ch;
    ch.q = a.q + gl * a.q_stride;
    ch.k = a.k + gl * a.k_stride;
    ch.k_step = a.k_step;
    ch.v = a.v + gl * a.v_stride;
    ch.v_step = a.v_step;
    ch.ld = a.ld;

    const float* state_in = a.state + (std::size_t) gl * kGdpState;
    float* state_out = a.state_out + (std::size_t) gl * kGdpState;

    __shared__ float s_state[kV * kStair];
    __shared__ float s_q[kS];
    __shared__ float s_k[kR][kS];
    __shared__ float s_v[kR][kV];
    __shared__ float s_z[kV];
    __shared__ float s_nw[kV];
    __shared__ float s_u[kV];
    __shared__ float s_uo[kV];
    __shared__ float s_yn;
    __shared__ float s_g;
    __shared__ float s_beta[kR];
    __shared__ float s_scale[kR + 1];

    // coalesced state load into the stair, unrolled so all four float4s a thread are in flight, issued before the
    // conv so its latency rides under the prologue
    constexpr int kLoadIters = (kV * (kS / 4)) / (4 * kS);
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
        const int i = tid + it * 4 * kS;
        const int row = i / (kS / 4);
        const int c4 = i % (kS / 4);
        reinterpret_cast<float4*>(s_state + (std::size_t) row * kStair)[c4] =
            reinterpret_cast<const float4*>(state_in + (std::size_t) row * kS)[c4];
    }
    if constexpr (CLK) t[1] = clock64();
    prologue_t1<4 * kS>(a, gl, ch, tid, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);
    // prologue_t1's last barrier publishes the stair too
    if constexpr (CLK) t[2] = clock64();

    const int col = tid >> 1;
    const int half = tid & 1;
    float m[kV];
    if (tid < 2 * kV) {
        const float4* s4 = reinterpret_cast<const float4*>(s_state + (std::size_t) col * kStair + half * kV);
#pragma unroll
        for (int q4 = 0; q4 < kV / 4; ++q4) {
            const float4 x = s4[q4];
            m[4 * q4 + 0] = x.x;
            m[4 * q4 + 1] = x.y;
            m[4 * q4 + 2] = x.z;
            m[4 * q4 + 3] = x.w;
        }
    }
    if (tid < 2 * kV) {
        updates2_pf<8>(s_q, s_k, s_v, s_beta, expf(s_g), col, half, m, s_uo, 0xffffffffu);
        if (half == 1) {
            const float zt = s_z[col];
            s_u[col] = s_uo[col] * (zt / (1.0f + expf(-zt)));
        }
        float4* d4 = reinterpret_cast<float4*>(s_state + (std::size_t) col * kStair + half * kV);
#pragma unroll
        for (int q4 = 0; q4 < kV / 4; ++q4) {
            float4 x;
            x.x = m[4 * q4 + 0];
            x.y = m[4 * q4 + 1];
            x.z = m[4 * q4 + 2];
            x.w = m[4 * q4 + 3];
            d4[q4] = x;
        }
    }
    __syncthreads();
    if constexpr (CLK) t[3] = clock64();
    if (tid == 0) {
        s_yn = 1.0f / sqrtf((float) (gdpfast::norm_dd<kV, true>(s_u) / kV) + a.eps_norm);
    }
    __syncthreads();
    if (tid < kV) {
        float* y = a.y + (std::size_t) gl * kV;
        y[tid] = (s_u[tid] * s_yn) * s_nw[tid];
    }
    if constexpr (CLK) t[4] = clock64();
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
        const int i = tid + it * 4 * kS;
        const int row = i / (kS / 4);
        const int c4 = i % (kS / 4);
        const float4 x = reinterpret_cast<const float4*>(s_state + (std::size_t) row * kStair)[c4];
        reinterpret_cast<float4*>(state_out + (std::size_t) row * kS)[c4] = x;
    }
    if constexpr (CLK) {
        t[5] = clock64();
        if (tid == 0) {
            clk[8 + gl] = t[5] - t[0];
            if (gl == 0) {
                for (int i = 0; i < 5; ++i) clk[i] = t[i + 1] - t[i];
            }
        }
    }
}

inline cudaError_t gdp_pipe_fused1_run(const GdpGroupsArgs& a, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0) {
        return cudaSuccess;
    }
    gdp_pipe_fused1_kernel<false><<<ngroups, 4 * kS, 0, stream>>>(a, nullptr);
    return cudaGetLastError();
}

// ---- one launch for T=1: prep blocks and chain blocks in one grid, a ticket a group -----------------------------
// Blocks [0, ng) run a group's prologue; blocks [ng, 2ng) run its chain. A chain block waits on the group's ticket,
// which its prep block raises after a threadfence + barrier. Both kinds are resident at once (24 blocks on 80 SMs,
// no dynamic shared), so there is no scheduler order to deadlock on. The ticket is reset by the chain block: calls on
// one stream are ordered, and the pipe's scratch is per device already (one launch a device at a time).
template <int NTHR>
__global__ __launch_bounds__(NTHR) void gdp_pipe_ticket_kernel(GdpPipeArgs a, int* tickets) {
    const int gl = (int) blockIdx.x % a.ng;
    if ((int) blockIdx.x < a.ng) {
        gdp_pipe_prep_body<NTHR, true>(a, gl, 0);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(tickets + gl, 1);
        }
    } else {
        if (threadIdx.x == 0) {
            while (atomicAdd(tickets + gl, 0) == 0) {
                __nanosleep(64);
            }
            __threadfence();
        }
        __syncthreads();
        gdp_pipe_chain1_body<false, true>(a, gl, nullptr);
        __syncthreads();
        if (threadIdx.x == 0) {
            tickets[gl] = 0;
        }
    }
}

// ---- scratch, kept per device (one chunk's rows outlive no launch) ---------------------------------------------
// [T * ng * kRowStride: the rows] [3 * conv_row: the hist sink for every row but the last] [ng * kGdpState: the state
// a multi-slice rows entry steps through]
inline std::size_t gdp_pipe_state_off(int ng, int T, int conv_row) {
    return (std::size_t) T * ng * kRowStride + 3 * (std::size_t) conv_row;
}

// the ticket words after the state slice: one int a group, rounded to a float4
inline std::size_t gdp_pipe_tickets_off(int ng, int T, int conv_row) {
    return gdp_pipe_state_off(ng, T, conv_row) + (std::size_t) ng * kGdpState;
}

inline float* gdp_pipe_scratch(int dev, int ng, int T, int conv_row) {
    static float* p[16] = {};
    static int have[16] = {};
    if (dev < 0 || dev >= 16) {
        return nullptr;
    }
    const int need = (int) (gdp_pipe_tickets_off(ng, T, conv_row) + (((ng + 3) & ~3)));
    if (have[dev] < need) {
        void* q = nullptr;
        if (cudaMalloc(&q, (std::size_t) need * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (cudaMemset(q, 0, (std::size_t) need * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(q);
            return nullptr;
        }
        if (p[dev] != nullptr) {
            cudaFree(p[dev]);
        }
        p[dev] = (float*) q;
        have[dev] = need;
    }
    return p[dev];
}

// the T=1 form: a wide prologue launch, then the single-row chain
inline cudaError_t gdp_pipe_run_t1(const GdpPipeArgs& a, cudaStream_t stream = nullptr) {
    if (a.ng <= 0 || a.T <= 0) {
        return cudaSuccess;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return cudaGetLastError();
    }
    float* scr = gdp_pipe_scratch(dev, a.ng, a.T, a.conv_row);
    if (scr == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    GdpPipeArgs p = a;
    p.scr = scr;
    gdp_pipe_prep1_kernel<4 * kS, true><<<dim3(1u, (unsigned) a.ng), 4 * kS, 0, stream>>>(p);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return e;
    }
    gdp_pipe_chain1_kernel<false><<<a.ng, kS, 0, stream>>>(p, nullptr);
    return cudaGetLastError();
}

// the ticket form: one launch, prep blocks then chain blocks for the same T=1 chunk
template <int NTHR>
inline cudaError_t gdp_pipe_ticket_run(const GdpPipeArgs& a, cudaStream_t stream = nullptr) {
    if (a.ng <= 0 || a.T <= 0) {
        return cudaSuccess;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return cudaGetLastError();
    }
    float* scr = gdp_pipe_scratch(dev, a.ng, a.T, a.conv_row);
    if (scr == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    GdpPipeArgs p = a;
    p.scr = scr;
    int* tickets = reinterpret_cast<int*>(scr + gdp_pipe_tickets_off(a.ng, a.T, a.conv_row));
    gdp_pipe_ticket_kernel<NTHR><<<2 * a.ng, NTHR, 0, stream>>>(p, tickets);
    return cudaGetLastError();
}

inline cudaError_t gdp_pipe_run(const GdpPipeArgs& a, cudaStream_t stream = nullptr) {
    if (a.ng <= 0 || a.T <= 0) {
        return cudaSuccess;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return cudaGetLastError();
    }
    float* scr = gdp_pipe_scratch(dev, a.ng, a.T, a.conv_row);
    if (scr == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    GdpPipeArgs p = a;
    p.scr = scr;
    gdp_pipe_prep_kernel<<<dim3((unsigned) a.T, (unsigned) a.ng), kS, 0, stream>>>(p);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return e;
    }
    gdp_pipe_chain_kernel<false, 8><<<a.ng, kS, 0, stream>>>(p, nullptr);
    return cudaGetLastError();
}

}  // namespace gdppipe
}  // namespace fnx::chonk
