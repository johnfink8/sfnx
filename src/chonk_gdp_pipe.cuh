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
__global__ __launch_bounds__(kS) void gdp_pipe_prep_kernel(GdpPipeArgs a) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.y;
    const int t = (int) blockIdx.x;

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

    gdpfast::prologue_par<kS, true>(r, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);

    float* dst = a.scr + ((std::size_t) t * a.ng + gl) * kRowStride;
    dst[kOffQ + lane] = s_q[lane];
#pragma unroll
    for (int i = 0; i < kR; ++i) {
        dst[kOffK + i * kS + lane] = s_k[i][lane];
    }
    if (lane < kV) {
#pragma unroll
        for (int i = 0; i < kR; ++i) {
            dst[kOffV + i * kV + lane] = s_v[i][lane];
        }
        dst[kOffZ + lane] = s_z[lane];
    }
    if (lane < kR) {
        dst[kOffB + lane] = s_beta[lane];
    }
    if (lane == 0) {
        dst[kOffG] = expf(s_g);   // the per-row kernel's own `expf(s_g)` argument, evaluated once here
    }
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

// ---- scratch, kept per device (one chunk's rows outlive no launch) ---------------------------------------------
// [T * ng * kRowStride: the rows] [3 * conv_row: the hist sink for every row but the last] [ng * kGdpState: the state
// a multi-slice rows entry steps through]
inline std::size_t gdp_pipe_state_off(int ng, int T, int conv_row) {
    return (std::size_t) T * ng * kRowStride + 3 * (std::size_t) conv_row;
}

inline float* gdp_pipe_scratch(int dev, int ng, int T, int conv_row) {
    static float* p[16] = {};
    static int have[16] = {};
    if (dev < 0 || dev >= 16) {
        return nullptr;
    }
    const int need = (int) (gdp_pipe_state_off(ng, T, conv_row) + (std::size_t) ng * kGdpState);
    if (have[dev] < need) {
        void* q = nullptr;
        if (cudaMalloc(&q, (std::size_t) need * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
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
