// The Gated Delta Product of one GDN layer over a chunk of T rows at once: each sub-chunk's delta (Householder)
// updates applied as one lower-triangular solve in shared memory instead of 3 sequential rank-1 updates a row
// (src/chonk_gdp.cuh, gdpfast::gdp_groups_step_fast, one call a row at ~16.6 us on a card).
//
// The recurrence, per group, per row t (S a state column j, k the unit key direction, v the target, b beta):
//   g_t      = exp((x > 20 ? x : log1p(exp(x))) * a),  x = alpha_t + dt      (the decay applies before the row's
//                                                                           first update only; steps 1, 2 use 1.0f)
//   u[t][r]  = b[t][r] (v[t][r] - g_t S^T k[t][r] - sum_{r' < r} (k[t][r] . k[t][r']) u[t][r'])   r = 0, 1, 2
//   S        = g_t S + sum_r k[t][r] u[t][r]^T
//   o_t      = (S^T q_t) / sqrt(128)      after the row's third update
//
// With G_t = prod_{s<=t} g_s (the decay from the sub-chunk's start through row t) the three updates of row t collapse
// into one 3 x 3 solve, and C rows into one C x C block solve (D_t = the row's three updates):
//   A_t[r][r'] = b[t][r] (k[t][r] . k[t][r'])                        r' < r   (no decay: inside a row g = 1)
//   F_t        = (I + A_t)^{-1} diag(b_t)                             (3 x 3, per row)
//   w_t        = F_t (v_t - G_t S0^T K_t)                             S0 = the state before the sub-chunk
//   M_ts       = F_t (G_t/G_s) (K_t^T K_s)                            s < t   (3 x 3)
//   D_t        = w_t - sum_{s<t} M_ts D_s                             (the triangular solve)
//   o_t        = G_t (S0^T q_t)/sqrt(128) + sum_{s<=t} (G_t/G_s) (K_s^T q_t) D_s / sqrt(128)
//   S_end      = G_last S0 + sum_s (G_last/G_s) K_s D_s
// Every decay enters as a ratio G_i/G_j <= 1 (a < 0 for every group of this model), so nothing is divided by a
// product of decays: the model's a runs from -0.07 to -2549, and a chunk whose G underflowed would take a v/G with
// it. src/gdn_prompt.cuh's chunked GDN uses the same ratios. Inside a sub-chunk the ratios are built as products of
// the reference's own per-row g (a 16 x 16 table), which keeps them within a rounding of the reference's own product.
//
// C = kSub rows a solve, sub-chunks in order: the state stays in shared memory for the whole chunk, and the C x C solve,
// its M blocks and its decay ratios are the only things that grow with the solve's width. A whole-chunk solve would
// spend T^2/2 3 x 3 dot products on the coupling; at T = 64, C = 16 that is 4x less work and 4x less scratch. The
// cost is T/C sequential steps inside one CTA, which is what the chunked GDN prompt path does too.
//
// Work split (four launches per layer per chunk):
//   gdp_chunk_prep_a_kernel  block (RPB rows, group): conv + silu for the rows' 704 channels each, the q/k L2 norms
//                            (the reference's ascending double sums), g_log
//   gdp_chunk_prep_b_kernel  block (sub-chunk, group): the sub-chunk's k and q tiles in shared memory, F_t from the
//                            row's 3 x 3 system, the decay ratio table, M's blocks (s < t) and the output's
//                            (K_s^T q_t) (s <= t)
//   gdp_chunk_rec_kernel     block (group, value-column slice): the state in shared memory, then per sub-chunk
//                            W = S0^T K, the F transform, the triangular solve, the outputs, and S_end as one
//                            (128 x 3C)(3C x KV0) matmul
//   gdp_chunk_epi_kernel     block (RPB rows, group): o * silu(z), the y RMS norm (ascending double sum over the 64
//                            value dims, as the reference sums it), nw
//
// Every matmul is one output element a thread with the reference's single ascending accumulator: at KV0 columns a CTA
// the output counts are 3C*KV0 .. 128*KV0, so the threads are the parallelism and there is no register tile to
// transpose the sums into. The dots read the 129-padded shared tiles, so a column of a tile is a distinct bank.
//
// Exactness: the arithmetic is the reference's, reassociated along the sub-chunk (the reference's per-row
// accumulation cannot survive a chunked solve), so a chunk's rows agree with T sequential steps to fp32 rounding, not
// bit for bit. tools/chonk_gdp_chunk_test.cu measures it (per-row y and the final state).
//
// Licence: the WY decomposition of the delta rule is the technique of /home/joe/ninfer-volta (Apache-2.0)
// recurrence/v100/chunk64.cu; no code is copied -- that kernel's MMA tiling and 16-wide blocks are a different
// arithmetic layout, and this one keeps chonk's F32 SIMT arithmetic and its per-row rounding.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "chonk_gdp_fast.cuh"
#include "chonk_gdp_pipe.cuh"

namespace fnx::chonk {
namespace gdpchunk {

constexpr int kS = kGdpS;   // 128 key dims (the state's rows, the dots' contraction)
constexpr int kV = kGdpV;   // 64 live value dims (the state's columns)
constexpr int kR = kGdpR;   // 3 delta updates per row
constexpr int kSub = 16;    // rows a triangular solve
constexpr int kChunkMax = 64;
constexpr int kChunkMin = 3;   // below this many rows the chunk's four launches lose to the per-row step
constexpr int kWyMinT = 128;   // rows the WY solve defaults on for: it wins at 64 but flips a token there, and holds
                               // token identity at 128 / 256 / 370 (the chunk-1024 tail) / 1024 / 4096
constexpr int kPrepThr = 192;   // one thread a 4-channel chunk of the 704 (176 chunks; 192 = six warps)
constexpr int kRecThr = 384;   // 12 warps: the cooperative width (S_upd's 384 column chunks; W/out split k 2x)
constexpr int kRPB = 4;     // rows a prep/epilogue block
constexpr int kPrepBThr = 256;   // prep b's threads (it has 12 blocks at T=16: fill the card)

// raw PTX shuffles (the full-mask form; the packed solve keeps every lane in the same control flow)
__device__ __forceinline__ float wy_shfl_xor(float v, int lane) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lane));
    return r;
}
__device__ __forceinline__ float wy_shfl_idx(float v, int src) {
    float r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(src));
    return r;
}
// shared-memory row pads: 129 floats keeps a column of a [row][kS] tile in distinct banks, and a [col][kS] state in
// distinct banks per column
constexpr int kPad = kS + 1;
constexpr int kTileRows = kSub * kR;
constexpr int kMPairs = kSub * (kSub - 1) / 2;   // M blocks inside a sub-chunk
constexpr int kPPairs = kSub * (kSub + 1) / 2;   // output pairs (s <= t) inside a sub-chunk

// The chunk's scratch, one block of floats per group (scr_floats(T) of them); every kernel indexes it the same way.
// nsc = the number of sub-chunks.
//   qh [T][kS]                 q_hat per row
//   kh [T][kR][kS]             k_hat per row and step
//   vv [T][kR][kV]             v per row and step
//   ff [T][9]                  F_t, row-major
//   lg [T]                     g_log per row
//   gg [nsc][kSub]             G_t inside its sub-chunk
//   dl [nsc][kSub]             G_last / G_t
//   mm [nsc][kMPairs][9]       M_ts for s < t inside the sub-chunk, t-major
//   pq [nsc][kPPairs][3]       (G_t/G_s) K_s^T q_t for s <= t, t-major
__host__ __device__ inline int scr_nsc(int T) { return (T + kSub - 1) / kSub; }
__host__ __device__ inline int scr_off_kh(int T) { return T * kS; }
// every region starts on a 4-float boundary, so a 16-byte access to any of them is aligned (the group stride is
// rounded to 8 floats below); the small arrays are padded to it
__host__ __device__ inline int scr_up4(int n) { return (n + 3) / 4 * 4; }
__host__ __device__ inline int scr_off_vv(int T) { return scr_off_kh(T) + T * kR * kS; }
__host__ __device__ inline int scr_off_ff(int T) { return scr_off_vv(T) + T * kR * kV; }
__host__ __device__ inline int scr_off_lg(int T) { return scr_off_ff(T) + scr_up4(9 * T); }
__host__ __device__ inline int scr_off_gg(int T) { return scr_off_lg(T) + scr_up4(T); }
__host__ __device__ inline int scr_off_dl(int T) { return scr_off_gg(T) + scr_up4(scr_nsc(T) * kSub); }
__host__ __device__ inline int scr_off_mm(int T) { return scr_off_dl(T) + scr_up4(scr_nsc(T) * kSub); }
__host__ __device__ inline int scr_off_pq(int T) { return scr_off_mm(T) + scr_nsc(T) * kMPairs * 9; }
__host__ __device__ inline int scr_floats(int T) { return scr_off_pq(T) + scr_nsc(T) * kPPairs * 3; }

// floats of scratch a chunk of T rows needs for ngroups groups
inline size_t gdp_chunk_scratch_floats(int T, int ngroups) {
    return (size_t) ngroups * (size_t) scr_floats(T);
}

struct GdpChunkArgs {
    // conv input: row t's window is rows t..t+3 of conv_win (the chunk's history is rows 0..2)
    const float* conv_win;
    int ld;
    const float* conv_w;
    int ldw;
    int q, q_stride;           // the group's q channels: gl * q_stride + i, i < kS
    int k, k_stride, k_step;   // the group's k channels: k + gl*k_stride + r*k_step + i
    int v, v_stride, v_step;   // the group's v channels: v + gl*v_stride + r*v_step + j
    const float* alpha;        // ssm_alpha x, per row
    int alpha_row, alpha_stride;
    const float* beta;         // ssm_beta logits, [kR] per row and group
    int beta_row, beta_stride, beta_step;
    const float* dt;           // ssm_dt bias, per group
    int dt_stride;
    const float* a;            // ssm_a, per group
    int a_stride;
    const float* state;        // [ngroups][kS][kV] packed: state[gl*kGdpState + j*kS + i] = S[i][j]
    const float* z;            // Wg x, [kV] per row and group
    int z_row;
    const float* nw;           // ssm_norm, [kV] per group
    float eps_norm;
    float* state_out;          // same layout and stride as state; may alias it
    float* y;                  // the group's output, [kV] per row and group
    int y_row;
    float* mixed;              // conv + silu per row and group, [kGdpCh]; null ok
    int mixed_row;
    float* scr;                // gdp_chunk_scratch_floats(T, ngroups)
    int T;
    int ngroups;
};

// ---- prep a: conv + silu, the q/k L2 norms, g_log --------------------------------------------------------------
__global__ void __launch_bounds__(kPrepThr) gdp_chunk_prep_a_kernel(GdpChunkArgs a, int st) {
    const int r0 = (int) blockIdx.x * kRPB, gl = (int) blockIdx.y, tid = threadIdx.x, T = a.T;
    const int nr = min(kRPB, T - r0);
    float* base = a.scr + (size_t) gl * st;
    float* qh = base;
    float* kh = base + scr_off_kh(T);
    float* vv = base + scr_off_vv(T);
    float* lg = base + scr_off_lg(T);
    __shared__ float s_q[kRPB][kS], s_k[kRPB][kR][kS], s_v[kRPB][kR][kV];
    __shared__ float s_scale[kRPB][1 + kR];

    GdpChannels ch;
    ch.q = a.q + gl * a.q_stride;
    ch.k = a.k + gl * a.k_stride;
    ch.k_step = a.k_step;
    ch.v = a.v + gl * a.v_stride;
    ch.v_step = a.v_step;
    ch.ld = a.ld;
    // The 704 channels are [q 128 | k 3x128 | v 3x64], every segment a multiple of 4, and the card's channel bases
    // and strides are multiples of 4; with the conv window/weights and mixed 16-byte aligned, one float4 covers
    // four channels of a row and a tap. The scalar path is the same arithmetic for any other layout.
    const bool v4 = ((a.ld | a.ldw | a.q | a.q_stride | a.k | a.k_stride | a.k_step | a.v | a.v_stride | a.v_step) & 3) == 0 &&
                    ((reinterpret_cast<uintptr_t>(a.conv_win) | reinterpret_cast<uintptr_t>(a.conv_w)) & 15) == 0 &&
                    (a.mixed == nullptr ||
                     (((a.mixed_row | (gl * kGdpCh)) & 3) == 0 && (reinterpret_cast<uintptr_t>(a.mixed) & 15) == 0));
    if (v4) {
        // One thread a 4-channel chunk, weights loaded once and the window rolled across the block's rows: the block
        // moves 11 float4 reads a chunk instead of 4 x (4 window + 4 weight) (4x less L2 traffic on the weights).
        constexpr int kC4 = kGdpCh / 4;   // 176 float4 chunks a row
        for (int e = tid; e < kC4; e += kPrepThr) {
            const int e2 = e * 4;
            int c;
            if (e2 < kS) {
                c = ch.q + e2;
            } else if (e2 < kS + kR * kS) {
                c = ch.k + ((e2 - kS) / kS) * ch.k_step + (e2 - kS) % kS;
            } else {
                c = ch.v + ((e2 - kS - kR * kS) / kV) * ch.v_step + (e2 - kS - kR * kS) % kV;
            }
            const float* win = a.conv_win + (size_t) r0 * a.ld + c;
            const float* cw = a.conv_w + c;
            const float4 w0 = *reinterpret_cast<const float4*>(cw);
            const float4 w1 = *reinterpret_cast<const float4*>(cw + a.ldw);
            const float4 w2 = *reinterpret_cast<const float4*>(cw + 2 * (size_t) a.ldw);
            const float4 w3 = *reinterpret_cast<const float4*>(cw + 3 * (size_t) a.ldw);
            float4 x0 = *reinterpret_cast<const float4*>(win);
            float4 x1 = *reinterpret_cast<const float4*>(win + a.ld);
            float4 x2 = *reinterpret_cast<const float4*>(win + 2 * (size_t) a.ld);
            float4 x3 = *reinterpret_cast<const float4*>(win + 3 * (size_t) a.ld);
            for (int row = 0; row < nr; ++row) {
                float4 acc;
                acc.x = fmaf(x0.x, w0.x, 0.0f);
                acc.y = fmaf(x0.y, w0.y, 0.0f);
                acc.z = fmaf(x0.z, w0.z, 0.0f);
                acc.w = fmaf(x0.w, w0.w, 0.0f);
                acc.x = fmaf(x1.x, w1.x, acc.x);
                acc.y = fmaf(x1.y, w1.y, acc.y);
                acc.z = fmaf(x1.z, w1.z, acc.z);
                acc.w = fmaf(x1.w, w1.w, acc.w);
                acc.x = fmaf(x2.x, w2.x, acc.x);
                acc.y = fmaf(x2.y, w2.y, acc.y);
                acc.z = fmaf(x2.z, w2.z, acc.z);
                acc.w = fmaf(x2.w, w2.w, acc.w);
                acc.x = fmaf(x3.x, w3.x, acc.x);
                acc.y = fmaf(x3.y, w3.y, acc.y);
                acc.z = fmaf(x3.z, w3.z, acc.z);
                acc.w = fmaf(x3.w, w3.w, acc.w);
                float4 y;
                y.x = acc.x / (1.0f + expf(-acc.x));
                y.y = acc.y / (1.0f + expf(-acc.y));
                y.z = acc.z / (1.0f + expf(-acc.z));
                y.w = acc.w / (1.0f + expf(-acc.w));
                if (e2 < kS) {
                    *reinterpret_cast<float4*>(&s_q[row][e2]) = y;
                } else if (e2 < kS + kR * kS) {
                    *reinterpret_cast<float4*>(&s_k[row][(e2 - kS) / kS][(e2 - kS) % kS]) = y;
                } else {
                    *reinterpret_cast<float4*>(&s_v[row][(e2 - kS - kR * kS) / kV][(e2 - kS - kR * kS) % kV]) = y;
                }
                if (a.mixed) {
                    *reinterpret_cast<float4*>(a.mixed + (size_t) (r0 + row) * a.mixed_row + gl * kGdpCh + e2) = y;
                }
                if (row + 1 < nr) {
                    x0 = x1, x1 = x2, x2 = x3;
                    x3 = *reinterpret_cast<const float4*>(win + (size_t) (row + 4) * a.ld);
                }
            }
        }
    } else {
        for (int e = tid; e < nr * kGdpCh; e += kPrepThr) {
            const int row = e / kGdpCh, e2 = e % kGdpCh;
            const int c = gdp_channel(ch, e2);
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < kGdpConv; ++k) {
                acc = fmaf(a.conv_win[(size_t) (r0 + row + k) * a.ld + c], a.conv_w[(size_t) k * a.ldw + c], acc);
            }
            const float y = acc / (1.0f + expf(-acc));
            if (e2 < kS) {
                s_q[row][e2] = y;
            } else if (e2 < kS + kR * kS) {
                s_k[row][(e2 - kS) / kS][(e2 - kS) % kS] = y;
            } else {
                s_v[row][(e2 - kS - kR * kS) / kV][(e2 - kS - kR * kS) % kV] = y;
            }
            if (a.mixed) {
                a.mixed[(size_t) (r0 + row) * a.mixed_row + gl * kGdpCh + e2] = y;
            }
        }
    }
    if (tid < nr) {   // g_log: one row a lane
        const float x = a.alpha[(size_t) (r0 + tid) * a.alpha_row + gl * a.alpha_stride] + a.dt[gl * a.dt_stride];
        lg[r0 + tid] = (x > 20.0f ? x : log1pf(expf(x))) * a.a[gl * a.a_stride];
    }
    __syncthreads();
    // the q/k L2 norms: lane row*(1+kR) + part, part 0 the row's q and 1..kR its three k vectors -- the reference's
    // ascending double sums, one vector a lane. q_hat = (x * 1/sqrt(mean(x^2) + eps/128)) / sqrt(128)
    const float eps = kGdpL2Eps / (float) kS, qk = gdp_inv_sqrt_s();
    if (tid < nr * (1 + kR)) {
        const int row = tid / (1 + kR), part = tid % (1 + kR);
        const float* src = part == 0 ? s_q[row] : s_k[row][part - 1];
        double ss = 0.0;
        for (int i = 0; i < kS; ++i) {
            ss += (double) src[i] * src[i];
        }
        s_scale[row][part] = 1.0f / sqrtf((float) (ss / kS) + eps);
    }
    __syncthreads();
    {   // q_hat/k_hat/v, four floats a thread step
        for (int e = tid; e < nr * (kS / 4); e += kPrepThr) {
            const int row = e / (kS / 4), i = (e % (kS / 4)) * 4;
            const float sc = s_scale[row][0];
            float4 v = *reinterpret_cast<const float4*>(&s_q[row][i]);
            v.x = (v.x * sc) * qk, v.y = (v.y * sc) * qk, v.z = (v.z * sc) * qk, v.w = (v.w * sc) * qk;
            *reinterpret_cast<float4*>(qh + (size_t) (r0 + row) * kS + i) = v;
        }
        for (int e = tid; e < nr * kR * (kS / 4); e += kPrepThr) {
            const int row = e / (kR * (kS / 4)), rr = (e / (kS / 4)) % kR, i = (e % (kS / 4)) * 4;
            const float sc = s_scale[row][1 + rr];
            float4 v = *reinterpret_cast<const float4*>(&s_k[row][rr][i]);
            v.x = (v.x * sc) * qk, v.y = (v.y * sc) * qk, v.z = (v.z * sc) * qk, v.w = (v.w * sc) * qk;
            *reinterpret_cast<float4*>(kh + (size_t) ((r0 + row) * kR + rr) * kS + i) = v;
        }
        for (int e = tid; e < nr * kR * (kV / 4); e += kPrepThr) {
            const int row = e / (kR * (kV / 4)), rr = (e / (kV / 4)) % kR, j = (e % (kV / 4)) * 4;
            *reinterpret_cast<float4*>(vv + (size_t) (r0 + row) * kR * kV + rr * kV + j) =
                *reinterpret_cast<const float4*>(&s_v[row][rr][j]);
        }
    }
}

// ---- prep b: F_t, the decay ratio table, M's blocks (s < t) and the output's K_s^T q_t (s <= t) -----------------
__global__ void __launch_bounds__(kPrepBThr) gdp_chunk_prep_b_kernel(GdpChunkArgs a, int st) {
    const int sc = (int) blockIdx.x, gl = (int) blockIdx.y, tid = threadIdx.x, T = a.T;
    const int t0 = sc * kSub, n = min(kSub, T - t0);
    float* base = a.scr + (size_t) gl * st;
    const float* qh = base;
    const float* kh = base + scr_off_kh(T);
    float* ff = base + scr_off_ff(T);
    const float* lg = base + scr_off_lg(T);
    float* gg = base + scr_off_gg(T) + sc * kSub;
    float* dl = base + scr_off_dl(T) + sc * kSub;
    float* mm = base + scr_off_mm(T) + (size_t) sc * kMPairs * 9;
    float* pq = base + scr_off_pq(T) + (size_t) sc * kPPairs * 3;
    __shared__ float kt[kTileRows][kPad];   // the sub-chunk's k_hat rows, tl*kR + r
    __shared__ float qt[kSub][kPad];        // the sub-chunk's q_hat rows
    __shared__ float ft[kSub][9];           // F_t
    __shared__ float bsm[kMPairs * 9];
    __shared__ float ratio[kSub][kSub];     // G_t/G_s, products of the rows' own g
    __shared__ float gsub[kSub];            // g_t inside the sub-chunk


    __shared__ float sal[kSub][kR * kR];
    // vector reads: scr_off_* keep every region of a group's block on a 4-float boundary and scr_floats rounds the
    // group stride to 8 floats, so these 16-byte loads are aligned for every T (a 9T-wide region is not)
    {
        const float4* mk = reinterpret_cast<const float4*>(kh + (size_t) t0 * kR * kS);
        const float4* mq = reinterpret_cast<const float4*>(qh + (size_t) t0 * kS);
        if (n == kSub) {
            constexpr int NK = kSub * kR * kS / 4 / kPrepBThr;   // 6 float4 a thread
            constexpr int NQ = kSub * kS / 4 / kPrepBThr;        // 2
            float4 vk[NK], vq[NQ];
#pragma unroll
            for (int q = 0; q < NK; ++q) vk[q] = mk[tid + q * kPrepBThr];
#pragma unroll
            for (int q = 0; q < NQ; ++q) vq[q] = mq[tid + q * kPrepBThr];
#pragma unroll
            for (int q = 0; q < NK; ++q) {
                const int e = tid + q * kPrepBThr;
                const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                float* d = kt[row] + i4;
                d[0] = vk[q].x, d[1] = vk[q].y, d[2] = vk[q].z, d[3] = vk[q].w;
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const int e = tid + q * kPrepBThr;
                const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                float* d = qt[row] + i4;
                d[0] = vq[q].x, d[1] = vq[q].y, d[2] = vq[q].z, d[3] = vq[q].w;
            }
        } else {
            const int nk4 = n * kR * kS / 4, nq4 = n * kS / 4;
#pragma unroll 4
            for (int e = tid; e < nk4; e += kPrepBThr) {
                const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                const float4 v4 = mk[e];
                float* d = kt[row] + i4;
                d[0] = v4.x, d[1] = v4.y, d[2] = v4.z, d[3] = v4.w;
            }
#pragma unroll 4
            for (int e = tid; e < nq4; e += kPrepBThr) {
                const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                const float4 v4 = mq[e];
                float* d = qt[row] + i4;
                d[0] = v4.x, d[1] = v4.y, d[2] = v4.z, d[3] = v4.w;
            }
        }
    }
    // the decay table in parallel: a row of the reference's own products a lane (the serial form was ~4k cycles)
    if (tid < n) gsub[tid] = expf(lg[t0 + tid]);
    __syncthreads();
    if (tid < n) {   // ratio[t][s] = g_{s+1} ... g_t, the reference's own products
        ratio[tid][tid] = 1.0f;
        for (int s = tid - 1; s >= 0; --s) ratio[tid][s] = ratio[tid][s + 1] * gsub[s + 1];
    }
    __syncthreads();
    if (tid < n) {
        gg[tid] = ratio[tid][0] * gsub[0];
        dl[tid] = ratio[n - 1][tid];
    }
    // the dots: one thread a (t, s) pair of row-blocks, its nine B_ts entries and three K_s^T q_t entries together
    // (the K rows are loaded once for both), and one thread a diagonal block for A_t's three entries and the t == s
    // pq row. Accumulators are 4-way in i (reassociation is the WY's own), the operands stay in shared.
    const int npair = n * (n - 1) / 2;
    const int npq = n * (n + 1) / 2;
    if (tid < npair + n) {
        if (tid < npair) {
            int tl = 1, rem = tid;
            while (rem >= tl) {
                rem -= tl;
                ++tl;
            }
            const float* kt0 = kt[tl * kR + 0];
            const float* kt1 = kt[tl * kR + 1];
            const float* kt2 = kt[tl * kR + 2];
            const float* ks0 = kt[rem * kR + 0];
            const float* ks1 = kt[rem * kR + 1];
            const float* ks2 = kt[rem * kR + 2];
            const float* qr = qt[tl];
            float b[9] = {}, p[3] = {};
#pragma unroll 4
            for (int i = 0; i < kS; i += 4) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float x0 = kt0[i + u], x1 = kt1[i + u], x2 = kt2[i + u];
                    const float y0 = ks0[i + u], y1 = ks1[i + u], y2 = ks2[i + u];
                    const float qv = qr[i + u];
                    b[0] = fmaf(x0, y0, b[0]); b[1] = fmaf(x0, y1, b[1]); b[2] = fmaf(x0, y2, b[2]);
                    b[3] = fmaf(x1, y0, b[3]); b[4] = fmaf(x1, y1, b[4]); b[5] = fmaf(x1, y2, b[5]);
                    b[6] = fmaf(x2, y0, b[6]); b[7] = fmaf(x2, y1, b[7]); b[8] = fmaf(x2, y2, b[8]);
                    p[0] = fmaf(y0, qv, p[0]); p[1] = fmaf(y1, qv, p[1]); p[2] = fmaf(y2, qv, p[2]);
                }
            }
            const float rt = ratio[tl][rem];
#pragma unroll
            for (int r = 0; r < 9; ++r) bsm[tid * 9 + r] = b[r];
            float* pout = pq + (size_t) (tl * (tl + 1) / 2 + rem) * 3;
            pout[0] = p[0] * rt, pout[1] = p[1] * rt, pout[2] = p[2] * rt;
        } else {
            const int tl = tid - npair;
            const float* k0 = kt[tl * kR + 0];
            const float* k1 = kt[tl * kR + 1];
            const float* k2 = kt[tl * kR + 2];
            const float* qr = qt[tl];
            float a10 = 0.0f, a20 = 0.0f, a21 = 0.0f, q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
#pragma unroll 4
            for (int i = 0; i < kS; i += 4) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float x0 = k0[i + u], x1 = k1[i + u], x2 = k2[i + u];
                    const float qv = qr[i + u];
                    a10 = fmaf(x1, x0, a10);
                    a20 = fmaf(x2, x0, a20);
                    a21 = fmaf(x2, x1, a21);
                    q0 = fmaf(x0, qv, q0);
                    q1 = fmaf(x1, qv, q1);
                    q2 = fmaf(x2, qv, q2);
                }
            }
            sal[tl][1 * kR + 0] = a10;
            sal[tl][2 * kR + 0] = a20;
            sal[tl][2 * kR + 1] = a21;
            float* pout = pq + (size_t) (tl * (tl + 1) / 2 + tl) * 3;
            pout[0] = q0, pout[1] = q1, pout[2] = q2;
        }
    }
    __syncthreads();
    if (tid < n) {   // F_t = (I + A_t)^{-1} diag(b_t)
        const int tl = tid;
        float bb[kR];
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            bb[r] = 1.0f / (1.0f + expf(-a.beta[(size_t) (t0 + tl) * a.beta_row + r * a.beta_step + gl * a.beta_stride]));
        }
        float al[kR][kR] = {};
        for (int r = 1; r < kR; ++r) {
            for (int rp = 0; rp < r; ++rp) al[r][rp] = bb[r] * sal[tl][r * kR + rp];
        }
        float li[kR][kR] = {};
        for (int r = 0; r < kR; ++r) {
            for (int c = 0; c <= r; ++c) {
                float val = r == c ? 1.0f : 0.0f;
                for (int m = c; m < r; ++m) val -= al[r][m] * li[m][c];
                li[r][c] = val;
            }
        }
        for (int r = 0; r < kR; ++r) {
            for (int c = 0; c < kR; ++c) {
                ft[tl][r * 3 + c] = li[r][c] * bb[c];
                ff[(size_t) (t0 + tl) * 9 + r * 3 + c] = li[r][c] * bb[c];
            }
        }
    }
    __syncthreads();
    if (tid < npair) {   // M_ts = F_t (G_t/G_s) B_ts, the nine entries of a pair together
        const int pr = tid;
        int tl = 1, rem = pr;
        while (rem >= tl) {
            rem -= tl;
            ++tl;
        }
        const float rt = ratio[tl][rem];
        const float* f = ft[tl];
        const float* b = bsm + pr * 9;
        float* m = mm + (size_t) pr * 9;
#pragma unroll
        for (int rr = 0; rr < 9; ++rr) {
            const int r = rr / 3, rp = rr % 3;
            float s = 0.0f;
            for (int q = 0; q < kR; ++q) {
                s = fmaf(f[r * 3 + q], b[q * 3 + rp], s);
            }
            m[rr] = s * rt;
        }
    }
    (void) npq;
}

// ---- the recurrence: one CTA per (group, value-column slice) ----------------------------------------------------
// The groups' 64 value columns are split over pc CTAs (a card's 12 groups make 72 CTAs, at most one a SM, each
// holding 9..11 columns) so no SM carries two CTAs' work. COLMAX is the padded column count (a multiple of 8 = a
// solve warp's 8 columns); a CTA's width nc is dynamic (c0 .. c0+nc-1), the columns nc..COLMAX-1 are private padding
// and never touch global memory. dd's row stride has one extra column (kStride) as the sink of the packed solve's
// idle lanes.
template <int COLMAX>
__global__ void __launch_bounds__(kRecThr) gdp_chunk_rec_kernel(GdpChunkArgs a, int st) {
    constexpr int kStride = COLMAX + 1;
    const int T = a.T, tid = threadIdx.x;
    const int pc = (int) gridDim.x / a.ngroups;
    const int gl = (int) blockIdx.x / pc, sl = (int) blockIdx.x % pc;
    const int c0 = (sl * kV) / pc, nc = ((sl + 1) * kV) / pc - c0;
    float* base = a.scr + (size_t) gl * st;
    const float* qh = base;
    const float* kh = base + scr_off_kh(T);
    const float* vv = base + scr_off_vv(T);
    const float* ff = base + scr_off_ff(T);
    const float* gg = base + scr_off_gg(T);
    const float* dl = base + scr_off_dl(T);
    const float* mm = base + scr_off_mm(T);
    const float* pq = base + scr_off_pq(T);
    extern __shared__ float sm[];
    float* ss = sm;                      // [COLMAX][kPad] the state, a column a row
    float* dd = ss + COLMAX * kPad;      // [kTileRows][kStride] W, then w, then D, then (G_last/G_s) D
    float* kt = dd + kTileRows * kStride;   // [kTileRows][kPad] the sub-chunk's k_hat rows
    float* qt = kt + kTileRows * kPad;      // [kSub][kPad] the sub-chunk's q_hat rows
    float* mt = qt + kSub * kPad;           // [kMPairs*9] this sub-chunk's M blocks
    float* pt = mt + kMPairs * 9;           // [kPPairs*3] this sub-chunk's output pairs
    const float* stin = a.state + (size_t) gl * kGdpState;
    float* stout = a.state_out + (size_t) gl * kGdpState;

    // the state's columns: the packed layout has i (the key dim) contiguous inside a column, 32 float4 a column;
    // with nc <= COLMAX <= 11 columns a thread loads at most one float4
    {
        const float4* s4 = reinterpret_cast<const float4*>(stin + (size_t) c0 * kS);
        for (int e = tid; e < nc * (kS / 4); e += kRecThr) {
            const int c = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
            const float4 v = s4[e];
            float* d = ss + c * kPad + i4;
            d[0] = v.x, d[1] = v.y, d[2] = v.z, d[3] = v.w;
        }
    }
    __syncthreads();
    const int nsc = scr_nsc(T);
    for (int sc = 0; sc < nsc; ++sc) {
        const int t0 = sc * kSub, n = min(kSub, T - t0);
        const float* gsc = gg + sc * kSub;
        const float* dsc = dl + sc * kSub;
        const int npair = n * (n - 1) / 2;
        // the sub-chunk's inputs: the k/q tiles, and this sub-chunk's M and output pairs. Every source and the
        // destination pair arrays are 16-byte aligned (scr_up4/scr_floats), and a sub-chunk's scratch regions are
        // kMPairs*9 / kPPairs*3 floats, so the rounded-up float4 copies read and write only scratch. Unrolled so the
        // loads overlap instead of one latency a loop step.
        {
            const float4* mk = reinterpret_cast<const float4*>(kh + (size_t) t0 * kR * kS);
            const float4* mq = reinterpret_cast<const float4*>(qh + (size_t) t0 * kS);
            const float4* mm4 = reinterpret_cast<const float4*>(mm + (size_t) sc * kMPairs * 9);
            const float4* pq4 = reinterpret_cast<const float4*>(pq + (size_t) sc * kPPairs * 3);
            if (n == kSub) {
                // full sub-chunk: issue every load first, then store, so the copy is one memory latency a step.
                // kt is 1536 float4 = 4 * kRecThr; qt 512 = kRecThr + 128; mt 270; pq 102.
                constexpr int NK = kSub * kR * kS / 4 / kRecThr;
                constexpr int NM = (9 * kMPairs + 3) / 4;
                constexpr int NP = (3 * kPPairs + 3) / 4;
                static_assert(kSub * kR * kS / 4 == NK * kRecThr, "kt copy is a whole number of thread passes");
                float4 vk[NK];
#pragma unroll
                for (int q = 0; q < NK; ++q) vk[q] = mk[tid + q * kRecThr];
                const float4 vq0 = mq[tid];
                const float4 vq1 = tid < kSub * kS / 4 - kRecThr ? mq[tid + kRecThr] : make_float4(0, 0, 0, 0);
                const float4 vm0 = tid < NM ? mm4[tid] : make_float4(0, 0, 0, 0);
                const float4 vp0 = tid < NP ? pq4[tid] : make_float4(0, 0, 0, 0);
#pragma unroll
                for (int q = 0; q < NK; ++q) {
                    const int e = tid + q * kRecThr;
                    const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                    float* d = kt + row * kPad + i4;
                    d[0] = vk[q].x, d[1] = vk[q].y, d[2] = vk[q].z, d[3] = vk[q].w;
                }
                {
                    const int row = tid / (kS / 4), i4 = (tid % (kS / 4)) * 4;
                    float* d = qt + row * kPad + i4;
                    d[0] = vq0.x, d[1] = vq0.y, d[2] = vq0.z, d[3] = vq0.w;
                }
                if (tid < kSub * kS / 4 - kRecThr) {
                    const int e = tid + kRecThr;
                    const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                    float* d = qt + row * kPad + i4;
                    d[0] = vq1.x, d[1] = vq1.y, d[2] = vq1.z, d[3] = vq1.w;
                }
                if (tid < NM) reinterpret_cast<float4*>(mt)[tid] = vm0;
                if (tid < NP) reinterpret_cast<float4*>(pt)[tid] = vp0;
            } else {
                const int nk4 = n * kR * kS / 4, nq4 = n * kS / 4, nm4 = (9 * npair + 3) / 4,
                          np4 = (3 * (n * (n + 1) / 2) + 3) / 4;
#pragma unroll 4
                for (int e = tid; e < nk4; e += kRecThr) {
                    const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                    const float4 v4 = mk[e];
                    float* d = kt + row * kPad + i4;
                    d[0] = v4.x, d[1] = v4.y, d[2] = v4.z, d[3] = v4.w;
                }
#pragma unroll 4
                for (int e = tid; e < nq4; e += kRecThr) {
                    const int row = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
                    const float4 v4 = mq[e];
                    float* d = qt + row * kPad + i4;
                    d[0] = v4.x, d[1] = v4.y, d[2] = v4.z, d[3] = v4.w;
                }
#pragma unroll 4
                for (int e = tid; e < nm4; e += kRecThr) reinterpret_cast<float4*>(mt)[e] = mm4[e];
#pragma unroll 4
                for (int e = tid; e < np4; e += kRecThr) reinterpret_cast<float4*>(pt)[e] = pq4[e];
            }
        }
        __syncthreads();
        // W = S0^T K: W[t*3+r][c] = sum_i kt[t*3+r][i] ss[c][i], 4 columns a slot
        {
            const int rows = n * kR, nc4 = (nc + 3) / 4;
            for (int slot = tid; slot < rows * nc4; slot += kRecThr) {
                const int row = slot / nc4, j0 = (slot % nc4) * 4;
                const float* krow = kt + row * kPad;
                const float* s0 = ss + (j0 + 0) * kPad;
                const float* s1 = ss + (j0 + 1) * kPad;
                const float* s2 = ss + (j0 + 2) * kPad;
                const float* s3 = ss + (j0 + 3) * kPad;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int i = 0; i < kS; ++i) {
                    const float kv = krow[i];
                    a0 = fmaf(kv, s0[i], a0);
                    a1 = fmaf(kv, s1[i], a1);
                    a2 = fmaf(kv, s2[i], a2);
                    a3 = fmaf(kv, s3[i], a3);
                }
                float* d = dd + row * kStride + j0;
                d[0] = a0, d[1] = a1, d[2] = a2, d[3] = a3;
            }
        }
        __syncthreads();
        // w = F_t (v_t - G_t W_t), in place: one thread a (row, column), so the 3 rows it rewrites are its own
        for (int e = tid; e < n * nc; e += kRecThr) {
            const int tl = e / nc, c = e % nc;
            const float g = gsc[tl];
            float x[kR];
#pragma unroll
            for (int q = 0; q < kR; ++q) {
                x[q] = vv[(size_t) ((t0 + tl) * kR + q) * kV + c0 + c] - g * dd[(tl * kR + q) * kStride + c];
            }
            float o[kR] = {};
#pragma unroll
            for (int r = 0; r < kR; ++r) {
#pragma unroll
                for (int q = 0; q < kR; ++q) o[r] = fmaf(ff[(size_t) (t0 + tl) * 9 + r * 3 + q], x[q], o[r]);
            }
#pragma unroll
            for (int r = 0; r < kR; ++r) dd[(tl * kR + r) * kStride + c] = o[r];
        }
        __syncthreads();
        // the triangular solve D_t = w_t - sum_{s<t} M_ts D_s. It decouples by value column, so a warp handles a
        // block of eight columns: each column is three consecutive lanes (r = 0..2, lane = j*3 + r, 24 lanes a
        // warp) holding all D_s(q) of its column in registers. With the t loop unrolled for a full sub-chunk the
        // 3 x 3 M_ts blocks are broadcast from shared (three words a load across the whole warp) and the only
        // cross-lane traffic is three shuffles a row; the lane's own acc is written to dd (a warp-uniform sink
        // column takes the idle lanes, so no lane ever branches).
        if (n == kSub) {
            // full sub-chunk: two columns a warp, twelve lanes a column (r = 0..2, part = 0..3); part strides 4
            // through s and the pair sums xor2 then xor1, which is the reference-association tree bit for bit.
            const int warp = tid >> 5, lane = tid & 31;
            const int kWarps = kRecThr / 32;
            const int cl = lane / 12, lw = lane % 12;
            const bool active = lane < 24;
            const int r = active ? lw / 4 : 0;
            const int part = lw & 3;
            const int srcb = active ? cl * 12 : 0;
            for (int cb = warp * 2; cb < COLMAX; cb += kWarps * 2) {
                const int c = active ? cb + cl : COLMAX;
                float d0[4] = {}, d1[4] = {}, d2[4] = {};
#pragma unroll
                for (int t = 0; t < kSub; ++t) {
                    float acc = part == 0 ? dd[(t * kR + r) * kStride + c] : 0.0f;
                    const int pb = t * (t - 1) / 2;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int s = part + 4 * j;
                        const int sj = s < t ? s : 0;
                        const float* m = mt + (pb + sj) * 9 + r * 3;
                        const float term = s < t ? (m[0] * d0[j] + (m[1] * d1[j] + m[2] * d2[j])) : 0.0f;
                        acc -= term;
                    }
                    acc += wy_shfl_xor(acc, 2);
                    acc += wy_shfl_xor(acc, 1);
                    const float w0 = wy_shfl_idx(acc, srcb + 0);
                    const float w1 = wy_shfl_idx(acc, srcb + 4);
                    const float w2 = wy_shfl_idx(acc, srcb + 8);
                    const int ji = t / 4, tp = t % 4;
                    d0[ji] = part == tp ? w0 : d0[ji];
                    d1[ji] = part == tp ? w1 : d1[ji];
                    d2[ji] = part == tp ? w2 : d2[ji];
                    const bool wr = active && part == 0;
                    dd[(t * kR + (wr ? r : 0)) * kStride + (wr ? c : COLMAX)] = acc;
                }
            }
        } else {
            // a partial sub-chunk (the last of a chunk): SP lanes an output with a CTA barrier a row
            const int outn = kR * nc;
            const int SP = outn * 4 <= kRecThr ? 4 : (outn * 2 <= kRecThr ? 2 : 1);
            const int idx = tid / SP, part = tid % SP;
            const bool live = tid < outn * SP;
            const int r = idx / nc, c = idx % nc;
            for (int t = 0; t < n; ++t) {
                float acc = 0.0f;
                if (live) {
                    acc = part == 0 ? dd[(t * kR + r) * kStride + c] : 0.0f;
                    const float* mrow = mt + (size_t) (t * (t - 1) / 2) * 9 + r * 3;
                    for (int s = part; s < t; s += SP) {
                        const float* d2 = dd + (size_t) s * kR * kStride + c;
                        const float* m2 = mrow + s * 9;
                        acc -= m2[0] * d2[0] + (m2[1] * d2[kStride] + m2[2] * d2[2 * kStride]);
                    }
                }
                for (int o = SP / 2; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && part == 0) dd[(t * kR + r) * kStride + c] = acc;
                __syncthreads();
            }
        }
        __syncthreads();
        // o_t = G_t (S0^T q_t) + sum_{s<=t} (K_s^T q_t) D_s, over sqrt(kS), into y
        {
            const float is = gdp_inv_sqrt_s();
            for (int e = tid; e < n * nc; e += kRecThr) {
                const int tl = e / nc, c = e % nc;
                const float* qrow = qt + tl * kPad;
                const float* scol = ss + c * kPad;
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < kS; ++i) acc = fmaf(qrow[i], scol[i], acc);
                float o = acc * gsc[tl];
                const float* prow = pt + (size_t) (tl * (tl + 1) / 2) * 3;
#pragma unroll 4
                for (int s = 0; s <= tl; ++s) {
                    const float* p = prow + s * 3;
                    const float* ds = dd + (size_t) s * kR * kStride + c;
                    o += p[0] * ds[0] + (p[1] * ds[kStride] + p[2] * ds[2 * kStride]);
                }
                a.y[(size_t) (t0 + tl) * a.y_row + gl * kV + c0 + c] = o * is;
            }
        }
        __syncthreads();
        // S_end = G_last S0 + sum_s (G_last/G_s) K_s D_s
        for (int e = tid; e < n * kR * kStride; e += kRecThr) dd[e] *= dsc[e / (kR * kStride)];
        __syncthreads();
        {
            const float glast = gsc[n - 1];
            const int rows = n * kR, nc4 = (nc + 3) / 4;
            for (int slot = tid; slot < kS * nc4; slot += kRecThr) {
                const int i = slot / nc4, j0 = (slot % nc4) * 4;
                float a0 = glast * ss[(j0 + 0) * kPad + i];
                float a1 = glast * ss[(j0 + 1) * kPad + i];
                float a2 = glast * ss[(j0 + 2) * kPad + i];
                float a3 = glast * ss[(j0 + 3) * kPad + i];
#pragma unroll 4
                for (int row = 0; row < rows; ++row) {
                    const float kv = kt[row * kPad + i];
                    const float* d = dd + (size_t) row * kStride + j0;
                    a0 = fmaf(kv, d[0], a0);
                    a1 = fmaf(kv, d[1], a1);
                    a2 = fmaf(kv, d[2], a2);
                    a3 = fmaf(kv, d[3], a3);
                }
                ss[(j0 + 0) * kPad + i] = a0;
                ss[(j0 + 1) * kPad + i] = a1;
                ss[(j0 + 2) * kPad + i] = a2;
                ss[(j0 + 3) * kPad + i] = a3;
            }
        }
        __syncthreads();
    }
    {
        float4* d4 = reinterpret_cast<float4*>(stout + (size_t) c0 * kS);
        for (int e = tid; e < nc * (kS / 4); e += kRecThr) {
            const int c = e / (kS / 4), i4 = (e % (kS / 4)) * 4;
            const float* s = ss + c * kPad + i4;
            d4[e] = make_float4(s[0], s[1], s[2], s[3]);
        }
    }
}

// ---- the epilogue: o * silu(z), the y norm, nw ------------------------------------------------------------------
__global__ void __launch_bounds__(kRPB * kV) gdp_chunk_epi_kernel(GdpChunkArgs a) {
    const int r0 = (int) blockIdx.x * kRPB, gl = (int) blockIdx.y;
    const int T = a.T, nr = min(kRPB, T - r0), tid = threadIdx.x, row = tid / kV, c = tid % kV;
    __shared__ float u[kRPB][kV];
    __shared__ float ssc[kRPB];
    if (tid < nr * kV) {
        const int t = r0 + row;
        float* y = a.y + (size_t) t * a.y_row + gl * kV;
        const float z = a.z[(size_t) t * a.z_row + gl * kV + c];
        u[row][c] = y[c] * (z / (1.0f + expf(-z)));
    }
    __syncthreads();
    if (tid < nr) {   // the reference's ascending double sum over the 64 value dims
        double ss = 0.0;
        for (int j = 0; j < kV; ++j) {
            ss += (double) u[tid][j] * u[tid][j];
        }
        ssc[tid] = 1.0f / sqrtf((float) (ss / kV) + a.eps_norm);
    }
    __syncthreads();
    if (tid < nr * kV) {
        a.y[(size_t) (r0 + row) * a.y_row + gl * kV + c] = (u[row][c] * ssc[row]) * a.nw[(size_t) gl * kV + c];
    }
}

// ---- launchers ------------------------------------------------------------------------------------------------
template <int COLMAX>
inline size_t gdp_chunk_rec_shm() {
    return (size_t) (COLMAX * kPad + kTileRows * (COLMAX + 1) + kTileRows * kPad + kSub * kPad + kMPairs * 9 +
                     kPPairs * 3) *
           sizeof(float);
}

template <int COLMAX>
inline cudaError_t gdp_chunk_launch_colmax(const GdpChunkArgs& a, int ngroups, int pc, cudaStream_t stream) {
    const int T = a.T;
    if (ngroups <= 0 || T <= 0) {
        return cudaSuccess;
    }
    if (T > kChunkMax) {
        return cudaErrorInvalidValue;
    }
    const int st = scr_floats(T);
    const int nsc = scr_nsc(T);
    const dim3 pgrid((T + kRPB - 1) / kRPB, ngroups);
    gdp_chunk_prep_a_kernel<<<pgrid, kPrepThr, 0, stream>>>(a, st);
    gdp_chunk_prep_b_kernel<<<dim3(nsc, ngroups), kPrepBThr, 0, stream>>>(a, st);
    static int configured[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        dev = 0;
    }
    if (dev >= 0 && dev < 16 && configured[dev] == 0) {
        cudaFuncSetAttribute(gdp_chunk_rec_kernel<COLMAX>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024 - 1024);
        configured[dev] = 1;
        if (cudaGetLastError() != cudaSuccess) {
            return cudaGetLastError();
        }
    }
    gdp_chunk_rec_kernel<COLMAX><<<ngroups * pc, kRecThr, gdp_chunk_rec_shm<COLMAX>(), stream>>>(a, st);
    gdp_chunk_epi_kernel<<<pgrid, kRPB * kV, 0, stream>>>(a);
    return cudaGetLastError();
}

// The column split: pc CTAs a group with ngroups * pc <= 80 (the card's SM count), so no SM runs two CTAs; COLMAX is
// the columns of a CTA rounded up to a solve warp's eight.
inline cudaError_t gdp_groups_chunk(const GdpChunkArgs& a, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0 || a.T <= 0) {
        return cudaSuccess;
    }
    if (a.T > kChunkMax) {
        return cudaErrorInvalidValue;
    }
    int pc = 80 / ngroups;
    if (pc < 1) pc = 1;
    if (pc > 8) pc = 8;
    const int colmax = ((kV + pc - 1) / pc + 7) / 8 * 8;
    switch (colmax) {
        case 8: return gdp_chunk_launch_colmax<8>(a, ngroups, pc, stream);
        case 16: return gdp_chunk_launch_colmax<16>(a, ngroups, pc, stream);
        case 24: return gdp_chunk_launch_colmax<24>(a, ngroups, pc, stream);
        case 32: return gdp_chunk_launch_colmax<32>(a, ngroups, pc, stream);
        case 64: return gdp_chunk_launch_colmax<64>(a, ngroups, pc, stream);
        default: return cudaErrorInvalidValue;
    }
}

// ---- the chunk's scratch, kept per device for the process (one Forward drives a device at a time) --------------
inline float* gdp_chunk_scratch(int dev, int ngroups) {
    static float* p[16] = {};
    static int have[16] = {};
    if (dev < 0 || dev >= 16) {
        return nullptr;
    }
    const int need = (int) gdp_chunk_scratch_floats(kChunkMax, ngroups);
    if (have[dev] < need) {
        void* q = nullptr;
        if (cudaMalloc(&q, (size_t) need * sizeof(float)) != cudaSuccess) {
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

// ---- the whole chunk in one launch, bit for bit the reference's per-row step ---------------------------------
// The chunked solve above cannot be bit-identical (it reassociates the reference's per-row accumulation along a
// sub-chunk), so it cannot replace the decode path's arithmetic. This can: a group's state columns are independent
// of every other group's, so ONE CTA per group can step row after row and keep the state in shared memory between
// rows, and each row's arithmetic is the very code gdp_groups_step_fast runs (prologue_par, updates<1>,
// epilogue_par -- the same functions, the same expressions, the same order). What changes is only that the state is
// loaded once and stored once instead of once per row, and that a T-row chunk is one launch instead of T:
// rows_gdp's loop issued 64 dependent 12-CTA launches a layer, which measured 2446.7 ms of 8929.2 ms at T = 64
// (27.4% of the pass, 13.2 us a launch) for 64 steps whose whole work is 3 x 128 x 64 fmas a lane.
//
// The row's pointers move exactly as rows_gdp built them per row: the conv window's next row, the row's alpha/beta
// slice, its z and y rows.
struct GdpRowsArgs {
    GdpGroupsArgs row;                        // row 0's args, exactly as one per-row call takes them
    int T;                                    // rows to step
    int conv_row;                             // floats between one row's conv window and the next
    int alpha_row, beta_row, z_row, y_row;     // the same for those pointers
};

__global__ __launch_bounds__(kS) void gdp_groups_rows_kernel(GdpRowsArgs a) {
    const int lane = (int) threadIdx.x;
    const int gl = (int) blockIdx.x;

    GdpChannels ch;
    ch.q = a.row.q + gl * a.row.q_stride;
    ch.k = a.row.k + gl * a.row.k_stride;
    ch.k_step = a.row.k_step;
    ch.v = a.row.v + gl * a.row.v_stride;
    ch.v_step = a.row.v_step;
    ch.ld = a.row.ld;

    extern __shared__ float s_state[];   // [kGdpV][kGdpS + 1]: the live state, held across the chunk's rows
    __shared__ float s_q[kS];
    __shared__ float s_k[kR][kS];
    __shared__ float s_v[kR][kV];
    __shared__ float s_u[kV];
    __shared__ float s_z[kV];
    __shared__ float s_nw[kV];
    __shared__ float s_g;
    __shared__ float s_beta[kR];
    __shared__ float s_scale[kR + 1];

    const float* state_in = a.row.state + (std::size_t) gl * kGdpState;
    float* state_out = a.row.state_out + (std::size_t) gl * kGdpState;

    // The state lives in shared memory between rows (row j at s_state + j * (kS + 1), a column a lane) and a row's
    // working copy of it in registers: holding the whole column in registers across the chunk instead measured slower
    // and faulted (see the header note), which is the same trade st2/st3 make for one row.
    gdpfast::stair_load_f4<kV, kS>(state_in, 0, lane, s_state);
    float* col = s_state + (std::size_t) (lane < kV ? lane : 0) * (kS + 1);
    for (int t = 0; t < a.T; ++t) {
        GdpGroupsArgs r = a.row;
        r.conv_win = a.row.conv_win + (std::size_t) t * a.conv_row;
        r.alpha = a.row.alpha + (std::size_t) t * a.alpha_row;
        r.beta = a.row.beta + (std::size_t) t * a.beta_row;
        r.z = a.row.z + (std::size_t) t * a.z_row;
        r.y = a.row.y + (std::size_t) t * a.y_row;
        // the previous row's epilogue reads s_u and s_nw; no barrier after it, so this one orders the rewrite
        __syncthreads();
        gdpfast::prologue_par<kS, true>(r, gl, ch, lane, s_q, s_k, s_v, s_z, s_nw, &s_g, s_beta, s_scale);
        if (lane < kV) {
            float m[kS];
#pragma unroll
            for (int i = 0; i < kS; ++i) {
                m[i] = col[i];
            }
            gdpfast::updates<1>(s_q, s_k, s_v, s_beta, expf(s_g), lane, m, s_u);
#pragma unroll
            for (int i = 0; i < kS; ++i) {
                col[i] = m[i];
            }
        }
        gdpfast::epilogue_par<true>(r, gl, lane, s_u, s_z, s_nw, s_scale);
    }
    __syncthreads();
    gdpfast::stair_store_f4<kV, kS>(state_out, 0, lane, s_state);
}

// The WY solve's switch: default ON for T >= kWyMinT, with CHONK_GDN_WY=0 restoring the bit-identical form. Its
// mixer output is NOT bit-identical to the per-row step (a sub-chunk's triangular solve reassociates that
// sub-chunk's deltas), and the trunk amplifies any such difference: y agrees to 7.2e-6 on the test's fill and to
// 3.8e-5 on the model's real data (32 layers x 2 cards, state 2.1e-6), yet --check at chunk 1024 with the other
// tiles off reads max|dlogit| 8.5 and 1019/1024 top-1, while token identity holds: chonk_tiled_gen --chunk
// 1024 --gen 32 and --chunk 4096 --gen 32 both equal llama tokens 2..33, a 64-token gen at chunk 1024 equals llama
// tokens 2..65, and --chunk 128 / 256 / 370 do too; at chunk 64 the WY solve flips the first token (the width's
// own --check is not bit-identical either), hence the threshold. The rate gain is +10% prefill at chunk 1024/4096.
inline bool gdp_wy_on() {
    static const bool on = [] {
        const char* v = std::getenv("CHONK_GDN_WY");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

inline bool gdp_wy_for(int T) { return T >= kWyMinT && gdp_wy_on(); }

// A/B knob for tools/chonk_rows64 --check and the profiler; the per-group CTA is opt-in (CHONK_GDP_ROWS=1) and off by
// default because on the merged tree it is the slower of the two: gdn 1768.5 ms against the loop's 1646.3 ms over
// 2418 tokens at T=64 (2 x V100-PCIE, 497.8 against 510.3 tok/s), the loop's per-row work having itself got cheaper
// (13.2 -> 8.9 us a launch), so one launch a layer saves less than the shared-memory state round trip a row costs.
// It is bit-identical and memcheck-clean (16/16 and 64/64 rows, 0.000e+00, skips 96/1500/2000; compute-sanitizer
// memcheck 0 errors), so it stays as the measured alternative, not as dead code. Note that holding the 128-float
// column in registers across the chunk instead of in shared does *not* work: that variant (255 registers, 488 bytes of
// spills) faulted at T=16 and disagreed with token() on 31 of 64 rows at the 2048 boundary, while the shared form of
// the same kernel was clean in every run; the cause of the fault was not established. The register copy is therefore
// per row, as st2/st3 have it.
inline bool gdp_rows_on() {
    static const bool on = [] {
        const char* v = std::getenv("CHONK_GDP_ROWS");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

// grid = one CTA a group; needs kGdpV * (kGdpS + 1) floats of dynamic shared (gdpfast::kStagedSmem).
inline cudaError_t gdp_groups_rows(const GdpRowsArgs& a, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0 || a.T <= 0) {
        return cudaSuccess;
    }
    static int configured[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        dev = 0;
    }
    if (dev >= 0 && dev < 16 && configured[dev] == 0) {
        cudaFuncSetAttribute(gdp_groups_rows_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) gdpfast::kStagedSmem);
        configured[dev] = 1;
    }
    gdp_groups_rows_kernel<<<ngroups, kS, gdpfast::kStagedSmem, stream>>>(a);
    return cudaGetLastError();
}

// ---- the pipelined form: the chunk's whole prologue in one wide launch, then the row chain alone (chonk_gdp_pipe) --
// Same GdpRowsArgs, same call site, and bit-identical to the per-row loop (the prep kernel runs prologue_par itself
// and the chain runs the same updates/epilogue expressions; tools/chonk_gdp_chunk_test.cu memcmps state/y/hist/mixed
// over 32 layers x 4 positions). It removes the per-row prologue -- the largest single phase of the per-row kernel's
// 19156 cycles (ld 1308, prologue 9976, updates 4996, store 1015, epilogue 1288) -- from the serial row path, which
// is what a bit-identical chunk form can do; the 128-deep dot stays 128 deep.
// The default since the wide chunk: at 1024 rows the pipe is 848 tok/s against the per-row loop's 624, and at 4096
// the per-row loop regresses (4096 launches a layer, 1.36 s of a 5.2 s pass) while the pipe holds 834. Bit-identical
// (chonk_gdp_chunk_test: 0 differing bits over 32 layers x 4 positions; --check 1024/1024 and 2418/2418 at 0.000e+00;
// --ref 8/8). CHONK_GDP_PIPE=0 keeps the per-row loop for an A/B.
inline bool gdp_pipe_on() {
    static const bool on = [] {
        const char* v = std::getenv("CHONK_GDP_PIPE");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

inline cudaError_t gdp_groups_rows_pipe(const GdpRowsArgs& ra, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0 || ra.T <= 0) {
        return cudaSuccess;
    }
    // one row is decode's shape: no row parallelism to spread the prologue over, so the T=1 form uses a wide prep
    // block and the single-row chain (whose state store is staged), not the chunk's 128-thread prep and parked u
    if (ra.T == 1) {
        gdppipe::GdpPipeArgs p{};
        p.row = ra.row;
        p.T = 1;
        p.ng = ngroups;
        p.conv_row = ra.conv_row;
        p.alpha_row = ra.alpha_row;
        p.beta_row = ra.beta_row;
        p.z_row = ra.z_row;
        p.y_row = ra.y_row;
        return gdppipe::gdp_pipe_run_t1(p, stream);
    }
    // a chunk wider than one chain CTA's u park is stepped as slices, each starting from the state the last one left
    constexpr int kSlice = gdppipe::kPipeT;
    const int ns = (ra.T + kSlice - 1) / kSlice;
    float* mid = nullptr;
    if (ns > 1) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return cudaGetLastError();
        }
        float* scr = gdppipe::gdp_pipe_scratch(dev, ngroups, kSlice, ra.conv_row);
        if (scr == nullptr) {
            return cudaErrorMemoryAllocation;
        }
        mid = scr + gdppipe::gdp_pipe_state_off(ngroups, kSlice, ra.conv_row);
    }
    for (int s = 0; s < ns; ++s) {
        const int t0 = s * kSlice;
        gdppipe::GdpPipeArgs p{};
        p.row = ra.row;
        p.T = ra.T - t0 < kSlice ? ra.T - t0 : kSlice;
        p.ng = ngroups;
        p.conv_row = ra.conv_row;
        p.alpha_row = ra.alpha_row;
        p.beta_row = ra.beta_row;
        p.z_row = ra.z_row;
        p.y_row = ra.y_row;
        p.row.conv_win = ra.row.conv_win + (std::size_t) t0 * ra.conv_row;
        p.row.alpha = ra.row.alpha + (std::size_t) t0 * ra.alpha_row;
        p.row.beta = ra.row.beta + (std::size_t) t0 * ra.beta_row;
        p.row.z = ra.row.z + (std::size_t) t0 * ra.z_row;
        p.row.y = ra.row.y + (std::size_t) t0 * ra.y_row;
        p.row.state = s == 0 ? ra.row.state : mid;
        p.row.state_out = s == ns - 1 ? ra.row.state_out : mid;
        const cudaError_t e = gdppipe::gdp_pipe_run(p, stream);
        if (e != cudaSuccess) {
            return e;
        }
    }
    return cudaGetLastError();
}

// ---- the decode dispatch: the ticket single launch, or the per-row step (CHONK_GDP_DECODE_PIPE) -----------------
// The pipe is a win when its prologue has rows to spread over (one wide launch); at T=1 the two-launch form pays a
// second launch and a scratch round trip for no extra parallelism, so it is opt-in. CHONK_GDP_DECODE_PIPE=1 runs the
// ticket form (prep and chain blocks in one launch), =2 the two-launch form, unset/0 the production per-row step.
// Measured on the decode shape in tools/chonk_gdp_decode_test.cu (32 layers x 4 positions, bit-identical): per-row
// 14.72 us/layer, fused one launch 16.30, two-launch 18.72, ticket 18.50; end to end 116.88 / 114.29 / 110.76 tok/s.
// The pipe needs rows to pay for its launches and decode has one, so unset/0 stays the default.
inline int gdp_decode_pipe_mode() {
    static const int mode = [] {
        const char* v = std::getenv("CHONK_GDP_DECODE_PIPE");
        if (v == nullptr || *v == '\0' || *v == '0') {
            return 0;
        }
        return *v == '2' && v[1] == '\0' ? 2 : 1;
    }();
    return mode;
}

inline cudaError_t gdp_groups_step_decode_pipe(const GdpGroupsArgs& a, int ngroups, cudaStream_t stream = nullptr) {
    return gdppipe::gdp_pipe_fused1_run(a, ngroups, stream);
}

// the call site's dispatch: the ticket launch, the two-launch pipe, or the production per-row step
inline cudaError_t gdp_groups_step_decode(const GdpGroupsArgs& a, int ngroups, cudaStream_t stream = nullptr) {
    const int mode = gdp_decode_pipe_mode();
    if (mode == 2) {
        GdpRowsArgs ra{};
        ra.row = a;
        ra.T = 1;
        ra.conv_row = a.ld;
        return gdp_groups_rows_pipe(ra, ngroups, stream);
    }
    if (mode == 1) {
        return gdp_groups_step_decode_pipe(a, ngroups, stream);
    }
    return gdpfast::gdp_groups_step_fast(a, ngroups, stream);
}

// The self-check (CHONK_GDN_WY_CHECK=1): run the per-row step on a copy of the same state from the same inputs and
// report where the chunk and it disagree -- the worst y over every row, and the final state. It is the only way to see
// the call site's real data, which tools/chonk_gdp_chunk_test.cu's synthetic fill cannot reach; it is also what proved
// the rows wiring feeds the same data as the test (3.8e-5 / 2.1e-6 over all 64 layer-and-card sites), leaving the
// trunk's amplification as the whole of the --check difference. Delete this block, gdp_wy_check and its body in
// gdp_groups_rows_wy when it has served its purpose.
inline bool gdp_wy_check() {
    static const bool on = [] {
        const char* v = std::getenv("CHONK_GDN_WY_CHECK");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

// ---- the chunks rows entry: the WY solve above, for rows_gdp ---------------------------------------------------
// Same GdpRowsArgs as gdp_groups_rows, same call site. It is NOT bit-identical to the per-row loop (a sub-chunk's
// solve reassociates the deltas it applies together, 7.4e-6 on y and 2.1e-6 on the state at worst over T = 16..64,
// tools/chonk_gdp_chunk_test.cu) but it is 8x cheaper a row at T = 64: 2.07 us against 16.6, where the bit-identical
// per-group CTA is ~10.5 (the 128-deep delta dot stays a serial chain per column). Pick per bar: the logits' 5e-4
// admits the WY solve.
inline cudaError_t gdp_groups_rows_wy(const GdpRowsArgs& ra, int ngroups, cudaStream_t stream = nullptr) {
    if (ngroups <= 0 || ra.T <= 0) {
        return cudaSuccess;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return cudaGetLastError();
    }
    float* scr = gdp_chunk_scratch(dev, ngroups);
    if (scr == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    const GdpGroupsArgs& r = ra.row;
    if (ra.T < kChunkMin) {   // one or two rows: four launches do not pay for themselves (30 us against 15 a row)
        for (int t = 0; t < ra.T; ++t) {
            GdpGroupsArgs rr = r;
            rr.conv_win = r.conv_win + (std::size_t) t * ra.conv_row;
            rr.alpha = r.alpha + (std::size_t) t * ra.alpha_row;
            rr.beta = r.beta + (std::size_t) t * ra.beta_row;
            rr.z = r.z + (std::size_t) t * ra.z_row;
            rr.y = r.y + (std::size_t) t * ra.y_row;
            const cudaError_t e = gdpfast::gdp_groups_step_fast(rr, ngroups, stream);
            if (e != cudaSuccess) {
                return e;
            }
        }
        return cudaSuccess;
    }
    GdpChunkArgs a{};
    a.conv_w = r.conv_w;
    a.ldw = r.ldw;
    a.ld = ra.conv_row;
    a.q = r.q;
    a.q_stride = r.q_stride;
    a.k = r.k;
    a.k_stride = r.k_stride;
    a.k_step = r.k_step;
    a.v = r.v;
    a.v_stride = r.v_stride;
    a.v_step = r.v_step;
    a.alpha = r.alpha;
    a.alpha_row = ra.alpha_row;
    a.alpha_stride = r.alpha_stride;
    a.beta = r.beta;
    a.beta_row = ra.beta_row;
    a.beta_stride = r.beta_stride;
    a.beta_step = r.beta_step;
    a.dt = r.dt;
    a.dt_stride = r.dt_stride;
    a.a = r.a;
    a.a_stride = r.a_stride;
    a.state = r.state;
    a.z_row = ra.z_row;
    a.nw = r.nw;
    a.eps_norm = r.eps_norm;
    a.state_out = r.state_out;
    a.y = r.y;
    a.y_row = ra.y_row;
    a.mixed = r.mixed;
    a.mixed_row = 0;   // the per-row loop writes one row's dump block a call; every row lands in the same buffer
    a.scr = scr;
    a.ngroups = ngroups;
    // kChunkMax is a performance knob, not a ceiling: a wider chunk is sliced, each slice starting from the state the
    // last one left (the rows path never exceeds it today, but nothing here should have to know kRowsMax)
    const bool check = gdp_wy_check();
    static float* st_cpy[16] = {};
    static float* y_ref[16] = {};
    static float* h_ref[16] = {};
    static int y_rows[16] = {};
    if (check && (st_cpy[dev] == nullptr || y_ref[dev] == nullptr || h_ref[dev] == nullptr || y_rows[dev] < ra.T)) {
        if (y_ref[dev] != nullptr) {
            cudaFree(y_ref[dev]);
            y_ref[dev] = nullptr;
        }
        if (cudaMalloc((void**) &st_cpy[dev], (size_t) ngroups * kGdpState * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &y_ref[dev], (size_t) ra.T * ngroups * kV * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &h_ref[dev], (size_t) 3 * ra.conv_row * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorMemoryAllocation;
        }
        y_rows[dev] = ra.T;
    }
    if (check) {
        if (cudaMemcpyAsync(st_cpy[dev], r.state, (size_t) ngroups * kGdpState * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return cudaGetLastError();
        }
    }
    for (int t0 = 0; t0 < ra.T; t0 += kChunkMax) {
        const int n = ra.T - t0 < kChunkMax ? ra.T - t0 : kChunkMax;
        a.conv_win = r.conv_win + (std::size_t) t0 * ra.conv_row;
        a.alpha = r.alpha + (std::size_t) t0 * ra.alpha_row;
        a.beta = r.beta + (std::size_t) t0 * ra.beta_row;
        a.z = r.z + (std::size_t) t0 * ra.z_row;
        a.y = r.y + (std::size_t) t0 * ra.y_row;
        a.T = n;
        const cudaError_t e = gdp_groups_chunk(a, ngroups, stream);
        if (e != cudaSuccess) {
            return e;
        }
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || !check) {
        return err;
    }
    for (int t = 0; t < ra.T; ++t) {
        GdpGroupsArgs rr = r;
        rr.state = rr.state_out = st_cpy[dev];
        rr.conv_win = r.conv_win + (std::size_t) t * ra.conv_row;
        rr.alpha = r.alpha + (std::size_t) t * ra.alpha_row;
        rr.beta = r.beta + (std::size_t) t * ra.beta_row;
        rr.z = r.z + (std::size_t) t * ra.z_row;
        rr.y = y_ref[dev] + (std::size_t) t * ngroups * kV;
        rr.hist_out = h_ref[dev];   // the per-row step writes the history; the chunk's rows path copies gwin instead
        gdpfast::gdp_groups_step_fast(rr, ngroups, stream);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return cudaGetLastError();
    }
    static std::vector<float> h_y, h_yr, h_s, h_sr;
    h_y.resize((size_t) ra.T * ngroups * kV);
    h_yr.resize(h_y.size());
    h_s.resize((size_t) ngroups * kGdpState);
    h_sr.resize(h_s.size());
    cudaMemcpy(h_y.data(), r.y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_yr.data(), y_ref[dev], h_yr.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s.data(), r.state_out, h_s.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sr.data(), st_cpy[dev], h_sr.size() * sizeof(float), cudaMemcpyDeviceToHost);
    // one screen a device: the 32 layers of a pass print in full, a second pass into the same process is quiet
    static int printed[16] = {};
    if (printed[dev] >= 64) {
        return err;
    }
    ++printed[dev];
    std::fprintf(stderr, "gdp wy check: T=%d ngroups=%d\n", ra.T, ngroups);
    float all_worst = 0.0f;
    int all_row = -1, all_grp = -1;
    for (int t = 0; t < ra.T; ++t) {
        float worst = 0.0f;
        int wg = -1;
        float per[32] = {};
        for (int gl = 0; gl < ngroups && gl < 32; ++gl) {
            float e = 0.0f;
            for (int c = 0; c < kV; ++c) {
                const size_t i = ((size_t) t * ngroups + gl) * kV + c;
                e = std::max(e, std::fabs(h_y[i] - h_yr[i]));
            }
            per[gl] = e;
            if (e > worst) {
                worst = e, wg = gl;
            }
        }
        if (worst > all_worst) {
            all_worst = worst, all_row = t, all_grp = wg;
        }
        if (t < 4) {
            std::fprintf(stderr, "  row %2d: y max abs %.3e (group %d)", t, worst, wg);
            for (int gl = 0; gl < ngroups && gl < 8; ++gl) std::fprintf(stderr, " %d:%.1e", gl, per[gl]);
            std::fprintf(stderr, "\n");
        }
    }
    float es = 0.0f;
    for (size_t i = 0; i < h_s.size(); ++i) es = std::max(es, std::fabs(h_s[i] - h_sr[i]));
    std::fprintf(stderr, "  y max abs over all %d rows %.3e (row %d, group %d);  state max abs %.3e\n", ra.T, all_worst,
                 all_row, all_grp, es);
    return err;
}

}  // namespace gdpchunk
}  // namespace fnx::chonk
