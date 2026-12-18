// Union-of-experts MXFP4 MoE for the batched prompt pass (chonk_rows.cu's rows()): one CTA per *distinct* expert in
// a T-row chunk's routing, instead of T calls of moe_fused (chonk_moe_fused.cuh) that read an expert's weights once
// per (row, expert) pair.
//
// At T = 16 the chunk's n_pairs = 160 selections land on ~137.6 of 512 experts (lambda = 0.3125 pairs per expert), so
// the routed expert bytes drop from 160 x 1.671 MB to ~137.6 x 1.671 MB per layer and card -- 14.0 % -- and the 32
// launches a chunk's layer costs today become three. The tile width is the entry count of a *tile* in llama's MMQ
// sense (mmid.cu:243-276, mmq.cuh:995-1008): 1 activation column for ~117 experts, 2 for ~18, 3 for ~1, so a CTA
// computes its expert's 1-4 activation columns (RMAX at a pass, `for (p0 ...)` for the rare wider expert) and never
// merges two experts into one CTA.
//
// The arithmetic is moe_row_packed's, exactly:
//   * a warp takes a whole weight row: lane L owns blocks L, L + 32, ... (so the up row's 24 blocks use lanes 0..23
//     and the down row's 64 blocks take two per lane);
//   * a block's 32 products are 16 __hfma2 fed to four f16 chains in the same eight steps;
//   * the chains are summed in f32 with the same parenthesization, scaled by fmaf(s, mxfp4_scale(blk.e), acc), and
//     the row's partials close with the same five-step __shfl_down tree.
// Only *which* CTA runs which row and how many activations share one weight-block read change, so every output float
// is the fused path's bit for bit (tools/chonk_rows_moe_test.cu checks T = 1, 2, 4, 8, 16 against the T x moe_fused
// loop on real blk.10 experts).
//
// The one bit-exact parallelism axis the plan names is rows per warp (RPW): a warp holds 2-4 whole rows'
// accumulators, each still on the identical 32-lane/1-block mapping, so one loop iteration issues 5 * RPW independent
// block loads instead of 5. It is a template parameter (with RMAX, the activations per weight-block read, and WARPS),
// because it changes nothing in the arithmetic but a lot in the load pipeline.
//
// The histogram (moe_rows_hist_kernel) is one CTA of 256 threads: counts and two block scans in shared memory, the
// device ids read in place, no cudaMemset, no host round trip, no second launch. Its tables are the job grid's
// arguments, so a graph captured at T = 16 stays valid: the expert kernels read n_jobs on the device and exit early
// (`z >= *n_jobs`), exactly as chonk_moe_sort.cuh's two-token kernels do.
//
// Measured (GPU1, blk.10's real MXFP4 experts, the card slice 2048 up rows / 2048 of 4096 down columns, per layer and
// card, min of five blocks, T = 16, 160 pairs on 137 experts; tools/chonk_rows_moe_test.cu):
//
//   stage                                     us/layer/card   bytes/layer/card   GB/s
//   today: 16 x moe_fused (32 launches)               685.5          267.4 MB    390
//   union: hist + up + down (3 launches)              582.0          229.0 MB    393
//     hist 4.8 us, up 320.0 us (358 GB/s), down 258.2 us (443 GB/s)
//   delta                                        -103.5 (-15.1 %)   -38.4 MB (-14.4 %)
//
// (Bit-identical output at T = 1, 2, 4, 8 and 16, so none of the delta is a numerics change. The RPW sweep at T = 16,
// up/down in us: up 1/1/8 327.6, 2/2/8 321.1, 2/4/4 319.9 (chosen), 2/4/8 332.9, 4/2/4 357.0; down 1/2/8 280.3,
// 2/1/8 273.6, 2/2/8 285.2, 2/4/8 260.1, 4/2/8 258.8 (chosen), 4/1/16 313.2. The achieved rate moves little with
// RPW on this box -- the T x moe_fused loop itself reads at 390 GB/s here -- so the union's gain is its bytes.)
//
// Wide chunks (rows() at its 64-row kRowsMax) are where the union pays: the per-row loop already amortizes the
// expert bytes by 1/T, and the union amortizes them by the routing's sharing on top. Same fixture, per layer and
// card, min of five blocks, with the T x moe_fused loop as the reference:
//
//   T    pairs  experts  weight reads (RMAX 2)   loop us   union us   delta
//   16     160      137              141           620.5      582.9    1.06x
//   64     640      362              432          2476.6     1923.9    1.29x
//   128   1280      471              765          4956.6     3504.3    1.41x
//
// Bit-identical to the loop at every one of those widths (tools/chonk_rows_moe_test.cu checks T = 1..128, every
// output float). The reads column is the other half of the cost model: a CTA takes RMAX of its expert's pairs at a
// time, so a tile wider than RMAX reads that expert's weights again -- 1.03x the ideal bytes at T = 16, 1.19x at
// T = 64, 1.62x at T = 128 -- and the union's rate per ideal byte falls accordingly (405, 375 and 365 GB/s of
// actual reads at T = 16, 64 and 128). RMAX 4 takes most of T = 128 back (up 1968.9 us, down 1329.8) but costs
// 8-10 % at T = 16, which is the width a short prompt runs at, so the defaults below stay the T = 16 optimum; a
// caller that knows its chunk is always wide can raise MOE_ROWS_UP_RMAX instead. The down shape's chosen
// RMAX 4 / RPW 2 / WARPS 8 is the best measured point at all three widths (258.9 / 790.1 / 1329.8 us).

#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_mxfp4_pack.cuh"

namespace fnx {
namespace rows_moe {

// The job table's layout inside the caller's int buffer, one array per pair:
//   [0..8)            n_jobs (the device-side grid limit)
//   ent       [n_pairs]  the union's distinct experts, ascending
//   job_n     [n_pairs]  that expert's pair count (= the width of its tile)
//   job_b     [n_pairs]  its group's base in the slot table
//   pair_t    [n_pairs]  slot -> p = t * topk + k (which activation row)
//   pair_slot [n_pairs]  p -> slot (the inverse map the down mix walks)
constexpr int kHistHead = 8;

constexpr size_t hist_ints(int n_pairs) { return (size_t) 5 * (size_t) n_pairs + (size_t) kHistHead; }

// Shared memory the histogram needs: four n_exp tables (counts, group base, job rank, fill cursor) and one warp-sum
// row.
constexpr size_t hist_smem(int n_exp) { return (size_t) (4 * n_exp + 32) * sizeof(int); }

// The buffers one layer's union needs beside the weights: gu is n_pairs * n_ff floats, y is n_pairs * lat floats,
// hist is hist_ints(n_pairs) ints, and tickets is moe_down_blocks(lat)'s count for this header's down shape (the
// existing per-token 16-warp count, since the union's down CTA also covers 16 rows).
constexpr size_t union_gu_floats(int n_ff, int n_pairs) { return (size_t) n_ff * (size_t) n_pairs; }

constexpr size_t union_y_floats(int lat, int n_pairs) { return (size_t) lat * (size_t) n_pairs; }

// ---------------------------------------------------------------- histogram

// Exclusive scan of one block's per-thread value; `wsum` is 32 ints of scratch and *total the block sum. All threads
// of the block must call it.
__device__ __forceinline__ int moe_block_scan_excl(int v, int * __restrict__ wsum, int * __restrict__ total,
                                                   int nthr) {
    int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, x, off);
        if ((threadIdx.x & 31) >= off) x += t;
    }
    const int w = threadIdx.x >> 5;
    const int nw = nthr >> 5;
    if ((threadIdx.x & 31) == 31) wsum[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = (threadIdx.x < nw) ? wsum[threadIdx.x] : 0;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, s, off);
            if ((threadIdx.x & 31) >= off) s += t;
        }
        if (threadIdx.x < nw) wsum[threadIdx.x] = s;
    }
    __syncthreads();
    const int base = (w > 0) ? wsum[w - 1] : 0;
    if (threadIdx.x == 0) *total = wsum[nw - 1];
    __syncthreads();
    return base + x - v;  // the warp's inclusive value less this thread's own
}

// Exclusive scan of `in[0..n)` into `out[0..n)`; out may alias in. One contiguous chunk per thread, so the result is
// position independent and n need not be a multiple of the block.
__device__ __forceinline__ void moe_scan_excl(const int * __restrict__ in, int * __restrict__ out, int n,
                                              int * __restrict__ wsum, int * __restrict__ total, int nthr) {
    const int chunk = (n + nthr - 1) / nthr;
    const int lo = threadIdx.x * chunk;
    const int hi = (lo + chunk < n) ? lo + chunk : n;
    int sum = 0;
    for (int i = lo; i < hi; ++i) sum += in[i];
    int run = moe_block_scan_excl(sum, wsum, total, nthr);
    for (int i = lo; i < hi; ++i) {
        const int v = in[i];
        out[i] = run;
        run += v;
    }
    __syncthreads();
}

// The chunk's routing (ids[p], p = t * topk + k) into the union's job table, on the device. One CTA, no memset, no
// host round trip. The within-group slot order is scheduling dependent and never enters an arithmetic expression: the
// up kernel writes slot-major activations and the down mix walks pairs in k order through pair_slot.
__global__ __launch_bounds__(256) void moe_rows_hist_kernel(const int * __restrict__ ids, int n_pairs, int n_exp,
                                                            int * __restrict__ hist) {
    extern __shared__ int sm[];
    int * const cnt = sm;
    int * const gbase = sm + n_exp;
    int * const rank = sm + 2 * n_exp;
    int * const cur = sm + 3 * n_exp;
    int * const wsum = sm + 4 * n_exp;  // 32
    __shared__ int s_total;

    int * const n_jobs = hist;
    int * const ent = hist + kHistHead;
    int * const job_n = ent + n_pairs;
    int * const job_b = job_n + n_pairs;
    int * const pair_t = job_b + n_pairs;
    int * const pair_slot = pair_t + n_pairs;

    const int nthr = blockDim.x;
    const int t = threadIdx.x;
    for (int e = t; e < n_exp; e += nthr) {
        cnt[e] = 0;
        cur[e] = 0;
    }
    __syncthreads();
    for (int p = t; p < n_pairs; p += nthr) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();

    moe_scan_excl(cnt, gbase, n_exp, wsum, &s_total, nthr);  // gbase: the counts' exclusive prefix
    for (int e = t; e < n_exp; e += nthr) rank[e] = cnt[e] ? 1 : 0;
    __syncthreads();
    moe_scan_excl(rank, rank, n_exp, wsum, &s_total, nthr);  // rank: the distinct experts' exclusive prefix
    if (t == 0) *n_jobs = s_total;
    for (int e = t; e < n_exp; e += nthr) {
        if (cnt[e] == 0) continue;
        const int z = rank[e];
        ent[z] = e;
        job_n[z] = cnt[e];
        job_b[z] = gbase[e];
    }
    __syncthreads();

    for (int p = t; p < n_pairs; p += nthr) {
        const int ex = ids[p];
        const int slot = gbase[ex] + atomicAdd(&cur[ex], 1);
        pair_t[slot] = p;
        pair_slot[p] = slot;
    }
}

// ---------------------------------------------------------------- the row

// One weight block's 32 products against one activation, as moe_row_packed does them: the four f16 chains fed in the
// same eight steps and summed in f32 with the same parenthesization. `w` is the block's 16 decoded half2 words.
__device__ __forceinline__ float moe_rows_block_sum(const __half2 * __restrict__ w,
                                                    const __half2 * __restrict__ xs, int stride, int kb) {
    const __half2 zero = __floats2half2_rn(0.0f, 0.0f);
    __half2 h0 = zero, h1 = zero, h2 = zero, h3 = zero;
    h0 = __hfma2(w[0], xs[0 * stride + kb], h0);  // i = 0: word 0, values 0..3
    h1 = __hfma2(w[1], xs[1 * stride + kb], h1);
    h2 = __hfma2(w[4], xs[2 * stride + kb], h2);  // i = 1: word 1, values 4..7
    h3 = __hfma2(w[5], xs[3 * stride + kb], h3);
    h0 = __hfma2(w[8], xs[4 * stride + kb], h0);  // i = 2: word 2, values 8..11
    h1 = __hfma2(w[9], xs[5 * stride + kb], h1);
    h2 = __hfma2(w[12], xs[6 * stride + kb], h2);  // i = 3: word 3, values 12..15
    h3 = __hfma2(w[13], xs[7 * stride + kb], h3);
    h0 = __hfma2(w[2], xs[8 * stride + kb], h0);  // i = 4: word 0, values 16..19
    h1 = __hfma2(w[3], xs[9 * stride + kb], h1);
    h2 = __hfma2(w[6], xs[10 * stride + kb], h2);  // i = 5: word 1, values 20..23
    h3 = __hfma2(w[7], xs[11 * stride + kb], h3);
    h0 = __hfma2(w[10], xs[12 * stride + kb], h0);  // i = 6: word 2, values 24..27
    h1 = __hfma2(w[11], xs[13 * stride + kb], h1);
    h2 = __hfma2(w[14], xs[14 * stride + kb], h2);  // i = 7: word 3, values 28..31
    h3 = __hfma2(w[15], xs[15 * stride + kb], h3);
    return ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
           ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
}

// Decode one block's 16 half2 words from moe_codes16's five words.
__device__ __forceinline__ void moe_rows_decode(const uint4 & c, __half2 * __restrict__ w) {
    mxfp4p_decode8(c.x, w[0], w[1], w[2], w[3]);
    mxfp4p_decode8(c.y, w[4], w[5], w[6], w[7]);
    mxfp4p_decode8(c.z, w[8], w[9], w[10], w[11]);
    mxfp4p_decode8(c.w, w[12], w[13], w[14], w[15]);
}

// gu[slot * n_ff + row] = sqrelu(clamp(W_up[ent[z]] x)), one CTA per expert z, its pairs RMAX at a time (a weight
// block is decoded once and fed to every activation in the tile), RPW whole rows per warp.
template <int RMAX, int RPW, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_group_up_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ hist, int n_pairs,
        const float * __restrict__ x, int lat, int topk, float * __restrict__ gu, int n_ff,
        int * __restrict__ tickets, int n_tickets) {
    extern __shared__ __half2 xs[];
    const int * n_jobs = hist;
    const int * ent = hist + kHistHead;
    const int * job_n = ent + n_pairs;
    const int * job_b = job_n + n_pairs;
    const int * pair_t = job_b + n_pairs;

    const int z = blockIdx.z;
    if (blockIdx.x == 0 && z == 0) {
        for (int i = threadIdx.x; i < n_tickets; i += blockDim.x) tickets[i] = 0;
    }
    if (z >= *n_jobs) return;

    const int stage = (MXFP4_QK / 2) * ((lat >> 5) + 1);
    const int nb = lat >> 5;
    const int stride = nb + 1;
    const int e = ent[z], np = job_n[z], base = job_b[z];
    const uint8_t * ew = w + (int64_t) e * w_stride;
    const int64_t rowb = (int64_t) nb * (int64_t) sizeof(mxfp4_block);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * (WARPS * RPW) + warp * RPW;

    for (int p0 = 0; p0 < np; p0 += RMAX) {
        const int R = (np - p0 < RMAX) ? np - p0 : RMAX;
        for (int r = 0; r < R; ++r) {
            moe_stage_half2(xs + r * stage, x + (int64_t) (pair_t[base + p0 + r] / topk) * lat, lat);
        }

        float acc[RPW][RMAX];
#pragma unroll
        for (int a = 0; a < RPW; ++a) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) acc[a][r] = 0.0f;
        }

        for (int kb = lane; kb < nb; kb += 32) {
            uint4 c[RPW];
            float sc[RPW];
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                const int row = row0 + a;
                if (row < n_ff) {
                    const uint8_t * blk = ew + (int64_t) row * rowb + (int64_t) kb * sizeof(mxfp4_block);
                    c[a] = moe_codes16(blk + 1);
                    sc[a] = mxfp4_scale(__ldg(blk));
                }
            }
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                if (row0 + a >= n_ff) continue;
                __half2 wv[16];
                moe_rows_decode(c[a], wv);
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    if (r < R) {
                        const float s = moe_rows_block_sum(wv, xs + r * stage, stride, kb);
                        acc[a][r] = fmaf(s, sc[a], acc[a][r]);
                    }
                }
            }
        }

#pragma unroll
        for (int a = 0; a < RPW; ++a) {
            if (row0 + a >= n_ff) continue;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                if (r < R) {
                    float v = acc[a][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0) gu[(size_t) (base + p0 + r) * n_ff + row0 + a] = elem_sqrelu_clamp(v);
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }
}

// y[slot * lat + row] = W_down[ent[z]] gu[slot], one CTA per expert, then the row group's last CTA mixes the chunk's
// pairs into accum[t * accum_stride + rr] in each token's k order -- moe_down_mix_kernel's last-ticket mix with kk
// mapped through pair_slot.
template <int RMAX, int RPW, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_group_down_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ hist, int n_pairs,
        const float * __restrict__ gu, int n_ff, const float * __restrict__ wts, float * __restrict__ y,
        float * __restrict__ accum, int accum_stride, int lat, int n_in, int topk, int n_tok,
        int * __restrict__ tickets) {
    extern __shared__ __half2 xs[];
    const int * n_jobs = hist;
    const int * ent = hist + kHistHead;
    const int * job_n = ent + n_pairs;
    const int * job_b = job_n + n_pairs;
    const int * pair_slot = job_b + n_pairs + n_pairs;

    const int z = blockIdx.z;
    if (z >= *n_jobs) return;

    const int stage = (MXFP4_QK / 2) * ((n_in >> 5) + 1);
    const int nb = n_in >> 5;
    const int stride = nb + 1;
    const int e = ent[z], np = job_n[z], base = job_b[z];
    const uint8_t * ew = w + (int64_t) e * w_stride;
    const int64_t rowb = (int64_t) nb * (int64_t) sizeof(mxfp4_block);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * (WARPS * RPW) + warp * RPW;

    for (int p0 = 0; p0 < np; p0 += RMAX) {
        const int R = (np - p0 < RMAX) ? np - p0 : RMAX;
        for (int r = 0; r < R; ++r) {
            moe_stage_half2(xs + r * stage, gu + (size_t) (base + p0 + r) * n_ff, n_in);
        }

        float acc[RPW][RMAX];
#pragma unroll
        for (int a = 0; a < RPW; ++a) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) acc[a][r] = 0.0f;
        }

        for (int kb = lane; kb < nb; kb += 32) {
            uint4 c[RPW];
            float sc[RPW];
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                const int row = row0 + a;
                if (row < lat) {
                    const uint8_t * blk = ew + (int64_t) row * rowb + (int64_t) kb * sizeof(mxfp4_block);
                    c[a] = moe_codes16(blk + 1);
                    sc[a] = mxfp4_scale(__ldg(blk));
                }
            }
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                if (row0 + a >= lat) continue;
                __half2 wv[16];
                moe_rows_decode(c[a], wv);
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    if (r < R) {
                        const float s = moe_rows_block_sum(wv, xs + r * stage, stride, kb);
                        acc[a][r] = fmaf(s, sc[a], acc[a][r]);
                    }
                }
            }
        }

#pragma unroll
        for (int a = 0; a < RPW; ++a) {
            if (row0 + a >= lat) continue;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                if (r < R) {
                    float v = acc[a][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0) y[(size_t) (base + p0 + r) * lat + row0 + a] = v;
                }
            }
        }
        __syncthreads();  // the next tile restages xs
    }

    // The pairs' rows reach L2 before the ticket moves; the last CTA of a row group reads them all back, the volatile
    // loads bypassing whatever this SM still has cached.
    __shared__ int s_done;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_done = atomicAdd(tickets + blockIdx.x, np) + np;  // this CTA covered np pairs
    }
    __syncthreads();
    if (s_done != n_pairs) return;
    const volatile float * vy = y;
    for (int r = threadIdx.x; r < WARPS * RPW; r += blockDim.x) {
        const int rr = blockIdx.x * (WARPS * RPW) + r;
        if (rr >= lat) continue;
        for (int t = 0; t < n_tok; ++t) {
            float a = 0.0f;
            for (int k = 0; k < topk; ++k) {
                const int p = t * topk + k;
                a = fmaf(vy[(size_t) pair_slot[p] * lat + rr], wts[p], a);
            }
            accum[(size_t) t * accum_stride + rr] = a;
        }
    }
}

// ---------------------------------------------------------------- launchers

// One launch's worth of the union's up pass; the grid is provisioned to n_pairs jobs and gated on the device's
// n_jobs, so no kernel argument depends on the routing.
template <int RMAX, int RPW, int WARPS>
inline void moe_group_up_t(const void * up_w, int64_t up_stride, const int * hist, const float * x, int lat,
                           int topk, float * gu, int n_ff, int n_pairs, int * tickets, int n_tickets,
                           cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_pairs <= 0 || topk <= 0) return;
    if ((lat % MXFP4_QK) != 0 || (n_ff % MXFP4_QK) != 0) return;
    if (up_w == nullptr || hist == nullptr || x == nullptr || gu == nullptr || tickets == nullptr) return;
    const int per = WARPS * RPW;
    moe_group_up_kernel<RMAX, RPW, WARPS>
            <<<dim3((n_ff + per - 1) / per, 1, n_pairs), 32 * WARPS,
               (size_t) RMAX * mxfp4_half2_smem(lat), stream>>>(static_cast<const uint8_t *>(up_w), up_stride, hist,
                                                                n_pairs, x, lat, topk, gu, n_ff, tickets, n_tickets);
}

template <int RMAX, int RPW, int WARPS>
inline void moe_group_down_t(const void * down_w, int64_t down_stride, const int * hist, const float * gu, int n_ff,
                             const float * wts, float * y, float * accum, int accum_stride, int lat, int n_in,
                             int topk, int n_tok, int n_pairs, int * tickets, cudaStream_t stream = nullptr) {
    if (n_in <= 0 || lat <= 0 || n_pairs <= 0 || topk <= 0 || n_tok <= 0) return;
    if ((n_in % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) return;
    if (down_w == nullptr || hist == nullptr || gu == nullptr || wts == nullptr || y == nullptr ||
        accum == nullptr || tickets == nullptr) {
        return;
    }
    const int per = WARPS * RPW;
    moe_group_down_kernel<RMAX, RPW, WARPS>
            <<<dim3((lat + per - 1) / per, 1, n_pairs), 32 * WARPS,
               (size_t) RMAX * mxfp4_half2_smem(n_in), stream>>>(
                    static_cast<const uint8_t *>(down_w), down_stride, hist, n_pairs, gu, n_ff, wts, y, accum,
                    accum_stride, lat, n_in, topk, n_tok, tickets);
}

inline void moe_rows_hist(const int * ids, int n_pairs, int n_exp, int * hist, cudaStream_t stream = nullptr) {
    if (n_pairs <= 0 || n_exp <= 0 || ids == nullptr || hist == nullptr) return;
    moe_rows_hist_kernel<<<1, 256, hist_smem(n_exp), stream>>>(ids, n_pairs, n_exp, hist);
}

// A CTA's rows for the down shape (also the ticket count the up launch zeroes); the union's down CTA covers
// WARPS * RPW rows, which is the fused path's 16 at the defaults below.
constexpr int MOE_ROWS_UP_RMAX = 2;
constexpr int MOE_ROWS_UP_RPW = 4;
constexpr int MOE_ROWS_UP_WARPS = 4;
constexpr int MOE_ROWS_DOWN_RMAX = 4;
constexpr int MOE_ROWS_DOWN_RPW = 2;
constexpr int MOE_ROWS_DOWN_WARPS = 8;

constexpr int moe_rows_down_blocks(int lat) {
    return (lat + MOE_ROWS_DOWN_WARPS * MOE_ROWS_DOWN_RPW - 1) / (MOE_ROWS_DOWN_WARPS * MOE_ROWS_DOWN_RPW);
}

// The whole union pass: histogram, up, down. The caller's buffers are hist_ints(n_pairs) ints, n_pairs * n_ff floats
// of gu (n_pairs = n_tok * topk) and n_pairs * lat floats of y; the up launch zeroes the down shape's tickets.
// Returns false when the shape is outside this path (the caller runs its per-row fused loop instead).
inline bool moe_rows_union(int n_exp, const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                           int n_ff, int lat, const int * ids, const float * wts, int topk, int n_tok,
                           const float * x, float * gu, float * y, int * hist, int * tickets, float * accum,
                           int accum_stride, cudaStream_t stream = nullptr) {
    const int n_pairs = n_tok * topk;
    if (n_exp <= 0 || n_exp > 1024 || n_tok <= 0 || topk <= 0 || n_pairs > 65535) return false;
    if (n_ff <= 0 || lat <= 0 || (n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) return false;
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr || gu == nullptr ||
        y == nullptr || hist == nullptr || tickets == nullptr || accum == nullptr) {
        return false;
    }
    moe_rows_hist(ids, n_pairs, n_exp, hist, stream);
    moe_group_up_t<MOE_ROWS_UP_RMAX, MOE_ROWS_UP_RPW, MOE_ROWS_UP_WARPS>(up_w, up_stride, hist, x, lat, topk, gu, n_ff,
                                                                        n_pairs, tickets,
                                                                        moe_rows_down_blocks(lat), stream);
    moe_group_down_t<MOE_ROWS_DOWN_RMAX, MOE_ROWS_DOWN_RPW, MOE_ROWS_DOWN_WARPS>(
            down_w, down_stride, hist, gu, n_ff, wts, y, accum, accum_stride, lat, n_ff, topk, n_tok, n_pairs,
            tickets, stream);
    return true;
}

}  // namespace rows_moe
}  // namespace fnx
