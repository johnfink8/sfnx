// Expert-ordered MoE decode: the fused path's work (chonk_moe_fused.cuh) with the expert id as the grid's z order,
// plus a two-token form that merges the pair's expert lists.
//
//   moe_sorted   sort the ten ids ascending on the device, then run the fused up kernel with the sorted ids (so z
//                ascends through the weights' addresses) and a down kernel whose final mix adds the experts in the
//                router's slot order, which keeps the output bit for bit the fused path's.
//   moe_batch2   two tokens in flight: their twenty pairs are rank-sorted together and equal ids are merged into one
//                z block, so a shared expert's weight rows are read once and applied to both tokens' activations.
//                Each token's mix still adds its ten experts in slot order, again bit for bit the fused path's.
//
// For one token the ten experts are distinct, so ordering can only change the address pattern, never merge a read;
// with two tokens the merged list removes the duplicated experts' reads outright. Both forms need the same scratch as
// the fused path (gu, y, tickets) plus the small id tables; a call still copies nothing to the host.
//
// The row arithmetic is moe_row_packed's (four f16 chains, f32 block scale, warp shuffle); the two-token row
// (moe_half2_row2) reads each weight block once and feeds both tokens' chains from it, so its per-token sums are the
// one-token kernel's exactly.
//
// Measured (GPU0, ten real blk.10 experts out of 64, min of nine blocks, tools/chonk_moe_sort_test.cu):
//
//   card slice 2048/2048, one token           fused 62.5 us      sorted 65.6 us (+4.9%, the sort kernel)
//   card slice, two tokens, two streams       fused 103.0 us     sorted 120.6 us    batch2 136.3 -> 102.3 us
//   whole expert 4096/4096, one token         fused 109.3 us     sorted 112.2 us (+2.6%)
//   whole expert, two tokens, two streams     fused 189.3 us     sorted 203.4 us    batch2 228.9 -> 171.9 us
//
// (batch2's pair of numbers are the 0 and 10 shared experts of 10; at 1, 2 and 4 shared it lands between them.) The
// sorted grid buys nothing: even when both tokens pick the same ten experts, so both streams walk the same weight
// addresses in the same order and the second should hit L2, it is 19% slower than the router-order pair. These shapes
// are latency-bound (255-306 GB/s of the card's 900), so the merged list's saved bytes only turn into time at full
// overlap, which a router does not produce: at the realistic 1-2 of 10 it loses 13-22%.

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_mxfp4.cuh"

namespace fnx {

// Top-k the router can hand this path; the merge kernel's tables are sized for two tokens.
constexpr int MOE_SORT_MAX_EXP = 16;

// s_ids[rank] = ids[slot] with ids ascending, pos[slot] = rank. One element per lane; the ids of one token are
// distinct, so the rank is a permutation.
__global__ void moe_sort_ids_kernel(const int * __restrict__ ids, int n, int * __restrict__ s_ids,
                                    int * __restrict__ pos) {
    const int i = threadIdx.x;
    if (i >= n) {
        return;
    }
    const int v = ids[i];
    int r = 0;
    for (int j = 0; j < n; ++j) {
        const int u = ids[j];
        if (u < v || (u == v && j < i)) {
            ++r;
        }
    }
    s_ids[r] = v;
    pos[i] = r;
}

// The two tokens' pairs merged into one ascending-id list of distinct experts: e_ids[e] is the expert, e_k0[e] its slot
// in token 0's router output (-1 if token 0 did not choose it), e_k1[e] the same for token 1. Both tokens' ids are
// distinct within a token, so a group holds at most two pairs. One thread, twenty elements.
__global__ void moe_merge2_kernel(const int * __restrict__ ids, int n_exp, int * __restrict__ e_ids,
                                  int * __restrict__ e_k0, int * __restrict__ e_k1, int * __restrict__ n_ent) {
    if (threadIdx.x != 0) {
        return;
    }
    int id[2 * MOE_SORT_MAX_EXP], tk[2 * MOE_SORT_MAX_EXP], kk[2 * MOE_SORT_MAX_EXP];
    const int n = 2 * n_exp;
    for (int t = 0; t < 2; ++t) {
        for (int k = 0; k < n_exp; ++k) {
            const int i = t * n_exp + k;
            id[i] = ids[i];
            tk[i] = t;
            kk[i] = k;
        }
    }
    for (int i = 1; i < n; ++i) {  // insertion sort, stable, so equal ids stay token 0 then token 1
        const int vi = id[i], vt = tk[i], vk = kk[i];
        int j = i - 1;
        while (j >= 0 && id[j] > vi) {
            id[j + 1] = id[j];
            tk[j + 1] = tk[j];
            kk[j + 1] = kk[j];
            --j;
        }
        id[j + 1] = vi;
        tk[j + 1] = vt;
        kk[j + 1] = vk;
    }
    int e = 0;
    for (int i = 0; i < n;) {
        int j = i;
        int a = -1, b = -1;
        while (j < n && id[j] == id[i]) {
            if (tk[j] == 0) {
                a = kk[j];
            } else {
                b = kk[j];
            }
            ++j;
        }
        e_ids[e] = id[i];
        e_k0[e] = a;
        e_k1[e] = b;
        ++e;
        i = j;
    }
    *n_ent = e;
}

// The fused down kernel with the y rows keyed by sorted rank: the final mix still walks the router's slots in order
// and reads y[pos[slot]], so the sum is the fused path's bit for bit.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_down_mix_sorted_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ s_ids,
        const float * __restrict__ gu, int gu_n, const float * __restrict__ wts, const int * __restrict__ pos,
        float * __restrict__ y, float * __restrict__ accum, int n_out, int n_in, int n_exp,
        int * __restrict__ tickets) {
    extern __shared__ __half2 xs[];
    const int k = blockIdx.z;
    moe_stage_half2(xs, gu + (size_t) k * gu_n, n_in);

    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    if (row < n_out) {
        const uint8_t * row_w =
                w + (size_t) s_ids[k] * (size_t) w_stride + (size_t) row * nb * sizeof(mxfp4_block);
        const float acc = moe_row_packed(row_w, xs, nb, lane);
        if (lane == 0) {
            y[(size_t) k * n_out + row] = acc;
        }
    }

    __shared__ int s_done;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_done = atomicAdd(tickets + blockIdx.x, 1) + 1;
    }
    __syncthreads();
    if (s_done != n_exp) {
        return;
    }
    const volatile float * vy = y;
    for (int r = threadIdx.x; r < WARPS; r += blockDim.x) {
        const int rr = blockIdx.x * WARPS + r;
        if (rr >= n_out) {
            continue;
        }
        float a = 0.0f;
        for (int kk = 0; kk < n_exp; ++kk) {
            a = fmaf(vy[(size_t) pos[kk] * n_out + rr], wts[kk], a);
        }
        accum[rr] = a;
    }
}

// The staged activation as half2: MXFP4_QK / 2 half2 per block over nb + 1 columns (mxfp4_half2_smem in half2s).
__host__ __device__ __forceinline__ int moe_stage_half2s(int n_in) {
    return (MXFP4_QK / 2) * ((n_in >> 5) + 1);
}

// One weight block, two staged activations: b is read once and both tokens' four f16 chains are fed from it. The
// per-token sum is moe_row_packed's (same block order, same chain assignment, same scale fma and warp reduce).
__device__ __forceinline__ void moe_half2_row2(const mxfp4_block * __restrict__ row_w,
                                               const __half2 * __restrict__ xs0, const __half2 * __restrict__ xs1,
                                               int nb, int lane, float & out0, float & out1) {
    const int stride = nb + 1;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const mxfp4_block b = row_w[kb];
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
        __half2 g0 = h0, g1 = h0, g2 = h0, g3 = h0;
#pragma unroll
        for (int i = 0; i < MXFP4_QK / 4; ++i) {
            const int q = i & 3;
            const int sh = (i & 4) ? 4 : 0;
            const unsigned n0 = b.qs[4 * q + 0] >> sh, n1 = b.qs[4 * q + 1] >> sh;
            const unsigned n2 = b.qs[4 * q + 2] >> sh, n3 = b.qs[4 * q + 3] >> sh;
            const __half2 w0 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n0)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n1)));
            const __half2 w1 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n2)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n3)));
            const __half2 xa0 = xs0[(2 * i) * stride + kb];
            const __half2 xv0 = xs0[(2 * i + 1) * stride + kb];
            const __half2 xa1 = xs1[(2 * i) * stride + kb];
            const __half2 xv1 = xs1[(2 * i + 1) * stride + kb];
            if ((i & 1) == 0) {
                h0 = __hfma2(w0, xa0, h0);
                h1 = __hfma2(w1, xv0, h1);
                g0 = __hfma2(w0, xa1, g0);
                g1 = __hfma2(w1, xv1, g1);
            } else {
                h2 = __hfma2(w0, xa0, h2);
                h3 = __hfma2(w1, xv0, h3);
                g2 = __hfma2(w0, xa1, g2);
                g3 = __hfma2(w1, xv1, g3);
            }
        }
        const float s0 = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                         ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
        const float s1 = ((__low2float(g0) + __high2float(g0)) + (__low2float(g1) + __high2float(g1))) +
                         ((__low2float(g2) + __high2float(g2)) + (__low2float(g3) + __high2float(g3)));
        const float sc = mxfp4_scale(b.e);
        acc0 = fmaf(s0, sc, acc0);
        acc1 = fmaf(s1, sc, acc1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    out0 = acc0;
    out1 = acc1;
}

// gu[(k0 + (token 1 ? n_exp : 0)) * n_out + row] = sqrelu(clamp(W_up[e_ids[e]] x[token])) for each token a merged
// entry covers; the pair's two weight-block dots share one read of the block.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_up_act_b2_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ e_ids,
        const int * __restrict__ e_k0, const int * __restrict__ e_k1, const int * __restrict__ n_ent,
        const float * __restrict__ x, int lat, float * __restrict__ gu, int n_out, int n_in, int n_exp,
        int * __restrict__ tickets, int n_tickets) {
    extern __shared__ __half2 xs[];
    const int stage = moe_stage_half2s(n_in);
    if (blockIdx.x == 0 && blockIdx.z == 0) {
        for (int i = threadIdx.x; i < n_tickets; i += blockDim.x) tickets[i] = 0;
    }
    const int e = blockIdx.z;
    if (e >= *n_ent) {
        return;
    }
    const int k0 = e_k0[e], k1 = e_k1[e];
    const int pt = k0 >= 0 ? 0 : 1;            // the token staged in xs
    const int kp = k0 >= 0 ? k0 : k1;
    const int ko = pt == 0 ? k1 : k0;          // the second token, -1 when only one chose this expert
    moe_stage_half2(xs, x + (size_t) pt * lat, n_in);
    if (ko >= 0) {
        moe_stage_half2(xs + stage, x + (size_t) (1 - pt) * lat, n_in);
    }

    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const mxfp4_block * row_w =
            (const mxfp4_block *) (w + (size_t) e_ids[e] * (size_t) w_stride) + (size_t) row * nb;
    if (ko < 0) {
        const float a = moe_row_packed((const uint8_t *) row_w, xs, nb, lane);
        if (lane == 0) {
            gu[(size_t) (pt * n_exp + kp) * n_out + row] = elem_sqrelu_clamp(a);
        }
    } else {
        float a, b;
        moe_half2_row2(row_w, xs, xs + stage, nb, lane, a, b);
        if (lane == 0) {
            gu[(size_t) (pt * n_exp + kp) * n_out + row] = elem_sqrelu_clamp(a);
            gu[(size_t) ((1 - pt) * n_exp + ko) * n_out + row] = elem_sqrelu_clamp(b);
        }
    }
}

// The merged down pass: each entry reads its weight row group once and dots both tokens' activations with it; the
// per-token ticket that closes a row group sums that token's ten experts in slot order.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_down_mix_b2_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ e_ids,
        const int * __restrict__ e_k0, const int * __restrict__ e_k1, const int * __restrict__ n_ent,
        const float * __restrict__ gu, int gu_n, const float * __restrict__ wts, float * __restrict__ y,
        float * __restrict__ accum, int n_out, int n_in, int n_exp, int * __restrict__ tickets) {
    const int e = blockIdx.z;
    if (e >= *n_ent) {
        return;
    }
    extern __shared__ __half2 xs[];
    const int stage = moe_stage_half2s(n_in);
    const int k0 = e_k0[e], k1 = e_k1[e];
    const int pt = k0 >= 0 ? 0 : 1;
    const int kp = k0 >= 0 ? k0 : k1;
    const int ko = pt == 0 ? k1 : k0;
    moe_stage_half2(xs, gu + (size_t) (pt * n_exp + kp) * gu_n, n_in);
    if (ko >= 0) {
        moe_stage_half2(xs + stage, gu + (size_t) ((1 - pt) * n_exp + ko) * gu_n, n_in);
    }

    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    if (row < n_out) {
        const mxfp4_block * row_w =
                (const mxfp4_block *) (w + (size_t) e_ids[e] * (size_t) w_stride) + (size_t) row * nb;
        if (ko < 0) {
            const float a = moe_row_packed((const uint8_t *) row_w, xs, nb, lane);
            if (lane == 0) {
                y[(size_t) (pt * n_exp + kp) * n_out + row] = a;
            }
        } else {
            float a, b;
            moe_half2_row2(row_w, xs, xs + stage, nb, lane, a, b);
            if (lane == 0) {
                y[(size_t) (pt * n_exp + kp) * n_out + row] = a;
                y[(size_t) ((1 - pt) * n_exp + ko) * n_out + row] = b;
            }
        }
    }

    __shared__ int s_done0, s_done1;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_done0 = k0 >= 0 ? atomicAdd(tickets + blockIdx.x, 1) + 1 : 0;
        s_done1 = k1 >= 0 ? atomicAdd(tickets + gridDim.x + blockIdx.x, 1) + 1 : 0;
    }
    __syncthreads();
    const volatile float * vy = y;
    for (int t = 0; t < 2; ++t) {
        const int done = t == 0 ? s_done0 : s_done1;
        if (done != n_exp) {
            continue;
        }
        const volatile float * yt = vy + (size_t) t * n_exp * n_out;
        const float * wt = wts + (size_t) t * n_exp;
        float * at = accum + (size_t) t * n_out;
        for (int r = threadIdx.x; r < WARPS; r += blockDim.x) {
            const int rr = blockIdx.x * WARPS + r;
            if (rr >= n_out) {
                continue;
            }
            float a = 0.0f;
            for (int kk = 0; kk < n_exp; ++kk) {
                a = fmaf(yt[(size_t) kk * n_out + rr], wt[kk], a);
            }
            at[rr] = a;
        }
    }
}

// What a sorted call needs beside the fused scratch (gu n_exp * n_ff floats, y n_exp * lat floats, tickets
// moe_down_blocks(lat) ints): one id table per token.
struct MoeSortScratch {
    int * s_ids = nullptr;
    int * pos = nullptr;
};

// The two-token call's entry tables, 2 * n_exp ints each plus n_ent; its fused scratch must be sized for two tokens:
// gu 2 * n_exp * n_ff floats, y 2 * n_exp * lat floats, tickets 2 * moe_down_blocks(lat) ints.
struct MoeBatch2Scratch {
    int * e_ids = nullptr;
    int * e_k0 = nullptr;
    int * e_k1 = nullptr;
    int * n_ent = nullptr;
};

// accum[lat] = sum_slot wts[slot] * W_down[ids[slot]] sqrelu(clamp(W_up[ids[slot]] x)), with the grid's experts in
// ascending id order. s.gu, s.y and s.tickets are the fused call's scratch.
inline void moe_sorted(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                       int n_ff, int lat, const int * ids, const float * wts, int n_exp, const float * x,
                       float * accum, const MoeFusedScratch & f, const MoeSortScratch & s,
                       cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_exp <= 0 || n_exp > MOE_SORT_MAX_EXP || (n_ff % MXFP4_QK) != 0 ||
        (lat % MXFP4_QK) != 0) {
        return;
    }
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr ||
        accum == nullptr || f.gu == nullptr || f.y == nullptr || f.tickets == nullptr || s.s_ids == nullptr ||
        s.pos == nullptr) {
        return;
    }
    moe_sort_ids_kernel<<<1, 32, 0, stream>>>(ids, n_exp, s.s_ids, s.pos);
    moe_up_act_kernel<MOE_FUSED_UP_WARPS>
            <<<dim3(moe_up_blocks(n_ff), 1, n_exp), 32 * MOE_FUSED_UP_WARPS, mxfp4_half2_smem(lat), stream>>>(
                    (const uint8_t *) up_w, up_stride, s.s_ids, x, f.gu, n_ff, lat, f.tickets,
                    moe_down_blocks(lat));
    moe_down_mix_sorted_kernel<MOE_FUSED_DOWN_WARPS>
            <<<dim3(moe_down_blocks(lat), 1, n_exp), 32 * MOE_FUSED_DOWN_WARPS, mxfp4_half2_smem(n_ff), stream>>>(
                    (const uint8_t *) down_w, down_stride, s.s_ids, f.gu, n_ff, wts, s.pos, f.y, accum, lat, n_ff,
                    n_exp, f.tickets);
}

// accum[t * lat] for both tokens at once, from ids and wts laid out [2][n_exp] and x [2][lat]. The merged list's
// distinct experts are the grid's z; equal ids across the pair share their weight reads. s.e_* tables are
// 2 * n_exp ints and s.n_ent one int on the device.
inline void moe_batch2(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                       int n_ff, int lat, const int * ids, const float * wts, int n_exp, const float * x,
                       float * accum, const MoeFusedScratch & f, const MoeBatch2Scratch & s,
                       cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_exp <= 0 || n_exp > MOE_SORT_MAX_EXP || (n_ff % MXFP4_QK) != 0 ||
        (lat % MXFP4_QK) != 0) {
        return;
    }
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr ||
        accum == nullptr || f.gu == nullptr || f.y == nullptr || f.tickets == nullptr || s.e_ids == nullptr ||
        s.e_k0 == nullptr || s.e_k1 == nullptr || s.n_ent == nullptr) {
        return;
    }
    moe_merge2_kernel<<<1, 32, 0, stream>>>(ids, n_exp, s.e_ids, s.e_k0, s.e_k1, s.n_ent);
    moe_up_act_b2_kernel<MOE_FUSED_UP_WARPS>
            <<<dim3(moe_up_blocks(n_ff), 1, 2 * n_exp), 32 * MOE_FUSED_UP_WARPS, 2 * mxfp4_half2_smem(lat),
               stream>>>((const uint8_t *) up_w, up_stride, s.e_ids, s.e_k0, s.e_k1, s.n_ent, x, lat, f.gu, n_ff,
                         lat, n_exp, f.tickets, 2 * moe_down_blocks(lat));
    moe_down_mix_b2_kernel<MOE_FUSED_DOWN_WARPS>
            <<<dim3(moe_down_blocks(lat), 1, 2 * n_exp), 32 * MOE_FUSED_DOWN_WARPS, 2 * mxfp4_half2_smem(n_ff),
               stream>>>((const uint8_t *) down_w, down_stride, s.e_ids, s.e_k0, s.e_k1, s.n_ent, f.gu, n_ff, wts,
                         f.y, accum, lat, n_ff, n_exp, f.tickets);
}

}  // namespace fnx
