// One MoE layer's routed experts in two launches, the router's ids and weights read on the device.
//
// The loop this replaces (chonk_forward.cu's moe_part1) copies the ten ids to the host and then, per expert, launches
// an up matvec, a squared-relu, a down matvec and an axpy: one blocking 40-byte D2H, one memset and 40 kernels for
// each layer and card, 28 layers a token. Here the same work is two kernels and no host round trip:
//
//   launch 1  moe_up_act_kernel     grid (blocks(n_ff), 1, n_exp)    gu[k] = sqrelu(clamp(W_up[ids[k]] x))
//   launch 2  moe_down_mix_kernel   grid (blocks(lat), 1, n_exp)     accum  = sum_k wts[k] * W_down[ids[k]] gu[k]
//
// The row arithmetic is mxfp4_matvec_half2_kernel's (chonk_mxfp4.cuh, the fastest of this model's expert paths): the
// activation staged once per block as transposed half2, a warp's lane taking every 32nd block of its row, four half2
// accumulators per block so the four f16 chains stay independent, the block scale in f32 and a warp shuffle reduce.
// It is copied rather than called because that kernel is one launch per matrix; the values are bit for bit its own,
// so this path is exact against the loop it replaces rather than merely close (the test checks the two agree).
//
// Launch 2's weighted add is the reference's order: the axpy loop adds expert k with fmaf(y_k, wts[k], accum) for k
// ascending, so the block that finishes an output row group last sums the ten experts' rows in that same order. The
// last-block ticket is a per-row-group counter the up kernel zeroes, so a call needs no memset, no D2H and no second
// round of launches.
//
// The splits the forward uses are the plan's: a card holds a row range of every expert's up matrix (n_ff rows of 768)
// and a compacted column range of every expert's down matrix (n_ff of 4096 columns, rows contiguous), i.e. the up
// rows and the down columns both number n_ff and an expert's block is w + ids[k] * stride.

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_mxfp4.cuh"

namespace fnx {

// One warp per row, WARPS rows per block, on ten real blk.10 experts and the two shapes (a card's 2048/2048 slice and
// the whole 4096/4096 expert), GPU0, min of five blocks each (tools/chonk_moe_fused_test.cu -sweep):
//
//   warps/block    4       8      16      32
//   up  2048    32.3    33.3    34.6    42.4 us      up  4096    59.2    60.8    63.1    79.5 us
//   down 2048   31.1    28.4    31.0    32.4 us      down 4096   52.7    48.5    50.1    50.8 us
//
// The up matvec's rows are 24 blocks wide, so its blocks want to be small and numerous (5120 blocks at 4 warps); the
// down matvec's are 64 wide and stage 8 KB per block, and 8 warps brings each block's rows up to that stage's cost.
constexpr int MOE_FUSED_UP_WARPS = 4;
constexpr int MOE_FUSED_DOWN_WARPS = 8;

// A block's staged activation as half2: xs[p * (nb + 1) + kb] for half2 p of block kb, the odd stride putting lanes on
// distinct banks. The same bytes mxfp4_matvec_half2_kernel stages, from a float4 read of x (16-byte aligned, n_in a
// multiple of 4).
__device__ __forceinline__ void moe_stage_half2(__half2 * xs, const float * __restrict__ x, int n_in) {
    const int stride = (n_in >> 5) + 1;
    const int n4 = n_in >> 2;
    const float4 * x4 = (const float4 *) x;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        const int kb = i >> 3;      // 8 float4 per 32-value block
        const int p = 2 * (i & 7);  // half2 p holds elements 2p, 2p + 1
        xs[p * stride + kb] = __floats2half2_rn(v.x, v.y);
        xs[(p + 1) * stride + kb] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
}

// One row of an MXFP4 matrix times the staged activation; the sum is the row's dot product on lane 0 (a warp takes a
// row), the value mxfp4_matvec_half2_kernel writes.
__device__ __forceinline__ float moe_half2_row(const mxfp4_block * __restrict__ row_w,
                                               const __half2 * __restrict__ xs, int nb, int lane) {
    const int stride = nb + 1;
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const mxfp4_block b = row_w[kb];
        __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0, h2 = h0, h3 = h0;
#pragma unroll
        for (int i = 0; i < MXFP4_QK / 4; ++i) {
            // 4 nibble bytes per step: bytes 4q..4q+3 hold values 4q..4q+3 in their low nibbles for i < 4 and values
            // 16+4q..16+4q+3 in their high nibbles for i >= 4, lining up with the staged half2 pair (2i, 2i + 1).
            const int q = i & 3;
            const int sh = (i & 4) ? 4 : 0;
            const unsigned n0 = b.qs[4 * q + 0] >> sh, n1 = b.qs[4 * q + 1] >> sh;
            const unsigned n2 = b.qs[4 * q + 2] >> sh, n3 = b.qs[4 * q + 3] >> sh;
            const __half2 w0 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n0)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n1)));
            const __half2 w1 = __halves2half2(__ushort_as_half(mxfp4_e2m1_half_bits(n2)),
                                              __ushort_as_half(mxfp4_e2m1_half_bits(n3)));
            const __half2 xa = xs[(2 * i) * stride + kb];
            const __half2 xv = xs[(2 * i + 1) * stride + kb];
            if ((i & 1) == 0) {  // two accumulator pairs, so the four f16 chains stay independent
                h0 = __hfma2(w0, xa, h0);
                h1 = __hfma2(w1, xv, h1);
            } else {
                h2 = __hfma2(w0, xa, h2);
                h3 = __hfma2(w1, xv, h3);
            }
        }
        const float s = ((__low2float(h0) + __high2float(h0)) + (__low2float(h1) + __high2float(h1))) +
                        ((__low2float(h2) + __high2float(h2)) + (__low2float(h3) + __high2float(h3)));
        acc = fmaf(s, mxfp4_scale(b.e), acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return acc;
}

// gu[k * n_out + row] = sqrelu(clamp(W_up[ids[k]] x)) for every up row of every selected expert. Activations are the
// shared latent, staged once per block. Block (0, 0, 0) also zeroes the down launch's tickets, which run after.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_up_act_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ ids,
        const float * __restrict__ x, float * __restrict__ gu, int n_out, int n_in,
        int * __restrict__ tickets, int n_tickets) {
    extern __shared__ __half2 xs[];
    if (blockIdx.x == 0 && blockIdx.z == 0) {
        for (int i = threadIdx.x; i < n_tickets; i += blockDim.x) tickets[i] = 0;
    }
    moe_stage_half2(xs, x, n_in);

    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const mxfp4_block * row_w =
            (const mxfp4_block *) (w + (size_t) ids[blockIdx.z] * (size_t) w_stride) + (size_t) row * nb;
    const float acc = moe_half2_row(row_w, xs, nb, lane);
    if (lane == 0) {
        gu[(size_t) blockIdx.z * n_out + row] = elem_sqrelu_clamp(acc);
    }
}

// y[k * n_out + row] = W_down[ids[k]] gu[k]; the block that finishes an output row group last adds the ten experts'
// rows with their weights, in id order, into accum.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void moe_down_mix_kernel(
        const uint8_t * __restrict__ w, int64_t w_stride, const int * __restrict__ ids,
        const float * __restrict__ gu, int gu_n, const float * __restrict__ wts,
        float * __restrict__ y, float * __restrict__ accum, int n_out, int n_in, int n_exp,
        int * __restrict__ tickets) {
    extern __shared__ __half2 xs[];
    const int k = blockIdx.z;
    moe_stage_half2(xs, gu + (size_t) k * gu_n, n_in);

    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    if (row < n_out) {
        const mxfp4_block * row_w =
                (const mxfp4_block *) (w + (size_t) ids[k] * (size_t) w_stride) + (size_t) row * nb;
        const float acc = moe_half2_row(row_w, xs, nb, lane);
        if (lane == 0) {
            y[(size_t) k * n_out + row] = acc;
        }
    }

    // The experts' rows reach L2 before the ticket moves; the last block of a row group reads them all back, the
    // volatile loads bypassing whatever this SM still has cached.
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
            a = fmaf(vy[(size_t) kk * n_out + rr], wts[kk], a);
        }
        accum[rr] = a;
    }
}

// What one call needs beside the weights: the ten experts' activations, their down rows, and one ticket per down row
// group. gu is n_exp * n_ff floats, y is n_exp * lat floats, tickets moe_down_blocks(lat) ints (the up kernel zeroes
// them on every call).
struct MoeFusedScratch {
    float * gu = nullptr;
    float * y = nullptr;
    int * tickets = nullptr;
};

// One warp per row, so a block of 32 * WARPS threads takes WARPS rows.
constexpr int moe_up_blocks(int n_ff) {
    return (n_ff + MOE_FUSED_UP_WARPS - 1) / MOE_FUSED_UP_WARPS;
}

constexpr int moe_down_blocks(int lat) {
    return (lat + MOE_FUSED_DOWN_WARPS - 1) / MOE_FUSED_DOWN_WARPS;
}

constexpr size_t moe_fused_gu_floats(int n_ff, int n_exp) { return (size_t) n_ff * (size_t) n_exp; }

constexpr size_t moe_fused_y_floats(int lat, int n_exp) { return (size_t) lat * (size_t) n_exp; }

// accum[lat] = sum_k wts[k] * W_down[ids[k]] sqrelu(clamp(W_up[ids[k]] x)), two launches. x is the latent, n_ff the
// card's expert width (up rows = down columns), lat the latent width (up columns = down rows). ids and wts are device
// arrays of n_exp; nothing is copied to the host. A no-op on a shape this path cannot take (n_ff or lat not a
// multiple of 32, or a null buffer), as the single-expert kernels are.
inline void moe_fused(const void * up_w, int64_t up_stride, const void * down_w, int64_t down_stride,
                      int n_ff, int lat, const int * ids, const float * wts, int n_exp, const float * x,
                      float * accum, const MoeFusedScratch & s, cudaStream_t stream = nullptr) {
    if (n_ff <= 0 || lat <= 0 || n_exp <= 0 || (n_ff % MXFP4_QK) != 0 || (lat % MXFP4_QK) != 0) {
        return;
    }
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr ||
        accum == nullptr || s.gu == nullptr || s.y == nullptr || s.tickets == nullptr) {
        return;
    }
    moe_up_act_kernel<MOE_FUSED_UP_WARPS>
            <<<dim3(moe_up_blocks(n_ff), 1, n_exp), 32 * MOE_FUSED_UP_WARPS, mxfp4_half2_smem(lat), stream>>>(
                    (const uint8_t *) up_w, up_stride, ids, x, s.gu, n_ff, lat, s.tickets, moe_down_blocks(lat));
    moe_down_mix_kernel<MOE_FUSED_DOWN_WARPS>
            <<<dim3(moe_down_blocks(lat), 1, n_exp), 32 * MOE_FUSED_DOWN_WARPS, mxfp4_half2_smem(n_ff), stream>>>(
                    (const uint8_t *) down_w, down_stride, ids, s.gu, n_ff, wts, s.y, accum, lat, n_ff, n_exp,
                    s.tickets);
}

}  // namespace fnx
