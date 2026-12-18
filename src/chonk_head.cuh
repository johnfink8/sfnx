// The vocabulary head's GEMV: y = output.weight[rows] * x for the vocabulary rows one card holds (the head split
// follows the plan's run_lo, so each card has 262144 / ncard consecutive rows), Q8_0 weights against Q8_1
// activations. The head is 855.6 MB of weights per token over two cards (15% of the token's bytes), 428 MB per
// card: the kernel's job is to read those bytes once, at streaming speed.
//
// One warp takes HEAD_ROWS consecutive rows and every lane takes every 32nd block of each row, as in
// q8_0_matvec_dp4a, but the loop carries HEAD_ROWS independent dp4a chains and the activation block is read once
// per (warp, block) instead of once per row. The block layout forces the weight loads: a q8_0 block is 34 bytes,
// so qs sits at offset 4k + 2 and neither 32-bit nor wider loads are aligned (the GPU faults on them) -- each
// 32-bit word is joined from two aligned 16-bit loads with __byte_perm, and n_in = 3072 makes the per-lane trip
// three blocks for both rows, so a lane's rows stay in lockstep.
//
// The batched matmul's lesson carries over (chonk_q8_batch.cuh): the __ldg 16-bit loads plus __byte_perm are the
// fast path, a memcpy from int8_t becomes 32 single-byte loads on the critical path.
//
// Integration: quantize the activation once (q8_1_quantize) and call head_matvec with the card's output.weight
// slice and its rows; n_out = 131072 for two cards, n_in = 3072. Rows are n_in / 32 contiguous blocks, and the
// output is y[row0 .. row0 + n_out).

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

constexpr int HEAD_ROWS = 4;    // output rows per warp
constexpr int HEAD_WARPS = 8;   // warps per block: 256 threads, HEAD_ROWS * HEAD_WARPS rows per block

// R rows per warp, one warp per R rows: lane kb takes block kb, kb + 32, ... of each of its R rows, so the warp
// reads 32 contiguous blocks (1088 bytes) per row per trip. The activation block's eight words and scale are
// loaded once and feed all R rows' dp4a chains.
template <int R, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void head_matvec_kernel(
        const uint8_t * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * (R * WARPS) + warp * R;
    if (row0 >= n_out) {
        return;
    }
    const int nb = n_in / Q8_0_QK;
    const size_t row_bytes = (size_t) nb * sizeof(q8_0_block);
    const uint8_t * base = w + (size_t) row0 * row_bytes;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const q8_1_block * xb = xq + kb;
        const uint32_t * xw = (const uint32_t *) (const void *) xb->qs;   // 36-byte blocks: qs is 4-byte aligned
        uint32_t xq4[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            xq4[k] = __ldg(xw + k);
        }
        const float xd = xb->d;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t * bp = base + (size_t) r * row_bytes + (size_t) kb * sizeof(q8_0_block);
            const uint16_t * wh = (const uint16_t *) (const void *) (bp + 2);
            uint32_t wq[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
            }
            const uint16_t dbits = __ldg((const uint16_t *) (const void *) bp);   // 34-byte rows stay 2-byte aligned
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                isum = __dp4a((int) wq[k], (int) xq4[k], isum);
            }
            acc[r] = fmaf((float) isum, q8_0_f16_to_f32(dbits) * xd, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0 && row0 + r < n_out) {
            y[row0 + r] = a;
        }
    }
}

// R rows per warp over R * WARPS rows per block; rows past n_out are dropped.
template <int R, int WARPS>
inline void head_matvec_rows(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                             cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    const int per_block = R * WARPS;
    const int blocks = (n_out + per_block - 1) / per_block;
    head_matvec_kernel<R, WARPS><<<blocks, 32 * WARPS, 0, stream>>>(
            (const uint8_t *) w, xq, y, n_out, n_in);
}

// ---- staged variant: 16-byte global loads through shared memory --------------------------------------------------------------------
//
// The 16-bit path above still spends one L1 sector request per lane per load: a warp's lanes sit 34 bytes apart, so a 32-lane 2-byte
// load touches ~34 sectors for 64 useful bytes (V100 delivers ~2 sectors/cycle/SM, which is what caps the tiled kernel near 437
// GB/s). Here a block stages HEAD_ST_CHUNK blocks of each of its rows into shared with 16-byte loads (a warp's 512 contiguous bytes
// = 16 sectors for 512 bytes), then each lane takes two qs words of a block from shared: four lanes per block, 2-byte shared loads
// (the only alignment shared allows for a 34-byte block), an integer sum over the four lanes, then the block scale. The integer dot
// is exact, so only the fma order differs from the direct path.

constexpr int HEAD_ST_ROWS = 32;                          // vocabulary rows per block (HEAD_ST_R per warp, HEAD_ST_WARPS warps)
constexpr int HEAD_ST_WARPS = 8;
constexpr int HEAD_ST_R = 4;
constexpr int HEAD_ST_CHUNK = 8;                          // blocks staged per round; n_in / 32 must be a multiple of it
constexpr int HEAD_ST_LANES = 4;                          // lanes per block in the compute phase (2 qs words each)

template <int ROWS, int WARPS, int R, int CHUNK>
__global__ __launch_bounds__(32 * WARPS) void head_matvec_smem_kernel(
        const uint8_t * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int CB = CHUNK * (int) sizeof(q8_0_block);   // staged bytes per row per round, a multiple of 16
    constexpr int VEC = CB / 16;
    __shared__ uint8_t sm[ROWS * CB];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_base = blockIdx.x * ROWS;
    const int row0 = row_base + warp * R;
    const int nb = n_in / Q8_0_QK;
    const size_t row_bytes = (size_t) nb * sizeof(q8_0_block);
    const int blk = lane / HEAD_ST_LANES;                  // this lane's block within the chunk
    const int sub = lane % HEAD_ST_LANES;                  // its two qs words: bytes 8 * sub .. 8 * sub + 8
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (int c0 = 0; c0 < nb; c0 += CHUNK) {
        __syncthreads();                                   // the previous round's compute is done
#pragma unroll
        for (int t = tid; t < ROWS * VEC; t += 32 * WARPS) {
            const int r = t / VEC, u = t - r * VEC;
            const int row = row_base + r;
            const uint4 v = row < n_out
                    ? __ldg((const uint4 *) (const void *) (w + (size_t) row * row_bytes + (size_t) c0 * sizeof(q8_0_block) +
                                                           (size_t) u * 16))
                    : make_uint4(0, 0, 0, 0);
            *(uint4 *) (void *) (sm + r * CB + u * 16) = v;
        }
        __syncthreads();
        {
            const q8_1_block * xb = xq + (c0 + blk);
            const uint32_t * xw = (const uint32_t *) (const void *) xb->qs;
            uint32_t xq4[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                xq4[k] = __ldg(xw + k);
            }
            const float xd = xb->d;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t * bp = sm + (warp * R + r) * CB + blk * sizeof(q8_0_block);
                const uint16_t * wh = (const uint16_t *) (const void *) (bp + 2 + 8 * sub);
                uint32_t wq[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    wq[k] = (uint32_t) wh[2 * k] | ((uint32_t) wh[2 * k + 1] << 16);
                }
                int isum = __dp4a((int) wq[0], (int) xq4[2 * sub], 0);
                isum = __dp4a((int) wq[1], (int) xq4[2 * sub + 1], isum);
                isum += __shfl_xor_sync(0xffffffffu, isum, 1);
                isum += __shfl_xor_sync(0xffffffffu, isum, 2);
                const uint16_t dbits = *(const uint16_t *) (const void *) bp;
                acc[r] = fmaf((float) isum, q8_0_f16_to_f32(dbits) * xd, acc[r]);
            }
        }
    }
    // Lanes 0, 4, 8, ... hold the eight blocks' group sums (lanes 4b .. 4b+3 are equal): reduce those, then the row is done.
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
        for (int off = 16; off >= HEAD_ST_LANES; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0 && row0 + r < n_out) {
            y[row0 + r] = a;
        }
    }
}

template <int ROWS, int WARPS, int R, int CHUNK>
inline void head_matvec_smem(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                             cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0) return;
    const int blocks = (n_out + ROWS - 1) / ROWS;
    head_matvec_smem_kernel<ROWS, WARPS, R, CHUNK><<<blocks, 32 * WARPS, 0, stream>>>(
            (const uint8_t *) w, xq, y, n_out, n_in);
}

// Staged when the row is whole CHUNK-block rounds (3072 values: 96 blocks = 12 rounds of 8), direct otherwise.
inline void head_matvec(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                        cudaStream_t stream = nullptr) {
    if (n_in % (Q8_0_QK * HEAD_ST_CHUNK) == 0) {
        head_matvec_smem<HEAD_ST_ROWS, HEAD_ST_WARPS, HEAD_ST_R, HEAD_ST_CHUNK>(w, xq, y, n_out, n_in, stream);
    } else {
        head_matvec_rows<HEAD_ROWS, HEAD_WARPS>(w, xq, y, n_out, n_in, stream);
    }
}

}  // namespace fnx
