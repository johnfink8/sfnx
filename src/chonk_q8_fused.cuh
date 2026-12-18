// Q8_0 int8 matvec in one launch: the block stages the activation's q8_1 blocks in shared memory
// itself, then does the same int8 dp4a dots as q8_0_matvec_dp4a_kernel.
//
// The loop this replaces (chonk_forward.cu's matvec: q8_1_quantize then q8_0_matvec_dp4a) is two
// launches and a round trip of the quantized activation through global memory. Here a block
// quantizes the whole activation into shared memory once -- 36 bytes per 32-value block, so 3.4 KB
// for this model's 3072-wide activations and 13.8 KB for 12288 -- and then every warp of the block
// walks its rows over that copy, so x is read from DRAM/L2 once per block instead of twice, and
// there is no second launch.
//
// The arithmetic is copied from chonk_q8.cuh rather than called, so the result is bit for bit the
// two-launch path's own (tools/chonk_q8_fused_test.cu checks this): the staging loop runs
// q8_1_quantize_kernel's per-block lane math and its five-step fmaxf tree over the same lane->
// element map, and the row loop is q8_0_matvec_dp4a_kernel's, with a lane's 32-byte block read
// coming from shared memory instead of global.
//
// GPU0, min of interleaved windows, tools/chonk_q8_fused_test.cu (two launches = q8_1_quantize +
// q8_0_matvec_dp4a, 1 launch saved; a whole 3072x3072 matrix, so the staging's replication over the
// grid shows up in the total):
//
//   shape           two launches   4 warps   8 warps   16 warps   32 warps
//   3072 x 3072        32.2 us      36.9      29.8       28.5       33.3
//   3072 x 12288      106.7 us     177.6     105.6       99.3      112.5
//
// 16 warps is the default: 16 rows pay for one staging of the activation (3.4 KB of shared memory
// at this model's 3072-wide activations, 13.8 KB at 12288), and the block's 16 warps then hide the
// staging's loads behind their rows' weight reads -- fused 16-warps is also a little quicker than
// q8_0_matvec_dp4a alone (29.5 us on 3072x3072, the pair less its 2.7 us quantize) because a lane's
// 32-byte activation block is two aligned shared loads instead of eight misaligned global ones.
//
// The row loop strides over the block's grid, so a block reuses its staged copy for several rows
// when the grid is capped (Q8_0_FUSED_MAX_BLOCKS): 160 blocks on 3072x3072 is 28.1 us and 80 on
// 3072x12288 is 97.2 us, another 2-3%. Uncapped is the default, since the right cap is the card's
// SM count.
//
// Where the staging is not worth it: a grid too small to fill the card, i.e. a narrow output. On
// n_out = 512 the pair is 10.6 us against 11.9 here, on n_out = 128 8.3 against 11.6: few blocks,
// each staging the activation for only its rows, and the second launch is cheaper. From n_out in
// the low thousands up, one launch wins (the shapes this model's linears have).

#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

constexpr int Q8_0_FUSED_WARPS = 16;

// One block per Q8_0_FUSED_WARPS rows; a smaller grid leaves each block several rows to walk, reusing
// its staged activation. 0 asks for one block per Q8_0_FUSED_WARPS rows.
constexpr int Q8_0_FUSED_MAX_BLOCKS = 0;

// A block's staged copy is nb * 36 bytes, and 48 KiB is sm_70's default dynamic shared memory
// ceiling, so an activation of up to 43690 floats (nb = 1024) fits. A wider one returns false.
constexpr int Q8_0_FUSED_MAX_NB = 1024;

// The staged activation, split so a lane's 32-byte block read is two aligned 16-byte shared loads:
// qs[kb * 32] then the f32 scales d[kb]. Those are q8_1_block's bytes, rearranged.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void q8_0_matvec_fused_kernel(
        const q8_0_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in, int nb, int grid) {
    extern __shared__ uint8_t q8_fused_smem[];
    int8_t * sq = (int8_t *) q8_fused_smem;
    float * sd = (float *) (q8_fused_smem + (size_t) nb * Q8_0_QK);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    // Quantize: warp `warp` takes blocks warp, warp + WARPS, ... Each lane holds one of the block's 32
    // values, exactly as q8_1_quantize_kernel's lane does, so d, inv and qs come out identical.
    for (int kb = warp; kb < nb; kb += WARPS) {
        const float v = x[(size_t) kb * Q8_0_QK + lane];
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        const float d = m / 127.0f;
        if (lane == 0) {
            sd[kb] = d == 0.0f ? 1.0f : d;
        }
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        int q = (int) rintf(v * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        sq[(size_t) kb * Q8_0_QK + lane] = (int8_t) q;
    }
    __syncthreads();

    for (int row = blockIdx.x * WARPS + warp; row < n_out; row += grid * WARPS) {
        const uint8_t * row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
        float acc = 0.0f;
        for (int kb = lane; kb < nb; kb += 32) {
            // 34-byte blocks make a 32-bit load misaligned; two 16-bit loads per word are the fast path
            const uint8_t * wp = row_w + (size_t) kb * sizeof(q8_0_block) + 2;
            uint32_t wq[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint16_t a, b;
                memcpy(&a, wp + 4 * k, 2);
                memcpy(&b, wp + 4 * k + 2, 2);
                wq[k] = (uint32_t) a | ((uint32_t) b << 16);
            }
            uint32_t xq4[8];
            memcpy(xq4, sq + (size_t) kb * Q8_0_QK, sizeof xq4);
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                isum = __dp4a((int) wq[k], (int) xq4[k], isum);
            }
            const float d = q8_0_scale_kb(row_w, kb) * sd[kb];
            acc = fmaf((float) isum, d, acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            y[row] = acc;
        }
    }
}

// y[n_out] = w[n_out][n_in] * x[n_in] in one launch, bit-identical to
// q8_1_quantize(x, xq, n_in) + q8_0_matvec_dp4a(w, xq, y, n_out, n_in). `max_blocks` caps the grid
// (0: one block per WARPS rows). Returns false, having launched nothing, for a shape this kernel
// cannot stage (n_in not a multiple of 32, or nb beyond Q8_0_FUSED_MAX_NB): the two-launch path is
// still the answer there.
template <int WARPS>
inline bool q8_0_matvec_fused_warps(const q8_0_block * w, const float * x, float * y, int n_out, int n_in,
                                    int max_blocks = Q8_0_FUSED_MAX_BLOCKS, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) return false;
    const int nb = n_in / Q8_0_QK;
    if (nb > Q8_0_FUSED_MAX_NB) return false;
    int blocks = (n_out + WARPS - 1) / WARPS;
    if (max_blocks > 0 && blocks > max_blocks) blocks = max_blocks;
    q8_0_matvec_fused_kernel<WARPS><<<blocks, 32 * WARPS, (size_t) nb * sizeof(q8_1_block), stream>>>(
            w, x, y, n_out, n_in, nb, blocks);
    return true;
}

inline bool q8_0_matvec_fused(const q8_0_block * w, const float * x, float * y, int n_out, int n_in,
                              cudaStream_t stream = nullptr) {
    return q8_0_matvec_fused_warps<Q8_0_FUSED_WARPS>(w, x, y, n_out, n_in, Q8_0_FUSED_MAX_BLOCKS, stream);
}

}  // namespace fnx
