// The vocabulary head's GEMV: y = output.weight[rows] * x for the vocabulary rows one card holds. The head split follows
// the plan's run_lo, so each card has n_vocab / ncard = 131072 consecutive rows of a 262144 x 3072 Q8_0 matrix: 427.8 MB of
// weights per card per token (855.6 MB over two cards, 15% of the token's bytes). This kernel's job is to read those bytes
// once at streaming speed; the output is 131072 floats.
//
// One warp per row, every lane takes three blocks of it (n_in = 3072 is 96 blocks, 96 / 32 = 3). The three are hoisted: 51
// two-byte weight loads and 24 activation words are issued before the first dp4a, so each warp has its whole row in flight.
// The 34-byte q8_0 block puts qs at offset 4k + 2, which is never 32-bit aligned (the GPU faults on 32-bit loads there), so
// each qs word is joined from two __ldg 16-bit loads by __byte_perm -- the fast path chonk_q8_batch.cuh documents; a memcpy
// from int8_t becomes 32 single-byte loads on the critical path. The 36-byte q8_1 activation blocks are 4-byte aligned, so
// their eight words are plain u32 loads.
//
// The block scale is converted with cvt.f32.f16 (__half2float) instead of q8_0_f16_to_f32's software expansion: one
// instruction rather than ~15, worth 14 us per head pass here (511.4 -> 497.5 us), bit-identical on real scales, which are
// f16 normals of m / 127 (both conversions agree on every normal, zero, subnormal and infinite value; they differ only in
// q8_0_f16_to_f32's NaN payload quieting, which a quantized scale never carries).
//
// Measured on GPU0 (V100-SXM2-16GB, 80 SMs, shared with other agents, interleaved min-of-window) against the engine's path,
// on the first 131072 rows of NemoChonk's output.weight, 427.8 MB per run:
//   q8_0_matvec_dp4a (the generic head path)   518.8 us   825 GB/s
//   this kernel                               496.8 us   861 GB/s
//   pure streaming read of the same bytes     482.1 us   887 GB/s
// and bit-identical output.
//
// The same sweep on a quiet V100-PCIE-32GB (1380 MHz SM, tools/chonk_head_test.cu, 131072 rows, interleaved min of 10
// windows) puts the kernel at the card's roofline and every wider-load rewrite behind it:
//   streaming read, 16-byte, coalesced (DRAM ceiling)   490.7 us   872 GB/s
//   row reads, coalesced uint4 (row->warp mapping)      490.9 us   872 GB/s
//   row reads, this kernel's 2-byte lane striding       521.0 us   821 GB/s
//   row reads, 4 blocks/lane, aligned u32 (24 lanes)    562.6 us   761 GB/s
//   row reads, 8 blocks/lane, aligned uint4 (12 lanes)  490.7 us   872 GB/s
//   q8_0_matvec_dp4a (the generic head path)            551.1 us   776 GB/s
//   this kernel                                         510.6 us   838 GB/s   (96% of the ceiling)
//   q8_0_matvec_dp4a_splitk, split 2 / 4                552.8 / 830.7 us
//   2 / 4 / 8 warps per CTA, same per-row order         520.0 - 657.6 us
//   4 blocks/lane, 4-byte decode, 1/2/4 warps per CTA   734.2 / 777.6 / 759.8 us
//   8 blocks/lane, 16-byte decode, 1/2/4 warps          698.6 / 734.2 / 736.9 us
//     ... the same decoded in two 4-block halves        693.5 us (no spill: ptxas reports 0 bytes stack frame)
//   coalesced 16-byte prewarm, then the 2-byte loads    752.4 us
// Two cards running it at once (the engine's per-token configuration) keep 510.2 and 511.0 us, i.e. 1.67 TB/s over the
// pair. Both split and both wider-load decodes change the lane->block mapping, so they reorder the summation; none of them
// is close enough to be worth that.
//
// Why the gap is small and why it stays: the head is at the DRAM roofline, 4% above a pure streaming read of the same
// bytes. The 8-block decode reads at exactly the streaming rate (490.7 us) but needs 12 lanes per row, so its per-lane
// dp4a/byte_perm count is 2.7x this kernel's; the 4-block decode keeps 24 lanes and pays with 4-byte loads at a 136-byte
// lane stride (562.6 us for the reads alone). The two remaining levers were measured and lose: __ldcs / __ldcg hints on
// the weight loads (553.6 / 3086.3 us on SXM: evict-first and L2-only both lose the L1 hits the 34-byte pattern needs),
// 4 rows per warp with the activation shared across them (543.5 us), 4/8 lanes per block to widen each load (555.0 /
// 639.4 us), shared-memory staging of 16-byte global loads (653.1 us: the barriers serialize the copy against the dots),
// and a coalesced 16-byte prewarm pass over the row before the lane-strided loads (752.4 us: it doubles the L1 traffic
// instead of saving DRAM time). A packed 32-byte-aligned layout (chonk_q8_pack.cuh) is not an option here either: its
// +5.9% bytes are 453 MB per card, which at the 872 GB/s ceiling is 519 us, slower than this kernel's 510.6 us.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

constexpr int HEAD_UNROLL = 3;   // blocks per lane per trip: a 3072-value row is 96 blocks over 32 lanes

// y[row] = output.weight[row] . dequantize(xq), one warp per row; n_in a multiple of 32. Rows are n_in / 32 contiguous
// q8_0 blocks; a lane's blocks are kb = lane, lane + 32, ..., in that order, so the fma order (and the result) is
// q8_0_matvec_dp4a's.
__global__ __launch_bounds__(32) void head_matvec_kernel(
        const uint8_t * __restrict__ w, const q8_1_block * __restrict__ xq, float * __restrict__ y,
        int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8_0_QK;
    const uint8_t * rp = w + (size_t) row * nb * sizeof(q8_0_block);
    float acc = 0.0f;
    int t = 0;
    // HEAD_UNROLL blocks per lane per trip, every load issued before the dots.
    for (; t + 32 * HEAD_UNROLL <= nb; t += 32 * HEAD_UNROLL) {
        const int kb0 = t + lane;
        uint32_t wq[HEAD_UNROLL][8];
        uint32_t xq4[HEAD_UNROLL][8];
        uint16_t sc[HEAD_UNROLL];
        float xd[HEAD_UNROLL];
#pragma unroll
        for (int u = 0; u < HEAD_UNROLL; ++u) {
            const int kb = kb0 + 32 * u;
            const uint8_t * bp = rp + (size_t) kb * sizeof(q8_0_block);
            const uint16_t * wh = (const uint16_t *) (const void *) (bp + 2);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wq[u][k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
            }
            sc[u] = __ldg((const uint16_t *) (const void *) bp);   // 34-byte rows stay 2-byte aligned
            const uint32_t * xw = (const uint32_t *) (const void *) (xq + kb)->qs;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                xq4[u][k] = __ldg(xw + k);
            }
            xd[u] = (xq + kb)->d;
        }
#pragma unroll
        for (int u = 0; u < HEAD_UNROLL; ++u) {
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                isum = __dp4a((int) wq[u][k], (int) xq4[u][k], isum);
            }
            acc = fmaf((float) isum, __half2float(__ushort_as_half(sc[u])) * xd[u], acc);
        }
    }
    // Rows whose block count is not a whole number of trips (never 3072): the leftover blocks, same order.
    for (int kb = t + lane; kb < nb; kb += 32) {
        const uint8_t * bp = rp + (size_t) kb * sizeof(q8_0_block);
        const uint16_t * wh = (const uint16_t *) (const void *) (bp + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
        }
        const uint32_t * xw = (const uint32_t *) (const void *) (xq + kb)->qs;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) __ldg(xw + k), isum);
        }
        const uint16_t dbits = __ldg((const uint16_t *) (const void *) bp);
        acc = fmaf((float) isum, __half2float(__ushort_as_half(dbits)) * (xq + kb)->d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// The head's entry point: `w` is this card's output.weight slice (n_out rows of n_in / 32 q8_0 blocks, n_out = 131072 for
// two cards), `xq` the activation quantized once by q8_1_quantize, y[n_out] the card's logits.
inline void head_matvec(const void * w, const q8_1_block * xq, float * y, int n_out, int n_in,
                        cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) return;
    head_matvec_kernel<<<n_out, 32, 0, stream>>>((const uint8_t *) w, xq, y, n_out, n_in);
}

}  // namespace fnx
