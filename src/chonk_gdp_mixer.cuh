// The GDN (recurrent) layer's projections in one launch: every matvec that reads the layer's normed activation --
// wq, the three wk segments, the three wv segments, wg, ssm_alpha and ssm_beta -- is a descriptor in a device array,
// and one grid covers all their rows, blockIdx.x choosing the descriptor and the row block.
//
// Why: chonk_forward.cu's gdp_mix quantizes the activation once (quant_act) and then issues ten q8_0_matvec_dp4a
// launches. A card's slice is 9312 rows of Q8_0 weights (30.4 MB), and ten launches pay ten gaps and ten tails: each
// launch drains before the next starts, and alpha (24 rows) and beta (72) fill a couple of CTAs out of eighty SMs.
// Here they overlap and one launch pays one gap. The fused grid also fixes what limits the ten: q8_0_matvec_dp4a_kernel
// runs one 32-thread CTA per row at 44 registers, so a card keeps 32 warps per SM; this kernel's CTAs are
// kGdpMixThreads wide at 31 registers, so 64 warps per SM, and the card's Q8_0 read rate goes from ~380 GB/s to
// ~720 of the 900 it can do.
//
// GPU0, min of interleaved windows, tools/chonk_gdp_mixer_test.cu on blk.10 (quantize + the ten matvecs vs quantize +
// one fused launch):
//
//   rows    ten calls    fused     saved
//   18528    129.0 us    79.8 us    38%
//    9312     84.3 us    44.5 us    47%
//
// (As a launch count, the layer's projection stage goes from 11 launches to 2: the ten matvecs are one, and the
// activation's quantize stays its own launch. The layer's eleventh matvec launch, attn_output, reads the mixer's
// output rather than this activation and cannot join either.)
//
// Bit-identical by construction: every warp runs q8_0_matvec_dp4a_kernel's own row loop (the lane's 32-byte block,
// eight dp4a, one fmaf with the product of the two scales, the shuffle tree), so a row's sum is the same sequence of
// roundings whatever block and warp it lands in. tools/chonk_gdp_mixer_test.cu checks all ten outputs bit for bit
// against the ten separate calls on blk.10's real tensors.
//
// The descriptor is (weight ptr, out ptr, n_out, type): exactly what a matvec needs, because n_in and the activation
// are the launch's -- every projection of the layer reads the same q8_1-quantized row. type must be Q8_0, the type the
// integer path's q8_1 activation is built for; GdpMixLayer::add refuses anything else, and the kernel asserts it so a
// hand-built device array cannot run with the wrong row stride.
//
// Launch count per layer: the ten matvecs become one; the activation's quantize stays its own launch, since a block
// cannot see the other blocks' quantization (see chonk_q8_fused.cuh for the per-block staging alternative, which pays
// a re-quantize per CTA to fold that launch away).

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {
namespace gdpmix {

// ggml's Q8_0 (fnx::T_Q8_0); named apart so this header does not pull in gguf.hpp's model geometry macros.
enum : uint32_t { kTypeQ8_0 = 8 };

// One matvec of the layer: y[n_out] = W[n_out][n_in] * x, W Q8_0, x the launch's q8_1 activation.
// w is typed, not void*: ptxas needs the block type's 2-byte alignment to fold a lane's 16-bit weight halves into
// LDG.E.U16 instead of byte loads, which is the difference between the row loop below and a 1.5x slower one.
struct GdpMixDesc {
    const q8_0_block* w;   // Q8_0 rows, n_out * (n_in / 32) blocks
    float* y;              // n_out floats
    int n_out;
    uint32_t type;         // kTypeQ8_0
};

// One warp per row, as q8_0_matvec_dp4a_kernel; four rows per CTA measured best (2, 4, 8 and 16 warps are within
// 1-2% of each other, 4 the quickest on both a card's slice and the full width).
constexpr int kGdpMixWarps = 4;
constexpr int kGdpMixThreads = 32 * kGdpMixWarps;
constexpr int kGdpMixMaxDesc = 16;

static_assert(sizeof(q8_0_block) == 34 && (sizeof(q8_0_block) / 2) * 2 == sizeof(q8_0_block),
              "the row loop reads a Q8_0 block as 17 uint16 halves");
static_assert(sizeof(q8_1_block) == 36, "a q8_1 block is the float scale and 32 int8 values, 9 words");
static_assert(offsetof(q8_1_block, qs) == 4, "the activation's values must be 4-byte aligned for the word loads");

__device__ __forceinline__ void gdp_mix_row(const GdpMixDesc& e, int row, const q8_1_block* __restrict__ xq,
                                            int n_in) {
    const int lane = threadIdx.x & 31;
    const int nb = n_in / Q8_0_QK;
    // 34-byte blocks make a 32-bit load misaligned; a block is 17 16-bit words, so the halves are read as uint16_t.
    // __ldg on each: the pointers come out of a descriptor (or a parameter), which does not tell ptxas they are global
    // and read-only, and without it the weight loads become generic LD.E ones and the activation's 32 bytes are
    // scalarized to byte loads -- the row loop then runs at two thirds of q8_0_matvec_dp4a_kernel's rate.
    const uint16_t* row_w = (const uint16_t*) e.w + (size_t) row * nb * (sizeof(q8_0_block) / 2);
    const uint32_t* xq32 = (const uint32_t*) xq;   // a block is 9 words: the float scale, then the 32 int8 values
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint16_t* wp = row_w + (size_t) kb * (sizeof(q8_0_block) / 2) + 1;
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo = __ldg(wp + 2 * k), hi = __ldg(wp + 2 * k + 1);
            wq[k] = lo | (hi << 16);
        }
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) __ldg(xq32 + (size_t) kb * 9 + 1 + k), isum);
        }
        const float d = q8_0_f16_to_f32(__ldg(row_w + (size_t) kb * (sizeof(q8_0_block) / 2))) * __ldg(&xq[kb].d);
        acc = fmaf((float) isum, d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        e.y[row] = acc;
    }
}

// One CTA per kGdpMixWarps rows of one descriptor; a descriptor's block range is ceil(n_out / kGdpMixWarps) wide and
// the ranges follow the array's order, so a block finds its descriptor by walking the prefix (at most
// kGdpMixMaxDesc integer steps, once per block, from an L1-resident array).
__global__ __launch_bounds__(kGdpMixThreads) void gdp_mix_kernel(const GdpMixDesc* __restrict__ desc, int n_desc,
                                                                const q8_1_block* __restrict__ xq, int n_in) {
    const int b = blockIdx.x;
    int di = 0, base = 0;
    for (; di < n_desc; ++di) {
        const int nb = (desc[di].n_out + kGdpMixWarps - 1) / kGdpMixWarps;
        if (b < base + nb) break;
        base += nb;
    }
    if (di == n_desc) {
        return;  // a grid wider than the descriptors: past the last row, nothing to write
    }
    const GdpMixDesc e = desc[di];
    assert(e.type == kTypeQ8_0 && "gdp_mix: descriptor is not Q8_0");
    const int row = (b - base) * kGdpMixWarps + (int) (threadIdx.x >> 5);
    if (row >= e.n_out) {
        return;  // the last block of a descriptor whose rows are not a multiple of kGdpMixWarps
    }
    gdp_mix_row(e, row, xq, n_in);
}

// A layer's descriptors and the grid they need, built on the host and uploaded once (the pointers and row counts are
// the model's, not the token's, so this lives beside the weights).
struct GdpMixLayer {
    GdpMixDesc d[kGdpMixMaxDesc] = {};
    int n = 0;       // descriptors added
    int blocks = 0;  // CTAs the launch needs
    int n_in = 0;    // the shared activation's width, from the first descriptor
    int rows = 0;    // total output rows, for the report

    // Append w[n_out][n_in] * x -> y. False (nothing added) for a type other than Q8_0, a width that is not a whole
    // number of Q8_0 blocks, a width that differs from the layer's first descriptor's, or more than kGdpMixMaxDesc.
    bool add(const q8_0_block* w, float* y, int n_out, int n_in, uint32_t type) {
        if (type != kTypeQ8_0 || n_out <= 0 || n_in <= 0 || (n_in % Q8_0_QK) != 0) return false;
        if ((n != 0 && n_in != this->n_in) || n >= kGdpMixMaxDesc) return false;
        this->n_in = n_in;
        d[n].w = w;
        d[n].y = y;
        d[n].n_out = n_out;
        d[n].type = type;
        blocks += (n_out + kGdpMixWarps - 1) / kGdpMixWarps;
        rows += n_out;
        ++n;
        return true;
    }
};

// desc must hold n_desc entries of GdpMixLayer::d, xq the quantized activation (n_in / 32 blocks).
inline void gdp_mix(const GdpMixDesc* desc, int n_desc, int blocks, const q8_1_block* xq, int n_in,
                    cudaStream_t stream = nullptr) {
    if (n_desc <= 0 || blocks <= 0) return;
    gdp_mix_kernel<<<blocks, kGdpMixThreads, 0, stream>>>(desc, n_desc, xq, n_in);
}

}  // namespace gdpmix
}  // namespace fnx
