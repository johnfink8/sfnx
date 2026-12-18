// The GDN (recurrent) layer's projections in one launch: every matvec that reads the layer's normed activation --
// wq, the three wk segments, the three wv segments, wg, ssm_alpha and ssm_beta -- is a descriptor in a device array,
// and one grid covers all their rows, blockIdx.x choosing the descriptor and the row.
//
// Why: chonk_forward.cu's gdp_mix quantizes the activation once (quant_act) and then issues ten q8_0_matvec_dp4a
// launches. A card's slice is 9312 rows of Q8_0 weights (30.4 MB), and ten launches pay ten gaps and ten tails: each
// launch drains before the next starts, and alpha (24 rows) and beta (72) fill a couple of CTAs out of eighty SMs.
// Here they overlap and one launch pays one gap. The fused grid also fixes what limits the ten:
// q8_0_matvec_dp4a_kernel runs one 32-thread CTA per row at 44 registers.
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
// The row loop is chonk_head.cuh's: a lane's 32-byte block is 17 16-bit loads (34-byte blocks are 4-byte aligned for
// no second block), two halves into a word with __byte_perm, the scale through __half2float -- and the row's 96
// blocks over 32 lanes is exactly three blocks a lane, issued before any dot so the next trip's loads are not behind
// the eight-deep dp4a chain. tools/chonk_gdp_mixer_rate_test.cu, min of 4 layers x 10 windows x 20 iters:
//
//   row loop                                        GPU1 us/layer  GB/s   GPU0 us/layer  GB/s
//   one block a lane, 4 warps a CTA (as before)        41.93       725      40.65       748
//   one block a lane, 1 warp a CTA                       --         --      41.11       739
//   three blocks a lane, 2 warps a CTA                   --         --      43.93       692
//   three blocks a lane, 4 warps a CTA                   --         --      42.96       708
//   three blocks a lane, 1 warp a CTA                  41.11       739      39.94       761   <- this kernel
//   ... the same with the activation's loads cut       40.50       751      39.63       767
//   a plain uint4 stream over the same 30.4 MB         37.53       810      37.02       821   (the read ceiling)
//
// (GPU1 is a decode card, V100-PCIe-32GB, loadavg 3.4; GPU0 a V100-SXM2-16GB, loadavg 4.5-6.0. Both loadavgs are
// five agents sharing the box, one card each.) End to end, a decode of the model on two cards moves from 8.98 to 8.95
// ms a token (111.33 to 111.69 tok/s, bin/chonk_bench --gpus 1,2 --prompt 10 --gen 128, the cards otherwise idle):
// 0.03 ms of the isolated 0.8 us a layer x 32 survives the rest of the token.
//
// So the row is at 91% of what a plain stream of its bytes costs, and the three-block trip with one warp a CTA is the
// best of the shapes measured. Four warps a CTA needs 56 registers a thread and keeps 24 warps an SM; one warp a CTA
// keeps 32 CTAs an SM (the hardware's limit) with the whole register file to itself. What loses, measured: staging the
// warp's 1088-byte slab into shared memory with coalesced uint32 loads (48.28 us at 4 warps -- the amplification it
// saves is L1 sectors, not DRAM, and the copy and the barriers cost more; chonk_head.cuh measures the same idea at
// 653 vs 510 us); a 2D grid whose y is the descriptor (61.34 us: the CTAs the small descriptors leave idle run
// through the SMs between the real ones); a persistent grid of the card's resident slots with a row grid-stride
// (44.29 us: 3.6 rows serially a CTA beats neither); 8 warps a CTA (45.67); and __ldcs on the weight loads (no
// change). The last 7% is the 34-byte block itself: 17 two-byte loads to feed eight dp4a, where a 16-byte read would
// need a lane -> block map that reorders the row's summation (chonk_head.cuh's 8-blocks-a-lane read, 872 GB/s).
//
// Bit-identical by construction: every warp runs q8_0_matvec_dp4a_kernel's own row loop (the lane's 32-byte block,
// eight dp4a in ascending block order, one fmaf with the product of the two scales, the shuffle tree), so a row's sum
// is the same sequence of roundings whatever block and warp it lands in. What changed is only how a block's 34 bytes
// reach a register: the same 17 halfwords, two of them combined by __byte_perm instead of `lo | hi << 16`, and the
// scale converted by __half2float, which is q8_0_f16_to_f32's value for every half bit pattern (chonk_q8.cuh asks for
// exactly that equivalence; chonk_head.cuh's logits already rely on it). tools/chonk_gdp_mixer_rate_test.cu checks
// every one of the 9312 outputs bit for bit against the kernel as it first shipped, on all 32 GDN layers' own
// descriptors, and tools/chonk_gdp_mixer_test.cu against the ten separate calls on blk.10's tensors.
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

#include <cuda_fp16.h>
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

// One warp (one row) per CTA: measured fastest of 1, 2 and 4 warps with the three-block trip below (see the table at
// the top), because a CTA of one warp leaves the whole register file to its row.
constexpr int kGdpMixWarps = 1;
constexpr int kGdpMixThreads = 32 * kGdpMixWarps;
constexpr int kGdpMixMaxDesc = 16;
constexpr int kGdpMixTrips = 3;   // blocks a lane a trip: a 3072-value row is 96 blocks over 32 lanes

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
    const uint8_t* rp = (const uint8_t*) e.w + (size_t) row * nb * sizeof(q8_0_block);
    float acc = 0.0f;
    int t = 0;
    // kGdpMixTrips blocks a lane a trip, every load issued before the trip's dots, which is chonk_head.cuh's row loop
    // and worth 3% here (the next trip's 17 loads would otherwise queue behind an eight-deep dp4a chain).
    for (; t + 32 * kGdpMixTrips <= nb; t += 32 * kGdpMixTrips) {
        uint32_t wq[kGdpMixTrips][8];
        uint32_t xw[kGdpMixTrips][8];
        uint16_t sc[kGdpMixTrips];
        float xd[kGdpMixTrips];
#pragma unroll
        for (int u = 0; u < kGdpMixTrips; ++u) {
            const int kb = t + lane + 32 * u;
            const uint8_t* bp = rp + (size_t) kb * sizeof(q8_0_block);
            const uint16_t* wh = (const uint16_t*) (const void*) (bp + 2);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wq[u][k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
            }
            sc[u] = __ldg((const uint16_t*) (const void*) bp);   // 34-byte rows stay 2-byte aligned
            const uint32_t* xw4 = (const uint32_t*) (const void*) (xq + kb)->qs;
#pragma unroll
            for (int k = 0; k < 8; ++k) xw[u][k] = __ldg(xw4 + k);
            xd[u] = (xq + kb)->d;
        }
#pragma unroll
        for (int u = 0; u < kGdpMixTrips; ++u) {
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) isum = __dp4a((int) wq[u][k], (int) xw[u][k], isum);
            acc = fmaf((float) isum, __half2float(__ushort_as_half(sc[u])) * xd[u], acc);
        }
    }
    // A row whose block count is not a whole number of trips (never 3072): the leftover blocks in the same order.
    for (int kb = t + lane; kb < nb; kb += 32) {
        const uint8_t* bp = rp + (size_t) kb * sizeof(q8_0_block);
        const uint16_t* wh = (const uint16_t*) (const void*) (bp + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
        }
        const uint32_t* xw4 = (const uint32_t*) (const void*) (xq + kb)->qs;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) isum = __dp4a((int) wq[k], (int) __ldg(xw4 + k), isum);
        const uint16_t dbits = __ldg((const uint16_t*) (const void*) bp);
        acc = fmaf((float) isum, __half2float(__ushort_as_half(dbits)) * (xq + kb)->d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        e.y[row] = acc;
    }
}

// One CTA per row of one descriptor; a descriptor's range is n_out wide and the ranges follow the array's order, so a
// block finds its descriptor by walking the prefix (at most kGdpMixMaxDesc integer steps, once per block, from an
// L1-resident array).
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
