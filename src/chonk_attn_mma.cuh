// NemoChonk's dense decode attention on Volta's tensor cores: score and PV both run on
// mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32, so a block does 16 query heads x 256 against the
// single f16 KV head with the same math chonk_attn.cuh spells out (1/16 logit scale, f16 cache
// [dim][pos], causal through the position index), for contexts up to 2048 positions.
//
// One HMMA is 16 x 16 x 4 made of four independent 8 x 8 quadrants (measured: tools/m884_probe.cu).
// The quadrant q = (lane >> 2) & 3 is (head half, position half); a lane's A row (a head) and B column
// (a position, or a dim in the PV pass) inside a quadrant are rl = (lane & 3) + ((lane >> 4) & 1) * 4,
// its two A registers (and two B registers) hold the 4 halves k = 0..3, and its eight D accumulators
// sit at rows r0, r0 + 2 and columns cb, cb + 1, cb + 4, cb + 5 for r0 = (lane & 1) +
// ((lane >> 4) & 1) * 4, cb = lane & 2.  So one HMMA covers exactly the 16 heads (A) times 16 positions
// (B): a warp takes one 16-position column tile of the scores for all heads.  The PV pass is the mirror
// image -- p as A (heads x 4 positions) and v as B (4 positions x 16 dims) -- and its B operand is the
// cache's own [dim][pos] order with the 4 positions contiguous, so no transposed tile is ever needed.
//
// A call is gridded (split, token).  A split owns ATTN_MMA_CH consecutive positions of its token's
// causal range, so the 2048-position case runs on 16 blocks instead of one; each split keeps its own
// softmax max/sum and its unnormalised PV output, and a small second kernel folds the splits together.
// The block's two dim stages are fetched into registers together, so the split pays one round of global
// latency for its K (and one for its V) instead of one per stage: at one token that is the difference
// between 27.9 and 22.7 us a call.
// A context that fits in one split skips the fold and the kernel normalises and writes the answer
// itself (one launch).
//
// The block's work lives in one device function with two entry points: chonk_attn_mma_kernel takes (pos0, n_pos) as
// arguments, and chonk_attn_mma_kernel_dev reads them from a device int2 so a captured launch graph replays at any
// position (any lane, any decode step) without host work.  The split count is the grid's x, so it is a launch-time
// value in both.
//
// The HMMA's A operands are f16, and one f16 rounding of q or of the softmax probabilities is worth
// ~3e-4 in the logits and therefore in the outputs, which the 5e-4 exactness bar leaves no room for.
// Both are split into a hi + lo f16 pair (q = qh + ql, p = ph + pl, ~22 significant bits together) and
// fed as two HMMAs into the same f32 accumulator.  The value side stays a single f16, as in the cache.

#pragma once

#include <cstddef>
#include <cmath>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_attn.cuh"

namespace fnx {

// Positions per block: one 16-position column tile per warp, so 8 warps cover 128 positions and the
// 2048-position case runs on 16 blocks.
constexpr int ATTN_MMA_CH = 128;
// Dims per staged K (and V) tile: half of a head, two stages per pass.
constexpr int ATTN_MMA_DK = 128;
constexpr int ATTN_MMA_WARPS = 8;
constexpr int ATTN_MMA_THREADS = 32 * ATTN_MMA_WARPS;
constexpr int ATTN_MMA_MAXSPLIT = (CHONK_ATTN_MAXPOS + ATTN_MMA_CH - 1) / ATTN_MMA_CH;
// Shared-memory strides, padded so the fragment reads of the mma stay bank-conflict free.
constexpr int ATTN_MMA_SQ_LD = CHONK_ATTN_HDIM + 8;   // [head][dim] q tiles
constexpr int ATTN_MMA_SV_LD = ATTN_MMA_CH + 8;       // [dim][pos] K and V tiles
constexpr int ATTN_MMA_SP_LD = ATTN_MMA_CH + 8;       // [head][pos] probabilities
constexpr int ATTN_MMA_SS_LD = ATTN_MMA_CH + 8;       // [head][pos] scores (f32)

// Phase clocks for the one-token breakdown (tools/chonk_attn_decode_test.cu builds with CHONK_ATTN_MMA_PROF):
// the body stamps clock64() for thread 0 at each phase boundary into g_attn_mma_prof[block][phase].  A release
// build compiles the stamps out, so the kernel it runs is the kernel measured.
#ifdef CHONK_ATTN_MMA_PROF
constexpr int ATTN_MMA_PROF_N = 8;
__device__ unsigned long long * g_attn_mma_prof = nullptr;
#define ATTN_MMA_PROF_MARK(i)                                                                          \
    do {                                                                                               \
        __syncthreads();                                                                               \
        if (threadIdx.x == 0) ::fnx::g_attn_mma_prof[blockIdx.x * ::fnx::ATTN_MMA_PROF_N + (i)] = clock64(); \
    } while (0)
#else
#define ATTN_MMA_PROF_MARK(i) do {} while (0)
#endif

static_assert(ATTN_MMA_MAXSPLIT * ATTN_MMA_CH >= CHONK_ATTN_MAXPOS, "every context fits in the splits");
static_assert(ATTN_MMA_CH == 16 * ATTN_MMA_WARPS, "one 16-position tile per warp");
static_assert(CHONK_ATTN_HDIM == 2 * ATTN_MMA_DK, "two dim stages");
static_assert(ATTN_MMA_CH % 8 == 0, "position octets");

// The block's shared memory.
struct AttnMmaSmem {
    __half qh[CHONK_ATTN_HEADS * ATTN_MMA_SQ_LD];
    __half ql[CHONK_ATTN_HEADS * ATTN_MMA_SQ_LD];
    __half kv[ATTN_MMA_DK * ATTN_MMA_SV_LD];   // the K tile, later the V tile, both [dim][pos]
    __half ph[CHONK_ATTN_HEADS * ATTN_MMA_SP_LD];
    __half pl[CHONK_ATTN_HEADS * ATTN_MMA_SP_LD];
    float score[CHONK_ATTN_HEADS * ATTN_MMA_SS_LD];
    float m[CHONK_ATTN_HEADS], l[CHONK_ATTN_HEADS];
};
constexpr size_t ATTN_MMA_SMEM = sizeof(AttnMmaSmem);

// d (each quadrant's 8 x 8) += a (8 x 4 row-major halves) * b (4 x 8 col-major halves), f16 products with
// f32 accumulation: Volta's HMMA.884.
__device__ __forceinline__ void attn_mma884(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Four contiguous f16 of a fragment: one 8-byte shared-memory read.
__device__ __forceinline__ void attn_ld4(const __half * p, unsigned & x0, unsigned & x1) {
    const uint2 v = *reinterpret_cast<const uint2 *>(p);
    x0 = v.x;
    x1 = v.y;
}

// Two halves that a fragment keeps in one 32-bit register, packed low then high (the k order).
__device__ __forceinline__ unsigned attn_pack2(__half lo, __half hi) {
    const __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<const unsigned *>(&h);
}

// One thread's share of a staged tile: dims [dchunk, dchunk + ATTN_MMA_DK) x positions [p0, p0 + np) read as
// 16-byte pieces along the contiguous position axis.  The loads are separate from the stores so a tile can be
// in flight while the tile in shared memory is still being multiplied (see the passes below).
constexpr int ATTN_MMA_OCT = ATTN_MMA_CH / 8;
constexpr int ATTN_MMA_NPT = ATTN_MMA_DK * ATTN_MMA_OCT / ATTN_MMA_THREADS;

struct AttnTile {
    uint4 v[ATTN_MMA_NPT];
    bool fast[ATTN_MMA_NPT];
};

__device__ __forceinline__ void attn_tile_load(AttnTile & t, const __half * __restrict__ src, int dchunk, int p0,
                                               int np, int max_pos, bool zero_pad, int tid) {
    const bool a16 = (max_pos % 8) == 0;
#pragma unroll
    for (int i = 0; i < ATTN_MMA_NPT; ++i) {
        const int e = tid + i * ATTN_MMA_THREADS;
        const int d = e / ATTN_MMA_OCT, po = (e % ATTN_MMA_OCT) * 8;
        const int gp = p0 + po;
        t.fast[i] = a16 && gp + 8 <= max_pos && (!zero_pad || gp + 8 <= p0 + np);
        t.v[i] = make_uint4(0, 0, 0, 0);
        if (t.fast[i]) t.v[i] = *reinterpret_cast<const uint4 *>(src + (size_t) (dchunk + d) * max_pos + gp);
    }
}

// zero_pad clears the positions past np (the V tile needs it: their probability is 0 and 0 * garbage is not 0).
__device__ __forceinline__ void attn_tile_store(AttnMmaSmem & s, const AttnTile & t, const __half * __restrict__ src,
                                                int dchunk, int p0, int np, int max_pos, bool zero_pad, int tid) {
#pragma unroll
    for (int i = 0; i < ATTN_MMA_NPT; ++i) {
        const int e = tid + i * ATTN_MMA_THREADS;
        const int d = e / ATTN_MMA_OCT, po = (e % ATTN_MMA_OCT) * 8;
        const int gp = p0 + po;
        __half * dst = s.kv + d * ATTN_MMA_SV_LD + po;
        if (t.fast[i]) {
            *reinterpret_cast<uint4 *>(dst) = t.v[i];
        } else {
            const __half * srow = src + (size_t) (dchunk + d) * max_pos + gp;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool ok = gp + j < max_pos && (!zero_pad || gp + j < p0 + np);
                dst[j] = ok ? srow[j] : __ushort_as_half(0);
            }
        }
    }
}

// blockIdx.x = split, blockIdx.y = token.  Token tok sits at position pos0 + tok and attends positions
// 0..pos0+tok; this block takes the split's slice of them and writes its unnormalised output plus its
// softmax max and sum to the split buffers, or (nsplit == 1) the normalised answer to out.
//
// The one body both kernels below run, as a device function so their math cannot drift apart: the only thing
// that differs between chonk_attn_mma_kernel and chonk_attn_mma_kernel_dev is where pos0 and n_pos come from.
__device__ __forceinline__ void chonk_attn_mma_body(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, float * __restrict__ part, float * __restrict__ pm,
        float * __restrict__ pl, float * __restrict__ out, AttnMmaSmem & s) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x, tok = blockIdx.y;
    const int pos = pos0 + tok;
    const int valid = min(pos + 1, n_pos);
    const int p0 = spl * ATTN_MMA_CH;
    const int np = min(ATTN_MMA_CH, valid - p0);
    const size_t slot = (size_t) tok * nsplit + spl;

    if (np <= 0) {
        // An empty split contributes nothing: l = 0 keeps the fold from reading its (unwritten) output.
        if (nsplit > 1 && tid < CHONK_ATTN_HEADS) {
            pm[slot * CHONK_ATTN_HEADS + tid] = -INFINITY;
            pl[slot * CHONK_ATTN_HEADS + tid] = 0.0f;
        }
        return;
    }

    // The quadrant and lane roles of the measured fragment layout.
    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = (quad >> 1) * 8 + rl;   // this lane's A row: a query head
    const int bc = (quad & 1) * 8 + rl;      // this lane's B column: a position (score) or a dim (PV)
    const int wpos = warp * 16;              // the warp's 16-position tile inside the split
    ATTN_MMA_PROF_MARK(0);

    // Both dim stages of the split's K are fetched into registers before anything else happens: the two reads
    // are one round of global latency instead of two, and the q staging below runs inside that round instead
    // of in front of the first tile's.  The staged values and their order are unchanged.
    constexpr int NST = CHONK_ATTN_HDIM / ATTN_MMA_DK;
    static_assert(NST == 2, "both dim stages are prefetched into registers");
    AttnTile tk[2];
    attn_tile_load(tk[0], kc, 0, p0, np, max_pos, false, tid);
    attn_tile_load(tk[1], kc, ATTN_MMA_DK, p0, np, max_pos, false, tid);

    // q as f16 hi + lo for this token, a float4 of dims per thread.  The whole token's q is four float4s a
    // thread, so they are all fetched before any of them is converted: one round of global latency instead of
    // four, and the conversions are the same ones.
    {
        const float * qg = q + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        constexpr int QV = CHONK_ATTN_HEADS * CHONK_ATTN_HDIM / (ATTN_MMA_THREADS * 4);
        static_assert(QV * ATTN_MMA_THREADS * 4 == CHONK_ATTN_HEADS * CHONK_ATTN_HDIM, "q at four dims a thread");
        float4 qv[QV];
#pragma unroll
        for (int i = 0; i < QV; ++i) qv[i] = *reinterpret_cast<const float4 *>(qg + tid * 4 + i * ATTN_MMA_THREADS * 4);
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * ATTN_MMA_THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const float xv[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half hi = __float2half_rn(xv[j]);
                s.qh[h * ATTN_MMA_SQ_LD + d + j] = hi;
                s.ql[h * ATTN_MMA_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
            }
        }
    }
    ATTN_MMA_PROF_MARK(1);

    // Score pass: this warp's 16 positions x all 16 heads, over two dim stages.  A is q (head x 4 dims),
    // B is the cache (4 dims x 16 positions) -- native [dim][pos], so a lane's 4 k halves are 4 separate
    // halves of the tile, one per dim.
    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < np;
    attn_tile_store(s, tk[0], kc, 0, p0, np, max_pos, false, tid);
    __syncthreads();
    for (int i = 0; i < NST; ++i) {
        const int dchunk = i * ATTN_MMA_DK;
        if (active) {
            const __half * bp = s.kv + (wpos + bc);
            for (int k4 = 0; k4 < ATTN_MMA_DK / 4; ++k4) {
                const int kl = 4 * k4;
                unsigned a0, a1, a0l, a1l;
                attn_ld4(s.qh + hd_a * ATTN_MMA_SQ_LD + dchunk + kl, a0, a1);
                attn_ld4(s.ql + hd_a * ATTN_MMA_SQ_LD + dchunk + kl, a0l, a1l);
                const unsigned b0 = attn_pack2(bp[kl * ATTN_MMA_SV_LD], bp[(kl + 1) * ATTN_MMA_SV_LD]);
                const unsigned b1 = attn_pack2(bp[(kl + 2) * ATTN_MMA_SV_LD], bp[(kl + 3) * ATTN_MMA_SV_LD]);
                attn_mma884(sc, a0, a1, b0, b1);
                attn_mma884(sc, a0l, a1l, b0, b1);
            }
        }
        __syncthreads();
        if (i + 1 < NST) {
            attn_tile_store(s, tk[1], kc, dchunk + ATTN_MMA_DK, p0, np, max_pos, false, tid);
            __syncthreads();
        }
    }
    ATTN_MMA_PROF_MARK(2);

    // Scatter the scores (1/16 scale); positions past np are -inf so the softmax below drops them.
    __syncthreads();
    if (active) {
        const int hd0 = (quad >> 1) * 8 + r0;
        const int po0 = wpos + (quad & 1) * 8 + cb;
        float * s0 = s.score + hd0 * ATTN_MMA_SS_LD;
        float * s1 = s.score + (hd0 + 2) * ATTN_MMA_SS_LD;
        const int off[4] = {0, 1, 4, 5};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
            const float v0 = po < np ? sc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
            const float v1 = po < np ? sc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
            s0[po] = v0;
            s1[po] = v1;
        }
    }
    ATTN_MMA_PROF_MARK(3);

    // Both dim stages of the split's V are fetched here, while the softmax below still has the tile buffer to
    // itself: the score pass is done with shared memory, so the V reads overlap the expf and the f16 split
    // rather than sitting in front of the PV pass.
    AttnTile tv[2];
    attn_tile_load(tv[0], vc, 0, p0, np, max_pos, true, tid);
    attn_tile_load(tv[1], vc, ATTN_MMA_DK, p0, np, max_pos, true, tid);

    // Softmax per head over the split's positions: 16 threads (a half warp) per head, 8 positions each.
    // The probabilities are kept unnormalised (exp of score - max) and split into hi + lo halves there;
    // the sum travels with them so the fold (or the store, with one split) divides once at the end.
    __syncthreads();
    {
        const int h = tid >> 4, slot16 = tid & 15;
        float mx = -INFINITY;
        for (int i = slot16; i < np; i += 16) mx = fmaxf(mx, s.score[h * ATTN_MMA_SS_LD + i]);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
        float sum = 0.0f;
        for (int i = slot16; i < np; i += 16) {
            const float e = expf(s.score[h * ATTN_MMA_SS_LD + i] - mx);
            s.score[h * ATTN_MMA_SS_LD + i] = e;
            sum += e;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
        for (int i = slot16; i < np; i += 16) {
            const float e = s.score[h * ATTN_MMA_SS_LD + i];
            const __half hi = __float2half_rn(e);
            s.ph[h * ATTN_MMA_SP_LD + i] = hi;
            s.pl[h * ATTN_MMA_SP_LD + i] = __float2half_rn(e - __half2float(hi));
        }
        // Positions past np get p = 0 so the PV pass can run whole 4-position groups (their v is 0 too).
        for (int i = np + slot16; i < ATTN_MMA_CH; i += 16) {
            s.ph[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
            s.pl[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
        }
        if (slot16 == 0) {
            s.m[h] = mx;
            s.l[h] = sum;
        }
    }
    ATTN_MMA_PROF_MARK(4);

    // PV pass: warp w owns dim groups w (stage 0) and 8 + w (stage 1) of all 16 heads.  A is p
    // (head x 4 positions), B is v (4 positions x 16 dims), so both fragments are 4 adjacent halves.
    float acc[2][8];
    attn_tile_store(s, tv[0], vc, 0, p0, np, max_pos, true, tid);
    __syncthreads();
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        float (&a)[8] = acc[st];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        const __half * aph = s.ph + hd_a * ATTN_MMA_SP_LD;
        const __half * apl = s.pl + hd_a * ATTN_MMA_SP_LD;
        const __half * bv = s.kv + (warp * 16 + bc) * ATTN_MMA_SV_LD;
        for (int k4 = 0; k4 < (np + 3) / 4; ++k4) {
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn_ld4(aph + 4 * k4, a0, a1);
            attn_ld4(apl + 4 * k4, a0l, a1l);
            attn_ld4(bv + 4 * k4, b0, b1);
            attn_mma884(a, a0, a1, b0, b1);
            attn_mma884(a, a0l, a1l, b0, b1);
        }
        __syncthreads();
        if (st + 1 < 2) {
            attn_tile_store(s, tv[1], vc, (st + 1) * ATTN_MMA_DK, p0, np, max_pos, true, tid);
            __syncthreads();
        }
    }
    ATTN_MMA_PROF_MARK(5);

    // The 16 x 256 output through the [head][dim] staging over the (now free) tile, so the global write is
    // contiguous; one split divides by its own sum right here.
    __syncthreads();
    {
        // The staging rows are padded by 8 floats: with a 256-float stride every head lands on the same
        // banks, and the lane's eight scattered writes would serialise.
        constexpr int SLD = CHONK_ATTN_HDIM + 8;
        float * so = reinterpret_cast<float *>(s.kv);
        const int hd0 = (quad >> 1) * 8 + r0;
        const int dm0 = (quad & 1) * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        const float inv0 = nsplit == 1 ? 1.0f / s.l[hd0] : 1.0f;
        const float inv1 = nsplit == 1 ? 1.0f / s.l[hd0 + 2] : 1.0f;
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            float * o0 = so + hd0 * SLD + st * ATTN_MMA_DK + warp * 16 + dm0;
            float * o1 = so + (hd0 + 2) * SLD + st * ATTN_MMA_DK + warp * 16 + dm0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[off[j]] = acc[st][off[j]] * inv0;
                o1[off[j]] = acc[st][off[j] + 2] * inv1;
            }
        }
        __syncthreads();
        ATTN_MMA_PROF_MARK(6);
        float * dst = nsplit == 1 ? out + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM
                                 : part + slot * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        for (int e = tid; e < CHONK_ATTN_HEADS * CHONK_ATTN_HDIM / 4; e += ATTN_MMA_THREADS) {
            const int h = e >> 6, d = (e & 63) * 4;
            *reinterpret_cast<float4 *>(dst + h * CHONK_ATTN_HDIM + d) =
                    *reinterpret_cast<const float4 *>(so + h * SLD + d);
        }
        if (nsplit > 1 && tid < CHONK_ATTN_HEADS) {
            pm[slot * CHONK_ATTN_HEADS + tid] = s.m[tid];
            pl[slot * CHONK_ATTN_HEADS + tid] = s.l[tid];
        }
    }
    ATTN_MMA_PROF_MARK(7);
}

// The launch-time-positioned form: the decode loop knows pos0 and n_pos on the host, so they are kernel arguments.
__global__ void __launch_bounds__(ATTN_MMA_THREADS) chonk_attn_mma_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, float * __restrict__ part, float * __restrict__ pm,
        float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    chonk_attn_mma_body(q, kc, vc, pos0, n_pos, max_pos, nsplit, part, pm, pl, out,
                        *reinterpret_cast<AttnMmaSmem *>(smem_raw));
}

// The graph form: (pos0, n_pos) is one int2 in device memory, so a captured launch replays for whatever position
// the device holds -- a different lane, the next decode step -- with no host work.  nsplit stays a launch-time
// value (the grid's x is it): it must be chonk_attn_mma_splits() for the *largest* range any lane will pass
// (i.e. ceil of longest valid range over ATTN_MMA_CH, ATTN_MMA_MAXSPLIT at the cap).  Both roundings are safe:
// a split whose slice starts past the range is empty and writes m = -inf, l = 0, which the fold drops (it costs
// the launch, not the answer), while one split too few would silently drop the tail of the softmax -- so the
// caller sizes for the maximum, which is what the 2048-position case always needs anyway.
__global__ void __launch_bounds__(ATTN_MMA_THREADS) chonk_attn_mma_kernel_dev(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        const int2 * __restrict__ pos, int max_pos, int nsplit, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    // One 8-byte load, uniform across the grid.  n_pos is clamped to the cache's length, the one read bound the
    // host wrapper used to enforce; pos0 + n_tok <= max_pos stays the caller's promise (as it always was).
    const int2 pv = *pos;
    chonk_attn_mma_body(q, kc, vc, pv.x, min(pv.y, max_pos), max_pos, nsplit, part, pm, pl, out,
                        *reinterpret_cast<AttnMmaSmem *>(smem_raw));
}

// Fold a call's splits: a block per (token, head), 64 threads of 4 dims each, so the split buffers are read by
// one block per head instead of one block per call.
//
// A split's max and sum give its weight, so the result is the softmax over the whole causal range, normalised
// once.  All of a split's partial output is a single float4 per thread, and every split's is fetched before any
// weight is computed: the reads are then one round of global latency wide instead of the sixteen strided ones a
// split-at-a-time order walks through, which is most of what this kernel used to cost at 16 splits.  The
// arithmetic is the previous kernel's, term for term and in split order -- including the `w * invl` product and
// the skip of a term whose weight is zero, which is kept as an add of an exact zero, since a split past the
// call's count (or one that came out empty, l = 0, m = -inf) has no partial output written and must not reach
// the sum.  That is what keeps the fold's answer bit-identical to the split-at-a-time form's.
constexpr int ATTN_MMA_FOLD_TB = 64;
static_assert(ATTN_MMA_FOLD_TB * 4 == CHONK_ATTN_HDIM, "one block folds a whole head");

__global__ __launch_bounds__(ATTN_MMA_FOLD_TB) void chonk_attn_mma_fold_kernel(
        const float * __restrict__ part, const float * __restrict__ pm, const float * __restrict__ pl, int nsplit,
        float * __restrict__ out) {
    const int h = blockIdx.x, tok = blockIdx.y, d0 = threadIdx.x * 4;
    // Reading past the call's splits is avoided by clamping the index; those weights are then zero, and their
    // registers are zeroed here so the add that follows is exact.
    const int last = nsplit - 1;
    float4 ps[ATTN_MMA_MAXSPLIT];
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        ps[sp] = sp < nsplit ? *reinterpret_cast<const float4 *>(
                                       part + (((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h) * CHONK_ATTN_HDIM + d0)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float mx = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        mx = sp < nsplit ? fmaxf(mx, pm[((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h]) : mx;
    }
    float w[ATTN_MMA_MAXSPLIT], lsum = 0.0f;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        const size_t k = ((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h;
        w[sp] = sp < nsplit ? expf(pm[k] - mx) : 0.0f;
        lsum += w[sp] * pl[k];
    }
    const float invl = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const float ww = w[sp] * invl;
        const float4 v = ww == 0.0f ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : ps[sp];
        acc.x += ww * v.x;
        acc.y += ww * v.y;
        acc.z += ww * v.z;
        acc.w += ww * v.w;
    }
    *reinterpret_cast<float4 *>(out + ((size_t) tok * CHONK_ATTN_HEADS + h) * CHONK_ATTN_HDIM + d0) = acc;
}

// ---------------------------------------------------------------------------------------------------------------
// A card's own query heads only.  The 2-card plan splits the 16 query heads between the cards (8 each: b.nhead and
// b.head0), and the kernel above computes all 16 on every call -- half of that work belongs to the peer's heads and
// is thrown away by the caller.  The kernels below take a head range (head0, hvalid <= 8) and compute only those
// heads; chonk_attn_mma's 16-head API and kernels stay byte for byte what they were for every existing caller.
//
// The HMMA layout is reused rather than shrunk: an m8n8k4 instruction's four quadrants are independent 8 x 8 tiles,
// so with an 8-head tile the old row half (the two head halves of the output) becomes four 8-position column
// groups: quadrant q covers positions q*8..q*8+7 for the same eight heads.  One warp then scores 8 heads x 32
// positions, and the four warps of a CTA cover the 128-position split.  The PV pass uses the same trick on its
// column (dim) axis: one warp computes 8 heads x 32 dims, and the four warps cover 128 dims; blockIdx.z selects
// which 128-dim half of the 256-dim output the CTA writes (so 2 CTAs per split run on separate SMs).
//
// That dim split changes no arithmetic: each score and each output element accumulates the same k4 groups in the
// same order, the softmax uses the same 16 threads per head and the same shfl_xor tree, and the fold is the same
// per-head sum over splits.  A call's output is bit-identical to the 16-head kernel's own heads, and the extra
// CTA doubles the SM count at every context length without moving a split boundary.
constexpr int ATTN_MMA8_HEADS = 8;
constexpr int ATTN_MMA8_WARPS = ATTN_MMA_CH / 32;   // 4 warps, 32 positions each = the 128-position split
constexpr int ATTN_MMA8_THREADS = 32 * ATTN_MMA8_WARPS;
constexpr int ATTN_MMA8_DG = CHONK_ATTN_HDIM / ATTN_MMA_DK;   // 2 dim groups, one CTA each
constexpr int ATTN_MMA8_OCT = ATTN_MMA_CH / 8;
constexpr int ATTN_MMA8_NPT = ATTN_MMA_DK * ATTN_MMA8_OCT / ATTN_MMA8_THREADS;
constexpr int ATTN_MMA8_SLD = ATTN_MMA_DK + 8;
static_assert(ATTN_MMA8_WARPS * 32 == ATTN_MMA_CH, "four 32-position warps cover the split");
static_assert(ATTN_MMA8_DG == 2, "two dim halves of the head dim");
static_assert(ATTN_MMA8_NPT * ATTN_MMA8_THREADS == ATTN_MMA_DK * ATTN_MMA8_OCT, "a tile per thread");
static_assert(ATTN_MMA8_DG * ATTN_MMA_DK == CHONK_ATTN_HDIM, "dim groups cover the head dim");

struct AttnMma8Smem {
    __half qh[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ql[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ph[ATTN_MMA8_HEADS * ATTN_MMA_SP_LD];
    __half pl[ATTN_MMA8_HEADS * ATTN_MMA_SP_LD];
    float score[ATTN_MMA8_HEADS * ATTN_MMA_SS_LD];
    float m[ATTN_MMA8_HEADS], l[ATTN_MMA8_HEADS];
    union {
        __half kv[ATTN_MMA_DK * ATTN_MMA_SV_LD];          // one K stage, then this CTA's V half
        float so[ATTN_MMA8_HEADS * ATTN_MMA8_SLD];        // [head][dim] output staging after the PV pass
    };
};
constexpr size_t ATTN_MMA8_SMEM = sizeof(AttnMma8Smem);

struct AttnTile8 {
    uint4 v[ATTN_MMA8_NPT];
    bool fast[ATTN_MMA8_NPT];
};

// Position chunks a tile needs: the score warps read up to the next 32-position boundary; the PV pass reads
// up to the next 4-position group.  Skipping the rest saves the cache reads (and stores) a short context never
// uses; stale shared memory past the bound is never read.
__device__ __forceinline__ int attn8_pos_lim(int np, bool zero_pad) {
    if (zero_pad) return (np + 3) & ~3;
    const int a = (np + 31) & ~31;
    return a < ATTN_MMA_CH ? a : ATTN_MMA_CH;
}

__device__ __forceinline__ void attn8_tile_load(AttnTile8 & t, const __half * __restrict__ src, int dchunk, int p0,
                                                int np, int max_pos, bool zero_pad, int tid) {
    const bool a16 = (max_pos % 8) == 0;
    const int lim = attn8_pos_lim(np, zero_pad);
#pragma unroll
    for (int i = 0; i < ATTN_MMA8_NPT; ++i) {
        const int e = tid + i * ATTN_MMA8_THREADS;
        const int d = e / ATTN_MMA8_OCT, po = (e % ATTN_MMA8_OCT) * 8;
        const int gp = p0 + po;
        t.v[i] = make_uint4(0, 0, 0, 0);
        t.fast[i] = a16 && po + 8 <= lim && gp + 8 <= max_pos && (!zero_pad || gp + 8 <= p0 + np);
        if (t.fast[i]) t.v[i] = *reinterpret_cast<const uint4 *>(src + (size_t) (dchunk + d) * max_pos + gp);
    }
}

// Tile into [dim][pos] (positions contiguous, the PV fragment's k order; K's score fragment gathers the four dims).
// zero_pad (V) clears the positions past np; K reads up to the next 32-position warp boundary and zeroes only
// positions past the cache's max_pos.
__device__ __forceinline__ void attn8_tile_store(AttnMma8Smem & s, const AttnTile8 & t, const __half * __restrict__ src,
                                                 int dchunk, int p0, int np, int max_pos, bool zero_pad, int tid) {
    const int lim = attn8_pos_lim(np, zero_pad);
#pragma unroll
    for (int i = 0; i < ATTN_MMA8_NPT; ++i) {
        const int e = tid + i * ATTN_MMA8_THREADS;
        const int d = e / ATTN_MMA8_OCT, po = (e % ATTN_MMA8_OCT) * 8;
        if (po >= lim) continue;
        const int gp = p0 + po;
        __half * dst = s.kv + d * ATTN_MMA_SV_LD + po;
        if (t.fast[i]) {
            *reinterpret_cast<uint4 *>(dst) = t.v[i];
        } else {
            const __half * srow = src + (size_t) (dchunk + d) * max_pos + gp;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool ok = po + j < lim && gp + j < max_pos && (!zero_pad || gp + j < p0 + np);
                dst[j] = ok ? srow[j] : __ushort_as_half(0);
            }
        }
    }
}

// One score k4 group's fragments: q hi + lo (head row, four dims) and the cache's four dims at this lane's
// position.  Split out of the loop so the next group's shared reads can be issued ahead of the current HMMAs.
__device__ __forceinline__ void attn8_score_frag(const __half * qh, const __half * ql, const __half * bp, int k4,
                                                 unsigned & a0, unsigned & a1, unsigned & a0l, unsigned & a1l,
                                                 unsigned & b0, unsigned & b1) {
    const int kl = 4 * k4;
    attn_ld4(qh + kl, a0, a1);
    attn_ld4(ql + kl, a0l, a1l);
    b0 = attn_pack2(bp[kl * ATTN_MMA_SV_LD], bp[(kl + 1) * ATTN_MMA_SV_LD]);
    b1 = attn_pack2(bp[(kl + 2) * ATTN_MMA_SV_LD], bp[(kl + 3) * ATTN_MMA_SV_LD]);
}

// blockIdx.x = split, blockIdx.y = token, blockIdx.z = dim group.  q and out are full [tok][16][256] rows; only
// heads [head0, head0 + hvalid) are read and written (hvalid <= 8, head0 + hvalid <= 16).
__device__ __forceinline__ void chonk_attn_mma8_body(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out, AttnMma8Smem & s) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x, tok = blockIdx.y, dg = blockIdx.z;
    const int pos = pos0 + tok;
    const int valid = min(pos + 1, n_pos);
    const int p0 = spl * ATTN_MMA_CH;
    const int np = min(ATTN_MMA_CH, valid - p0);
    const size_t slot = (size_t) tok * nsplit + spl;

    if (np <= 0) {
        if (nsplit > 1 && dg == 0 && tid < hvalid) {
            const size_t k = slot * CHONK_ATTN_HEADS + head0 + tid;
            pm[k] = -INFINITY;
            pl[k] = 0.0f;
        }
        return;
    }

    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = rl;                     // this lane's A row: head 0..7 in every quadrant
    const int bc = quad * 8 + rl;            // this lane's B column inside the warp's 32-column group
    const int wpos = warp * 32;              // this warp's 32-position score tile

    // K stage 0 and q are fetched into registers together (one round of global latency); q is stored while the
    // stage-0 tile lands in the buffer, and stage 1 / V are loaded into the same registers during the preceding
    // stage's HMMAs so each staging round hides behind the compute before its store.
    AttnTile8 t;
    attn8_tile_load(t, kc, 0, p0, np, max_pos, false, tid);
    {
        constexpr int QV = ATTN_MMA8_HEADS * CHONK_ATTN_HDIM / (ATTN_MMA8_THREADS * 4);
        static_assert(QV * ATTN_MMA8_THREADS * 4 == ATTN_MMA8_HEADS * CHONK_ATTN_HDIM, "q at four dims a thread");
        const float * qg = q + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        float4 qv[QV];
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * ATTN_MMA8_THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            qv[i] = h < hvalid ? *reinterpret_cast<const float4 *>(
                                         qg + (size_t) (head0 + h) * CHONK_ATTN_HDIM + d)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * ATTN_MMA8_THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const float xv[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half hi = __float2half_rn(xv[j]);
                s.qh[h * ATTN_MMA_SQ_LD + d + j] = hi;
                s.ql[h * ATTN_MMA_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
            }
        }
    }
    attn8_tile_store(s, t, kc, 0, p0, np, max_pos, false, tid);
    __syncthreads();

    // Score pass over the two dim stages.  A is q (head x 4 dims), B is the cache (4 dims x position).
    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < np;
    {
        attn8_tile_load(t, kc, ATTN_MMA_DK, p0, np, max_pos, false, tid);
        if (active) {
            const __half * qh = s.qh + hd_a * ATTN_MMA_SQ_LD;
            const __half * ql = s.ql + hd_a * ATTN_MMA_SQ_LD;
            const __half * bp = s.kv + (wpos + bc);
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn8_score_frag(qh, ql, bp, 0, a0, a1, a0l, a1l, b0, b1);
#pragma unroll
            for (int k4 = 0; k4 < ATTN_MMA_DK / 4; ++k4) {
                unsigned na0 = 0, na1 = 0, na0l = 0, na1l = 0, nb0 = 0, nb1 = 0;
                if (k4 + 1 < ATTN_MMA_DK / 4) attn8_score_frag(qh, ql, bp, k4 + 1, na0, na1, na0l, na1l, nb0, nb1);
                attn_mma884(sc, a0, a1, b0, b1);
                attn_mma884(sc, a0l, a1l, b0, b1);
                a0 = na0; a1 = na1; a0l = na0l; a1l = na1l; b0 = nb0; b1 = nb1;
            }
        }
        __syncthreads();
        attn8_tile_store(s, t, kc, ATTN_MMA_DK, p0, np, max_pos, false, tid);
        __syncthreads();
        attn8_tile_load(t, vc, dg * ATTN_MMA_DK, p0, np, max_pos, true, tid);
        if (active) {
            const __half * qh = s.qh + hd_a * ATTN_MMA_SQ_LD + ATTN_MMA_DK;
            const __half * ql = s.ql + hd_a * ATTN_MMA_SQ_LD + ATTN_MMA_DK;
            const __half * bp = s.kv + (wpos + bc);
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn8_score_frag(qh, ql, bp, 0, a0, a1, a0l, a1l, b0, b1);
#pragma unroll
            for (int k4 = 0; k4 < ATTN_MMA_DK / 4; ++k4) {
                unsigned na0 = 0, na1 = 0, na0l = 0, na1l = 0, nb0 = 0, nb1 = 0;
                if (k4 + 1 < ATTN_MMA_DK / 4) attn8_score_frag(qh, ql, bp, k4 + 1, na0, na1, na0l, na1l, nb0, nb1);
                attn_mma884(sc, a0, a1, b0, b1);
                attn_mma884(sc, a0l, a1l, b0, b1);
                a0 = na0; a1 = na1; a0l = na0l; a1l = na1l; b0 = nb0; b1 = nb1;
            }
        }
    }
    __syncthreads();

    // Scatter the scores (1/16 scale); positions past np are -inf so the softmax below drops them.
    if (active) {
        const int hd0 = r0;
        const int po0 = wpos + quad * 8 + cb;
        float * s0 = s.score + hd0 * ATTN_MMA_SS_LD;
        float * s1 = s.score + (hd0 + 2) * ATTN_MMA_SS_LD;
        const int off[4] = {0, 1, 4, 5};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
            const float v0 = po < np ? sc[off[j]] * CHONK_ATTN_SCALE : -INFINITY;
            const float v1 = po < np ? sc[off[j] + 2] * CHONK_ATTN_SCALE : -INFINITY;
            s0[po] = v0;
            s1[po] = v1;
        }
    }
    __syncthreads();

    // Softmax per head over the split's positions: 16 threads per head, 8 positions each (same thread split and
    // reduction tree as the 16-head kernel, so each head's max, sum and hi+lo probabilities are bit-identical).
    {
        const int h = tid >> 4, slot16 = tid & 15;
        if (np == ATTN_MMA_CH) {
            // A full split is the common case: keep all eight scores in registers so the eight expf calls issue
            // back to back instead of one at a time behind the runtime loop and the sum chain.
            float sv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) sv[j] = s.score[h * ATTN_MMA_SS_LD + slot16 + j * 16];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, sv[j]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            float ev[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ev[j] = expf(sv[j] - mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += ev[j];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half hi = __float2half_rn(ev[j]);
                s.ph[h * ATTN_MMA_SP_LD + slot16 + j * 16] = hi;
                s.pl[h * ATTN_MMA_SP_LD + slot16 + j * 16] = __float2half_rn(ev[j] - __half2float(hi));
            }
            if (slot16 == 0) {
                s.m[h] = mx;
                s.l[h] = sum;
            }
        } else {
            float mx = -INFINITY;
            for (int i = slot16; i < np; i += 16) mx = fmaxf(mx, s.score[h * ATTN_MMA_SS_LD + i]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            float sum = 0.0f;
            for (int i = slot16; i < np; i += 16) {
                const float e = expf(s.score[h * ATTN_MMA_SS_LD + i] - mx);
                s.score[h * ATTN_MMA_SS_LD + i] = e;
                sum += e;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            for (int i = slot16; i < np; i += 16) {
                const float e = s.score[h * ATTN_MMA_SS_LD + i];
                const __half hi = __float2half_rn(e);
                s.ph[h * ATTN_MMA_SP_LD + i] = hi;
                s.pl[h * ATTN_MMA_SP_LD + i] = __float2half_rn(e - __half2float(hi));
            }
            // Only the positions the last 4-position PV group reads need to be zero past np.
            const int npad = (np + 3) & ~3;
            for (int i = np + slot16; i < npad; i += 16) {
                s.ph[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
                s.pl[h * ATTN_MMA_SP_LD + i] = __ushort_as_half(0);
            }
            if (slot16 == 0) {
                s.m[h] = mx;
                s.l[h] = sum;
            }
        }
    }
    attn8_tile_store(s, t, vc, dg * ATTN_MMA_DK, p0, np, max_pos, true, tid);
    __syncthreads();

    // PV pass: A is p (head x 4 positions), B is v (4 positions x dim), this CTA's 128 dims across four warps.
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    {
        const __half * aph = s.ph + hd_a * ATTN_MMA_SP_LD;
        const __half * apl = s.pl + hd_a * ATTN_MMA_SP_LD;
        const __half * bv = s.kv + (warp * 32 + bc) * ATTN_MMA_SV_LD;
        for (int k4 = 0; k4 < (np + 3) / 4; ++k4) {
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn_ld4(aph + 4 * k4, a0, a1);
            attn_ld4(apl + 4 * k4, a0l, a1l);
            attn_ld4(bv + 4 * k4, b0, b1);
            attn_mma884(acc, a0, a1, b0, b1);
            attn_mma884(acc, a0l, a1l, b0, b1);
        }
    }
    __syncthreads();

    // Output through the [head][dim] staging over the now-free tile buffer; a single split normalises here.
    {
        float * so = s.so;
        const int hd0 = r0;
        const int dm0 = warp * 32 + quad * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        const float inv0 = nsplit == 1 ? 1.0f / s.l[hd0] : 1.0f;
        const float inv1 = nsplit == 1 ? 1.0f / s.l[hd0 + 2] : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            so[hd0 * ATTN_MMA8_SLD + dm0 + off[j]] = acc[off[j]] * inv0;
            so[(hd0 + 2) * ATTN_MMA8_SLD + dm0 + off[j]] = acc[off[j] + 2] * inv1;
        }
        __syncthreads();
        const int dim0 = dg * ATTN_MMA_DK;
        float * dst = nsplit == 1 ? out + ((size_t) tok * CHONK_ATTN_HEADS + head0) * CHONK_ATTN_HDIM + dim0
                                 : part + ((slot * CHONK_ATTN_HEADS + head0) * CHONK_ATTN_HDIM) + dim0;
        for (int e = tid; e < hvalid * ATTN_MMA_DK / 4; e += ATTN_MMA8_THREADS) {
            const int h = e >> 5, d = (e & 31) * 4;
            *reinterpret_cast<float4 *>(dst + (size_t) h * CHONK_ATTN_HDIM + d) =
                    *reinterpret_cast<const float4 *>(so + h * ATTN_MMA8_SLD + d);
        }
        if (nsplit > 1 && dg == 0 && tid < hvalid) {
            const size_t k = slot * CHONK_ATTN_HEADS + head0 + tid;
            pm[k] = s.m[tid];
            pl[k] = s.l[tid];
        }
    }
}

__global__ void __launch_bounds__(ATTN_MMA8_THREADS) chonk_attn_mma8_kernel(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos0, int n_pos, int max_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    chonk_attn_mma8_body(q, kc, vc, pos0, n_pos, max_pos, nsplit, head0, hvalid, part, pm, pl, out,
                         *reinterpret_cast<AttnMma8Smem *>(smem_raw));
}

__global__ void __launch_bounds__(ATTN_MMA8_THREADS) chonk_attn_mma8_kernel_dev(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        const int2 * __restrict__ pos, int max_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    const int2 pv = *pos;
    chonk_attn_mma8_body(q, kc, vc, pv.x, min(pv.y, max_pos), max_pos, nsplit, head0, hvalid, part, pm, pl, out,
                         *reinterpret_cast<AttnMma8Smem *>(smem_raw));
}

// Fold for a head range: one 64-dim block per dim half (so 8 heads x 4 dim blocks = 32 blocks for a card), 64
// threads of one dim each.  The split-order arithmetic is chonk_attn_mma_fold_kernel's term for term, for one dim
// per thread instead of four: same MAXSPLIT iterations, same clamp of the read of an absent split, same skip of a
// zero weight, so each element is bit-identical to that kernel's.
constexpr int ATTN_MMA_FOLD8_TB = 64;
constexpr int ATTN_MMA_FOLD8_DB = CHONK_ATTN_HDIM / ATTN_MMA_FOLD8_TB;   // 4 dim blocks

__global__ __launch_bounds__(ATTN_MMA_FOLD8_TB) void chonk_attn_mma_fold_heads_kernel(
        const float * __restrict__ part, const float * __restrict__ pm, const float * __restrict__ pl, int nsplit,
        int head0, float * __restrict__ out) {
    const int h = head0 + blockIdx.x, tok = blockIdx.y, d = blockIdx.z * ATTN_MMA_FOLD8_TB + threadIdx.x;
    const int last = nsplit - 1;
    float ps[ATTN_MMA_MAXSPLIT];
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        ps[sp] = sp < nsplit ? part[(((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h) * CHONK_ATTN_HDIM + d]
                             : 0.0f;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        mx = sp < nsplit ? fmaxf(mx, pm[((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h]) : mx;
    }
    float w[ATTN_MMA_MAXSPLIT], lsum = 0.0f;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        const size_t k = ((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h;
        w[sp] = sp < nsplit ? expf(pm[k] - mx) : 0.0f;
        lsum += w[sp] * pl[k];
    }
    const float invl = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_MAXSPLIT; ++sp) {
        const float ww = w[sp] * invl;
        const float v = ww == 0.0f ? 0.0f : ps[sp];
        acc += ww * v;
    }
    out[((size_t) tok * CHONK_ATTN_HEADS + h) * CHONK_ATTN_HDIM + d] = acc;
}

// ---------------------------------------------------------------------------------------------------------------
// Decode fast path (opt-in via chonk_attn_mma_heads(..., fast=true)).  It differs from the exact kernels above in
// how the 256-dim dot product is split across the CTA's warps and in its split width (64 positions instead of 128),
// so its output is within the hi+lo tensor-core accuracy but not bit-identical to the 16-head kernel; it is admitted
// by the end-to-end token identity gates, not the memcmp test.  The split is chosen for the SM array: at 512
// positions 8 CTAs (was 4), at 2048 32 CTAs (was 16), each with eight warps -- one 32-dim slice of the head dim per
// warp for the score pass (partial sums reduced across the eight warps), one warp per query head for the softmax,
// and one 32-dim slice per warp for PV.  The split workspace is the compact 8-head layout and takes exactly the
// same bytes as the full 16-head layout at twice the split count (32 * 8 heads == 16 * 16 heads), so the decode
// workspace allocation is unchanged.
constexpr int ATTN_MMA_F_MAXSPLIT = 32;   // 2048 positions at 64 (or 1024 at 32): the fold's warp of weights
constexpr int ATTN_MMA_F_WARPS = 8;
constexpr int ATTN_MMA_F_THREADS = 32 * ATTN_MMA_F_WARPS;
constexpr int ATTN_MMA_F_SLD = CHONK_ATTN_HDIM + 8;
static_assert(ATTN_MMA_F_WARPS == ATTN_MMA8_HEADS, "one warp per owned head for the softmax");

template <int CH> struct AttnMmaFastSmemT {
    static_assert(CH == 32 || CH == 64, "fast split width: 32 or 64 positions");
    static constexpr int SV_LD = CH + 8;
    __half qh[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ql[ATTN_MMA8_HEADS * ATTN_MMA_SQ_LD];
    __half ph[ATTN_MMA8_HEADS * SV_LD];
    __half pl[ATTN_MMA8_HEADS * SV_LD];
    float score[ATTN_MMA8_HEADS * SV_LD];
    float part[ATTN_MMA_F_WARPS * ATTN_MMA8_HEADS * CH];   // [warp][head][pos]
    float m[ATTN_MMA8_HEADS], l[ATTN_MMA8_HEADS];
    union {
        __half kv[CHONK_ATTN_HDIM * SV_LD];                // K then V, all 256 dims x CH positions
        float so[ATTN_MMA8_HEADS * ATTN_MMA_F_SLD];        // [head][dim] output staging
    };
};

template <int CH> struct AttnTileFT {
    static constexpr int OCT = CH / 8;
    static constexpr int NPT = CHONK_ATTN_HDIM * OCT / ATTN_MMA_F_THREADS;
    uint4 v[NPT];
    bool fast[NPT];
};

template <int CH> __device__ __forceinline__ int attnf_pos_lim(int np, bool zero_pad) {
    if (zero_pad) return (np + 3) & ~3;
    return np <= 32 ? 32 : CH;
}

template <int CH> __device__ __forceinline__ void attnf_tile_load(AttnTileFT<CH> & t, const __half * __restrict__ src,
                                                                  int p0, int np, int max_pos, bool zero_pad,
                                                                  int tid) {
    constexpr int OCT = CH / 8, NPT = CHONK_ATTN_HDIM * OCT / ATTN_MMA_F_THREADS;
    const bool a16 = (max_pos % 8) == 0;
    const int lim = attnf_pos_lim<CH>(np, zero_pad);
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int e = tid + i * ATTN_MMA_F_THREADS;
        const int d = e / OCT, po = (e % OCT) * 8;
        const int gp = p0 + po;
        t.v[i] = make_uint4(0, 0, 0, 0);
        t.fast[i] = a16 && po + 8 <= lim && gp + 8 <= max_pos && (!zero_pad || gp + 8 <= p0 + np);
        if (t.fast[i]) t.v[i] = *reinterpret_cast<const uint4 *>(src + (size_t) d * max_pos + gp);
    }
}

template <int CH> __device__ __forceinline__ void attnf_tile_store(AttnMmaFastSmemT<CH> & s,
                                                                  const AttnTileFT<CH> & t,
                                                                  const __half * __restrict__ src, int p0, int np,
                                                                  int max_pos, bool zero_pad, int tid) {
    constexpr int OCT = CH / 8, NPT = CHONK_ATTN_HDIM * OCT / ATTN_MMA_F_THREADS, SV_LD = CH + 8;
    const int lim = attnf_pos_lim<CH>(np, zero_pad);
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int e = tid + i * ATTN_MMA_F_THREADS;
        const int d = e / OCT, po = (e % OCT) * 8;
        if (po >= lim) continue;
        const int gp = p0 + po;
        __half * dst = s.kv + d * SV_LD + po;
        if (t.fast[i]) {
            *reinterpret_cast<uint4 *>(dst) = t.v[i];
        } else {
            const __half * srow = src + (size_t) d * max_pos + gp;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool ok = po + j < lim && gp + j < max_pos && (!zero_pad || gp + j < p0 + np);
                dst[j] = ok ? srow[j] : __ushort_as_half(0);
            }
        }
    }
}

template <int CH>
__device__ __forceinline__ void chonk_attn_mma_fast_body(
        const float * __restrict__ q, __half * kc, __half * vc,
        int pos0, int n_pos, int max_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out, AttnMmaFastSmemT<CH> & s,
        const float * __restrict__ k_new, const float * __restrict__ v_new, int append_pos) {
    constexpr int SV_LD = CH + 8;
    constexpr int NG = CH / 32;   // 32-position groups per split: 1 for CH=32, 2 for CH=64
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x, tok = blockIdx.y;
    const int pos = pos0 + tok;
    const int valid = min(pos + 1, n_pos);
    const int p0 = spl * CH;
    const int np = min(CH, valid - p0);
    const size_t slot = (size_t) tok * nsplit + spl;

    if (np <= 0) {
        if (nsplit > 1 && tid < hvalid) {
            pm[slot * ATTN_MMA8_HEADS + tid] = -INFINITY;
            pl[slot * ATTN_MMA8_HEADS + tid] = 0.0f;
        }
        return;
    }
    // The decode call's KV append rides in this launch: the split that stages append_pos's column writes the
    // cache entry first (the same __float2half_rn bytes chonk_attn_append stores), then the barrier makes it
    // visible before the tile load reads it.
    if (k_new != nullptr && p0 <= append_pos && append_pos < p0 + CH) {
        kc[(size_t) tid * max_pos + append_pos] = __float2half_rn(k_new[tid]);
        vc[(size_t) tid * max_pos + append_pos] = __float2half_rn(v_new[tid]);
        __syncthreads();
    }

    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = rl;
    const int bc = quad * 8 + rl;

    AttnTileFT<CH> tk;
    attnf_tile_load<CH>(tk, kc, p0, np, max_pos, false, tid);
    {
        constexpr int QV = ATTN_MMA8_HEADS * CHONK_ATTN_HDIM / (ATTN_MMA_F_THREADS * 4);
        static_assert(QV * ATTN_MMA_F_THREADS * 4 == ATTN_MMA8_HEADS * CHONK_ATTN_HDIM, "q at four dims a thread");
        const float * qg = q + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        float4 qv[QV];
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * ATTN_MMA_F_THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            qv[i] = h < hvalid ? *reinterpret_cast<const float4 *>(
                                         qg + (size_t) (head0 + h) * CHONK_ATTN_HDIM + d)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < QV; ++i) {
            const int e = tid * 4 + i * ATTN_MMA_F_THREADS * 4;
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const float xv[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half hi = __float2half_rn(xv[j]);
                s.qh[h * ATTN_MMA_SQ_LD + d + j] = hi;
                s.ql[h * ATTN_MMA_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
            }
        }
    }
    attnf_tile_store<CH>(s, tk, kc, p0, np, max_pos, false, tid);
    __syncthreads();
    // V is fetched into registers now; its store waits until every warp has finished reading K from the shared tile.
    AttnTileFT<CH> tv;
    attnf_tile_load<CH>(tv, vc, p0, np, max_pos, true, tid);

    // Score: warp w owns dims [32w, 32w+32); each lane's position tiles are the NG 32-position groups.
    float sc[NG][8] = {};
    {
        const __half * qh = s.qh + hd_a * ATTN_MMA_SQ_LD + warp * 32;
        const __half * ql = s.ql + hd_a * ATTN_MMA_SQ_LD + warp * 32;
#pragma unroll
        for (int k4 = 0; k4 < 32 / 4; ++k4) {
            const int kl = 4 * k4;
            unsigned a0, a1, a0l, a1l;
            attn_ld4(qh + kl, a0, a1);
            attn_ld4(ql + kl, a0l, a1l);
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g * 32 < np) {
                    const __half * bp = s.kv + (warp * 32) * SV_LD + g * 32 + bc;
                    const unsigned b0 = attn_pack2(bp[kl * SV_LD], bp[(kl + 1) * SV_LD]);
                    const unsigned b1 = attn_pack2(bp[(kl + 2) * SV_LD], bp[(kl + 3) * SV_LD]);
                    attn_mma884(sc[g], a0, a1, b0, b1);
                    attn_mma884(sc[g], a0l, a1l, b0, b1);
                }
            }
        }
    }
    // Scatter each warp's partial scores into [warp][head][pos]; the reduction below sums the eight warps in order.
    {
        const int off[4] = {0, 1, 4, 5};
        const int po0 = quad * 8 + cb;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g * 32 < np) {
                    const int p = g * 32 + po;
                    s.part[((warp * ATTN_MMA8_HEADS + r0) * CH) + p] = sc[g][off[j]];
                    s.part[((warp * ATTN_MMA8_HEADS + r0 + 2) * CH) + p] = sc[g][off[j] + 2];
                }
            }
        }
    }
    __syncthreads();
    attnf_tile_store<CH>(s, tv, vc, p0, np, max_pos, true, tid);
    // Reduce the eight dim-slice partials into the scaled scores (masking positions past np in the softmax).
    for (int e = tid; e < ATTN_MMA8_HEADS * CH; e += ATTN_MMA_F_THREADS) {
        const int h = e / CH, p = e % CH;
        if (p < np) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < ATTN_MMA_F_WARPS; ++w) v += s.part[((w * ATTN_MMA8_HEADS + h) * CH) + p];
            s.score[h * SV_LD + p] = v * CHONK_ATTN_SCALE;
        }
    }
    __syncthreads();
    // Softmax: one warp per head, NG positions per lane.
    {
        const int h = warp;
        float sv[NG], ev[NG];
        float mx = -INFINITY;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int p = lane + g * 32;
            sv[g] = p < np ? s.score[h * SV_LD + p] : -INFINITY;
            mx = fmaxf(mx, sv[g]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        float sum = 0.0f;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int p = lane + g * 32;
            ev[g] = p < np ? expf(sv[g] - mx) : 0.0f;
            sum += ev[g];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        const int npad = (np + 3) & ~3;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int p = lane + g * 32;
            if (p < np) {
                const __half hi = __float2half_rn(ev[g]);
                s.ph[h * SV_LD + p] = hi;
                s.pl[h * SV_LD + p] = __float2half_rn(ev[g] - __half2float(hi));
            } else if (p < npad) {
                s.ph[h * SV_LD + p] = __ushort_as_half(0);
                s.pl[h * SV_LD + p] = __ushort_as_half(0);
            }
        }
        if (lane == 0) {
            s.m[h] = mx;
            s.l[h] = sum;
        }
    }
    __syncthreads();
    // PV: warp w owns dims [32w, 32w+32), all eight heads; k4 walks the split's positions.
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    {
        const __half * aph = s.ph + hd_a * SV_LD;
        const __half * apl = s.pl + hd_a * SV_LD;
        const __half * bv = s.kv + (warp * 32 + bc) * SV_LD;
        for (int k4 = 0; k4 < (np + 3) / 4; ++k4) {
            unsigned a0, a1, a0l, a1l, b0, b1;
            attn_ld4(aph + 4 * k4, a0, a1);
            attn_ld4(apl + 4 * k4, a0l, a1l);
            attn_ld4(bv + 4 * k4, b0, b1);
            attn_mma884(acc, a0, a1, b0, b1);
            attn_mma884(acc, a0l, a1l, b0, b1);
        }
    }
    __syncthreads();
    {
        float * so = s.so;
        const int hd0 = r0;
        const int dm0 = warp * 32 + quad * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        const float inv0 = nsplit == 1 ? 1.0f / s.l[hd0] : 1.0f;
        const float inv1 = nsplit == 1 ? 1.0f / s.l[hd0 + 2] : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            so[hd0 * ATTN_MMA_F_SLD + dm0 + off[j]] = acc[off[j]] * inv0;
            so[(hd0 + 2) * ATTN_MMA_F_SLD + dm0 + off[j]] = acc[off[j] + 2] * inv1;
        }
        __syncthreads();
        for (int e = tid; e < hvalid * CHONK_ATTN_HDIM / 4; e += ATTN_MMA_F_THREADS) {
            const int h = e >> 6, d = (e & 63) * 4;
            float * dst;
            if (nsplit == 1) {
                dst = out + ((size_t) tok * CHONK_ATTN_HEADS + head0 + h) * CHONK_ATTN_HDIM + d;
            } else {
                dst = part + ((slot * ATTN_MMA8_HEADS + h) * CHONK_ATTN_HDIM) + d;
            }
            *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(so + h * ATTN_MMA_F_SLD + d);
        }
        if (nsplit > 1 && tid < hvalid) {
            pm[slot * ATTN_MMA8_HEADS + tid] = s.m[tid];
            pl[slot * ATTN_MMA8_HEADS + tid] = s.l[tid];
        }
    }
}

template <int CH>
__global__ void __launch_bounds__(ATTN_MMA_F_THREADS) chonk_attn_mma_fast_kernel(
        const float * __restrict__ q, __half * kc, __half * vc,
        int pos0, int n_pos, int max_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out,
        const float * __restrict__ k_new, const float * __restrict__ v_new, int append_pos) {
    extern __shared__ __align__(16) char smem_raw[];
    chonk_attn_mma_fast_body<CH>(q, kc, vc, pos0, n_pos, max_pos, nsplit, head0, hvalid, part, pm, pl, out,
                                 *reinterpret_cast<AttnMmaFastSmemT<CH> *>(smem_raw), k_new, v_new, append_pos);
}

template <int CH>
__global__ void __launch_bounds__(ATTN_MMA_F_THREADS) chonk_attn_mma_fast_kernel_dev(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        const int2 * __restrict__ pos, int max_pos, int nsplit, int head0, int hvalid, float * __restrict__ part,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    const int2 pv = *pos;
    chonk_attn_mma_fast_body<CH>(q, const_cast<__half *>(kc), const_cast<__half *>(vc), pv.x, min(pv.y, max_pos),
                                 max_pos, nsplit, head0, hvalid, part, pm, pl, out,
                                 *reinterpret_cast<AttnMmaFastSmemT<CH> *>(smem_raw), nullptr, nullptr, -1);
}

// Fold for the compact 8-head split layout: 64 dims a block, 64 threads of one dim each, up to 32 splits.  The
// split weights (softmax across splits, normalisation) are computed once by warp 0 and shared, then each dim sums
// the splits in order and skips a zero weight (an empty split's part buffer is unwritten).
constexpr int ATTN_MMA_FF_TB = 64;
constexpr int ATTN_MMA_FF_DB = CHONK_ATTN_HDIM / ATTN_MMA_FF_TB;

__global__ __launch_bounds__(ATTN_MMA_FF_TB) void chonk_attn_mma_fold_f64_kernel(
        const float * __restrict__ part, const float * __restrict__ pm, const float * __restrict__ pl, int nsplit,
        int head0, float * __restrict__ out) {
    __shared__ float ww[ATTN_MMA_F_MAXSPLIT];
    const int hl = blockIdx.x, tok = blockIdx.y, db = blockIdx.z, tid = threadIdx.x;
    const int h = head0 + hl;
    if (tid < 32) {
        float mx = -INFINITY;
        if (tid < nsplit) mx = pm[((size_t) tok * nsplit + tid) * ATTN_MMA8_HEADS + hl];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        float w = 0.0f, ls = 0.0f;
        if (tid < nsplit) {
            const size_t k = ((size_t) tok * nsplit + tid) * ATTN_MMA8_HEADS + hl;
            w = expf(pm[k] - mx);
            ls = w * pl[k];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
        const float invl = ls > 0.0f ? 1.0f / ls : 0.0f;
        ww[tid] = tid < nsplit ? w * invl : 0.0f;   // every entry read by the loop below is defined
    }
    __syncthreads();
    const int d = db * ATTN_MMA_FF_TB + tid;
    // All the split partials are fetched before any of them is accumulated, so the reads are one round of
    // latency wide instead of one behind each branch; a zero weight skips the read (its part slot may be unwritten).
    float ps[ATTN_MMA_F_MAXSPLIT];
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_F_MAXSPLIT; ++sp)
        ps[sp] = sp < nsplit && ww[sp] != 0.0f
                         ? part[(((size_t) tok * nsplit + sp) * ATTN_MMA8_HEADS + hl) * CHONK_ATTN_HDIM + d]
                         : 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < ATTN_MMA_F_MAXSPLIT; ++sp) acc += ww[sp] * ps[sp];
    out[((size_t) tok * CHONK_ATTN_HEADS + h) * CHONK_ATTN_HDIM + d] = acc;
}

// Splits a call needs: one per ATTN_MMA_CH positions of the longest causal range in it.
inline int chonk_attn_mma_splits(int pos0, int n_pos, int n_tok) {
    const int maxvalid = min(pos0 + n_tok, n_pos);
    return max(1, (maxvalid + ATTN_MMA_CH - 1) / ATTN_MMA_CH);
}

// Floats the split buffers need (the workspace holds the partial outputs, then their max and sum).
inline size_t chonk_attn_mma_workspace(int n_tok, int nsplit) {
    return (size_t) n_tok * nsplit * (CHONK_ATTN_HEADS * CHONK_ATTN_HDIM + 2 * CHONK_ATTN_HEADS) * sizeof(float);
}

// One-time opt-in to the shared memory the kernel wants (the 48 KiB default is not enough).
inline cudaError_t chonk_attn_mma_init() {
    cudaError_t e = cudaFuncSetAttribute((const void *) chonk_attn_mma_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_MMA_SMEM);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute((const void *) chonk_attn_mma8_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_MMA8_SMEM);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute((const void *) chonk_attn_mma_fast_kernel<32>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(AttnMmaFastSmemT<32>));
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute((const void *) chonk_attn_mma_fast_kernel<64>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(AttnMmaFastSmemT<64>));
}

// Causal attention for n_tok query tokens on the tensor cores; token tok is at position pos0 + tok and sees
// positions 0..pos0+tok, limited to the n_pos cached ones.  ws must hold chonk_attn_mma_workspace(n_tok,
// chonk_attn_mma_splits(...)) bytes whenever that is more than one split; a single-split call writes out
// itself and needs none.  Appends must be issued first on the same stream.
inline void chonk_attn_mma(const float * q, const __half * kc, const __half * vc, int pos0, int n_pos, int max_pos,
                           int n_tok, float * out, float * ws, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || pos0 < 0 || n_pos <= 0 || n_pos > max_pos || n_pos > CHONK_ATTN_MAXPOS ||
            pos0 + n_tok > max_pos) {
        return;
    }
    static const cudaError_t init = chonk_attn_mma_init();
    if (init != cudaSuccess) {
        return;
    }
    const int nsplit = chonk_attn_mma_splits(pos0, n_pos, n_tok);
    float * part = ws;
    float * pm = ws + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS;
    chonk_attn_mma_kernel<<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATTN_MMA_SMEM, stream>>>(
            q, kc, vc, pos0, n_pos, max_pos, nsplit, part, pm, pl, out);
    if (nsplit > 1) {
        chonk_attn_mma_fold_kernel<<<dim3(CHONK_ATTN_HEADS, n_tok), ATTN_MMA_FOLD_TB, 0, stream>>>(part, pm, pl,
                                                                                                 nsplit, out);
    }
}

// One-time opt-in to the shared memory the graph form wants, done outside capture (call it at setup).
inline cudaError_t chonk_attn_mma_dev_init() {
    cudaError_t e = cudaFuncSetAttribute((const void *) chonk_attn_mma_kernel_dev,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_MMA_SMEM);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute((const void *) chonk_attn_mma8_kernel_dev,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_MMA8_SMEM);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute((const void *) chonk_attn_mma_fast_kernel_dev<32>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(AttnMmaFastSmemT<32>));
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute((const void *) chonk_attn_mma_fast_kernel_dev<64>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(AttnMmaFastSmemT<64>));
}

// The graph-capturable form of chonk_attn_mma: d_pos holds (pos0, n_pos), so the same captured launches serve every
// lane and every decode step.  nsplit -- the grid's x, hence fixed for the life of the graph -- is the split count
// for the longest range that will be passed (chonk_attn_mma_splits of it); see chonk_attn_mma_kernel_dev for
// what the rounding costs.  ws must hold chonk_attn_mma_workspace(n_tok, nsplit) bytes when nsplit > 1.  The
// device side must keep pos0 >= 0, n_pos >= 1 and pos0 + n_tok <= max_pos, and n_pos is clamped to max_pos.
inline void chonk_attn_mma_dev(const float * q, const __half * kc, const __half * vc, const int2 * d_pos, int max_pos,
                               int n_tok, int nsplit, float * out, float * ws, cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || nsplit <= 0 || nsplit > ATTN_MMA_MAXSPLIT || d_pos == nullptr || max_pos <= 0) {
        return;
    }
    static const cudaError_t init = chonk_attn_mma_dev_init();
    if (init != cudaSuccess) {
        return;
    }
    float * part = ws;
    float * pm = ws + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS;
    chonk_attn_mma_kernel_dev<<<dim3(nsplit, n_tok), ATTN_MMA_THREADS, ATTN_MMA_SMEM, stream>>>(
            q, kc, vc, d_pos, max_pos, nsplit, part, pm, pl, out);
    if (nsplit > 1) {
        chonk_attn_mma_fold_kernel<<<dim3(CHONK_ATTN_HEADS, n_tok), ATTN_MMA_FOLD_TB, 0, stream>>>(part, pm, pl,
                                                                                                 nsplit, out);
    }
}

// Causal attention for the heads a card owns.  Same contract (q, out full [tok][16][256] rows, ws sized by
// chonk_attn_mma_workspace) and same split boundaries as chonk_attn_mma; only heads [head0, head0 + n_heads) are
// read, computed and written.  An all-16 call (head0 0, n_heads 16) is the original kernel untouched; a range of at
// most 8 heads runs the 8-head / two-dim-group kernel; a wider range is covered in 8-head tiles.
inline int chonk_attn_mma_heads_fast_ch(int maxvalid) {
    // 32 positions per split halves the per-CTA body while the split table still fits the 32-split fold (<= 1024);
    // one 33..64-position range stays at 64 so it is a single split with no fold launch at all.
    return (maxvalid <= 32 || (maxvalid > 64 && maxvalid <= 1024)) ? 32 : 64;
}

inline int chonk_attn_mma_heads_fast_splits(int pos0, int n_pos, int n_tok) {
    const int maxvalid = min(pos0 + n_tok, n_pos);
    const int ch = chonk_attn_mma_heads_fast_ch(maxvalid);
    return max(1, (maxvalid + ch - 1) / ch);
}

// The decode path's fast 8-head kernel (chonk_attn_mma_heads(..., fast=true)) is admitted by token identity, not
// bit-identity (its score/PV reduction order differs from the exact kernel by up to 2e-6); CHONK_ATTN_MMA_FAST=0
// selects the exact head-range kernel, which is bit-identical to the original 16-head kernel for the owned heads.
inline bool chonk_attn_mma_fast_on() {
    static const bool on = [] {
        const char * v = std::getenv("CHONK_ATTN_MMA_FAST");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

inline void chonk_attn_mma_heads(const float * q, const __half * kc, const __half * vc, int pos0, int n_pos,
                                 int max_pos, int n_tok, int head0, int n_heads, float * out, float * ws,
                                 cudaStream_t stream = nullptr, bool fast = false) {
    if (n_tok <= 0 || pos0 < 0 || n_pos <= 0 || n_pos > max_pos || n_pos > CHONK_ATTN_MAXPOS ||
            pos0 + n_tok > max_pos || head0 < 0 || n_heads <= 0 || head0 + n_heads > CHONK_ATTN_HEADS) {
        return;
    }
    if (head0 == 0 && n_heads == CHONK_ATTN_HEADS) {
        chonk_attn_mma(q, kc, vc, pos0, n_pos, max_pos, n_tok, out, ws, stream);
        return;
    }
    static const cudaError_t init = chonk_attn_mma_init();
    if (init != cudaSuccess) {
        return;
    }
    if (fast && n_heads <= ATTN_MMA8_HEADS) {
        const int valid = min(pos0 + n_tok, n_pos);
        const int ch = chonk_attn_mma_heads_fast_ch(valid);
        const int nsplit = chonk_attn_mma_heads_fast_splits(pos0, n_pos, n_tok);
        float * part = ws;
        float * pm = ws + (size_t) n_tok * nsplit * ATTN_MMA8_HEADS * CHONK_ATTN_HDIM;
        float * pl = pm + (size_t) n_tok * nsplit * ATTN_MMA8_HEADS;
        for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
            const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
            if (ch == 32) {
                chonk_attn_mma_fast_kernel<32><<<dim3(nsplit, n_tok), ATTN_MMA_F_THREADS,
                                                 sizeof(AttnMmaFastSmemT<32>), stream>>>(
                        q, const_cast<__half *>(kc), const_cast<__half *>(vc), pos0, n_pos, max_pos, nsplit, h0, hv,
                        part, pm, pl, out, nullptr, nullptr, -1);
            } else {
                chonk_attn_mma_fast_kernel<64><<<dim3(nsplit, n_tok), ATTN_MMA_F_THREADS,
                                                 sizeof(AttnMmaFastSmemT<64>), stream>>>(
                        q, const_cast<__half *>(kc), const_cast<__half *>(vc), pos0, n_pos, max_pos, nsplit, h0, hv,
                        part, pm, pl, out, nullptr, nullptr, -1);
            }
            if (nsplit > 1) {
                chonk_attn_mma_fold_f64_kernel<<<dim3(hv, n_tok, ATTN_MMA_FF_DB), ATTN_MMA_FF_TB, 0, stream>>>(
                        part, pm, pl, nsplit, h0, out);
            }
        }
        return;
    }
    const int nsplit = chonk_attn_mma_splits(pos0, n_pos, n_tok);
    float * part = ws;
    float * pm = ws + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS;
    for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
        const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
        chonk_attn_mma8_kernel<<<dim3(nsplit, n_tok, ATTN_MMA8_DG), ATTN_MMA8_THREADS, ATTN_MMA8_SMEM, stream>>>(
                q, kc, vc, pos0, n_pos, max_pos, nsplit, h0, hv, part, pm, pl, out);
        if (nsplit > 1) {
            chonk_attn_mma_fold_heads_kernel<<<dim3(hv, n_tok, ATTN_MMA_FOLD8_DB), ATTN_MMA_FOLD8_TB, 0, stream>>>(
                    part, pm, pl, nsplit, h0, out);
        }
    }
}

// Decode call: the KV append and the 8-head fast attention in one launch. The fast kernel's split holding pos
// writes kc/vc[d][pos] (the same __float2half_rn bytes chonk_attn_append stores) and the block barrier makes them
// visible to its tile load; every other split attends positions before pos and never reads it. The exact
// fallback (CHONK_ATTN_MMA_FAST=0 or a wider head range) issues chonk_attn_append first, unchanged.
inline void chonk_attn_mma_heads_append(const float * q, __half * kc, __half * vc, const float * k_new,
                                        const float * v_new, int pos, int max_pos, int head0, int n_heads,
                                        float * out, float * ws, cudaStream_t stream = nullptr, bool fast = false) {
    if (k_new == nullptr || v_new == nullptr) {
        chonk_attn_mma_heads(q, kc, vc, pos, pos + 1, max_pos, 1, head0, n_heads, out, ws, stream, fast);
        return;
    }
    if (pos < 0 || pos >= max_pos) return;
    const bool fuse = fast && n_heads > 0 && n_heads <= ATTN_MMA8_HEADS &&
                      !(head0 == 0 && n_heads == CHONK_ATTN_HEADS);
    if (!fuse) {
        chonk_attn_append(kc, vc, k_new, v_new, pos, max_pos, stream);
        chonk_attn_mma_heads(q, kc, vc, pos, pos + 1, max_pos, 1, head0, n_heads, out, ws, stream, fast);
        return;
    }
    if (head0 < 0 || head0 + n_heads > CHONK_ATTN_HEADS || pos + 1 > CHONK_ATTN_MAXPOS) return;
    static const cudaError_t init = chonk_attn_mma_init();
    if (init != cudaSuccess) return;
    const int valid = pos + 1;
    const int ch = chonk_attn_mma_heads_fast_ch(valid);
    const int nsplit = chonk_attn_mma_heads_fast_splits(pos, valid, 1);
    float * part = ws;
    float * pm = ws + (size_t) nsplit * ATTN_MMA8_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) nsplit * ATTN_MMA8_HEADS;
    for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
        const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
        if (ch == 32) {
            chonk_attn_mma_fast_kernel<32><<<dim3(nsplit, 1), ATTN_MMA_F_THREADS, sizeof(AttnMmaFastSmemT<32>),
                                             stream>>>(q, kc, vc, pos, valid, max_pos, nsplit, h0, hv, part, pm, pl,
                                                       out, k_new, v_new, pos);
        } else {
            chonk_attn_mma_fast_kernel<64><<<dim3(nsplit, 1), ATTN_MMA_F_THREADS, sizeof(AttnMmaFastSmemT<64>),
                                             stream>>>(q, kc, vc, pos, valid, max_pos, nsplit, h0, hv, part, pm, pl,
                                                       out, k_new, v_new, pos);
        }
        if (nsplit > 1) {
            chonk_attn_mma_fold_f64_kernel<<<dim3(hv, 1, ATTN_MMA_FF_DB), ATTN_MMA_FF_TB, 0, stream>>>(part, pm, pl,
                                                                                                    nsplit, h0, out);
        }
    }
}

// The graph-capturable form of chonk_attn_mma_heads: d_pos holds (pos0, n_pos) and nsplit is the grid's x for the
// longest range the graph will see, exactly as chonk_attn_mma_dev.  head0 and n_heads are capture-time constants.
// With fast=true nsplit is chonk_attn_mma_heads_fast_splits() of the largest range instead (up to 32), and the
// workspace is the compact 8-head layout (same bytes as the 16-head one at half the split count).
inline void chonk_attn_mma_dev_heads(const float * q, const __half * kc, const __half * vc, const int2 * d_pos,
                                     int max_pos, int n_tok, int nsplit, int head0, int n_heads, float * out,
                                     float * ws, cudaStream_t stream = nullptr, bool fast = false) {
    const int maxsplit = (fast && n_heads <= ATTN_MMA8_HEADS) ? ATTN_MMA_F_MAXSPLIT : ATTN_MMA_MAXSPLIT;
    if (n_tok <= 0 || nsplit <= 0 || nsplit > maxsplit || d_pos == nullptr || max_pos <= 0 || head0 < 0 ||
            n_heads <= 0 || head0 + n_heads > CHONK_ATTN_HEADS) {
        return;
    }
    if (head0 == 0 && n_heads == CHONK_ATTN_HEADS) {
        chonk_attn_mma_dev(q, kc, vc, d_pos, max_pos, n_tok, nsplit, out, ws, stream);
        return;
    }
    static const cudaError_t init = chonk_attn_mma_dev_init();
    if (init != cudaSuccess) {
        return;
    }
    if (fast && n_heads <= ATTN_MMA8_HEADS) {
        if (nsplit > ATTN_MMA_F_MAXSPLIT) return;
        float * part = ws;
        float * pm = ws + (size_t) n_tok * nsplit * ATTN_MMA8_HEADS * CHONK_ATTN_HDIM;
        float * pl = pm + (size_t) n_tok * nsplit * ATTN_MMA8_HEADS;
        for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
            const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
            chonk_attn_mma_fast_kernel_dev<64><<<dim3(nsplit, n_tok), ATTN_MMA_F_THREADS,
                                                 sizeof(AttnMmaFastSmemT<64>), stream>>>(
                    q, kc, vc, d_pos, max_pos, nsplit, h0, hv, part, pm, pl, out);
            if (nsplit > 1) {
                chonk_attn_mma_fold_f64_kernel<<<dim3(hv, n_tok, ATTN_MMA_FF_DB), ATTN_MMA_FF_TB, 0, stream>>>(
                        part, pm, pl, nsplit, h0, out);
            }
        }
        return;
    }
    float * part = ws;
    float * pm = ws + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS;
    for (int h0 = head0; h0 < head0 + n_heads; h0 += ATTN_MMA8_HEADS) {
        const int hv = min(ATTN_MMA8_HEADS, head0 + n_heads - h0);
        chonk_attn_mma8_kernel_dev<<<dim3(nsplit, n_tok, ATTN_MMA8_DG), ATTN_MMA8_THREADS, ATTN_MMA8_SMEM, stream>>>(
                q, kc, vc, d_pos, max_pos, nsplit, h0, hv, part, pm, pl, out);
        if (nsplit > 1) {
            chonk_attn_mma_fold_heads_kernel<<<dim3(hv, n_tok, ATTN_MMA_FOLD8_DB), ATTN_MMA_FOLD8_TB, 0, stream>>>(
                    part, pm, pl, nsplit, h0, out);
        }
    }
}

// The DSA path's compact cache: n_pos selected positions, laid out [dim][n_pos], byte-identical to a paged cache
// whose max_pos is n_pos.  One query token sees all of them, i.e. the causal call at the last position, so this is
// the dense path with pos0 = n_pos - 1: same kernel, same splits, same fold.  (pos0 = 0 would make
// valid = min(0 + 1, n_pos) = 1 and attend a single position.)
inline void chonk_attn_mma_compact(const float * q, const __half * gk, const __half * gv, int n_pos, float * out,
                                   float * ws, cudaStream_t stream = nullptr) {
    chonk_attn_mma(q, gk, gv, n_pos - 1, n_pos, n_pos, 1, out, ws, stream);
}

}  // namespace fnx
