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
    return cudaFuncSetAttribute((const void *) chonk_attn_mma_kernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_MMA_SMEM);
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
    return cudaFuncSetAttribute((const void *) chonk_attn_mma_kernel_dev,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTN_MMA_SMEM);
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

// The DSA path's compact cache: n_pos selected positions, laid out [dim][n_pos], byte-identical to a paged cache
// whose max_pos is n_pos.  One query token sees all of them, i.e. the causal call at the last position, so this is
// the dense path with pos0 = n_pos - 1: same kernel, same splits, same fold.  (pos0 = 0 would make
// valid = min(0 + 1, n_pos) = 1 and attend a single position.)
inline void chonk_attn_mma_compact(const float * q, const __half * gk, const __half * gv, int n_pos, float * out,
                                   float * ws, cudaStream_t stream = nullptr) {
    chonk_attn_mma(q, gk, gv, n_pos - 1, n_pos, n_pos, 1, out, ws, stream);
}

}  // namespace fnx
