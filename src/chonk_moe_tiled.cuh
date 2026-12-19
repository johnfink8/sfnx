// The wide-chunk MXFP4 MoE on the tensor cores: fnx's job-table tile GEMM (src/prefill.cu, src/moe_mma.cuh) with
// chonk's shapes (latent 768 = 24 MXFP4 blocks, the card's FF slice 2048 = 64 blocks, 512 experts, top-10).
//
// Every k-step of 64 columns the CTA (128 threads, up to 64 output rows and up to 64 pairs of one job) stages two
// pieces into shared memory:
//   * the weight tile, each MXFP4 block decoded to f16 *once per element* (128 threads: two blocks a row, 64 rows),
//     which is what HMMA.884's A-fragment row sharing then reads as a broadcast rather than as a second register
//     decode (chonk_moe_mma4.cuh's packed staging decoded per lane and lost 12% on the up for exactly that), read
//     through the read-only cache so a row's lines survive the tile's k-steps;
//   * the activation tile, f16: up reads the latent rows converted once into the front of the gu scratch, down
//     reads the h16 rows the up epilogue wrote (up to the shape check's lat <= topk * n_ff).
// Each warp then takes a 32-row x 32-token corner on HMMA.884 (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32, the
// fragment map of src/moe_mma.cuh), with the next step's weights and activations fetched into registers while the
// tensor cores run the current one. A job of at most 32 pairs is split over the two token warps' k chunks (the
// shared memory's 64 tokens are otherwise half idle), the same split src/moe_mma.cuh uses.
//
// The job table is prefill.cu's: one device histogram (k_tiled_count, k_tiled_jobbase) and a ballot fill (k_tiled_fill)
// into 64-pair TiledJobs (up's rows are the tokens p / topk, its outputs the pairs; down's rows and outputs are the
// pairs), in a section of the caller's hist buffer. The layer's three compute launches follow prefill.cu's pattern
// (gate|up, swiglu_h16, down) in chonk's single-up + squared-relu form:
//   k_tiled_gemm (up, sqrelu epilogue)       -> h16[pair][row] f16  (the swiglu_h16 intermediate, rounded once)
//   k_tiled_gemm (down)                      -> y[pair][row] f32
// with k_tiled_f16 on x first (a small prepass into the front of the caller's gu scratch, so every up CTA reads f16
// rows) and k_tiled_mix summing the ten pairs of each token in k order (fmaf, same chain as the scalar union's mix).
// The up GEMM writes its f16 intermediate directly: the separate f32 gu[pair][row] write and its f16 conversion
// pass are gone, and the values are bit-identical to what that conversion produced (the same f32 epilogue value
// rounded to f16 once).
//
// Numerics: the MXFP4 weights are exact in f16 (an integer <= 12 times a power of two; blocks whose E8M0 scale is
// below f16's subnormal range contribute < 4e-7 weights and round to zero), and the activations are rounded to f16
// once, exactly as the scalar union stages them. The products are f16 x f16 accumulated in f32 by HMMA.884, whereas
// the scalar chain accumulates four f16 __hfma2 chains inside each 32-value block and closes them in f32: the scalar
// union's own rounding is ~4e-4 L2-relative against an f64 dot (tiled is ~1e-8), so the outputs are NOT bit-identical
// to the scalar union (tools/chonk_moe_tiled_test.cu prints the max |diff| on gu, y and accum; the wide-chunk
// --check logits differ too), and this path is opt-in behind CHONK_MOE_TILED. The 17-byte and packed-plane weight
// layouts decode to the same f16 tiles, so they are bit-identical to each other.
//
// The h16 scratch lives inside the caller's hist buffer behind the job tables (hist_ints sizes it: n_pairs * 1024
// ints for the card's 2048-column FF slice), so no call-site buffer is needed and the tiled path only runs when the
// shape's n_ff fits that cap.

#pragma once

#include <algorithm>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_mxfp4_pack.cuh"

namespace fnx {
namespace moe_tiled {

constexpr int TL_THREADS = 128;
constexpr int TL_BM = 64;                          // output rows a CTA computes
constexpr int TL_KC = 64;                          // k per step: two MXFP4 blocks
constexpr int TL_LD = TL_KC + 8;                   // shared tile row stride, halves (16-byte aligned)
constexpr int TL_SLD = TL_BM + 8;                  // epilogue tile row stride, floats
constexpr int TL_JOB = 64;                         // pairs a job computes
constexpr int TL_NB = TL_KC / MXFP4_QK;            // MXFP4 blocks per k-step
constexpr int TL_WPR = TL_KC / MXFP4_QK;           // blocks a weight-staging thread handles (2 threads a row)
constexpr int TL_V8 = TL_KC / 8;                   // activation uint4s a row
constexpr int TL_XV = TL_JOB * TL_KC / 8 / TL_THREADS;  // activation uint4s per thread
constexpr int TL_MAXEXP = 1024;                    // the union's expert cap (hist_ints is sized for this)
constexpr int TL_NFF_CAP = 2048;                   // the card's FF slice the h16 scratch is sized for
constexpr int TL_JOB_INTS = 2 + 2 * TL_JOB;        // w, n, y[64], out[64]
static_assert(TL_BM == 64 && TL_THREADS == 128 && TL_WPR == 2, "the weight staging map");
static_assert(TL_XV == 4 && TL_V8 == 8, "the activation staging map");

constexpr size_t tl_smem_bytes() {
    const size_t tiles = (size_t) (TL_BM + TL_JOB) * TL_LD * sizeof(__half);
    const size_t out = (size_t) TL_JOB * TL_SLD * sizeof(float);
    return tiles > out ? tiles : out;
}

struct TiledJob {
    int w;
    int n;
    int y[TL_JOB];
    int out[TL_JOB];
};
static_assert(sizeof(TiledJob) == (size_t) TL_JOB_INTS * sizeof(int), "job layout");

// The tiled tables' layout inside the caller's hist buffer:
//   [0]                     n_jobs (read by the device grid limit)
//   [8 .. 8+1024)           cnt[e]
//   [1032 .. 1032+1024)     jbase[e]
//   [2056 ..)               jobs_gu[max_jobs], jobs_dn[max_jobs], then h16
constexpr int TL_HIST_HEAD = 8;
constexpr int TL_CNT_OFF = TL_HIST_HEAD;
constexpr int TL_JBASE_OFF = TL_CNT_OFF + TL_MAXEXP;
constexpr int TL_JOBS_OFF = TL_JBASE_OFF + TL_MAXEXP;
static_assert(TL_JOBS_OFF % 4 == 0 && (2 * TL_JOB_INTS) % 4 == 0, "h16 needs 16-byte alignment");

inline constexpr size_t tiled_jobs_alloc(int n_pairs) {
    return (size_t) TL_MAXEXP + ((size_t) n_pairs + TL_JOB - 1) / TL_JOB;
}

inline constexpr size_t tiled_h16_off_ints(int n_pairs) {
    // 128-byte aligned: the f16 tiles are read and written in 128-byte row segments (8 uint4s a row), so a
    // 64-byte-misaligned h16 split every segment across two cache lines.
    const size_t end = (size_t) TL_JOBS_OFF + 2 * tiled_jobs_alloc(n_pairs) * (size_t) TL_JOB_INTS;
    return (end + 31) / 32 * 32;
}

inline constexpr size_t tiled_hist_ints(int n_pairs) {
    return tiled_h16_off_ints(n_pairs) + (size_t) n_pairs * (TL_NFF_CAP / 2);
}

// ---------------------------------------------------------------- job table

__global__ void k_tiled_count(const int * __restrict__ ids, int n_pairs, int * __restrict__ cnt) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n_pairs) atomicAdd(&cnt[ids[p]], 1);
}

// One block over the experts: jbase[e] = the first job of e, njobs = the job count. A 64-pair job per ceil(cnt/64).
__global__ void k_tiled_jobbase(const int * __restrict__ cnt, int n_exp, int * __restrict__ jbase,
                                int * __restrict__ njobs) {
    __shared__ int s[TL_MAXEXP];
    const int e = threadIdx.x;
    const int nthr = blockDim.x;
    const int nj = e < n_exp ? (cnt[e] + TL_JOB - 1) / TL_JOB : 0;
    s[e] = nj;
    __syncthreads();
    for (int o = 1; o < nthr; o <<= 1) {
        const int a = e >= o ? s[e - o] : 0;
        __syncthreads();
        s[e] += a;
        __syncthreads();
    }
    if (e < n_exp) jbase[e] = s[e] - nj;
    if (e == n_exp - 1) njobs[0] = s[e];
}

// Pair p into the next slot of its expert's jobs, scanning the pairs in index order so a pair always lands in the
// same job and slot. Jobs are written in both tables: up's y is the token p/topk, down's y the pair p.
constexpr int TL_FILL_THREADS = 256;
__global__ void __launch_bounds__(TL_FILL_THREADS) k_tiled_fill(
        const int * __restrict__ ids, int n_pairs, int topk, const int * __restrict__ cnt,
        const int * __restrict__ jbase, TiledJob * __restrict__ jobs_gu, TiledJob * __restrict__ jobs_dn) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (cnt[e] == 0) return;
    __shared__ int wsum[TL_FILL_THREADS / 32];
    int base = 0;
    for (int p0 = 0; p0 < n_pairs; p0 += TL_FILL_THREADS) {
        const int p = p0 + tid;
        const bool mine = p < n_pairs && ids[p] == e;
        const unsigned m = __ballot_sync(0xffffffffu, mine);
        if (lane == 0) wsum[warp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < TL_FILL_THREADS / 32; ++w) {
            before += w < warp ? wsum[w] : 0;
            total += wsum[w];
        }
        if (mine) {
            const int s = base + before + __popc(m & ((1u << lane) - 1u));
            const int j = jbase[e] + s / TL_JOB, k = s % TL_JOB;
            jobs_gu[j].y[k] = p / topk;
            jobs_gu[j].out[k] = p;
            jobs_dn[j].y[k] = p;
            jobs_dn[j].out[k] = p;
            if (k == 0) {
                jobs_gu[j].w = jobs_dn[j].w = e;
                jobs_gu[j].n = jobs_dn[j].n = min(TL_JOB, cnt[e] - (s / TL_JOB) * TL_JOB);
            }
        }
        base += total;
        __syncthreads();
    }
}

// ---------------------------------------------------------------- the GEMM

__device__ __forceinline__ void tl_hmma(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t tl_h2u(__half2 v) { return *reinterpret_cast<const uint32_t *>(&v); }

// One 32-value MXFP4 block decoded to f16 into shared memory: the doubled-E2M1 values (exact in f16) scaled by the
// block's E8M0 scale, which is a power of two in f16's range for every real weight. lo holds columns 0..15, hi
// holds 16..31 (the ggml block's nibble order), exactly as chonk_moe_mma4.cuh's mma4_put_f16 stages it.
__device__ __forceinline__ void tl_put_f16(__half * __restrict__ dst, const moe_blk17 & b) {
    __half2 lo[8], hi[8];
    const __half2 s2 = __half2half2(__float2half_rn(b.sc));
    const uint32_t words[4] = {b.c.x, b.c.y, b.c.z, b.c.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        __half2 v01, v23, v16, v18;
        mxfp4p_decode8(words[q], v01, v23, v16, v18);
        lo[2 * q] = __hmul2(v01, s2);
        lo[2 * q + 1] = __hmul2(v23, s2);
        hi[2 * q] = __hmul2(v16, s2);
        hi[2 * q + 1] = __hmul2(v18, s2);
    }
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(lo);
    *reinterpret_cast<uint4 *>(dst + 8) = *reinterpret_cast<const uint4 *>(lo + 4);
    *reinterpret_cast<uint4 *>(dst + 16) = *reinterpret_cast<const uint4 *>(hi);
    *reinterpret_cast<uint4 *>(dst + 24) = *reinterpret_cast<const uint4 *>(hi + 4);
}

// The activation tile's elements a thread owns: TL_XV rows at 8 columns (src/moe_mma.cuh's MmX map), read from
// f16 rows. Both passes stage f16: up reads x converted once into the front of the h16 scratch, down reads the h16
// rows the conversion launch wrote.
struct TiledX {
    uint4 v[TL_XV];
    int off[TL_XV];  // row-start offset (halves) of x, -1 past the job's rows (zeroed), -2 past its token tiles
    __device__ __forceinline__ void rows(const TiledJob & jb, int nt, int ldx) {
#pragma unroll
        for (int i = 0; i < TL_XV; ++i) {
            const int j = (threadIdx.x + i * TL_THREADS) / TL_V8;
            off[i] = j < jb.n ? jb.y[j] * ldx : j < nt * 16 ? -1 : -2;
        }
    }
    __device__ __forceinline__ void fetch(const void * __restrict__ x, int k0) {
        const int c = (threadIdx.x % TL_V8) * 8;
#pragma unroll
        for (int i = 0; i < TL_XV; ++i) {
            v[i] = make_uint4(0, 0, 0, 0);
            if (off[i] >= 0) {
                v[i] = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(x) + off[i] + k0 + c);
            }
        }
    }
    __device__ __forceinline__ void put(__half * __restrict__ sx) const {
        const int c = (threadIdx.x % TL_V8) * 8;
#pragma unroll
        for (int i = 0; i < TL_XV; ++i) {
            *reinterpret_cast<uint4 *>(sx + (size_t) ((threadIdx.x + i * TL_THREADS) / TL_V8) * TL_LD + c) = v[i];
        }
    }
};

// One ggml 17-byte MXFP4 block from global through the read-only cache: the five aligned 32-bit loads and four PRMT
// gathers of moe_load_block, with __ldg rather than __ldcs. The read-only cache keeps a row's 128-byte lines across
// the 12-32 k-steps of a tile (a row is 408 or 1088 bytes), where the streaming hint sent each of the five loads'
// 16 touched sectors to L2 again and cost 18-30% of the pass.
__device__ __forceinline__ moe_blk17 tl_load_block17(const uint8_t * __restrict__ blk) {
    const unsigned o = (unsigned) ((uintptr_t) blk & 3u);
    const uint32_t * w = (const uint32_t *) ((uintptr_t) blk & ~(uintptr_t) 3u);
    const uint32_t sel = 0x3210u + (o + 1u) * 0x1111u;
    const uint32_t w0 = __ldg(w + 0), w1 = __ldg(w + 1), w2 = __ldg(w + 2);
    const uint32_t w3 = __ldg(w + 3), w4 = __ldg(w + 4);
    moe_blk17 b;
    b.c.x = __byte_perm(w0, w1, sel);
    b.c.y = __byte_perm(w1, w2, sel);
    b.c.z = __byte_perm(w2, w3, sel);
    b.c.w = __byte_perm(w3, w4, sel);
    b.sc = mxfp4_scale((uint8_t) (w0 >> (8 * o)));
    return b;
}

// out[jb.out[j] * nrows + row0 + r] = ACT(sum_k W[jb.w][row][k] * x[jb.y[j]][k]) for the job's pairs j and the
// CTA's 64 rows. PACKED selects chonk_moe_pack.hpp's planes over ggml's 17-byte blocks; ACT applies the squared-relu
// clamp in the epilogue (up). OUT_F16 writes the epilogue as f16 (the up pass's h16 intermediate, the rounding the
// old gu conversion did); false writes f32 (down's y, or the up f32 used to check the epilogue's precision).
// Follows src/moe_mma.cuh's k_moe_mma loop and fragment map.
template <bool PACKED, bool ACT, bool OUT_F16>
__global__ __launch_bounds__(TL_THREADS) void k_tiled_gemm(
        const uint8_t * __restrict__ w, size_t sa, size_t row_a, const TiledJob * __restrict__ jobs,
        const int * __restrict__ njobs, const void * __restrict__ x, int ldx, void * __restrict__ out, int nrows,
        int ncols) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ TiledJob jb;
    extern __shared__ __align__(32) __half smem[];  // the weight tile (TL_BM rows), then the activation tile (TL_JOB)
    __half * const sw = smem;
    __half * const sx = smem + TL_BM * TL_LD;
    for (int k = threadIdx.x; k < TL_JOB_INTS; k += TL_THREADS) {
        reinterpret_cast<int *>(&jb)[k] = reinterpret_cast<const int *>(jobs + ji)[k];
    }
    __syncthreads();

    const int row0 = blockIdx.x * TL_BM;
    const uint8_t * const ew = w + (size_t) jb.w * sa;
    const int nb = ncols / MXFP4_QK;
    const int n = jb.n, nt = (n + 15) / 16;
    constexpr int WR = TL_BM / 32;              // 2 row groups of 32 rows
    constexpr int WT = TL_THREADS / 32 / WR;    // 2 warps a row group
    constexpr int TT = 4 / WT;                  // 2 token tiles a warp
    constexpr int LO = 16 * TT;                 // 32 tokens of a split's partial
    static_assert(WR * WT == TL_THREADS / 32 && TT * WT == 4, "warp layout");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rg = warp % WR, tg = warp / WR;
    const bool split = WT > 1 && nt <= TT;
    const int tb = split ? 0 : tg * TT;
    const int q = (lane >> 2) & 3, rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int sw4 = (q & 1) << 2;
    const __half * const arow = sw + (rg * 32 + (q >> 1) * 16 + rl) * TL_LD;
    const __half * const bcol = sx + (tb * 16 + (q & 1) * 8 * TT + (rl ^ sw4)) * TL_LD;

    float acc[2][TT][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][t][j] = 0.f;

    const int wr = threadIdx.x / TL_WPR, wu = threadIdx.x % TL_WPR;
    const int wrow = row0 + wr;
    moe_blk17 pref;
    const uint8_t * const wraw = ew + (size_t) wrow * row_a + (size_t) wu * sizeof(mxfp4_block);
    const uint8_t * const wpc = ew + ((size_t) wrow * nb + wu) * MOE_PACK_CODE_BYTES;
    const uint8_t * const wps = ew + (size_t) nrows * nb * MOE_PACK_CODE_BYTES + (size_t) wrow * nb + wu;
    auto fetch_w = [&](int step) {
        if constexpr (PACKED) {
            pref.c = __ldg(reinterpret_cast<const uint4 *>(wpc + (size_t) step * TL_NB * MOE_PACK_CODE_BYTES));
            pref.sc = mxfp4_scale(__ldg(wps + (size_t) step * TL_NB));
        } else {
            pref = tl_load_block17(wraw + (size_t) step * TL_NB * sizeof(mxfp4_block));
        }
    };
    TiledX xt;
    xt.rows(jb, nt, ldx);
    fetch_w(0);
    xt.fetch(x, 0);
    int step = 0;
    for (int k0 = 0; k0 < ncols; k0 += TL_KC, ++step) {
        tl_put_f16(sw + wr * TL_LD + wu * 32, pref);
        xt.put(sx);
        __syncthreads();
        if (k0 + TL_KC < ncols) {
            fetch_w(step + 1);
            xt.fetch(x, k0 + TL_KC);
        }
        if (tb < nt) {
            const int kt0 = split ? tg : 0, kts = split ? WT : 1;
#pragma unroll
            for (int i = 0; i < TL_KC / 16; ++i) {
                const int kt = kt0 + i * kts, kk = kt * 16;
                if (kt >= TL_KC / 16) break;
                // 16 k per kk in two 8-k halves: each half's uint4 serves two HMMAs (k4 pairs), so only the
                // current half's A and B fragments are live (16 registers fewer than holding all 16 k at once)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint4 a[2], b[TT];
#pragma unroll
                    for (int r = 0; r < 2; ++r)
                        a[r] = *reinterpret_cast<const uint4 *>(arow + r * 8 * TL_LD + kk + h * 8);
#pragma unroll
                    for (int t = 0; t < TT; ++t)
                        b[t] = *reinterpret_cast<const uint4 *>(bcol + t * 8 * TL_LD + kk + h * 8);
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh)
#pragma unroll
                        for (int r = 0; r < 2; ++r)
#pragma unroll
                            for (int t = 0; t < TT; ++t) {
                                const uint4 & A = a[r];
                                const uint4 & B = b[t];
                                tl_hmma(acc[r][t], kh ? A.z : A.x, kh ? A.w : A.y,
                                        kh ? B.z : B.x, kh ? B.w : B.y);
                            }
                }
            }
        }
        __syncthreads();
    }

    // the epilogue tile over shared memory: token-major [token][row], rows padded to TL_SLD; a split's partial sums
    // are one such [LO][row] block per tg (src/moe_mma.cuh)
    float * const so = reinterpret_cast<float *>(smem);
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    float * const sob = so + (split ? tg * LO * TL_SLD : tb * 16 * TL_SLD) + rg * 32 + (q >> 1) * 16;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = r * 8 + r0 + ((j >> 1) & 1) * 2;
                const int tok = (q & 1) * 8 * TT + t * 8 + ((cb + (j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                sob[tok * TL_SLD + row] = acc[r][t][j];
            }
    __syncthreads();
    for (int e = threadIdx.x; e < n * TL_BM; e += TL_THREADS) {
        const int j = e / TL_BM, r = e % TL_BM, row = row0 + r;
        float v = so[j * TL_SLD + r];
        if (split) {
#pragma unroll
            for (int g = 1; g < WT; ++g) v += so[g * LO * TL_SLD + j * TL_SLD + r];
        }
        if constexpr (ACT) v = elem_sqrelu_clamp(v);
        if constexpr (OUT_F16) {
            reinterpret_cast<__half *>(out)[(size_t) jb.out[j] * nrows + row] = __float2half_rn(v);
        } else {
            reinterpret_cast<float *>(out)[(size_t) jb.out[j] * nrows + row] = v;
        }
    }
}

// f32 rows -> f16 rows (x before the up pass, into the front of the gu scratch), 8 values a thread in one 16-byte
// store. n must be a multiple of 8 (the shape check's 64-value rows make it so). Same rounding as chunk_stage_rows.
__global__ void k_tiled_f16(const float * __restrict__ gu, __half * __restrict__ h16, size_t n) {
    const size_t n8 = n >> 3;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n8; e += (size_t) gridDim.x * blockDim.x) {
        const float4 * p = reinterpret_cast<const float4 *>(gu) + 2 * e;
        const float4 a = p[0], b = p[1];
        const uint4 v = make_uint4(tl_h2u(__floats2half2_rn(a.x, a.y)), tl_h2u(__floats2half2_rn(a.z, a.w)),
                                   tl_h2u(__floats2half2_rn(b.x, b.y)), tl_h2u(__floats2half2_rn(b.z, b.w)));
        reinterpret_cast<uint4 *>(h16)[e] = v;
    }
}

// accum[t][r] = sum_k wts[t*topk+k] * y[(t*topk+k)][r], k ascending (the scalar union's mix order).
__global__ void k_tiled_mix(const float * __restrict__ y, const float * __restrict__ wts, int topk, int n_tok,
                            int lat, float * __restrict__ accum, int stride) {
    const size_t n = (size_t) n_tok * lat;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / lat), r = (int) (i % lat);
        float a = 0.f;
        for (int k = 0; k < topk; ++k) {
            const int p = t * topk + k;
            a = fmaf(y[(size_t) p * lat + r], wts[p], a);
        }
        accum[(size_t) t * stride + r] = a;
    }
}

// ---------------------------------------------------------------- launchers

inline unsigned tl_blocks(size_t n) {
    return (unsigned) std::min<size_t>(4096, (n + 255) / 256);
}

template <bool PACKED, bool ACT, bool OUT_F16 = true>
inline void tiled_gemm_launch(const void * w, int64_t sa, const TiledJob * jobs, const int * njobs,
                              const void * x, int ldx, void * out, int nrows, int ncols, int njobs_grid,
                              cudaStream_t stream = nullptr) {
    const size_t row_a = (size_t) (ncols / MXFP4_QK) * sizeof(mxfp4_block);
    const dim3 grid((unsigned) ((nrows + TL_BM - 1) / TL_BM), (unsigned) njobs_grid);
    k_tiled_gemm<PACKED, ACT, OUT_F16><<<grid, TL_THREADS, tl_smem_bytes(), stream>>>(
            static_cast<const uint8_t *>(w), (size_t) sa, row_a, jobs, njobs, x, ldx, out, nrows, ncols);
}

// The whole tiled pass: job table, up GEMM (sqrelu epilogue, f16 out), down GEMM, mix. Caller's buffers: gu is
// the union's scratch (its front holds the x f16 rows: n_tok * lat halves), y n_pairs * lat floats, hist
// hist_ints(n_pairs) ints (includes the h16 scratch the up pass writes and the down pass reads), accum n_tok *
// accum_stride floats. Returns false when the shape is outside the tiled path.
inline bool moe_tiled_union(int n_exp, const void * up_w, int64_t up_stride, const void * down_w,
                            int64_t down_stride, int n_ff, int lat, const int * ids, const float * wts, int topk,
                            int n_tok, const float * x, float * gu, float * y, int * hist, float * accum,
                            int accum_stride, MoeLayout lay = MoeLayout{}, cudaStream_t stream = nullptr) {
    const int n_pairs = n_tok * topk;
    if (n_exp <= 0 || n_exp > TL_MAXEXP || n_tok <= 0 || topk <= 0) return false;
    if (n_ff <= 0 || lat <= 0 || (n_ff % TL_BM) != 0 || (lat % TL_BM) != 0) return false;
    if (n_ff > TL_NFF_CAP) return false;
    if (up_w == nullptr || down_w == nullptr || ids == nullptr || wts == nullptr || x == nullptr || gu == nullptr ||
        y == nullptr || hist == nullptr || accum == nullptr) {
        return false;
    }
    if (lay.up && (!moe_pack_ok(lat / MXFP4_QK, n_ff) || !moe_pack_ok(n_ff / MXFP4_QK, lat))) return false;
    // x (n_tok x lat f32) is converted to f16 once into the front of the gu scratch; the up GEMM reads it there and
    // writes its f16 intermediate to the h16 scratch, which the down GEMM then reads. Needs n_tok * lat <= n_pairs *
    // n_ff halves (holds for the model: 768 <= 10 * 2048); without it the shape stays on the scalar union.
    if ((int64_t) n_tok * lat > (int64_t) n_pairs * n_ff) return false;

    const size_t jobs_alloc = tiled_jobs_alloc(n_pairs);
    int * const njobs = hist;
    int * const cnt = hist + TL_CNT_OFF;
    int * const jbase = hist + TL_JBASE_OFF;
    TiledJob * const jobs_gu = reinterpret_cast<TiledJob *>(hist + TL_JOBS_OFF);
    TiledJob * const jobs_dn = jobs_gu + jobs_alloc;
    __half * const h16 = reinterpret_cast<__half *>(hist + tiled_h16_off_ints(n_pairs));
    __half * const x16 = reinterpret_cast<__half *>(gu);  // x's f16 rows at the front of the scratch
    // Every active expert has at least one job: sum ceil(c/64) <= min(n_exp, n_pairs) + ceil(n_pairs / 64).
    const int grid_jobs =
            (int) ((size_t) std::min(n_exp, n_pairs) + ((size_t) n_pairs + TL_JOB - 1) / TL_JOB);

    cudaMemsetAsync(cnt, 0, (size_t) n_exp * sizeof(int), stream);
    k_tiled_count<<<(n_pairs + 255) / 256, 256, 0, stream>>>(ids, n_pairs, cnt);
    k_tiled_jobbase<<<1, ((n_exp + 31) / 32) * 32, 0, stream>>>(cnt, n_exp, jbase, njobs);
    k_tiled_fill<<<n_exp, TL_FILL_THREADS, 0, stream>>>(ids, n_pairs, topk, cnt, jbase, jobs_gu, jobs_dn);

    k_tiled_f16<<<tl_blocks(((size_t) n_tok * (size_t) lat + 7) / 8), 256, 0, stream>>>(
            x, x16, (size_t) n_tok * (size_t) lat);
    if (lay.up) {
        tiled_gemm_launch<true, true, true>(up_w, up_stride, jobs_gu, njobs, x16, lat, h16, n_ff, lat, grid_jobs,
                                            stream);
    } else {
        tiled_gemm_launch<false, true, true>(up_w, up_stride, jobs_gu, njobs, x16, lat, h16, n_ff, lat, grid_jobs,
                                             stream);
    }
    if (lay.down) {
        tiled_gemm_launch<true, false, false>(down_w, down_stride, jobs_dn, njobs, h16, n_ff, y, lat, n_ff,
                                              grid_jobs, stream);
    } else {
        tiled_gemm_launch<false, false, false>(down_w, down_stride, jobs_dn, njobs, h16, n_ff, y, lat, n_ff,
                                               grid_jobs, stream);
    }
    k_tiled_mix<<<tl_blocks((size_t) n_tok * (size_t) lat), 256, 0, stream>>>(y, wts, topk, n_tok, lat, accum,
                                                                            accum_stride);
    return true;
}

}  // namespace moe_tiled
}  // namespace fnx
