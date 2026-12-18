// NemoChonk's MQA decode attention on the tensor cores over an int8 K/V cache with one f32 scale per
// position and per tensor (the "kv8" tier): 16 query heads x 256, one KV head x 256, no RoPE, no q/k
// norm, no DSA mask, causal by the position index, 1/16 logit scale -- chonk_attn.cuh's mathematics.
//
//   k[d][p] = (float) kc[d][p] * ks[p]        kc in [-127, 127], one scale per (tensor, position)
//   v[d][p] = (float) vc[d][p] * vs[p]
//   score[p] = (1/16) * sum_d q[h][d] * k[d][p]
//   prob[p]  = exp(score[p] - max) / sum
//   out[h][d] = sum_p prob[p] * v[d][p]
//
// Storage: kc / vc are int8 [dim 256][max_pos], ks / vs are f32 [max_pos] -- 256 + 4 bytes per vector
// and therefore 520 bytes per position for K and V against f16's 1024 (49.2% saved). This is the same
// format chonk_attn_int8.cuh calls GROUP = 256 (one scale per row), so its quantization error is that
// tier's; what differs is the decode path: chonk_attn_int8.cuh runs the dot in f32 on the CUDA cores
// and stops at CHONK_ATTN_MAXPOS = 2048, this one runs it on Volta's HMMA (chonk_attn_mma.cuh's
// structure, splits and fold) up to KV8_MAXPOS = 8192.
//
// The HMMA's operands are f16, so a tile of int8 codes is widened into the same f16 [dim][pos] staging
// chonk_attn_mma.cuh uses -- but only the *code* is widened (exact: |code| <= 127 is an integer f16),
// never code * scale. The scale is applied in f32 afterwards, to the finished dot for the scores and to
// the probability for the PV pass, so the tensor-core product is the exact integer dot q . code in f32
// accumulation and the dequantization costs one f32 multiply per (position, head) rather than an f16
// rounding of every K element. q is split into hi + lo f16 (as in chonk_attn_mma.cuh) so its own 11-bit
// mantissa is not the limiter, and the probabilities likewise.
//
// A call is gridded (split, token): a split owns KV8_CH = 128 consecutive positions of its token's
// causal range, so an 8192-position context runs on 64 blocks and each keeps its own softmax max/sum
// and unnormalised PV output; a second kernel folds them. A context that fits one split skips the fold.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_attn.cuh"
#include "chonk_attn_mma.cuh"

namespace fnx {

// One f16 rounding of q or of a probability is worth ~3e-4, so both are split hi + lo exactly as
// chonk_attn_mma.cuh does; the layouts, the fragment roles and the split sizes are shared with it.
constexpr int KV8_CH = ATTN_MMA_CH;
constexpr int KV8_DK = ATTN_MMA_DK;
constexpr int KV8_WARPS = ATTN_MMA_WARPS;
constexpr int KV8_THREADS = ATTN_MMA_THREADS;
constexpr int KV8_SQ_LD = ATTN_MMA_SQ_LD;
constexpr int KV8_SV_LD = ATTN_MMA_SV_LD;
constexpr int KV8_SP_LD = ATTN_MMA_SP_LD;
constexpr int KV8_SS_LD = ATTN_MMA_SS_LD;
// This tier's causal range; the DSA path takes over above it, as it does above CHONK_ATTN_MAXPOS.
constexpr int KV8_MAXPOS = 8192;
constexpr int KV8_MAXSPLIT = (KV8_MAXPOS + KV8_CH - 1) / KV8_CH;

static_assert(KV8_MAXSPLIT * KV8_CH >= KV8_MAXPOS, "every context fits in the splits");
static_assert(KV8_MAXSPLIT <= 64, "the fold keeps one weight per split in registers");

// Bytes of one int8 cache (K or V): codes [256][max_pos] plus one f32 scale per position.
inline size_t chonk_attn_kv8_cache_bytes(int max_pos) {
    return (size_t) CHONK_ATTN_HDIM * (size_t) max_pos + sizeof(float) * (size_t) max_pos;
}

// Bytes of the whole KV cache (K and V) for one position, scales included: 2 * (256 + 4).
constexpr float chonk_attn_kv8_bytes_per_pos() {
    return 2.0f * ((float) CHONK_ATTN_HDIM + (float) sizeof(float));
}

// The block's shared memory.
struct AttnKv8Smem {
    __half qh[CHONK_ATTN_HEADS * KV8_SQ_LD];
    __half ql[CHONK_ATTN_HEADS * KV8_SQ_LD];
    __half kv[KV8_DK * KV8_SV_LD];             // the K tile, later the V tile, both [dim][pos]
    __half ph[CHONK_ATTN_HEADS * KV8_SP_LD];
    __half pl[CHONK_ATTN_HEADS * KV8_SP_LD];
    float score[CHONK_ATTN_HEADS * KV8_SS_LD];
    float ksc[KV8_CH], vsc[KV8_CH];            // this split's per-position scales
    float m[CHONK_ATTN_HEADS], l[CHONK_ATTN_HEADS];
};
constexpr size_t KV8_SMEM = sizeof(AttnKv8Smem);

// Round one f32 to the symmetric int8 range at this vector's scale.
__device__ __forceinline__ int8_t chonk_attn_kv8_code(float x, float scale) {
    int q = __float2int_rn(x / scale);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return (int8_t) q;
}

// Append one position: kc[d][pos] = int8(k[d] / scale), ks[pos] = scale, and the same for v. 256 threads,
// one per dim: a warp abs-max reduction, the eight warp maxima combined by thread 0 (one scale for all
// 256 dims, so there is nothing to segment). A vector that is all zero gets scale 1 and all-zero codes.
__global__ __launch_bounds__(CHONK_ATTN_HDIM) void chonk_attn_kv8_append_kernel(
        int8_t * __restrict__ kc, int8_t * __restrict__ vc, float * __restrict__ ks, float * __restrict__ vs,
        const float * __restrict__ k, const float * __restrict__ v, int pos, int max_pos) {
    __shared__ float s_scale[2];
    __shared__ float s_warp[2 * CHONK_ATTN_WARPS];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ak = fabsf(k[tid]), av = fabsf(v[tid]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_down_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, off));
    }
    if (lane == 0) {
        s_warp[warp] = ak;
        s_warp[CHONK_ATTN_WARPS + warp] = av;
    }
    __syncthreads();
    if (tid == 0) {
        float mk = 0.0f, mv = 0.0f;
#pragma unroll
        for (int w = 0; w < CHONK_ATTN_WARPS; ++w) {
            mk = fmaxf(mk, s_warp[w]);
            mv = fmaxf(mv, s_warp[CHONK_ATTN_WARPS + w]);
        }
        s_scale[0] = (mk > 0.0f ? mk : 127.0f) / 127.0f;
        s_scale[1] = (mv > 0.0f ? mv : 127.0f) / 127.0f;
        ks[pos] = s_scale[0];
        vs[pos] = s_scale[1];
    }
    __syncthreads();
    kc[(size_t) tid * max_pos + pos] = chonk_attn_kv8_code(k[tid], s_scale[0]);
    vc[(size_t) tid * max_pos + pos] = chonk_attn_kv8_code(v[tid], s_scale[1]);
}

// Two codes as one 32-bit register of two f16 -- one packed conversion (I2F twice + F2F.PACK). Every code
// in [-127, 127] converts exactly: the integer has at most 7 significant bits, far inside f16's 11.
__device__ __forceinline__ unsigned chonk_attn_kv8_pair(unsigned w, int shift) {
    const __half2 h = __floats2half2_rn((float) (int) (signed char) (w >> shift),
                                        (float) (int) (signed char) (w >> (shift + 8)));
    return *reinterpret_cast<const unsigned *>(&h);
}

// Eight signed int8 codes of one dim (eight consecutive positions, one 8-byte load) -> eight f16 halves,
// three instructions per two codes, and no rounding.
__device__ __forceinline__ uint4 chonk_attn_kv8_widen(unsigned w0, unsigned w1) {
    uint4 o;
    o.x = chonk_attn_kv8_pair(w0, 0);
    o.y = chonk_attn_kv8_pair(w0, 16);
    o.z = chonk_attn_kv8_pair(w1, 0);
    o.w = chonk_attn_kv8_pair(w1, 16);
    return o;
}

// One thread's share of a staged tile: dims [dchunk, dchunk + KV8_DK) x positions [p0, p0 + np) read as
// 8-byte pieces along the contiguous position axis, widened to f16 in registers. The loads are separate
// from the stores so a tile can be in flight while the tile in shared memory is still being multiplied.
constexpr int KV8_OCT = KV8_CH / 8;
constexpr int KV8_NPT = KV8_DK * KV8_OCT / KV8_THREADS;

struct Kv8Tile {
    uint4 v[KV8_NPT];
    bool fast[KV8_NPT];
};

__device__ __forceinline__ void kv8_tile_load(Kv8Tile & t, const int8_t * __restrict__ src, int dchunk, int p0,
                                              int np, int max_pos, bool zero_pad, int tid) {
    const bool a8 = (max_pos % 8) == 0;
#pragma unroll
    for (int i = 0; i < KV8_NPT; ++i) {
        const int e = tid + i * KV8_THREADS;
        const int d = e / KV8_OCT, po = (e % KV8_OCT) * 8;
        const int gp = p0 + po;
        t.fast[i] = a8 && gp + 8 <= max_pos && (!zero_pad || gp + 8 <= p0 + np);
        t.v[i] = make_uint4(0, 0, 0, 0);
        if (t.fast[i]) {
            const uint2 c = *reinterpret_cast<const uint2 *>(src + (size_t) (dchunk + d) * max_pos + gp);
            t.v[i] = chonk_attn_kv8_widen(c.x, c.y);
        }
    }
}

// zero_pad clears the positions past np (the V tile needs it: their probability is 0 and 0 * garbage is not 0).
__device__ __forceinline__ void kv8_tile_store(AttnKv8Smem & s, const Kv8Tile & t, const int8_t * __restrict__ src,
                                               int dchunk, int p0, int np, int max_pos, bool zero_pad, int tid) {
#pragma unroll
    for (int i = 0; i < KV8_NPT; ++i) {
        const int e = tid + i * KV8_THREADS;
        const int d = e / KV8_OCT, po = (e % KV8_OCT) * 8;
        const int gp = p0 + po;
        __half * dst = s.kv + d * KV8_SV_LD + po;
        if (t.fast[i]) {
            *reinterpret_cast<uint4 *>(dst) = t.v[i];
        } else {
            const int8_t * srow = src + (size_t) (dchunk + d) * max_pos + gp;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool ok = gp + j < max_pos && (!zero_pad || gp + j < p0 + np);
                dst[j] = ok ? __int2half_rn((int) srow[j]) : __ushort_as_half(0);
            }
        }
    }
}

// blockIdx.x = split, blockIdx.y = token. Token tok sits at position pos0 + tok and attends positions
// 0..pos0+tok; this block takes the split's slice of them -- widening its int8 codes to f16 -- and writes
// its unnormalised output plus its softmax max and sum to the split buffers, or (nsplit == 1) the
// normalised answer to out.
__global__ void __launch_bounds__(KV8_THREADS) chonk_attn_kv8_kernel(
        const float * __restrict__ q, const int8_t * __restrict__ kc, const int8_t * __restrict__ vc,
        const float * __restrict__ ks, const float * __restrict__ vs, int pos0, int n_pos, int max_pos, int nsplit,
        float * __restrict__ part, float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ out) {
    extern __shared__ __align__(16) char smem_raw[];
    AttnKv8Smem & s = *reinterpret_cast<AttnKv8Smem *>(smem_raw);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int spl = blockIdx.x, tok = blockIdx.y;
    const int pos = pos0 + tok;
    const int valid = min(pos + 1, n_pos);
    const int p0 = spl * KV8_CH;
    const int np = min(KV8_CH, valid - p0);
    const size_t slot = (size_t) tok * nsplit + spl;

    if (np <= 0) {
        // An empty split contributes nothing: l = 0 keeps the fold from reading its (unwritten) output.
        if (nsplit > 1 && tid < CHONK_ATTN_HEADS) {
            pm[slot * CHONK_ATTN_HEADS + tid] = -INFINITY;
            pl[slot * CHONK_ATTN_HEADS + tid] = 0.0f;
        }
        return;
    }

    // The quadrant and lane roles of the measured fragment layout (chonk_attn_mma.cuh).
    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    const int hd_a = (quad >> 1) * 8 + rl;   // this lane's A row: a query head
    const int bc = (quad & 1) * 8 + rl;      // this lane's B column: a position (score) or a dim (PV)
    const int wpos = warp * 16;              // the warp's 16-position tile inside the split

    // This split's per-position scales, staged once.
    for (int i = tid; i < KV8_CH; i += KV8_THREADS) {
        s.ksc[i] = i < np ? ks[p0 + i] : 0.0f;
        s.vsc[i] = i < np ? vs[p0 + i] : 0.0f;
    }

    // q as f16 hi + lo for this token, a float4 of dims per thread.
    {
        const float * qg = q + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        for (int e = tid * 4; e < CHONK_ATTN_HEADS * CHONK_ATTN_HDIM; e += KV8_THREADS * 4) {
            const float4 x = *reinterpret_cast<const float4 *>(qg + e);
            const int h = e / CHONK_ATTN_HDIM, d = e % CHONK_ATTN_HDIM;
            const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half hi = __float2half_rn(xv[j]);
                s.qh[h * KV8_SQ_LD + d + j] = hi;
                s.ql[h * KV8_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
            }
        }
    }

    // Score pass: this warp's 16 positions x all 16 heads, over two dim stages. A is q (head x 4 dims),
    // B is the widened cache (4 dims x 16 positions). The first tile is staged before the loop; inside it,
    // the next tile's loads are issued ahead of the multiplies and only committed to shared memory once
    // every warp is done with the current one, so the global latency hides behind its predecessor's HMMAs.
    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool active = wpos < np;
    constexpr int NST = CHONK_ATTN_HDIM / KV8_DK;
    Kv8Tile tl;
    kv8_tile_load(tl, kc, 0, p0, np, max_pos, false, tid);
    kv8_tile_store(s, tl, kc, 0, p0, np, max_pos, false, tid);
    __syncthreads();
    for (int i = 0; i < NST; ++i) {
        const int dchunk = i * KV8_DK;
        if (i + 1 < NST) kv8_tile_load(tl, kc, dchunk + KV8_DK, p0, np, max_pos, false, tid);
        if (active) {
            const __half * bp = s.kv + (wpos + bc);
            for (int k4 = 0; k4 < KV8_DK / 4; ++k4) {
                const int kl = 4 * k4;
                unsigned a0, a1, a0l, a1l;
                attn_ld4(s.qh + hd_a * KV8_SQ_LD + dchunk + kl, a0, a1);
                attn_ld4(s.ql + hd_a * KV8_SQ_LD + dchunk + kl, a0l, a1l);
                const unsigned b0 = attn_pack2(bp[kl * KV8_SV_LD], bp[(kl + 1) * KV8_SV_LD]);
                const unsigned b1 = attn_pack2(bp[(kl + 2) * KV8_SV_LD], bp[(kl + 3) * KV8_SV_LD]);
                attn_mma884(sc, a0, a1, b0, b1);
                attn_mma884(sc, a0l, a1l, b0, b1);
            }
        }
        __syncthreads();
        if (i + 1 < NST) {
            kv8_tile_store(s, tl, kc, dchunk + KV8_DK, p0, np, max_pos, false, tid);
            __syncthreads();
        }
    }

    // Scatter the scores (1/16 scale, then the position's K scale); positions past np are -inf so the
    // softmax below drops them.
    __syncthreads();
    if (active) {
        const int hd0 = (quad >> 1) * 8 + r0;
        const int po0 = wpos + (quad & 1) * 8 + cb;
        float * s0 = s.score + hd0 * KV8_SS_LD;
        float * s1 = s.score + (hd0 + 2) * KV8_SS_LD;
        const int off[4] = {0, 1, 4, 5};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int po = po0 + off[j];
            const float scale = po < np ? CHONK_ATTN_SCALE * s.ksc[po] : 0.0f;
            s0[po] = po < np ? sc[off[j]] * scale : -INFINITY;
            s1[po] = po < np ? sc[off[j] + 2] * scale : -INFINITY;
        }
    }

    // Softmax per head over the split's positions: 16 threads (a half warp) per head, 8 positions each.
    // The probabilities stay unnormalised and take the position's V scale here; both are split into
    // hi + lo halves. The sum stays the plain sum of the exponentials, so with vs folded in the result is
    // the same weighted average.
    __syncthreads();
    {
        const int h = tid >> 4, slot16 = tid & 15;
        float mx = -INFINITY;
        for (int i = slot16; i < np; i += 16) mx = fmaxf(mx, s.score[h * KV8_SS_LD + i]);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
        float sum = 0.0f;
        for (int i = slot16; i < np; i += 16) {
            const float e = expf(s.score[h * KV8_SS_LD + i] - mx);
            s.score[h * KV8_SS_LD + i] = e;
            sum += e;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
        for (int i = slot16; i < np; i += 16) {
            const float ev = s.score[h * KV8_SS_LD + i] * s.vsc[i];
            const __half hi = __float2half_rn(ev);
            s.ph[h * KV8_SP_LD + i] = hi;
            s.pl[h * KV8_SP_LD + i] = __float2half_rn(ev - __half2float(hi));
        }
        // Positions past np get p = 0 so the PV pass can run whole 4-position groups (their v is 0 too).
        for (int i = np + slot16; i < KV8_CH; i += 16) {
            s.ph[h * KV8_SP_LD + i] = __ushort_as_half(0);
            s.pl[h * KV8_SP_LD + i] = __ushort_as_half(0);
        }
        if (slot16 == 0) {
            s.m[h] = mx;
            s.l[h] = sum;
        }
    }

    // PV pass: warp w owns dim groups w (stage 0) and 8 + w (stage 1) of all 16 heads. A is p
    // (head x 4 positions), B is v (4 positions x 16 dims), so both fragments are 4 adjacent halves.
    float acc[2][8];
    kv8_tile_load(tl, vc, 0, p0, np, max_pos, true, tid);
    kv8_tile_store(s, tl, vc, 0, p0, np, max_pos, true, tid);
    __syncthreads();
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st + 1 < 2) kv8_tile_load(tl, vc, (st + 1) * KV8_DK, p0, np, max_pos, true, tid);
        float (&a)[8] = acc[st];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        const __half * aph = s.ph + hd_a * KV8_SP_LD;
        const __half * apl = s.pl + hd_a * KV8_SP_LD;
        const __half * bv = s.kv + (warp * 16 + bc) * KV8_SV_LD;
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
            kv8_tile_store(s, tl, vc, (st + 1) * KV8_DK, p0, np, max_pos, true, tid);
            __syncthreads();
        }
    }

    // The 16 x 256 output through the [head][dim] staging over the (now free) tile, so the global write is
    // contiguous; one split divides by its own sum right here.
    __syncthreads();
    {
        constexpr int SLD = CHONK_ATTN_HDIM + 8;
        float * so = reinterpret_cast<float *>(s.kv);
        const int hd0 = (quad >> 1) * 8 + r0;
        const int dm0 = (quad & 1) * 8 + cb;
        const int off[4] = {0, 1, 4, 5};
        const float inv0 = nsplit == 1 ? 1.0f / s.l[hd0] : 1.0f;
        const float inv1 = nsplit == 1 ? 1.0f / s.l[hd0 + 2] : 1.0f;
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            float * o0 = so + hd0 * SLD + st * KV8_DK + warp * 16 + dm0;
            float * o1 = so + (hd0 + 2) * SLD + st * KV8_DK + warp * 16 + dm0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[off[j]] = acc[st][off[j]] * inv0;
                o1[off[j]] = acc[st][off[j] + 2] * inv1;
            }
        }
        __syncthreads();
        float * dst = nsplit == 1 ? out + (size_t) tok * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM
                                 : part + slot * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
        for (int e = tid; e < CHONK_ATTN_HEADS * CHONK_ATTN_HDIM / 4; e += KV8_THREADS) {
            const int h = e >> 6, d = (e & 63) * 4;
            *reinterpret_cast<float4 *>(dst + h * CHONK_ATTN_HDIM + d) =
                    *reinterpret_cast<const float4 *>(so + h * SLD + d);
        }
        if (nsplit > 1 && tid < CHONK_ATTN_HEADS) {
            pm[slot * CHONK_ATTN_HEADS + tid] = s.m[tid];
            pl[slot * CHONK_ATTN_HEADS + tid] = s.l[tid];
        }
    }
}

// Fold a call's splits: a block per (token, head), 64 threads of 4 dims each. A split's max and sum give
// its weight, so the result is the softmax over the whole causal range, normalised once. Empty splits
// (l = 0) contribute nothing.
__global__ void __launch_bounds__(64) chonk_attn_kv8_fold_kernel(
        const float * __restrict__ part, const float * __restrict__ pm, const float * __restrict__ pl, int nsplit,
        float * __restrict__ out) {
    const int h = blockIdx.x, tok = blockIdx.y, d0 = threadIdx.x * 4;
    // Reading past the call's splits is avoided by clamping the index; those weights are then zero.
    const int last = nsplit - 1;
    float mx = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < KV8_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        mx = sp < nsplit ? fmaxf(mx, pm[((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h]) : mx;
    }
    float w[KV8_MAXSPLIT], lsum = 0.0f;
#pragma unroll
    for (int sp = 0; sp < KV8_MAXSPLIT; ++sp) {
        const int s = min(sp, last);
        const size_t k = ((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h;
        w[sp] = sp < nsplit ? expf(pm[k] - mx) : 0.0f;
        lsum += w[sp] * pl[k];
    }
    const float invl = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int sp = 0; sp < KV8_MAXSPLIT; ++sp) {
        if (w[sp] * invl == 0.0f) continue;
        const int s = min(sp, last);
        const float ww = w[sp] * invl;
        const float4 v = *reinterpret_cast<const float4 *>(
                part + (((size_t) tok * nsplit + s) * CHONK_ATTN_HEADS + h) * CHONK_ATTN_HDIM + d0);
        acc.x += ww * v.x;
        acc.y += ww * v.y;
        acc.z += ww * v.z;
        acc.w += ww * v.w;
    }
    *reinterpret_cast<float4 *>(out + ((size_t) tok * CHONK_ATTN_HEADS + h) * CHONK_ATTN_HDIM + d0) = acc;
}

// Splits a call needs: one per KV8_CH positions of the longest causal range in it.
inline int chonk_attn_kv8_splits(int pos0, int n_pos, int n_tok) {
    const int maxvalid = min(pos0 + n_tok, n_pos);
    return max(1, (maxvalid + KV8_CH - 1) / KV8_CH);
}

// Floats the split buffers need (the partial outputs, then their max and sum).
inline size_t chonk_attn_kv8_workspace(int n_tok, int nsplit) {
    return (size_t) n_tok * nsplit * (CHONK_ATTN_HEADS * CHONK_ATTN_HDIM + 2 * CHONK_ATTN_HEADS) * sizeof(float);
}

// One-time opt-in to the shared memory the kernel wants (the 48 KiB default is not enough).
inline cudaError_t chonk_attn_kv8_init() {
    return cudaFuncSetAttribute((const void *) chonk_attn_kv8_kernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) KV8_SMEM);
}

// Causal attention for n_tok query tokens over the int8 cache; token tok is at position pos0 + tok and sees
// positions 0..pos0+tok, limited to the n_pos cached ones. ws must hold chonk_attn_kv8_workspace(n_tok,
// chonk_attn_kv8_splits(...)) bytes whenever that is more than one split; a single-split call writes out
// itself and needs none. Appends must be issued first on the same stream.
inline void chonk_attn_kv8(const float * q, const int8_t * kc, const int8_t * vc, const float * ks, const float * vs,
                           int pos0, int n_pos, int max_pos, int n_tok, float * out, float * ws,
                           cudaStream_t stream = nullptr) {
    if (n_tok <= 0 || pos0 < 0 || n_pos <= 0 || n_pos > max_pos || n_pos > KV8_MAXPOS || pos0 + n_tok > max_pos) {
        return;
    }
    static const cudaError_t init = chonk_attn_kv8_init();
    if (init != cudaSuccess) {
        return;
    }
    const int nsplit = chonk_attn_kv8_splits(pos0, n_pos, n_tok);
    float * part = ws;
    float * pm = ws + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
    float * pl = pm + (size_t) n_tok * nsplit * CHONK_ATTN_HEADS;
    chonk_attn_kv8_kernel<<<dim3(nsplit, n_tok), KV8_THREADS, KV8_SMEM, stream>>>(
            q, kc, vc, ks, vs, pos0, n_pos, max_pos, nsplit, part, pm, pl, out);
    if (nsplit > 1) {
        chonk_attn_kv8_fold_kernel<<<dim3(CHONK_ATTN_HEADS, n_tok), 64, 0, stream>>>(part, pm, pl, nsplit, out);
    }
}

}  // namespace fnx
