// The hyper-connection read + RMSNorm as the prologue of the q8 matvec that reads it.
//
// elem_hc_read_norm_f4_kernel is one block of 256 threads: it reads three streams, rounds the weighted sum of
// them to f32, sums the squares in double over the row with the same tree, then writes (m * scale) * w. Every
// matvec of that row follows it immediately (a card does 101 such pairs a token, 5.86 us each in the nsys
// profile: 1.18 ms, one of the largest rows), and the quantize that feeds an integer matvec is a third launch.
// This header folds all three into the matvec's own grid:
//
//   elem_hc_read_norm_f4 + q8_1_quantize + q8_pack_matvec_dp4a  ->  norm_gemm_packed<T>     (T tensors)
//   elem_hc_read_norm_f4 + q8_1_quantize + q8_0_matvec_dp4a     ->  norm_gemm_q8              (a descriptor set)
//
// Shape: block 0 of the matvec's grid runs the norm+quantize prologue and publishes the row twice -- the f32
// normed row to y (so every later reader of the activation, DSA's indexer key and the dumps among them, still
// finds it) and the q8_1 blocks to a per-device scratch. The rest of the grid spins on the publish, then each
// block copies the 36 * nb bytes of q8_1 blocks into shared memory and runs the reference's row loop over them.
// Every block reads 3.4 KB of activation instead of the 36 KB the three streams would take, which is what makes
// the fold cheaper than the launch it deletes: at 3072 rows a redundant per-CTA norm would read 6.9 MB (and at
// the 18528 rows of a GDN layer's ten projections, 42 MB).
//
// Bit-identity is by construction, not by tolerance:
//   - the read keeps elem_hc_read_norm_f4_kernel's double expression and its (float) rounding, and the row is
//     staged in f32 in shared memory, so the second pass squares the same rounded floats the first pass wrote;
//   - the square sum is that kernel's: thread t adds sm[t], sm[t + 256], ... and then the same 8-warp block
//     tree. A block here is 16 warps, so the sum is restricted to threads 0..255 with a stride of 256, and warps
//     0..7 own red[]. The read itself is elementwise, so every warp of the block may run it;
//   - the elementwise output is the same float expression, (sm[i] * scale) * w[i], and the quantize is
//     q8_1_quantize_kernel's per-block lane math (fabsf, five-step fmaxf tree, m / 127, the zero-scale cases,
//     rintf, the clamp), on the same lane -> value map;
//   - a row loop is the reference kernel's own: the lane's 32-value block, the same ascending dp4a chain or the
//     same 32-value fmaf chain, the same fmaf(float(isum), d_w * d_x, acc), the same shuffle tree. Only where
//     the lane's 32 bytes come from changes (shared memory instead of global), and which warp computes which row.
//
// tools/chonk_norm_gemm_test.cu checks the matvec output, the normed row and the published q8_1 blocks bit for
// bit against the launches this replaces, on the real blk.10 tensors of both widths, then times them.
//
// The tag. A launch waits for its own prologue through a device flag whose value is unique to the launch: the
// caller passes a counter that increases (this header keeps one per device, so a fused launch's tag never
// repeats). A captured graph replays a frozen kernel argument, so a captured token must take the tag from device
// memory instead -- chonk_ring.cuh's tagw scheme, which Forward::sum_across does not do yet either. The spin is
// bounded: a block that does not see its tag after ~0.3 s computes the norm and quantize itself (write_y off),
// so a lost publisher costs time and never hangs the card.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_gdp_mixer.cuh"
#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"

namespace fnx {
namespace ng {

// Rows a block computes (one warp a row). 16 warps: 64 warps an SM at the 16 KB of shared memory a 3072-wide
// prologue takes, which is what the q8_0 fused matvec measured best at this width too.
#ifndef FNX_NG_WARPS
#define FNX_NG_WARPS 16
#endif
constexpr int NG_WARPS = FNX_NG_WARPS;
constexpr int NG_THREADS = 32 * NG_WARPS;
constexpr int NG_PROD = 256;   // the norm's thread count: part of the bit-identity contract, not a tuning knob
constexpr int NG_MAX_NB = 1024;  // n_in / 32 published blocks; 3072 and 768 need 96 and 24

// One packed (32 int8 + fp32 scale) Q8_0 tensor of the launch: chonk_q8_pack.cuh's planes and n_out rows.
struct packed_desc {
    const int8_t * qs;
    const float * d;
    float * y;
    int n_out;
};

template <int T>
struct packed_args {
    packed_desc t[T];
};

// ---- the prologue ---------------------------------------------------------------------------------

// sm: n floats, the rounded weighted stream sums (this block's own stage). red: 32 doubles, the block tree.
// xq: the nb q8_1 blocks of the quantized row, published to global. Bit-identical to
// elem_hc_read_norm_f4_kernel + q8_1_quantize_kernel (see the header comment).
template <int WARPS>
__device__ __forceinline__ void prologue(const float * x, const float * r, const float * wn, float * y,
                                         q8_1_block * xq, int n, float eps, float * sm, double * red,
                                         bool write_y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const double r0 = r[0], r1 = r[1], r2 = r[2];

    // elem_hc_read_norm_f4_kernel's expression per element -- the width of a load cannot move a value -- scalar
    // here because this path shares its register budget with the row loop, which wants all of it.
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        sm[i] = (float) (r0 * x[i] + r1 * x[n + i] + r2 * x[2 * (int64_t) n + i]);
    }
    __syncthreads();

    // the row's square sum: 256 threads, thread t adds sm[t], sm[t + 256], ... (the reference's order)
    double s = 0.0;
    if (threadIdx.x < NG_PROD) {
        for (int i = threadIdx.x; i < n; i += NG_PROD) {
            const double v = (double) sm[i];
            s += v * v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0 && warp < NG_PROD / 32) {
        red[warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        constexpr int NW = NG_PROD / 32;
        double v = threadIdx.x < NW ? red[threadIdx.x] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) {
            red[0] = v;
        }
    }
    __syncthreads();

    const float mean = (float) (red[0] / (double) n);
    const float scale = 1.0f / sqrtf(mean + eps);
    // the norm's elementwise output and q8_1_quantize_kernel's block quantize, on the reference's lane map
    const int nb = n >> 5;
    for (int b = warp; b < nb; b += WARPS) {
        const int i = b * Q8_0_QK + lane;
        const float v = (sm[i] * scale) * wn[i];
        if (write_y) {
            y[i] = v;
        }
        float m = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        const float d = m / 127.0f;
        if (lane == 0) {
            xq[b].d = d == 0.0f ? 1.0f : d;
        }
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        int q = (int) rintf(v * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        xq[b].qs[lane] = (int8_t) q;
    }
}

// The spin: true when this launch's tag is published, false after ~0.3 s at 1.4 GHz (the caller then recomputes
// the row locally instead of waiting). A few free polls, then a clock64 backoff that doubles from 64 cycles to
// 1 K, as chonk_ring.cuh's wait does: a block's spin is then about one read of the line a microsecond, not one
// every 100 ns, so several hundred waiting blocks do not crowd the publisher's own loads and stores out of L2.
__device__ __forceinline__ bool await_tag(const unsigned * flag, unsigned tag) {
    const long long t0 = clock64();
    unsigned tries = 0;
    while (*(const volatile unsigned *) flag != tag) {
        if (tries < 8) {
            ++tries;
            continue;
        }
        const long long d = 64LL << (tries - 8 < 4 ? tries - 8 : 4);
        const long long b0 = clock64();
        while (clock64() - b0 < d) {
        }
        if (tries < 12) {
            ++tries;
        }
        if (clock64() - t0 > 400000000LL) {
            return false;
        }
    }
    return true;
}

// shared memory one launch needs: sm[n] floats (the f32 row, block 0's stage) and red[32] doubles
inline size_t smem_bytes(int n) {
    return (size_t) n * sizeof(float) + 32 * sizeof(double);
}

// ---- the scratch: the published q8_1 blocks and the flag, per device ------------------------------

struct scratch {
    q8_1_block * xq = nullptr;
    unsigned * flag = nullptr;
};

inline scratch & scratch_get(int n) {  // n <= ELEM_N: one allocation covers every width this model has
    static scratch s[16];
    static bool tried[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return s[0];
    }
    if (!tried[dev]) {
        tried[dev] = true;
        if (cudaMalloc((void **) &s[dev].xq, (size_t) (ELEM_N / 32) * sizeof(q8_1_block) + 2 * sizeof(unsigned)) ==
            cudaSuccess) {
            s[dev].flag = (unsigned *) (s[dev].xq + ELEM_N / 32);
            cudaMemset(s[dev].flag, 0, 2 * sizeof(unsigned));
        } else {
            cudaGetLastError();
        }
    }
    (void) n;
    return s[dev];
}

// the launch's tag: increasing per device, so a flag never repeats a value
inline unsigned next_tag() {
    static unsigned c[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        dev = 0;
    }
    if (++c[dev] == 0) {
        ++c[dev];
    }
    return c[dev];
}

// ---- the row loops, over the published q8_1 activation ---------------------------------------------

// One packed Q8_0 row: q8_pack_matvec_dp4a_kernel's arithmetic.
__device__ __forceinline__ float packed_row(const int8_t * __restrict__ qs, const float * __restrict__ rd,
                                            int row, int nb, const q8_1_block * xq, int lane) {
    const int8_t * rq = qs + (size_t) row * nb * Q8P_QK;
    const float * rr = rd + (size_t) row * nb;
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK + 16);
        const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq[kb].qs);  // qs sits at offset 4
        const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
        const uint4 xb = make_uint4(xw[4], xw[5], xw[6], xw[7]);
        const int isum = q8p_dp4a8(wa, wb, xa, xb);
        acc = fmaf((float) isum, rr[kb] * xq[kb].d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return acc;
}

// One 34-byte Q8_0 row: gdpmix::gdp_mix_row's arithmetic.
__device__ __forceinline__ float q8_row(const gdpmix::GdpMixDesc & e, int row, int nb,
                                        const q8_1_block * __restrict__ xq, int lane) {
    const uint16_t * row_w = (const uint16_t *) e.w + (size_t) row * nb * (sizeof(q8_0_block) / 2);
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint16_t * wp = row_w + (size_t) kb * (sizeof(q8_0_block) / 2) + 1;
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = (uint32_t) __ldg(wp + 2 * k) | ((uint32_t) __ldg(wp + 2 * k + 1) << 16);
        }
        const uint32_t * xq32 = (const uint32_t *) xq;   // 9 words a block: the scale, then the 32 int8 values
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
    return acc;
}

// ---- the kernels: the prologue, then a row loop over the published activation -----------------------

template <int T>
__global__ __launch_bounds__(NG_THREADS, 4) void norm_gemm_packed_kernel(
        packed_args<T> a, int total_rows, const float * x, const float * r, const float * wn, float * yn,
        q8_1_block * xqg, unsigned * flag, unsigned tag, int n_in, float eps) {
    extern __shared__ uint8_t smem[];
    const int nb = n_in >> 5;
    float * sm = (float *) smem;
    double * red = (double *) (smem + (size_t) n_in * sizeof(float));
    __shared__ int lost;

    if (blockIdx.x == 0) {
        prologue<NG_WARPS>(x, r, wn, yn, xqg, n_in, eps, sm, red, true);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            *(volatile unsigned *) flag = tag;
        }
    } else {
        if (threadIdx.x == 0) {
            lost = await_tag(flag, tag) ? 0 : 1;
        }
        __syncthreads();
        if (lost) {
            // The publisher is lost (it cannot be, unless the card is wedged): compute the row here, publish it
            // the same way so later blocks find it, and carry on. Identical bytes, so a racing writer is harmless.
            prologue<NG_WARPS>(x, r, wn, yn, xqg, n_in, eps, sm, red, false);
            __threadfence();
            __syncthreads();
        }
    }

    const int lane = threadIdx.x & 31;
    for (int g = blockIdx.x * NG_WARPS + (int) (threadIdx.x >> 5); g < total_rows; g += gridDim.x * NG_WARPS) {
        // the tensor is the last whose first row is <= g; the parameter is read at a constant offset
        const int8_t * qs = a.t[0].qs;
        const float * rd = a.t[0].d;
        float * yy = a.t[0].y;
        int row = g, base = 0;
#pragma unroll
        for (int k = 1; k < T; ++k) {
            base += a.t[k - 1].n_out;
            if (g >= base) {
                row = g - base;
                qs = a.t[k].qs;
                rd = a.t[k].d;
                yy = a.t[k].y;
            }
        }
        const float acc = packed_row(qs, rd, row, nb, xqg, lane);
        if (lane == 0) {
            yy[row] = acc;
        }
    }
}

// desc: gdpmix's own descriptor array (wq, the three wk, the three wv, wg, alpha, beta); row_slots: the rows its
// 4-row blocks cover, i.e. sum over the descriptors of 4 * ceil(n_out / 4) -- gdp_mix_kernel's own numbering.
__global__ __launch_bounds__(NG_THREADS, 4) void norm_gemm_q8_kernel(
        const gdpmix::GdpMixDesc * __restrict__ desc, int n_desc, int row_slots, const float * x,
        const float * r, const float * wn, float * yn, q8_1_block * xqg, unsigned * flag, unsigned tag,
        int n_in, float eps) {
    extern __shared__ uint8_t smem[];
    const int nb = n_in >> 5;
    float * sm = (float *) smem;
    double * red = (double *) (smem + (size_t) n_in * sizeof(float));
    __shared__ int lost;

    if (blockIdx.x == 0) {
        prologue<NG_WARPS>(x, r, wn, yn, xqg, n_in, eps, sm, red, true);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            *(volatile unsigned *) flag = tag;
        }
    } else {
        if (threadIdx.x == 0) {
            lost = await_tag(flag, tag) ? 0 : 1;
        }
        __syncthreads();
        if (lost) {
            // The publisher is lost (it cannot be, unless the card is wedged): compute the row here, publish it
            // the same way so later blocks find it, and carry on. Identical bytes, so a racing writer is harmless.
            prologue<NG_WARPS>(x, r, wn, yn, xqg, n_in, eps, sm, red, false);
            __threadfence();
            __syncthreads();
        }
    }

    // The descriptor a row belongs to: the walk is monotone in the row index (a warp's rows only grow), so it
    // advances a handful of times instead of once a row, and a span is a division only when it does (gdp_mix_kernel
    // pays this walk once a block; a row loop that paid it a row would cost more than the row's dots).
    const int lane = threadIdx.x & 31;
    int di = 0, base = 0, span = 0;
    int g = blockIdx.x * NG_WARPS + (int) (threadIdx.x >> 5);
    const int stride = (int) gridDim.x * NG_WARPS;
    while (di < n_desc) {
        span = (desc[di].n_out + gdpmix::kGdpMixWarps - 1) / gdpmix::kGdpMixWarps * gdpmix::kGdpMixWarps;
        if (g < base + span) {
            break;
        }
        base += span;
        ++di;
    }
    for (; di < n_desc && g < row_slots; g += stride) {
        while (g >= base + span && di + 1 < n_desc) {
            base += span;
            ++di;
            span = (desc[di].n_out + gdpmix::kGdpMixWarps - 1) / gdpmix::kGdpMixWarps * gdpmix::kGdpMixWarps;
        }
        const int row = g - base;
        if (row >= desc[di].n_out) {
            continue;  // a slot past a descriptor whose n_out is not a multiple of 4
        }
        const gdpmix::GdpMixDesc e = desc[di];
        const float acc = q8_row(e, row, nb, xqg, lane);
        if (lane == 0) {
            e.y[row] = acc;
        }
    }
}

// ---- launchers: false when the fold does not apply, so the caller runs the two-launch path ----------

inline bool ok_shape(int n_in) {
    return n_in > 0 && (n_in & 31) == 0 && (n_in >> 5) <= NG_MAX_NB && n_in <= ELEM_N;
}

template <int T>
inline bool norm_gemm_packed(const float * x, const float * r, const float * wn, float * yn, int n_in,
                             const packed_desc (&d)[T], cudaStream_t st = nullptr, float eps = ELEM_EPS) {
    if (!ok_shape(n_in) || x == nullptr || r == nullptr || wn == nullptr) {
        return false;
    }
    int total = 0;
    packed_desc a[T];
    for (int i = 0; i < T; ++i) {
        if (d[i].n_out <= 0 || d[i].qs == nullptr || d[i].y == nullptr) {
            return false;
        }
        a[i] = d[i];
        total += d[i].n_out;
    }
    scratch & sc = scratch_get(n_in);
    if (sc.xq == nullptr) {
        return false;
    }
    packed_args<T> args{};
    for (int i = 0; i < T; ++i) {
        args.t[i] = a[i];
    }
    const unsigned tag = next_tag();
    const int grid = (total + NG_WARPS - 1) / NG_WARPS;
    norm_gemm_packed_kernel<T><<<grid, NG_THREADS, smem_bytes(n_in), st>>>(
            args, total, x, r, wn, yn, sc.xq, sc.flag, tag, n_in, eps);
    return true;
}

inline bool norm_gemm_q8(const float * x, const float * r, const float * wn, float * yn, int n_in,
                         const gdpmix::GdpMixDesc * desc, int n_desc, int row_slots,
                         cudaStream_t st = nullptr, float eps = ELEM_EPS) {
    if (!ok_shape(n_in) || x == nullptr || r == nullptr || wn == nullptr || desc == nullptr || n_desc <= 0) {
        return false;
    }
    scratch & sc = scratch_get(n_in);
    if (sc.xq == nullptr) {
        return false;
    }
    const unsigned tag = next_tag();
    const int grid = (row_slots + NG_WARPS - 1) / NG_WARPS;
    norm_gemm_q8_kernel<<<grid, NG_THREADS, smem_bytes(n_in), st>>>(
            desc, n_desc, row_slots, x, r, wn, yn, sc.xq, sc.flag, tag, n_in, eps);
    return true;
}

}  // namespace ng
}  // namespace fnx
