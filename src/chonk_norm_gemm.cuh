// The hyper-connection read + RMSNorm + q8_1 quantize as the prologue of the q8 matvec that reads it.
//
// elem_hc_read_norm_f4_kernel is one block of 256 threads that reads three streams, rounds the weighted sum of
// them to f32, sums the squares in double over the row, then writes (m * scale) * w; the matvec of that row
// follows it immediately, after a q8_1 quantize of it. A card does 101 such triples a token at 5.9 + 2.4 us
// (5.86 us of it the norm alone, 1.18 ms a forward), so this header folds all three into the matvec's own grid:
//
//   elem_hc_read_norm_f4 + q8_1_quantize + q8_pack_matvec_dp4a  ->  norm_gemm_packed<T>   (T packed tensors)
//   elem_hc_read_norm_f4 + q8_1_quantize + q8_0_matvec_dp4a     ->  norm_gemm_q8            (a descriptor set)
//
// Shape. Block 0 of the matvec's grid runs the prologue -- the float4 read into shared memory, the double sum
// over the row, then the normed f32 row and its q8_1 blocks -- and raises the launch's tag. Every other block
// spins on that tag, then reads the 36 * nb bytes of the quantized row (3.4 KB at 3072) instead of recomputing the
// norm from the three streams (36 KB a block: 6.9 MB at 3072 rows, 42 MB at the 18528 rows of a GDN layer's ten
// projections). y is written as well as xq, so every later reader of the activation (the indexer's key, the dumps)
// finds the row where the reference kernel would have put it.
//
// One block, not many: the reference's own 4.06 us of work is that block's *latency* (36 KB of reads, the tree,
// then 12 KB of norm weight and 12 KB of writes), and splitting it across the first blocks of the grid pays back
// in handshakes more than it saves -- measured at 2-3 us of gate latency for 5 us of split work, 4 us worse for a
// ten-descriptor launch, with 4, 8 and 16 slicers alike.
//
// Measured (tools/chonk_norm_gemm_test.cu, one V100, min of five interleaved windows, the model's own blk.10):
//
//   3072x3072 packed, 3072 rows   norm + quantize + matvec 26.4 us, 3 launches  ->  24.8 us, 1 launch   (-1.6)
//   blk.10's ten GDN projections, 18528 rows            87.9 us, 3 launches  ->  91.3 us, 1 launch   (+3.4)
//   the same row in this shape (16 warps, no prologue at all)   80.6 us against gdp_mix's 78.2
//
// which is why chonk_forward.cu's patch folds only the packed projections: gdp_mix_kernel's four-warp CTA runs the
// 34-byte row loop 2.4 us quicker on 18528 rows than this header's sixteen-warp one, more than the fold's two
// launches are worth there. The prologue itself is now within ~1 us of the pair it replaces; what is left is that
// the reference norm kernel's 4.06 us is one block's serial latency, and a fusion cannot remove latency it inherits.
//
// Bit-identity is by construction, not by tolerance:
//   - the read keeps elem_hc_read_norm_f4_kernel's double expression and its (float) rounding, and the row is
//     staged in f32 in shared memory, so the second pass squares the same rounded floats the first pass wrote;
//   - the square sum is that kernel's: thread t adds sm[t], sm[t + 256], ... and then the same 8-warp block tree
//     (a block here is 16 warps, so the sum is threads 0..255 with a stride of 256 and warps 0..7 own red[]);
//   - the elementwise output is the same float expression, (sm[i] * scale) * w[i], and the quantize is
//     q8_1_quantize_kernel's per-block lane math (fabsf, the five-step fmaxf tree, m / 127, the zero-scale
//     cases, rintf, the clamp), on the same lane -> value map;
//   - a row loop is the reference kernel's own: the lane's 32-value block, the same ascending dp4a chain, the
//     same fmaf(float(isum), d_w * d_x, acc), the same shuffle tree -- only which warp computes which row differs.
//
// tools/chonk_norm_gemm_test.cu checks the matvec output, the normed row and the published q8_1 blocks bit for
// bit against the launches this replaces, on the real blk.10 tensors at both widths, then times them.
//
// The tag. A launch waits for its own row through a device flag whose value is unique to the launch: the caller
// passes a counter that increases (this header keeps one per device, so a fused launch's tag never repeats). A
// captured graph replays a frozen kernel argument, so a captured token must take the tag from device memory
// instead -- chonk_ring.cuh's tagw scheme, which Forward::sum_across does not do yet either. Every spin is
// bounded (~0.3 s); a block that gives up computes the row itself, so a lost publisher costs time, never a hang.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "chonk_elem.cuh"
#include "chonk_gdp_mixer.cuh"
#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"

namespace fnx {
namespace ng {

// Rows a block computes (one warp a row).
constexpr int NG_WARPS = 16;
constexpr int NG_THREADS = 32 * NG_WARPS;
constexpr int NG_PROD = 256;      // the norm's thread count: part of the bit-identity contract, not a tuning knob
constexpr int NG_MAX_NB = 1024;   // n_in / 32 published blocks; 3072 and 768 need 96 and 24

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

// The published row and its handshake, per device.
struct pub {
    q8_1_block * xq;     // n/32 blocks: the quantized row
    float * m;           // n floats: the row's rounded stream sums (the fallback's stage)
    unsigned * flag;     // the row is complete (the tag of the launch that published it)
};

// ---- the spin ---------------------------------------------------------------------------------------

// True when *flag holds tag, false after ~0.3 s at 1.4 GHz. A few free polls, then a clock64 backoff that
// doubles from 64 cycles to 1 K, as chonk_ring.cuh's wait does: a waiting block then costs the publisher about
// one read of the line a microsecond instead of one every 100 ns, so several hundred of them do not crowd its
// own loads and stores out of L2.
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

// ---- the publication --------------------------------------------------------------------------------

// The whole row from one block, no handshake, out of a global stage: the fallback for a block whose publisher is
// lost (it cannot be, unless the card is wedged). Writes the same y and xq the publication above would have.
template <int WARPS>
__device__ void publish_serial(const pub & p, const float * x, const float * r, const float * wn, float * y,
                               int n, float eps, unsigned tag, double * red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const double r0 = r[0], r1 = r[1], r2 = r[2];

    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        p.m[i] = (float) (r0 * x[i] + r1 * x[n + i] + r2 * x[2 * (int64_t) n + i]);
    }
    __syncthreads();

    double s = 0.0;
    if (threadIdx.x < NG_PROD) {
#pragma unroll 4
        for (int i = (int) threadIdx.x; i < n; i += NG_PROD) {
            const double v = (double) p.m[i];
            s += v * v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    __syncthreads();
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
    const int nb = n >> 5;
    for (int b = warp; b < nb; b += WARPS) {
        const int i = b * Q8_0_QK + lane;
        const float v = (p.m[i] * scale) * wn[i];
        y[i] = v;
        float mx = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float d = mx / 127.0f;
        if (lane == 0) {
            p.xq[b].d = d == 0.0f ? 1.0f : d;
        }
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        int qv = (int) rintf(v * inv);
        qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
        p.xq[b].qs[lane] = (int8_t) qv;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned *) &p.flag[0] = tag;
    }
}

// The publication: block 0 reads the three streams, rounds them into shared memory, sums the squares in double
// over the row, and writes the normed f32 row and its q8_1 blocks. Every other block waits for the launch's tag
// and then reads the 36 * nb bytes of the activation (3.4 KB at 3072) instead of recomputing the norm from the
// three streams (36 KB a block: 6.9 MB at 3072 rows, 42 MB at the 18528 rows of a GDN layer's ten projections).
//
// One block, not a hundred: the reference's own 4.06 us of work is this block's *latency* -- 36 KB of reads, the
// tree, then 12 KB of norm weight and 12 KB of writes -- and splitting it across blocks pays more in handshakes
// than it saves (measured: two gates cost 2-3 us, the read and the output they split cost 5 us together).
template <int WARPS>
__device__ void publish(const pub & p, const float * x, const float * r, const float * wn, float * y, int n,
                        float eps, unsigned tag, float * sm, double * red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nv = n >> 2;
    const double r0 = r[0], r1 = r[1], r2 = r[2];
    const float4 * x4 = (const float4 *) x;
    float4 * sm4 = (float4 *) sm;

    if (blockIdx.x == 0) {
        // the read, float4 as elem_hc_read_norm_f4_kernel does it: elementwise, so any warp may take any tile
        const int tiles = (nv + 31) >> 5;
        for (int t = warp; t < tiles; t += WARPS) {
            const int q = (t << 5) + lane;
            if (q >= nv) {
                continue;
            }
            const float4 x0 = x4[q], x1 = x4[nv + q], x2 = x4[2 * nv + q];
            float4 o;
            o.x = (float) (r0 * x0.x + r1 * x1.x + r2 * x2.x);
            o.y = (float) (r0 * x0.y + r1 * x1.y + r2 * x2.y);
            o.z = (float) (r0 * x0.z + r1 * x1.z + r2 * x2.z);
            o.w = (float) (r0 * x0.w + r1 * x1.w + r2 * x2.w);
            sm4[q] = o;
        }
        __syncthreads();

        // the row's square sum: 256 threads, thread t adds sm[t], sm[t + 256], ... (the reference's order)
        double s = 0.0;
        if (threadIdx.x < NG_PROD) {
#pragma unroll 4
            for (int i = (int) threadIdx.x; i < n; i += NG_PROD) {
                const double v = (double) sm[i];
                s += v * v;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        __syncthreads();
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
            y[i] = v;
            float mx = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            }
            const float d = mx / 127.0f;
            if (lane == 0) {
                p.xq[b].d = d == 0.0f ? 1.0f : d;
            }
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            int qv = (int) rintf(v * inv);
            qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
            p.xq[b].qs[lane] = (int8_t) qv;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            *(volatile unsigned *) &p.flag[0] = tag;
        }
    } else {
        // wait for this launch's tag; a lost publisher (it cannot be, unless the card is wedged) computes the
        // whole row here and publishes it the same way -- identical bytes, so a racing writer is harmless
        const bool seen = threadIdx.x != 0 || await_tag(p.flag, tag);
        __syncthreads();
        if (!seen) {
            publish_serial<WARPS>(p, x, r, wn, y, n, eps, tag, red);
        }
    }
}

// shared memory one launch needs: sm[n] floats (block 0's stage) and red[32] doubles
inline size_t smem_bytes(int n) {
    return (size_t) n * sizeof(float) + 32 * sizeof(double);
}

// ---- the scratch: the published row and the launch tag, per device ------------------------------

struct scratch {
    pub p{};
    bool ready = false;
};

inline scratch & scratch_get() {
    static scratch s[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        dev = 0;
    }
    scratch & sc = s[dev];
    if (sc.ready) {
        return sc;
    }
    sc.ready = true;
    const size_t xq = (size_t) (ELEM_N / 32) * sizeof(q8_1_block);
    const size_t m = (size_t) ELEM_N * sizeof(float);
    const size_t words = 4;   // flag, pad
    if (cudaMalloc((void **) &sc.p.xq, xq + m + words * sizeof(unsigned)) != cudaSuccess) {
        cudaGetLastError();
        sc.p = pub{};
        return sc;
    }
    uint8_t * base = (uint8_t *) sc.p.xq;
    sc.p.m = (float *) (base + xq);
    sc.p.flag = (unsigned *) (base + xq + m);
    cudaMemset(sc.p.flag, 0, words * sizeof(unsigned));
    return sc;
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

// ---- the row loops over the published q8_1 activation ----------------------------------------------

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

// ---- the kernels: the prologue, then a row loop over the published activation ------------------------

template <int T>
__global__ __launch_bounds__(NG_THREADS) void norm_gemm_packed_kernel(
        packed_args<T> a, int total_rows, const float * x, const float * r, const float * wn, float * yn,
        pub p, unsigned tag, int n_in, float eps) {
    extern __shared__ uint8_t smem[];
    const int nb = n_in >> 5;
    __shared__ double red[32];
    publish<NG_WARPS>(p, x, r, wn, yn, n_in, eps, tag, (float *) smem, red);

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
        const float acc = packed_row(qs, rd, row, nb, p.xq, lane);
        if (lane == 0) {
            yy[row] = acc;
        }
    }
}

// desc: gdpmix's own descriptor array (wq, the three wk, the three wv, wg, alpha, beta); row_slots: the rows its
// 4-row blocks cover, i.e. sum over the descriptors of 4 * ceil(n_out / 4) -- gdp_mix_kernel's own numbering.
__global__ __launch_bounds__(NG_THREADS) void norm_gemm_q8_kernel(
        const gdpmix::GdpMixDesc * __restrict__ desc, int n_desc, int row_slots, const float * x,
        const float * r, const float * wn, float * yn, pub p, unsigned tag, int n_in, float eps) {
    extern __shared__ uint8_t smem[];
    const int nb = n_in >> 5;
    __shared__ double red[32];
    publish<NG_WARPS>(p, x, r, wn, yn, n_in, eps, tag, (float *) smem, red);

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
        const float acc = q8_row(e, row, nb, p.xq, lane);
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
    for (int i = 0; i < T; ++i) {
        if (d[i].n_out <= 0 || d[i].qs == nullptr || d[i].d == nullptr || d[i].y == nullptr) {
            return false;
        }
        total += d[i].n_out;
    }
    scratch & sc = scratch_get();
    if (sc.p.xq == nullptr) {
        return false;
    }
    packed_args<T> args{};
    for (int i = 0; i < T; ++i) {
        args.t[i] = d[i];
    }
    const unsigned tag = next_tag();
    const int grid = (total + NG_WARPS - 1) / NG_WARPS;
    norm_gemm_packed_kernel<T><<<grid, NG_THREADS, smem_bytes(n_in), st>>>(args, total, x, r, wn, yn, sc.p, tag, n_in, eps);
    return true;
}

inline bool norm_gemm_q8(const float * x, const float * r, const float * wn, float * yn, int n_in,
                         const gdpmix::GdpMixDesc * desc, int n_desc, int row_slots,
                         cudaStream_t st = nullptr, float eps = ELEM_EPS) {
    if (!ok_shape(n_in) || x == nullptr || r == nullptr || wn == nullptr || desc == nullptr || n_desc <= 0) {
        return false;
    }
    scratch & sc = scratch_get();
    if (sc.p.xq == nullptr) {
        return false;
    }
    const unsigned tag = next_tag();
    const int grid = (row_slots + NG_WARPS - 1) / NG_WARPS;
    norm_gemm_q8_kernel<<<grid, NG_THREADS, smem_bytes(n_in), st>>>(desc, n_desc, row_slots, x, r, wn, yn, sc.p, tag, n_in, eps);
    return true;
}

}  // namespace ng
}  // namespace fnx
