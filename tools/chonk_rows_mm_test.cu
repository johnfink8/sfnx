// Bit-exactness and speed of the tiled rows matmuls (src/chonk_rows_mm.cuh) against the one-warp-per-row kernels
// they replaced, on the real GGUF slices the batched prompt pass runs.
//
//   bin/chonk_rows_mm_test [model.gguf]
//
// For every slice the prefill path dispatches -- the GDN layer's ten 34-byte Q8_0 projections, the packed Q8_0
// (32+4) slices of the dense FFN, the shared expert, the latent pair and the attention projections, and the two
// packed slices the f32-activation fallback takes -- each T in {1, 2, 16, 32, 64} is run through both kernels on the
// same quantized activation and the outputs are compared with memcmp (every f32 bit pattern). Then both are timed
// (interleaved, min of N rounds) and the table prints ms, the activation bytes read, and the speedup.
//
// The reference kernels are the ones committed at b9a296c, verbatim (namespace ref).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_35B
#define FNX_35B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif

#include "../src/chonk_rows.cuh"
#include "../src/gguf.hpp"

namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- the kernels this replaces, verbatim from b9a296c ------------------------------------------

namespace ref {

using fnx::q8_0_block;
using fnx::q8_1_block;
using fnx::q8_pack_view;
using fnx::q8_0_scale_kb;
using fnx::q8p_dp4a8;

constexpr int kRowsWarps = 4;

constexpr int rows_step(int left) {
    return left >= 64 ? 64 : left >= 32 ? 32 : left >= 16 ? 16 : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
}

template <int T>
__global__ __launch_bounds__(32 * kRowsWarps) void rows_q8_mm_kernel(const q8_0_block * __restrict__ w,
                                                                    const q8_1_block * __restrict__ xq,
                                                                    float * __restrict__ y, int n_out, int n_in,
                                                                    int ystride) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsWarps + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / fnx::Q8_0_QK;
    const uint8_t * row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const uint16_t * wh = (const uint16_t *) (const void *) (row_w + (size_t) kb * sizeof(q8_0_block) + 2);
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
        }
        const float dw = q8_0_scale_kb(row_w, kb);
        const q8_1_block * xb = xq + kb;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint32_t * xw = (const uint32_t *) (const void *) xb->qs;
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                isum = __dp4a((int) wq[k], (int) __ldg(xw + k), isum);
            }
            acc[t] = fmaf((float) isum, dw * xb->d, acc[t]);
            xb += nb;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            y[(size_t) t * ystride + row] = a;
        }
    }
}

inline void rows_q8_mm(const q8_0_block * w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                       int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % fnx::Q8_0_QK) != 0) return;
    const size_t nb = (size_t) (n_in / fnx::Q8_0_QK);
    const int grid = (n_out + kRowsWarps - 1) / kRowsWarps;
    for (int t0 = 0; t0 < n_rows;) {
        const int rows = rows_step(n_rows - t0);
        const q8_1_block * xr = xq + (size_t) t0 * nb;
        float * yr = y + (size_t) t0 * ystride;
        switch (rows) {
            case 64: rows_q8_mm_kernel<64><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 32: rows_q8_mm_kernel<32><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 16: rows_q8_mm_kernel<16><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 8: rows_q8_mm_kernel<8><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 4: rows_q8_mm_kernel<4><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            case 2: rows_q8_mm_kernel<2><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
            default: rows_q8_mm_kernel<1><<<grid, 32 * kRowsWarps, 0, stream>>>(w, xr, yr, n_out, n_in, ystride); break;
        }
        t0 += rows;
    }
}

template <int T>
__global__ __launch_bounds__(32 * kRowsWarps) void rows_q8p_mm_kernel(const int8_t * __restrict__ wq,
                                                                     const float * __restrict__ wd,
                                                                     const q8_1_block * __restrict__ xq,
                                                                     float * __restrict__ y, int n_out, int n_in,
                                                                     int ystride) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsWarps + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / fnx::Q8P_QK;
    const int8_t * rq = wq + (size_t) row * nb * fnx::Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * fnx::Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * fnx::Q8P_QK + 16);
        const float dw = rd[kb];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const q8_1_block * xb = xq + (size_t) t * nb + kb;
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xb->qs);
            const uint4 xa = make_uint4(xw[0], xw[1], xw[2], xw[3]);
            const uint4 xc = make_uint4(xw[4], xw[5], xw[6], xw[7]);
            const int isum = q8p_dp4a8(wa, wb, xa, xc);
            acc[t] = fmaf((float) isum, dw * xb->d, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            y[(size_t) t * ystride + row] = a;
        }
    }
}

inline void rows_q8p_mm(const q8_pack_view & w, const q8_1_block * xq, float * y, int n_out, int n_in, int n_rows,
                        int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % fnx::Q8P_QK) != 0) return;
    const size_t nb = (size_t) (n_in / fnx::Q8P_QK);
    const int grid = (n_out + kRowsWarps - 1) / kRowsWarps;
    for (int t0 = 0; t0 < n_rows;) {
        const int rows = rows_step(n_rows - t0);
        const q8_1_block * xr = xq + (size_t) t0 * nb;
        float * yr = y + (size_t) t0 * ystride;
        switch (rows) {
            case 64: rows_q8p_mm_kernel<64><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 32: rows_q8p_mm_kernel<32><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 16: rows_q8p_mm_kernel<16><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 8: rows_q8p_mm_kernel<8><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 4: rows_q8p_mm_kernel<4><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            case 2: rows_q8p_mm_kernel<2><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
            default: rows_q8p_mm_kernel<1><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, yr, n_out, n_in, ystride); break;
        }
        t0 += rows;
    }
}

template <int T>
__global__ __launch_bounds__(32 * kRowsWarps) void rows_q8p_f32_mm_kernel(const int8_t * __restrict__ wq,
                                                                          const float * __restrict__ wd,
                                                                          const float * __restrict__ x, int xstride,
                                                                          float * __restrict__ y, int n_out,
                                                                          int n_in, int ystride) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsWarps + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / fnx::Q8P_QK;
    const int8_t * rq = wq + (size_t) row * nb * fnx::Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * fnx::Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * fnx::Q8P_QK + 16);
        const int8_t * qa = reinterpret_cast<const int8_t *>(&wa);
        const int8_t * qb = reinterpret_cast<const int8_t *>(&wb);
        float wf[32];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            wf[j] = (float) qa[j];
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            wf[16 + j] = (float) qb[j];
        }
        const float dw = rd[kb];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xb = x + (size_t) t * xstride + (size_t) kb * fnx::Q8P_QK;
            const float4 * v4 = reinterpret_cast<const float4 *>(xb);
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 q = __ldg(v4 + c);
                const float * qf = reinterpret_cast<const float *>(&q);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s = fmaf(wf[4 * c + j], qf[j], s);
                }
            }
            acc[t] = fmaf(s, dw, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            y[(size_t) t * ystride + row] = a;
        }
    }
}

inline void rows_q8p_f32_mm(const q8_pack_view & w, const float * x, int xstride, float * y, int n_out, int n_in,
                            int n_rows, int ystride, cudaStream_t stream = nullptr) {
    if (n_out <= 0 || n_in <= 0 || n_rows <= 0 || (n_in % fnx::Q8P_QK) != 0) return;
    const int grid = (n_out + kRowsWarps - 1) / kRowsWarps;
    for (int t0 = 0; t0 < n_rows;) {
        const int rows = rows_step(n_rows - t0);
        const float * xr = x + (size_t) t0 * xstride;
        float * yr = y + (size_t) t0 * ystride;
        switch (rows) {
            case 64: rows_q8p_f32_mm_kernel<64><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride); break;
            case 32: rows_q8p_f32_mm_kernel<32><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride); break;
            case 16: rows_q8p_f32_mm_kernel<16><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride); break;
            case 8: rows_q8p_f32_mm_kernel<8><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride); break;
            case 4: rows_q8p_f32_mm_kernel<4><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride); break;
            case 2: rows_q8p_f32_mm_kernel<2><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride); break;
            default: rows_q8p_f32_mm_kernel<1><<<grid, 32 * kRowsWarps, 0, stream>>>(w.qs, w.d, xr, xstride, yr, n_out, n_in, ystride); break;
        }
        t0 += rows;
    }
}

}  // namespace ref

// ---- harness ----------------------------------------------------------------------------------

enum layout { L_Q8_0, L_PACK, L_F32 };

struct slice {
    const char * name;
    int n_out, n_in;
    layout lay;
    bool gdn;   // part of the GDN layer's ten-projection set
};

double ms_of(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
    return (double) ms;
}

struct bench {
    cudaEvent_t e0, e1;
    bench() {
        ck(cudaEventCreate(&e0), "ev");
        ck(cudaEventCreate(&e1), "ev");
    }
    template <class F>
    double run(F f, int reps) {
        f();
        ck(cudaDeviceSynchronize(), "sync");
        double best = 1e30;
        for (int r = 0; r < reps; ++r) {
            ck(cudaEventRecord(e0), "rec");
            f();
            ck(cudaEventRecord(e1), "rec");
            ck(cudaEventSynchronize(e1), "sync");
            best = std::min(best, ms_of(e0, e1));
        }
        return best;
    }
};

std::vector<uint8_t> read_tensor(const fnx::Gguf & g, const char * name) {
    const fnx::Tensor & t = g.t(name);
    return std::vector<uint8_t>(t.data, t.data + t.nbytes);
}

void fill_act(std::vector<float> & x, std::mt19937_64 & rng) {
    std::normal_distribution<float> nd(0.0f, 0.9f);
    for (auto & v : x) v = nd(rng);
}

struct totals {
    double old_ms = 0, new_ms = 0;
};

totals run_slice(const fnx::Gguf & g, const slice & s, int T, int reps, bool verbose) {
    const int nb = s.n_in / 32;
    std::mt19937_64 rng(0x9E3779B97F4A7C15ull ^ (uint64_t) s.n_out ^ ((uint64_t) s.n_in << 20) ^ (uint64_t) T);

    // host weights
    std::vector<uint8_t> raw = read_tensor(g, s.name);
    std::vector<uint8_t> packed;
    if (s.lay != L_Q8_0) {
        packed.resize(fnx::q8_pack_bytes((int64_t) s.n_out * nb));
        fnx::q8_pack_host((const fnx::q8_0_block *) raw.data(),
                          fnx::q8_pack_carve(packed.data(), (int64_t) s.n_out * nb), (int64_t) s.n_out * nb);
    }

    // activations: the q8_1 rows a chunk quantizes, and their f32 source
    std::vector<float> xf((size_t) T * s.n_in);
    fill_act(xf, rng);
    std::vector<fnx::q8_1_block> xq((size_t) T * nb);
    std::vector<float> xqd((size_t) T * nb);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            float m = 0.0f;
            for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(xf[(size_t) t * s.n_in + b * 32 + i]));
            const float d = m / 127.0f;
            fnx::q8_1_block & o = xq[(size_t) t * nb + b];
            o.d = d == 0.0f ? 1.0f : d;
            const float inv = d == 0.0f ? 0.0f : 1.0f / d;
            for (int i = 0; i < 32; ++i) {
                int q = (int) lrintf(xf[(size_t) t * s.n_in + b * 32 + i] * inv);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                o.qs[i] = (int8_t) q;
            }
        }
    }

    // device buffers
    void *dw = nullptr, *dxq = nullptr, *dxf = nullptr;
    void *dy0 = nullptr, *dy1 = nullptr;
    ck(cudaMalloc(&dw, packed.empty() ? raw.size() : packed.size()), "w");
    ck(cudaMemcpy(dw, packed.empty() ? raw.data() : packed.data(), packed.empty() ? raw.size() : packed.size(),
                  cudaMemcpyHostToDevice), "w up");
    ck(cudaMalloc(&dxq, xq.size() * sizeof(fnx::q8_1_block)), "xq");
    ck(cudaMemcpy(dxq, xq.data(), xq.size() * sizeof(fnx::q8_1_block), cudaMemcpyHostToDevice), "xq up");
    ck(cudaMalloc(&dxf, xf.size() * sizeof(float)), "xf");
    ck(cudaMemcpy(dxf, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice), "xf up");
    const size_t ybytes = (size_t) T * s.n_out * sizeof(float);
    ck(cudaMalloc(&dy0, ybytes), "y0");
    ck(cudaMalloc(&dy1, ybytes), "y1");
    ck(cudaMemset(dy0, 0xA5, ybytes), "y0");
    ck(cudaMemset(dy1, 0x5A, ybytes), "y1");

    const int64_t nblocks = (int64_t) s.n_out * nb;
    const fnx::q8_pack_view pv = fnx::q8_pack_carve(dw, nblocks);
    const auto * w34 = (const fnx::q8_0_block *) dw;
    const auto * xq_d = (const fnx::q8_1_block *) dxq;
    const float * xf_d = (const float *) dxf;
    float * y0 = (float *) dy0, * y1 = (float *) dy1;

    auto old_run = [&]() {
        if (s.lay == L_Q8_0) {
            ref::rows_q8_mm(w34, xq_d, y0, s.n_out, s.n_in, T, s.n_out);
        } else if (s.lay == L_PACK) {
            ref::rows_q8p_mm(pv, xq_d, y0, s.n_out, s.n_in, T, s.n_out);
        } else {
            ref::rows_q8p_f32_mm(pv, xf_d, s.n_in, y0, s.n_out, s.n_in, T, s.n_out);
        }
    };
    auto new_run = [&]() {
        if (s.lay == L_Q8_0) {
            fnx::chonk::rows_q8_mm(w34, xq_d, y1, s.n_out, s.n_in, T, s.n_out);
        } else if (s.lay == L_PACK) {
            fnx::chonk::rows_q8p_mm(pv, xq_d, y1, s.n_out, s.n_in, T, s.n_out);
        } else {
            fnx::chonk::rows_q8p_f32_mm(pv, xf_d, s.n_in, y1, s.n_out, s.n_in, T, s.n_out);
        }
    };

    old_run();
    new_run();
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> h0((size_t) T * s.n_out), h1((size_t) T * s.n_out);
    ck(cudaMemcpy(h0.data(), dy0, ybytes, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(h1.data(), dy1, ybytes, cudaMemcpyDeviceToHost), "d2h");
    bool exact = std::memcmp(h0.data(), h1.data(), ybytes) == 0;
    double maxd = 0.0;
    size_t nd = 0;
    for (size_t i = 0; i < h0.size(); ++i) {
        if (std::memcmp(&h0[i], &h1[i], 4) != 0) {
            ++nd;
            maxd = std::max(maxd, (double) std::fabs(h0[i] - h1[i]));
        }
    }

    bench bn;
    const double t_old = bn.run(old_run, reps);
    const double t_new = bn.run(new_run, reps);

    const double blk = s.lay == L_Q8_0 ? 34.0 / 32.0 : 36.0 / 32.0;
    const double wbytes = (double) s.n_out * s.n_in * blk;
    const double act_old = (double) s.n_out * T * s.n_in * (s.lay == L_F32 ? 4.0 : 36.0 / 32.0);
    const double tiles_new = s.lay == L_F32 ? (double) fnx::chonk::kF32Out : (double) fnx::chonk::kTileOut;
    const double act_new = std::ceil((double) s.n_out / tiles_new) * T * s.n_in * (s.lay == L_F32 ? 4.0 : 36.0 / 32.0);

    if (verbose) {
        std::printf("  %-26s %5dx%-5d %-6s T=%-2d  old %8.3f ms (act %6.1f MB)  new %8.3f ms (act %5.1f MB)  "
                    "%5.2fx  %s",
                    s.name, s.n_out, s.n_in,
                    s.lay == L_Q8_0 ? "Q8_0" : s.lay == L_PACK ? "packed" : "f32", T, t_old, act_old / 1e6, t_new,
                    act_new / 1e6, t_old / t_new, exact ? "exact" : "DIFF");
        if (!exact) std::printf("  (%zu elems, max|d| %.3e)", nd, maxd);
        std::printf("\n");
    }
    if (!exact) {
        ++g_fail;
        std::printf("FAIL: %s %dx%d T=%d: %zu of %zu elements differ, max|d| %.3e\n", s.name, s.n_out, s.n_in, T, nd,
                    h0.size(), maxd);
    }
    cudaFree(dw);
    cudaFree(dxq);
    cudaFree(dxf);
    cudaFree(dy0);
    cudaFree(dy1);
    totals tt;
    tt.old_ms = t_old;
    tt.new_ms = t_new;
    return tt;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string model = argc > 1 ? argv[1]
                                       : "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-"
                                         "00001-of-00002.gguf";
    const int reps = argc > 2 ? std::atoi(argv[2]) : 9;
    fnx::Gguf g(model);

    const slice slices[] = {
            // the GDN layer's ten projections (34-byte Q8_0)
            {"blk.0.attn_q.weight", 3072, 3072, L_Q8_0, true},
            {"blk.0.attn_k.weight", 9216, 3072, L_Q8_0, true},
            {"blk.0.attn_v.weight", 4608, 3072, L_Q8_0, true},
            {"blk.0.attn_gate.weight", 1536, 3072, L_Q8_0, false},
            {"blk.0.ssm_alpha.weight", 24, 3072, L_Q8_0, false},
            {"blk.0.ssm_beta.weight", 72, 3072, L_Q8_0, false},
            {"blk.0.attn_output.weight", 3072, 1536, L_Q8_0, true},
            // the packed Q8_0 slices the prefill runs with a q8_1 activation
            {"blk.0.ffn_up.weight", 12288, 3072, L_PACK, false},
            {"blk.3.ffn_up_shexp.weight", 4096, 3072, L_PACK, false},
            {"blk.3.ffn_latent_down.weight", 768, 3072, L_PACK, false},
            {"blk.3.ffn_latent_up.weight", 3072, 768, L_PACK, false},
            {"blk.3.attn_q.weight", 4096, 3072, L_PACK, false},
            {"blk.3.attn_output.weight", 3072, 4096, L_PACK, false},
            // the f32-activation fallback
            {"blk.0.ffn_down.weight", 3072, 12288, L_F32, false},
            {"blk.3.ffn_down_shexp.weight", 3072, 4096, L_F32, false},
    };

    const int ts[] = {1, 2, 16, 32, 64};
    for (int T : ts) {
        std::printf("T=%d\n", T);
        for (const slice & s : slices) run_slice(g, s, T, reps, true);
    }

    // the GDN set at T=64: the ten projections a layer runs
    std::printf("\nGDN layer set at T=64 (attn_q + 3x attn_k + 3x attn_v + attn_gate + ssm_alpha + ssm_beta + "
                "attn_output):\n");
    const struct {
        const char * name;
        int segs;
        int n_out, n_in;
    } gdn[] = {{"blk.0.attn_q.weight", 1, 3072, 3072},   {"blk.0.attn_k.weight", 3, 3072, 3072},
               {"blk.0.attn_v.weight", 3, 1536, 3072},   {"blk.0.attn_gate.weight", 1, 1536, 3072},
               {"blk.0.ssm_alpha.weight", 1, 24, 3072},  {"blk.0.ssm_beta.weight", 1, 72, 3072},
               {"blk.0.attn_output.weight", 1, 3072, 1536}};
    totals sum;
    for (const auto & e : gdn) {
        const slice s{e.name, e.n_out, e.n_in, L_Q8_0, true};
        totals t = run_slice(g, s, 64, reps, true);
        sum.old_ms += t.old_ms * e.segs;
        sum.new_ms += t.new_ms * e.segs;
    }
    std::printf("  GDN total: old %.3f ms -> new %.3f ms  (%.2fx)\n", sum.old_ms, sum.new_ms, sum.old_ms / sum.new_ms);

    std::printf("\n%s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
