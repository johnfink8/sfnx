// Ablation profiler for the GDN Q8 projection tile (src/chonk_gdp_proj_mma.cuh), f16-staged path.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "chonk_gdp_proj_mma.cuh"
#include "chonk_rows.cuh"
#include "gguf.hpp"

namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

using fnx::q8_0_block;
using fnx::q8_1_block;
using namespace fnx::gdpproj;

#define CUDA_TRY(x)                                                                              \
    do {                                                                                         \
        const cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorName(err_));       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr int N = 3072;

__device__ __forceinline__ void hmma_nop(float (&d)[8]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]));
}

// MODE bits: 1 skip w16 ldg+sts, 2 skip x ldg+put, 4 skip both barriers, 8 hmma->nop,
// 16 flush->one add, 32 skip all staging
template <int MODE>
__device__ __forceinline__ void blk_mode(PjSmem & sm, int blk, int warp_row0, int warp_tok0, const __half * arow,
                                         const __half * bcol, float (&acc)[2][2][8], float (&tmp)[2][2][8], int q,
                                         int r0, int cb, int sw4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kk = blk * 32 + i * 8;
        uint4 a[2], b[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) a[r] = *reinterpret_cast<const uint4 *>(arow + r * 8 * kPjLD + kk);
#pragma unroll
        for (int t = 0; t < 2; ++t) b[t] = *reinterpret_cast<const uint4 *>(bcol + t * 8 * kPjLD + kk);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const bool first = i == 0 && kh == 0;
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 & A = a[r];
                    const uint4 & B = b[t];
                    if constexpr ((MODE & 8) != 0) {
                        hmma_nop(tmp[r][t]);
                    } else if (first) {
                        pj_hmma0(tmp[r][t], kh ? A.z : A.x, kh ? A.w : A.y, kh ? B.z : B.x, kh ? B.w : B.y);
                    } else {
                        pj_hmma(tmp[r][t], kh ? A.z : A.x, kh ? A.w : A.y, kh ? B.z : B.x, kh ? B.w : B.y);
                    }
                }
        }
    }
    if constexpr ((MODE & 16) != 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[r][t][j] += tmp[r][t][j];
    } else {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int rbase = (q >> 1) * 16 + r * 8 + r0;
            const float w0 = sm.wd[(warp_row0 + rbase) * kPjNB + blk];
            const float w2 = sm.wd[(warp_row0 + rbase + 2) * kPjNB + blk];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int cbase = (q & 1) * 16 + t * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int x = cb + (j & 1) + ((j >> 2) & 1) * 4;
                    const float wd = ((j >> 1) & 1) ? w2 : w0;
                    const float dx = sm.xd[(warp_tok0 + cbase + (x ^ sw4)) * kPjNB + blk];
                    acc[r][t][j] = fmaf(tmp[r][t][j], wd * dx, acc[r][t][j]);
                }
            }
        }
    }
}

template <int MODE>
__global__ __launch_bounds__(kPjThreads, 1) void k_prof(GdpProjDescs desc, int n_desc,
                                                        const q8_1_block * __restrict__ xq, int n_in, int n_rows) {
    __shared__ PjSmem sm;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp % kPjRG, tg = warp / kPjRG;
    const int nb = n_in / 32;
    int n_rt = 0;
    for (int i = 0; i < n_desc; ++i) n_rt += (desc.d[i].n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (n_rows + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr;
    const int slot = (int) blockIdx.x, sup = (int) blockIdx.y;
    const int rt = (sup % nsx) * sr + slot % sr;
    const int tt = (sup / nsx) * st + slot / sr;
    if (rt >= n_rt || tt >= n_tt) return;
    int di = 0, base = 0;
    for (; di < n_desc; ++di) {
        const int n = (desc.d[di].n_out + kPjRows - 1) / kPjRows;
        if (rt < base + n) break;
        base += n;
    }
    const GdpProjDesc e = desc.d[di];
    const int n_out = e.n_out, ystride = e.ystride;
    const int t0 = tt * kPjTok, row0 = (rt - base) * kPjRows;
    const int nt = min(kPjTok, n_rows - t0);
    const int q = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4;
    const int cb = lane & 2;
    const int sw4 = (q & 1) << 2;
    const int warp_row0 = rg * 32, warp_tok0 = tg * 32;
    const __half * const arow = sm.w + (warp_row0 + (q >> 1) * 16 + rl) * kPjLD;
    const __half * const bcol = sm.x + (warp_tok0 + (q & 1) * 16 + (rl ^ sw4)) * kPjLD;

    for (int e = tid; e < (kPjTok - nt) * (kPjLD / 8); e += kPjThreads) {
        const int t = nt + e / (kPjLD / 8), o = (e % (kPjLD / 8)) * 8;
        *reinterpret_cast<uint4 *>(sm.x + t * kPjLD + o) = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int t = nt + tid; t < kPjTok; t += kPjThreads) {
        sm.xd[t * kPjNB + 0] = 0.0f;
        sm.xd[t * kPjNB + 1] = 0.0f;
    }
    if constexpr ((MODE & 32) == 0) {
        // initialise smem so compute has defined data
    }

    float acc[2][2][8], tmp[2][2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[r][t][j] = 0.0f;
                tmp[r][t][j] = 0.0f;
            }

    for (int kb0 = 0; kb0 < nb; kb0 += kPjNB) {
        if constexpr ((MODE & 4) == 0) __syncthreads();
        PjWords tx;
        if constexpr ((MODE & 32) == 0) {
            if constexpr ((MODE & 1) == 0) {
                pj_stage_w16(sm, e.w16, e.d, n_in, nb, row0, n_out, kb0, tid);
            }
            if constexpr ((MODE & 2) == 0) {
                pj_load_x(tx, xq, nb, t0, nt, kb0, tid);
                pj_put_x(sm, tx, tid);
            }
        }
        if constexpr ((MODE & 4) == 0) __syncthreads();
#pragma unroll
        for (int b = 0; b < kPjNB; ++b)
            blk_mode<MODE>(sm, b, warp_row0, warp_tok0, arow, bcol, acc, tmp, q, r0, cb, sw4);
    }

    const int yrow = row0 + warp_row0 + (q >> 1) * 16 + r0;
    const int ycol = t0 + warp_tok0 + (q & 1) * 16 + cb;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = yrow + r * 8 + ((j >> 1) & 1) * 2;
                const int col = ycol + t * 8 + (((j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                if (row < n_out && col < n_rows) e.y[(size_t) col * ystride + row] = acc[r][t][j];
            }
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    double us(const std::function<void()> &f, int iters) {
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return (double) ms * 1000.0 / iters;
    }
};

const char *kGguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
const char *kNames[6] = {"blk.10.attn_q.weight", "blk.10.attn_k.weight", "blk.10.attn_v.weight",
                         "blk.10.attn_gate.weight", "blk.10.ssm_alpha.weight", "blk.10.ssm_beta.weight"};
const int kRows[6] = {3072, 9216, 4608, 1536, 24, 72};

template <int MODE>
double run_mode(const GdpProjDescs &pack, const q8_1_block *xq, int T,
                const std::vector<fnx::gdpproj::GdpProjDesc> &dd) {
    int n_rt = 0;
    for (int i = 0; i < 10; ++i) n_rt += (dd[i].n_out + kPjRows - 1) / kPjRows;
    const int n_tt = (T + kPjTok - 1) / kPjTok;
    const int sr = n_rt < kPjSR ? n_rt : kPjSR, st = n_tt < kPjST ? n_tt : kPjST;
    const int nsx = (n_rt + sr - 1) / sr, nsy = (n_tt + st - 1) / st;
    const dim3 grid((unsigned) (sr * st), (unsigned) (nsx * nsy));
    Timer tm;
    double best = 1e30;
    for (int w = 0; w < 8; ++w) {
        const int iters = (MODE == 0) ? 4 : 4;
        best = std::min(best, tm.us([&] { k_prof<MODE><<<grid, kPjThreads>>>(pack, 10, xq, N, T); }, iters));
    }
    return best;
}

int main(int argc, char** argv) {
    fnx::Gguf gg(kGguf);
    fnx::chonk::rows_launches = 0;
    // load card 1 slice like chonk_gdp_proj_test
    struct P {
        const uint8_t *hw;
        uint8_t *dw;
        int n_out, ybuf, ycol, ystride;
    };
    std::vector<P> proj;
    uint8_t *host[6] = {}, *dev[6] = {};
    for (int t = 0; t < 6; ++t) {
        const fnx::Tensor &tt = gg.t(kNames[t]);
        host[t] = (uint8_t *) tt.data;
        uint8_t *raw = nullptr;
        CUDA_TRY(cudaMalloc((void **) &raw, tt.nbytes + 4));
        dev[t] = raw + 2;
        CUDA_TRY(cudaMemcpy(dev[t], tt.data, tt.nbytes, cudaMemcpyHostToDevice));
    }
    const int kb = N / 32 * 34, ng = 12, g0 = 12;
    const int segk = kRows[1] / 3, segv = kRows[2] / 3;
    const int ld = ng * 704, kb_ = ng * 128, vb_ = kb_ + 3 * ng * 128;
    const int ybuf10[10] = {0, 0, 0, 0, 0, 0, 0, 1, 2, 3};
    const int ystr10[4] = {ld, 768, 24, 72};
    auto add = [&](int t, int row, int n_out, int col) {
        P p;
        p.hw = host[t] + (size_t) row * kb;
        p.dw = dev[t] + (size_t) row * kb;
        p.n_out = n_out;
        p.ybuf = ybuf10[proj.size()];
        p.ycol = col;
        p.ystride = ystr10[p.ybuf];
        proj.push_back(p);
    };
    add(0, g0 * 128, ng * 128, 0);
    for (int s = 0; s < 3; ++s) add(1, s * segk + g0 * 128, ng * 128, kb_ + s * ng * 128);
    for (int s = 0; s < 3; ++s) add(2, s * segv + g0 * 64, ng * 64, vb_ + s * ng * 64);
    add(3, g0 * 64, ng * 64, 0);
    add(4, 0, kRows[4], 0);
    add(5, 0, kRows[5], 0);

    const int maxT = 4096, nb = N / 32;
    std::vector<float> x((size_t) maxT * N);
    for (int t = 0; t < maxT; ++t)
        for (int i = 0; i < N; ++i) {
            const double ph = (double) t * 0.017 + (double) i;
            x[(size_t) t * N + i] = (float) (std::sin(ph * 0.7213) + 0.5 * std::sin(ph * 0.1131));
        }
    float *xd = nullptr;
    q8_1_block *xq = nullptr;
    CUDA_TRY(cudaMalloc((void **) &xd, x.size() * sizeof(float)));
    CUDA_TRY(cudaMalloc((void **) &xq, (size_t) maxT * nb * sizeof(q8_1_block)));
    CUDA_TRY(cudaMemcpy(xd, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    fnx::chonk::rows_q8_quant(xd, N, xq, N, maxT, nullptr);

    size_t vtot = 0, dtot = 0;
    for (auto &p : proj) {
        vtot += fnx::projf16::value_bytes(p.n_out, N);
        dtot += fnx::projf16::scale_bytes(p.n_out, N);
    }
    __half *arena = nullptr;
    float *scale = nullptr;
    CUDA_TRY(cudaMalloc((void **) &arena, vtot));
    CUDA_TRY(cudaMalloc((void **) &scale, dtot));
    __half *fd[10];
    float *fs[10];
    fnx::projf16::SliceJob jobs[10];
    size_t vo = 0, so = 0;
    for (int i = 0; i < 10; ++i) {
        fd[i] = (__half *) ((uint8_t *) arena + vo);
        vo += fnx::projf16::value_bytes(proj[i].n_out, N);
        fs[i] = (float *) ((uint8_t *) scale + so);
        so += fnx::projf16::scale_bytes(proj[i].n_out, N);
        jobs[i] = {proj[i].dw, fd[i], fs[i], proj[i].n_out, N, false};
        fnx::projf16::add(proj[i].dw, fd[i], fs[i], proj[i].n_out, N);
    }
    fnx::projf16::convert_slices(jobs, 10, nullptr);
    CUDA_TRY(cudaDeviceSynchronize());

    float *y[4];
    const int yw[4] = {12 * 704, 768, 24, 72};
    for (int b = 0; b < 4; ++b) CUDA_TRY(cudaMalloc((void **) &y[b], (size_t) maxT * yw[b] * sizeof(float)));

    std::vector<fnx::gdpproj::GdpProjDesc> dd(10);
    GdpProjDescs pack;
    for (int i = 0; i < 10; ++i) {
        dd[i] = {(const q8_0_block *) proj[i].dw, y[proj[i].ybuf] + proj[i].ycol, proj[i].n_out, proj[i].ystride,
                 fd[i], fs[i]};
        pack.d[i] = dd[i];
    }
    if (argc > 1 && std::string(argv[1]) == "one") {
        k_prof<0><<<dim3(64, 80), kPjThreads>>>(pack, 10, xq, N, 4096);
        CUDA_TRY(cudaDeviceSynchronize());
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "occ1") {
        // force 1 CTA/SM: request 60KB dynamic smem (opt-in) -> 29+60 > 48KB and > 96/2
        auto setattr = [](auto fn) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536); };
        setattr(k_prof<0>); setattr(k_prof<32>); setattr(k_prof<32+4>);
        const dim3 grid(64, 80);
        Timer tm;
        for (int T : {1024, 4096}) {
            const double flop = 2.0 * T * 9312.0 * N;
#define RUN(fn, nm)                                                                              \
            do {                                                                                 \
                double best = 1e30;                                                              \
                for (int w = 0; w < 8; ++w)                                                      \
                    best = std::min(best, tm.us([&] { fn<<<grid, kPjThreads, 60000>>>(pack, 10, xq, N, T); }, 4)); \
                std::printf("  occ1 T=%4d %-22s %8.1f us %5.1f TFLOPS\n", T, nm, best, flop / (best * 1e6)); \
            } while (0)
            RUN(k_prof<0>, "full");
            RUN(k_prof<32>, "no staging");
            RUN(k_prof<32+4>, "compute+flush only");
        }
        return 0;
    }
    const double flop4096 = 2.0 * 4096.0 * 9312 * N;
    std::printf("ablation: us and TFLOPS(4096) for the 10 GDN projections (f16 arena), T=1024/4096\n");
    for (int T : {1024, 4096}) {
        const double flop = 2.0 * T * 9312.0 * N;
        auto pr = [&](const char *name, double us) {
            std::printf("  T=%4d %-22s %8.1f us  %5.1f TFLOPS\n", T, name, us, flop / (us * 1e6));
        };
        pr("full", run_mode<0>(pack, xq, T, dd));
        pr("no w16 ldg+sts", run_mode<1>(pack, xq, T, dd));
        pr("no x ldg+put", run_mode<2>(pack, xq, T, dd));
        pr("no barriers", run_mode<4>(pack, xq, T, dd));
        pr("no hmma", run_mode<8>(pack, xq, T, dd));
        pr("no flush (add C)", run_mode<16>(pack, xq, T, dd));
        pr("no staging", run_mode<32>(pack, xq, T, dd));
        pr("compute+flush only", run_mode<32 + 4>(pack, xq, T, dd));
        pr("compute only", run_mode<32 + 16>(pack, xq, T, dd));
        pr("staging only", run_mode<8 + 16>(pack, xq, T, dd));
    }
    return 0;
}
