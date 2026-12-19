// Exactness and cost of the GDN layer's ten projections on the tensor cores (src/chonk_gdp_proj_mma.cuh) against the
// dp4a tile the batched pass runs today (src/chonk_rows_mm.cuh's rows_q8_mm, which is q8_0_matvec_dp4a_kernel's own
// row loop) and against a host fp64 dot of the same q8 values, on blk.10's real Q8_0 weights in the plan's card slice
// (12 of the model's 24 groups, so 9312 rows of 3072: wq 1536, three wk segments 1536, three wv 768, wg 768, ssm_alpha
// 24, ssm_beta 72) at T = 64, 1024 and 4096 activation rows.
//
// The rows are placed 2 bytes into their device buffers (the arena's alignment: the loader packs tensors back to back),
// and the outputs use the chunk pass's layout: one ld-wide row for wq, the three wk segments and the three wv segments at
// their column offsets, wg into a 768 latent, ssm_alpha into 24 and ssm_beta into 72 -- so both the row offsets and the
// strides are exercised. The tile runs all ten as one descriptor set (one launch), the dp4a reference as ten calls.
//
// What it prints: for every projection, the max |diff| of the tile against the dp4a chain over all T rows and how many
// elements differ at all; the max |diff| of both against fp64 on a sample of (row, token) pairs, absolute and as a
// fraction of the row's L1; and the ten projections' microseconds and TFLOPS for both paths (min of interleaved
// windows, the two paths alternating inside a window so a co-tenant's drift hits both).
//
//   build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//            -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src \
//            tools/chonk_gdp_proj_test.cu src/gguf.cpp -o /tmp/chonk_gdp_proj_test
//   run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_gdp_proj_test [model.gguf] [--reps N]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "chonk_gdp_proj_mma.cuh"
#include "chonk_rows.cuh"
#include "gguf.hpp"

// chonk_rows_mm.cuh counts its launches in a symbol chonk_rows.cu defines.
namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

namespace {

using fnx::q8_0_block;
using fnx::q8_1_block;

int g_fail = 0;

#define CUDA_TRY(x)                                                                              \
    do {                                                                                         \
        const cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorName(err_));       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

const char* kDefaultGguf =
        "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

constexpr int N = 3072;

// blk.10's GDN projection tensors: the trunk's own rows on the host, one device copy each.
struct Real {
    const uint8_t* host[6] = {};
    uint8_t* dev[6] = {};
    int rows[6] = {};
};

void need_q8(const fnx::Gguf& gg, const char* name, int want_rows, const uint8_t** host, uint8_t** dev, int* rows) {
    const fnx::Tensor& t = gg.t(name);
    if (t.type != fnx::T_Q8_0) {
        std::fprintf(stderr, "%s: type %s, not Q8_0\n", name, fnx::type_name(t.type).c_str());
        std::exit(1);
    }
    if ((int) t.ne[0] != N || (int) t.nrows() != want_rows) {
        std::fprintf(stderr, "%s: %dx%lld, expected %dx%d\n", name, (int) t.ne[0], (long long) t.nrows(), N,
                     want_rows);
        std::exit(1);
    }
    *host = t.data;
    *rows = want_rows;
    // 2 bytes in: the forward's arena packs tensors back to back, so a Q8_0 slice is only 2-byte aligned there
    uint8_t* raw = nullptr;
    CUDA_TRY(cudaMalloc((void**) &raw, t.nbytes + 4));
    *dev = raw + 2;
    CUDA_TRY(cudaMemcpy(*dev, t.data, t.nbytes, cudaMemcpyHostToDevice));
}

Real load_real(const fnx::Gguf& gg) {
    Real r;
    need_q8(gg, "blk.10.attn_q.weight", 3072, &r.host[0], &r.dev[0], &r.rows[0]);
    need_q8(gg, "blk.10.attn_k.weight", 9216, &r.host[1], &r.dev[1], &r.rows[1]);
    need_q8(gg, "blk.10.attn_v.weight", 4608, &r.host[2], &r.dev[2], &r.rows[2]);
    need_q8(gg, "blk.10.attn_gate.weight", 1536, &r.host[3], &r.dev[3], &r.rows[3]);
    need_q8(gg, "blk.10.ssm_alpha.weight", 24, &r.host[4], &r.dev[4], &r.rows[4]);
    need_q8(gg, "blk.10.ssm_beta.weight", 72, &r.host[5], &r.dev[5], &r.rows[5]);
    return r;
}

// One projection of the layer: the plan's slice of a tensor (rows [hrow0, hrow0 + n_out)), its host and device row
// pointers, and the column offset and stride rows_gdp writes it at.
struct Proj {
    const char* name;
    const uint8_t* hw;   // host rows, Q8_0
    const uint8_t* dw;   // device rows
    int n_out;
    int ybuf;    // 0: the chunk row (wg's row3-wide buffer), 1: wg's latent, 2: alpha, 3: beta
    int ycol;    // the column offset inside that buffer's row
    int ystride; // floats between chunk rows
};

// A card's ten: the plan gives attn_q/k/v/gate 12 of 24 groups (contiguous row ranges; k and v in three step segments)
// and ssm_alpha/ssm_beta whole to every card, exactly chonk_forward.cu's descriptors.
std::vector<Proj> card_projs(const Real& r, int g0, int ng) {
    const int kb = N / 32 * 34;   // a Q8_0 row's bytes
    const int seg_k = r.rows[1] / 3, seg_v = r.rows[2] / 3;
    std::vector<Proj> p;
    // the chunk pass's column layout: one ld-wide row for wq, the three wk segments, the three wv segments;
    // wg into a 768 latent, alpha into 24 and beta into 72
    const int ld = ng * 704, kb_ = ng * 128, vb_ = kb_ + 3 * ng * 128;
    const int ybuf[10] = {0, 0, 0, 0, 0, 0, 0, 1, 2, 3};
    auto add = [&](const char* nm, int t, int row, int n_out, int col) {
        Proj q;
        q.name = nm;
        q.hw = r.host[t] + (size_t) row * kb;
        q.dw = r.dev[t] + (size_t) row * kb;
        q.n_out = n_out;
        q.ybuf = ybuf[p.size()];
        q.ycol = col;
        q.ystride = q.ybuf == 0 ? ld : q.ybuf == 1 ? 768 : q.ybuf == 2 ? 24 : 72;
        p.push_back(q);
    };
    add("wq", 0, g0 * 128, ng * 128, 0);
    for (int s = 0; s < 3; ++s) {
        static const char* const nm[3] = {"wk0", "wk1", "wk2"};
        add(nm[s], 1, s * seg_k + g0 * 128, ng * 128, kb_ + s * ng * 128);
    }
    for (int s = 0; s < 3; ++s) {
        static const char* const nm[3] = {"wv0", "wv1", "wv2"};
        add(nm[s], 2, s * seg_v + g0 * 64, ng * 64, vb_ + s * ng * 64);
    }
    add("wg", 3, g0 * 64, ng * 64, 0);
    add("alpha", 4, 0, r.rows[4], 0);
    add("beta", 5, 0, r.rows[5], 0);
    if ((int) p.size() != 10) {
        std::fprintf(stderr, "built %zu projections\n", p.size());
        std::exit(1);
    }
    return p;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() {
        CUDA_TRY(cudaEventCreate(&a));
        CUDA_TRY(cudaEventCreate(&b));
    }
    ~Timer() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    double us(const std::function<void()>& f, int iters) {
        CUDA_TRY(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) f();
        CUDA_TRY(cudaEventRecord(b));
        CUDA_TRY(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_TRY(cudaEventElapsedTime(&ms, a, b));
        return (double) ms * 1000.0 / (double) iters;
    }
};

double half_to_double(uint16_t h) {
    const __half v = __ushort_as_half(h);
    return (double) __half2float(v);
}

// The exact dot of the q8 values that were staged: W[row][k] = qs_w * dw (dw the block's f16), x[t][k] = qs_x * dx,
// both in double.
void fp64_row(const uint8_t* wrow, const q8_1_block* xrow, int nb, double* out, double* l1) {
    double s = 0.0, a = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = wrow + (size_t) b * 34;
        const double dw = half_to_double((uint16_t) (p[0] | (p[1] << 8)));
        const int8_t* wq = (const int8_t*) (const void*) (p + 2);
        const double dx = (double) xrow[b].d;
        for (int j = 0; j < 32; ++j) {
            const double t = ((double) wq[j] * dw) * ((double) xrow[b].qs[j] * dx);
            s += t;
            a += std::fabs(t);
        }
    }
    *out = s;
    *l1 = a;
}

double tflops(int T, double ms) {
    const double rows = 9312.0;
    const double flop = 2.0 * (double) T * rows * (double) N;
    return flop / (ms * 1e9);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string path = kDefaultGguf;
    int reps_scale = 1;
    bool time_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--time") time_only = true;
        else if (a == "--reps" && i + 1 < argc) {
            reps_scale = std::max(1, std::atoi(argv[++i]));
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        } else {
            path = a;
        }
    }
    fnx::Gguf gg(path);
    const Real real = load_real(gg);
    // card 1's slice: 12 groups from 12, so no row offset is zero by accident
    const std::vector<Proj> proj = card_projs(real, 12, 12);
    int total_rows = 0;
    for (const Proj& p : proj) total_rows += p.n_out;
    std::printf("blk.10 GDN projections, one card's slice: %d Q8_0 rows of %d (device rows 2 bytes into their buffers,\n"
                "the arena's alignment, and the chunk pass's column offsets and strides)\n", total_rows, N);

    const int nb = N / 32;
    const int ts[3] = {64, 1024, 4096};
    const int maxT = ts[2];
    std::vector<float> x((size_t) maxT * N);
    for (int t = 0; t < maxT; ++t) {
        for (int i = 0; i < N; ++i) {
            // a normed activation's range: RMS ~1, no long tails
            const double ph = (double) t * 0.017 + (double) i;
            x[(size_t) t * N + (size_t) i] = (float) (std::sin(ph * 0.7213) + 0.5 * std::sin(ph * 0.1131));
        }
    }
    float* x_d = nullptr;
    q8_1_block* xq = nullptr;
    CUDA_TRY(cudaMalloc((void**) &x_d, (size_t) maxT * N * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &xq, (size_t) maxT * nb * sizeof(q8_1_block)));
    CUDA_TRY(cudaMemcpy(x_d, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    fnx::chonk::rows_q8_quant(x_d, N, xq, N, maxT, nullptr);

    // the four output buffers each path writes, in the chunk pass's layout: the ld-wide chunk row, the latent,
    // alpha and beta
    const float yw[4] = {12.0f * 704.0f, 768.0f, 24.0f, 72.0f};
    float *y_ref[4] = {}, *y_mma[4] = {};
    for (int b = 0; b < 4; ++b) {
        const size_t bytes = (size_t) maxT * (size_t) yw[b] * sizeof(float);
        CUDA_TRY(cudaMalloc((void**) &y_ref[b], bytes));
        CUDA_TRY(cudaMalloc((void**) &y_mma[b], bytes));
    }
    auto run_ref = [&](int T) {
        for (int i = 0; i < 10; ++i)
            fnx::chonk::rows_q8_mm((const q8_0_block*) proj[i].dw, xq, y_ref[proj[i].ybuf] + proj[i].ycol,
                                   proj[i].n_out, N, T, proj[i].ystride, nullptr);
    };
    auto run_mma = [&](int T) {
        fnx::gdpproj::GdpProjDesc d[10];
        for (int i = 0; i < 10; ++i)
            d[i] = {(const q8_0_block*) proj[i].dw, y_mma[proj[i].ybuf] + proj[i].ycol, proj[i].n_out,
                    proj[i].ystride};
        fnx::gdpproj::gdp_proj_mma(d, 10, xq, N, T, nullptr);
    };

    // ---- f16 preconversion arena for the ten slices (the loader's 2-byte aligned pointers exercise the 2-mod-4
    // conversion path), and a switch to arm/disarm the registry the launchers look weights up in
    size_t vtot = 0, dtot = 0;
    for (const Proj& p : proj) {
        vtot += fnx::projf16::value_bytes(p.n_out, N);
        dtot += fnx::projf16::scale_bytes(p.n_out, N);
    }
    __half* f16arena = nullptr;
    float* f16scale = nullptr;
    CUDA_TRY(cudaMalloc((void**) &f16arena, vtot));
    CUDA_TRY(cudaMalloc((void**) &f16scale, dtot));
    __half* f16dst[10];
    float* f16d[10];
    fnx::projf16::SliceJob jobs[10];
    {
        size_t voff = 0, doff = 0;
        for (int i = 0; i < 10; ++i) {
            f16dst[i] = (__half*) ((uint8_t*) f16arena + voff);
            voff += fnx::projf16::value_bytes(proj[i].n_out, N);
            f16d[i] = (float*) ((uint8_t*) f16scale + doff);
            doff += fnx::projf16::scale_bytes(proj[i].n_out, N);
            jobs[i] = {proj[i].dw, f16dst[i], f16d[i], proj[i].n_out, N, false};
        }
    }
    auto enable_f16 = [&](bool on) {
        fnx::projf16::clear();
        if (!on) return;
        for (int i = 0; i < 10; ++i) fnx::projf16::add(proj[i].dw, f16dst[i], f16d[i], proj[i].n_out, N);
    };
    Timer tm;
    double conv_us = 1e30;
    for (int w = 0; w < 8; ++w) {
        CUDA_TRY(cudaEventRecord(tm.a));
        fnx::projf16::convert_slices(jobs, 10, nullptr);
        CUDA_TRY(cudaEventRecord(tm.b));
        CUDA_TRY(cudaEventSynchronize(tm.b));
        float ms = 0;
        CUDA_TRY(cudaEventElapsedTime(&ms, tm.a, tm.b));
        conv_us = std::min(conv_us, (double) ms * 1000.0);
    }
    std::printf("\nf16 arena: %.1f MB values + %.1f MB scales, convert %.1f us (%.0f GB/s src+dst)\n",
                (double) vtot / (1024.0 * 1024.0), (double) dtot / (1024.0 * 1024.0), conv_us,
                (double) (vtot + dtot + 10.0 * 9312.0 * nb * 34.0) / conv_us / 1e3);

    // ---- exactness: the tile against the dp4a chain over every row, both against fp64 on a sample
    for (int ti = 0; ti < (time_only ? 0 : 3); ++ti) {
        const int T = ts[ti];
        run_ref(T);
        run_mma(T);
        CUDA_TRY(cudaDeviceSynchronize());
        double tile_max = 0.0;               // the tile against the dp4a chain
        double dp_abs = 0.0, mma_abs = 0.0;  // both against the host fp64 dot
        double dp_rel = 0.0, mma_rel = 0.0;  // ... and as a fraction of the row's L1
        long long neq = 0;
        std::mt19937 rng(0x5eedu + (unsigned) T);
        std::vector<q8_1_block> xh((size_t) T * nb);
        CUDA_TRY(cudaMemcpy(xh.data(), xq, xh.size() * sizeof(q8_1_block), cudaMemcpyDeviceToHost));
        std::vector<float> ar[4], am[4];
        for (int b = 0; b < 4; ++b) {
            const size_t n = (size_t) T * (size_t) yw[b];
            ar[b].resize(n);
            am[b].resize(n);
            CUDA_TRY(cudaMemcpy(ar[b].data(), y_ref[b], n * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_TRY(cudaMemcpy(am[b].data(), y_mma[b], n * sizeof(float), cudaMemcpyDeviceToHost));
        }
        // the f16-staged tile against the source-staged tile: every float's bits must agree
        enable_f16(true);
        run_mma(T);
        CUDA_TRY(cudaDeviceSynchronize());
        long long bits_diff = 0, bits_total = 0;
        for (int b = 0; b < 4; ++b) {
            const size_t n = (size_t) T * (size_t) yw[b];
            std::vector<float> af(n);
            CUDA_TRY(cudaMemcpy(af.data(), y_mma[b], n * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < n; ++k) {
                if (std::memcmp(&am[b][k], &af[k], sizeof(float)) != 0) ++bits_diff;
                ++bits_total;
            }
        }
        enable_f16(false);
        std::printf("\nT=%d:\n", T);
        std::printf("  f16-stage tile vs source-stage tile: %lld of %lld floats differ bitwise\n", bits_diff,
                    bits_total);
        if (bits_diff != 0) {
            std::printf("  FAIL: f16 staging changed the tile's arithmetic\n");
            ++g_fail;
        }
        for (int i = 0; i < 10; ++i) {
            const int yb = proj[i].ybuf;   // this projection's region of its output buffer
            const int yc = proj[i].ycol, yst = proj[i].ystride;
            auto at = [&](const std::vector<float>& v, int t, int r) -> float& {
                return const_cast<float&>(v[(size_t) t * (size_t) yst + (size_t) yc + (size_t) r]);
            };
            const size_t n = (size_t) T * proj[i].n_out;
            float mx = 0.0f;
            long long d = 0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < proj[i].n_out; ++r) {
                    const float dv = std::fabs(at(ar[yb], t, r) - at(am[yb], t, r));
                    if (dv > mx) mx = dv;
                    if (dv > 0.0f) ++d;
                }
            neq += d;
            tile_max = std::max(tile_max, (double) mx);
            std::printf("  %-6s %5d rows: tile-dp4a max |diff| %.4g, %lld of %zu differ\n", proj[i].name,
                        proj[i].n_out, (double) mx, d, n);
            // fp64 on 12 (row, token) pairs a projection
            double fp_dp = 0.0, fp_mm = 0.0, fp_l1 = 0.0;
            for (int s = 0; s < 12; ++s) {
                const int r = (int) (rng() % (unsigned) proj[i].n_out);
                const int t = (int) (rng() % (unsigned) T);
                double ref = 0.0, l1 = 0.0;
                fp64_row(proj[i].hw + (size_t) r * nb * 34, xh.data() + (size_t) t * nb, nb, &ref, &l1);
                const double dp = (double) at(ar[yb], t, r);
                const double mm = (double) at(am[yb], t, r);
                const double l1s = std::max(1e-30, l1);
                dp_abs = std::max(dp_abs, std::fabs(dp - ref));
                mma_abs = std::max(mma_abs, std::fabs(mm - ref));
                fp_dp = std::max(fp_dp, std::fabs(dp - ref));
                fp_mm = std::max(fp_mm, std::fabs(mm - ref));
                fp_l1 = std::max(fp_l1, std::max(std::fabs(dp - ref), std::fabs(mm - ref)) / l1s);
                dp_rel = std::max(dp_rel, std::fabs(dp - ref) / l1s);
                mma_rel = std::max(mma_rel, std::fabs(mm - ref) / l1s);
            }
            std::printf("          fp64 (12 samples): dp4a max %.3g, tile max %.3g, up to %.2g of the row's L1\n",
                        fp_dp, fp_mm, fp_l1);
        }
        std::printf("  all ten: tile-dp4a max |diff| %.4g (%lld elements differ)\n", tile_max, neq);
        std::printf("  fp64 sample (12 a projection): dp4a max %.4g (%.2g of L1), tile max %.4g (%.2g of L1)\n",
                    dp_abs, dp_rel, mma_abs, mma_rel);
        if (!(mma_rel < 1e-6 && dp_rel < 1e-6 && tile_max < 1e-4)) {
            std::printf("  FAIL: the tile is not in the dp4a chain's rounding class\n");
            ++g_fail;
        }
    }

    // ---- cost: the ten projections, both paths plus f16-staged tile, min of interleaved windows
    std::printf("\nten projections, one card's 9312 rows:\n");
    std::printf("  %6s %14s %10s %12s %10s %12s %10s %7s\n", "T", "dp4a (us)", "TFLOPS", "tile (us)", "TFLOPS",
                "f16 (us)", "TFLOPS", "speedup");
    for (int ti = 0; ti < 3; ++ti) {
        const int T = ts[ti];
        const int iters = std::max(1, (reps_scale * 1024) / T);
        const int windows = 8;
        run_ref(T);
        enable_f16(false);
        run_mma(T);
        CUDA_TRY(cudaDeviceSynchronize());
        double best_ref = 1e30, best_mma = 1e30, best_f16 = 1e30;
        for (int w = 0; w < windows; ++w) {
            best_ref = std::min(best_ref, tm.us([&] { run_ref(T); }, iters));
            enable_f16(false);
            best_mma = std::min(best_mma, tm.us([&] { run_mma(T); }, iters));
            enable_f16(true);
            best_f16 = std::min(best_f16, tm.us([&] { run_mma(T); }, iters));
            enable_f16(false);
        }
        const double ms_ref = best_ref / 1e3, ms_mma = best_mma / 1e3, ms_f16 = best_f16 / 1e3;
        std::printf("  %6d %14.1f %10.1f %12.1f %10.1f %12.1f %10.1f %6.2fx\n", T, best_ref, tflops(T, ms_ref),
                    best_mma, tflops(T, ms_mma), best_f16, tflops(T, ms_f16), best_mma / best_f16);
    }
    std::printf("\n%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
