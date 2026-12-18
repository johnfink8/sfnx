// The dense FFN's f32-activation down projection (src/chonk_dense_down_mma.cuh) against the previous tile schedule
// (src/chonk_rows_mm.cuh's rows_q8p_f32_mm) and a host fp64 dot, on the dense layer's real packed ffn_down card
// slice (3072 x 6144 of the 12288 columns, the plan's second card) at T = 64 and 1024; and the two schedules'
// microseconds on the same shape at T = 64, 1024 and 2418.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//     -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src \
//     tools/chonk_dense_down_test.cu src/gguf.cpp -o /tmp/chonk_dense_down_test
// Run:
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_dense_down_test [model.gguf] [--reps N] [--dev N]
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

#include "chonk_dense_down_mma.cuh"
#include "chonk_rows_mm.cuh"
#include "gguf.hpp"

namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

namespace {

using fnx::q8_0_block;
using fnx::q8_pack_view;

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
constexpr int kGuMax = 12288;
constexpr int kDenseIn = 6144;   // one card's column slice of the 12288-wide down projection
constexpr int kDenseOut = 3072;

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

// Card 1's column slice of blk.<dense>.ffn_down.weight (rows 0..3071, columns [6144, 12288)), packed with the
// same host repack the loader uses. Keeps the packed host planes too, for the fp64 dot.
struct DenseDown {
    int n_out = 0, n_in = 0;
    std::vector<int8_t> hqs;   // [n_out][n_in/32][32]
    std::vector<float> hd;     // [n_out][n_in/32]
    q8_pack_view w{};
    void* raw_w = nullptr;
    float* x = nullptr;        // [maxT][kGuMax], the chunk pass's stride (only the first n_in columns meaningful)
    float* y_old = nullptr;
    float* y_new = nullptr;
    float* y_mma = nullptr;
};

DenseDown load_down(const fnx::Gguf& gg, int layer, int maxT) {
    const fnx::Tensor& t = gg.t("blk." + std::to_string(layer) + ".ffn_down.weight");
    if (t.type != fnx::T_Q8_0) {
        std::fprintf(stderr, "ffn_down: type %s, not Q8_0\n", fnx::type_name(t.type).c_str());
        std::exit(1);
    }
    if ((int) t.ne[0] != 2 * kDenseIn || (int) t.nrows() != kDenseOut) {
        std::fprintf(stderr, "ffn_down: %dx%lld, expected %dx%d\n", (int) t.ne[0], (long long) t.nrows(), 2 * kDenseIn,
                     kDenseOut);
        std::exit(1);
    }
    DenseDown d;
    d.n_out = kDenseOut;
    d.n_in = kDenseIn;
    const int nb_total = (int) (t.ne[0] / 32), nb = d.n_in / 32;
    const int col0_blocks = (int) (kDenseIn / 32);   // card 1's half
    std::vector<uint8_t> slice((size_t) d.n_out * (size_t) nb * 34);
    const uint8_t* src = (const uint8_t*) t.data;
    for (int r = 0; r < d.n_out; ++r)
        std::memcpy(slice.data() + (size_t) r * (size_t) nb * 34,
                    src + ((size_t) r * (size_t) nb_total + (size_t) col0_blocks) * 34, (size_t) nb * 34);
    const size_t nblocks = (size_t) d.n_out * (size_t) nb;
    std::vector<uint8_t> hpack(fnx::q8_pack_bytes((int64_t) nblocks));
    fnx::q8_pack_host((const q8_0_block*) slice.data(), fnx::q8_pack_carve(hpack.data(), (int64_t) nblocks),
                      (int64_t) nblocks);
    d.hqs.resize(nblocks * 32);
    d.hd.resize(nblocks);
    std::memcpy(d.hqs.data(), hpack.data(), nblocks * 32);
    std::memcpy(d.hd.data(), hpack.data() + nblocks * 32, nblocks * sizeof(float));
    CUDA_TRY(cudaMalloc(&d.raw_w, hpack.size()));
    CUDA_TRY(cudaMemcpy(d.raw_w, hpack.data(), hpack.size(), cudaMemcpyHostToDevice));
    d.w = fnx::q8_pack_carve(d.raw_w, (int64_t) nblocks);

    std::vector<float> hx((size_t) maxT * (size_t) kGuMax);
    for (int t = 0; t < maxT; ++t)
        for (int i = 0; i < kGuMax; ++i) {
            const double ph = (double) t * 0.017 + (double) i;
            hx[(size_t) t * (size_t) kGuMax + (size_t) i] =
                    (float) (std::sin(ph * 0.7213) + 0.5 * std::sin(ph * 0.1131));
        }
    CUDA_TRY(cudaMalloc((void**) &d.x, hx.size() * sizeof(float)));
    CUDA_TRY(cudaMemcpy(d.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    const size_t ybytes = (size_t) maxT * (size_t) N * sizeof(float);
    CUDA_TRY(cudaMalloc((void**) &d.y_old, ybytes));
    CUDA_TRY(cudaMalloc((void**) &d.y_new, ybytes));
    CUDA_TRY(cudaMalloc((void**) &d.y_mma, ybytes));
    return d;
}

void free_down(DenseDown& d) {
    CUDA_TRY(cudaFree(d.raw_w));
    CUDA_TRY(cudaFree(d.x));
    CUDA_TRY(cudaFree(d.y_old));
    CUDA_TRY(cudaFree(d.y_new));
    CUDA_TRY(cudaFree(d.y_mma));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string path = kDefaultGguf;
    int dev = 1, reps = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dev" && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        } else path = a;
    }
    CUDA_TRY(cudaSetDevice(dev));
    fnx::Gguf gg(path);

    int dense_l = -1;
    for (int l = 0; l < 64; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (gg.tensors().count(p + "ffn_up.weight")) {
            dense_l = l;
            break;
        }
    }
    if (dense_l < 0) {
        std::fprintf(stderr, "model: no dense layer\n");
        return 1;
    }
    std::printf("layers: dense bloc.%d; dense down card slice %d x %d, packed\n", dense_l, kDenseOut, kDenseIn);

    DenseDown d = load_down(gg, dense_l, 2418);
    const int ts[3] = {64, 1024, 2418};
    Timer tm;

    // Exactness at T = 64 and 1024 over every output element, and both schedules against a host fp64 dot on a sample
    // of rows and tokens (the tile corners, tile boundaries and the tail).
    for (int ti = 0; ti < 2; ++ti) {
        const int T = ts[ti];
        const size_t ybytes = (size_t) T * (size_t) N * sizeof(float);
        CUDA_TRY(cudaMemset(d.y_old, 0xA5, ybytes));
        CUDA_TRY(cudaMemset(d.y_new, 0x5A, ybytes));
        CUDA_TRY(cudaMemset(d.y_mma, 0x3C, ybytes));
        fnx::chonk::rows_q8p_f32_mm(d.w, d.x, kGuMax, d.y_old, d.n_out, d.n_in, T, N, nullptr);
        fnx::densedown::rows_q8p_f32_mm_blocked(d.w, d.x, kGuMax, d.y_new, d.n_out, d.n_in, T, N, nullptr);
        fnx::densedown::rows_q8p_f32_mm_mma(d.w, d.x, kGuMax, d.y_mma, d.n_out, d.n_in, T, N, nullptr);
        CUDA_TRY(cudaDeviceSynchronize());
        std::vector<float> ho((size_t) T * (size_t) N), hn((size_t) T * (size_t) N), hm((size_t) T * (size_t) N);
        CUDA_TRY(cudaMemcpy(ho.data(), d.y_old, ybytes, cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaMemcpy(hn.data(), d.y_new, ybytes, cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaMemcpy(hm.data(), d.y_mma, ybytes, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(ho.data(), hn.data(), ybytes) == 0;
        double wdiff_b = 0.0, wdiff_m = 0.0;
        int ndiff = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            if (std::memcmp(&ho[i], &hn[i], sizeof(float)) != 0) {
                ++ndiff;
                wdiff_b = std::max(wdiff_b, (double) std::fabs(ho[i] - hn[i]));
            }
            wdiff_m = std::max(wdiff_m, (double) std::fabs(ho[i] - hm[i]));
        }
        std::printf("T=%d: blocked-f32 vs previous schedule: %s (%d of %zu differ, max |d| %.3e); mma hi+lo vs previous: "
                    "max |d| %.3e\n", T, same ? "memcmp equal" : "DIFFERS", ndiff, ho.size(), wdiff_b, wdiff_m);

        // host fp64 sample: rows at every kF32Out=16 boundary + the last, tokens at token-group/launch boundaries
        std::vector<int> rows = {0, 1, 15, 16, 17, 31, 32, 1535, 1536, 3070, 3071};
        std::vector<int> toks = {0, 1, 7, 8, 9, 15, 16, T / 2, T - 8, T - 2, T - 1};
        double max_abs = 0.0, max_rel = 0.0, max_abs_m = 0.0, max_rel_m = 0.0;
        const int nb = d.n_in / 32;
        for (int row : rows) {
            if (row < 0 || row >= kDenseOut) continue;
            const int8_t* wq = d.hqs.data() + (size_t) row * (size_t) nb * 32;
            const float* wd = d.hd.data() + (size_t) row * (size_t) nb;
            for (int tok : toks) {
                if (tok < 0 || tok >= T) continue;
                double s = 0.0, a = 0.0;
                // x host values are recomputed here (same formula as load_down)
                for (int b = 0; b < nb; ++b) {
                    const double dw = (double) wd[b];
                    for (int j = 0; j < 32; ++j) {
                        const int k = b * 32 + j;
                        const double ph = (double) tok * 0.017 + (double) k;
                        const double xv = (double) (float) (std::sin(ph * 0.7213) + 0.5 * std::sin(ph * 0.1131));
                        const double t = ((double) wq[b * 32 + j] * dw) * xv;
                        s += t;
                        a += std::fabs(t);
                    }
                }
                const float got_o = ho[(size_t) tok * N + row];
                const float got_n = hn[(size_t) tok * N + row];
                const float got_m = hm[(size_t) tok * N + row];
                const double eo = std::fabs((double) got_o - s), en = std::fabs((double) got_n - s);
                const double em = std::fabs((double) got_m - s);
                max_abs = std::max(max_abs, std::max(eo, en));
                max_rel = std::max(max_rel, std::max(eo, en) / (a > 0.0 ? a : 1.0));
                max_abs_m = std::max(max_abs_m, em);
                max_rel_m = std::max(max_rel_m, em / (a > 0.0 ? a : 1.0));
            }
        }
        std::printf("T=%d: vs host fp64 over %zu samples: f32 schedules max |d| %.3e (%.3e of L1), mma hi+lo max |d| "
                    "%.3e (%.3e of L1)\n", T, rows.size() * toks.size(), max_abs, max_rel, max_abs_m, max_rel_m);
    }

    // Timing: both schedules, interleaved windows so both see the same clocks
    const int n_rt = (kDenseOut + fnx::chonk::kF32Out - 1) / fnx::chonk::kF32Out;
    for (int ti = 0; ti < 3; ++ti) {
        const int T = ts[ti];
        const int iters = reps * (T == 64 ? 8 : 1);
        double to = 1e18, tn = 1e18, tmm = 1e18;
        for (int r = 0; r < (T == 64 ? 4 : 2); ++r) {
            to = std::min(to, tm.us([&] {
                     fnx::chonk::rows_q8p_f32_mm(d.w, d.x, kGuMax, d.y_old, d.n_out, d.n_in, T, N, nullptr);
                 }, iters));
            tn = std::min(tn, tm.us([&] {
                     fnx::densedown::rows_q8p_f32_mm_blocked(d.w, d.x, kGuMax, d.y_new, d.n_out, d.n_in, T, N, nullptr);
                 }, iters));
            tmm = std::min(tmm, tm.us([&] {
                      fnx::densedown::rows_q8p_f32_mm_mma(d.w, d.x, kGuMax, d.y_mma, d.n_out, d.n_in, T, N, nullptr);
                  }, iters));
        }
        const double act_bytes = (double) n_rt * (double) T * (double) d.n_in * 4.0;
        const double wt_bytes = (double) d.n_out * (double) d.n_in * 36.0 / 32.0;
        const int ng = T >= fnx::chonk::kF32T ? T / fnx::chonk::kF32T : 0;
        const int nsy = ng > 0 ? (ng + fnx::densedown::kDdST - 1) / fnx::densedown::kDdST : 1;
        const double old_gb = (act_bytes + wt_bytes) / 1e9;
        const double new_gb = (act_bytes / fnx::densedown::kDdSR + wt_bytes * (double) nsy) / 1e9;
        const int n_tt = (T + fnx::gdpproj::kPjTok - 1) / fnx::gdpproj::kPjTok;
        const int n_rtm = (d.n_out + fnx::gdpproj::kPjRows - 1) / fnx::gdpproj::kPjRows;
        const int srm = n_rtm < fnx::densedown::kDdMmaSR ? n_rtm : fnx::densedown::kDdMmaSR;
        const int stm = n_tt < fnx::densedown::kDdMmaST ? n_tt : fnx::densedown::kDdMmaST;
        (void) srm; (void) stm;
        const double wt_tile = (double) fnx::gdpproj::kPjRows * d.n_in * 36.0 / 32.0;
        const double act_tile = (double) fnx::gdpproj::kPjTok * d.n_in * 4.0;
        const double mma_gb = ((double) n_rtm * (double) n_tt * (wt_tile + act_tile)) / 1e9;
        const double mma_sw_gb = ((double) ((n_rtm + srm - 1) / srm) * n_tt * act_tile +
                                  (double) ((n_tt + stm - 1) / stm) * n_rtm * wt_tile) / 1e9;
        std::printf("T=%4d: previous %8.3f ms (%.2f GB)  blocked %8.3f ms (%.2f GB)  mma-hi+lo %8.3f ms (%.2f TFLOPS, "
                    "%.2f GB untiled / %.2f GB super-tiled)  %.2fx\n",
                    T, to / 1e3, old_gb, tn / 1e3, new_gb, tmm / 1e3,
                    (2.0 * T * d.n_out * d.n_in) / (tmm * 1e-6) / 1e12, mma_gb, mma_sw_gb, to / tmm);
    }
    free_down(d);
    return 0;
}
