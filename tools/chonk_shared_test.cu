// Cost, exactness and fused-path identity for the shared expert's three Q8 projections at chunk width: the 34-byte
// Q8_0 slices the forward holds (the plan leaves the shared expert unpacked), the tensor-core tile (the aligned
// 34-byte loader) against the dp4a chain, and the fused elementwise/owner-add paths against the separate kernels
// they replace.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//     -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src \
//     tools/chonk_shared_test.cu src/gguf.cpp -o bin/chonk_shared_test
// Run: CUDA_VISIBLE_DEVICES=1 bin/chonk_shared_test [model.gguf] [--reps N] [--T 1024,2418,4096]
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

#include "chonk_q8_proj_mma.cuh"
#include "chonk_rows.cuh"
#include "gguf.hpp"

namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

namespace {
using fnx::q8_0_block;
using fnx::q8_1_block;
constexpr int N = 3072;
constexpr int kGuMax = 12288;
constexpr int LAT = 768;

#define CUDA_TRY(x)                                                                              \
    do {                                                                                         \
        const cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorName(err_));       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

std::vector<uint8_t> extract_slice(const fnx::Tensor& t, bool rows, int row0, int col0, int n_out, int n_in) {
    const int nb_total = (int) (t.ne[0] / 32), nb = n_in / 32;
    std::vector<uint8_t> out((size_t) n_out * (size_t) nb * 34);
    const uint8_t* src = (const uint8_t*) t.data;
    if (rows) {
        std::memcpy(out.data(), src + (size_t) row0 * (size_t) nb_total * 34, out.size());
    } else {
        const int b0 = col0 / 32;
        for (int r = 0; r < n_out; ++r)
            std::memcpy(out.data() + (size_t) r * (size_t) nb * 34,
                        src + ((size_t) r * (size_t) nb_total + (size_t) b0) * 34, (size_t) nb * 34);
    }
    return out;
}

struct Proj {
    std::string name;
    int n_out = 0, n_in = 0, ystride = 0, ycol = 0;
    void* raw = nullptr;
    const q8_0_block* w34 = nullptr;
    q8_1_block* xq = nullptr;
    float* y_ref = nullptr;
    float* y_tile = nullptr;
};

Proj make_proj(const std::string& name, const std::string& tensor, const fnx::Gguf& gg, bool rows, int row0, int col0,
               int n_out, int n_in, int ystride, int ycol) {
    const fnx::Tensor& t = gg.t(tensor);
    if (t.type != fnx::T_Q8_0) {
        std::fprintf(stderr, "%s: %s not Q8_0\n", name.c_str(), fnx::type_name(t.type).c_str());
        std::exit(1);
    }
    Proj p;
    p.name = name;
    p.n_out = n_out; p.n_in = n_in; p.ystride = ystride; p.ycol = ycol;
    const std::vector<uint8_t> host = extract_slice(t, rows, row0, col0, n_out, n_in);
    // the model's shared slices land on 32-byte boundaries in the arena (the aligned loader path); the +2 offset
    // would exercise the general 2-byte-aligned gdp path instead
    CUDA_TRY(cudaMalloc(&p.raw, host.size() + 4));
    uint8_t* dst = (uint8_t*) p.raw;
    CUDA_TRY(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice));
    p.w34 = (const q8_0_block*) dst;
    return p;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { CUDA_TRY(cudaEventCreate(&a)); CUDA_TRY(cudaEventCreate(&b)); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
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

std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p <= s.size()) {
        const size_t c = s.find(',', p);
        const std::string one = s.substr(p, c == std::string::npos ? std::string::npos : c - p);
        if (!one.empty()) v.push_back(std::atoi(one.c_str()));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string path = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    int reps_scale = 1;
    std::vector<int> Ts;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps_scale = std::max(1, std::atoi(argv[++i]));
        else if (a == "--T" && i + 1 < argc) Ts = parse_ints(argv[++i]);
        else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        else path = a;
    }
    if (Ts.empty()) Ts = {1024, 2418, 4096};
    fnx::Gguf gg(path);
    int moe_l = -1;
    for (int l = 0; l < 64 && moe_l < 0; ++l)
        if (gg.tensors().count("blk." + std::to_string(l) + ".ffn_up_shexp.weight")) moe_l = l;
    if (moe_l < 0) { std::fprintf(stderr, "model: no MoE shared expert layer\n"); return 1; }
    const std::string p = "blk." + std::to_string(moe_l) + ".";
    const auto& lu = gg.t(p + "ffn_latent_up.weight");
    const auto& us = gg.t(p + "ffn_up_shexp.weight");
    const auto& ds = gg.t(p + "ffn_down_shexp.weight");
    const int mx = *std::max_element(Ts.begin(), Ts.end());
    std::vector<Proj> projs;
    projs.push_back(make_proj("latent_up", p + "ffn_latent_up.weight", gg, true, (int) (lu.nrows() / 2), 0,
                              (int) (lu.nrows() / 2), (int) lu.ne[0], N, (int) (lu.nrows() / 2)));
    projs.push_back(make_proj("up_sh", p + "ffn_up_shexp.weight", gg, true, (int) (us.nrows() / 2), 0,
                              (int) (us.nrows() / 2), N, kGuMax, 0));
    projs.push_back(make_proj("down_sh", p + "ffn_down_shexp.weight", gg, false, 0, (int) (ds.ne[0] / 2),
                              (int) ds.nrows(), (int) (ds.ne[0] / 2), N, 0));

    Timer tm;
    for (Proj& q : projs) {
        const int nb = q.n_in / 32;
        std::vector<float> hx((size_t) mx * (size_t) q.n_in);
        for (int t = 0; t < mx; ++t)
            for (int i = 0; i < q.n_in; ++i) {
                const double ph = (double) t * 0.017 + (double) i;
                hx[(size_t) t * (size_t) q.n_in + (size_t) i] = (float) (std::sin(ph * 0.7213) + 0.5 * std::sin(ph * 0.1131));
            }
        float* xin = nullptr;
        CUDA_TRY(cudaMalloc((void**) &xin, hx.size() * sizeof(float)));
        CUDA_TRY(cudaMemcpy(xin, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMalloc((void**) &q.xq, (size_t) mx * (size_t) nb * sizeof(q8_1_block)));
        fnx::chonk::rows_q8_quant(xin, q.n_in, q.xq, q.n_in, mx, nullptr);
        cudaFree(xin);
        const size_t ybytes = (size_t) mx * (size_t) q.ystride * sizeof(float);
        CUDA_TRY(cudaMalloc((void**) &q.y_ref, ybytes));
        CUDA_TRY(cudaMalloc((void**) &q.y_tile, ybytes));
        CUDA_TRY(cudaMemset(q.y_ref, 0, ybytes));
        CUDA_TRY(cudaMemset(q.y_tile, 0, ybytes));
    }
    auto run_ref = [&](Proj& q, int T) {
        fnx::chonk::rows_q8_mm(q.w34, q.xq, q.y_ref + q.ycol, q.n_out, q.n_in, T, q.ystride, nullptr);
    };
    auto run_tile = [&](Proj& q, int T) {
        fnx::q8proj::q8_proj_mma(q.w34, q.xq, q.y_tile + q.ycol, q.n_out, q.n_in, T, q.ystride, nullptr);
    };

    std::printf("shared projections at MoE layer %d (card 1, 34-byte rows), T=%d\n", moe_l, mx);
    {
        const int T = std::min(mx, 1024);
        for (Proj& q : projs) {
            run_ref(q, T); CUDA_TRY(cudaDeviceSynchronize());
            const size_t nbuf = (size_t) T * (size_t) q.ystride;
            std::vector<float> ar(nbuf), at(nbuf);
            CUDA_TRY(cudaMemcpy(ar.data(), q.y_ref, nbuf * sizeof(float), cudaMemcpyDeviceToHost));
            run_tile(q, T); CUDA_TRY(cudaDeviceSynchronize());
            CUDA_TRY(cudaMemcpy(at.data(), q.y_tile, nbuf * sizeof(float), cudaMemcpyDeviceToHost));
            double mx_t = 0.0, sum_t = 0.0, sum_r = 0.0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < q.n_out; ++r) {
                    const size_t i = (size_t) t * q.ystride + q.ycol + r;
                    mx_t = std::max(mx_t, (double) std::fabs(ar[i] - at[i]));
                    sum_t += std::fabs(ar[i] - at[i]);
                    sum_r += std::fabs(ar[i]);
                }
            std::printf("  %-9s %5d x %4d: tile-dp4a max |diff| %.4g mean rel %.3g\n", q.name.c_str(), q.n_out,
                        q.n_in, mx_t, sum_t / std::max(1e-30, sum_r));
            // the general 2-byte-aligned gdp_proj_mma path against the aligned loader tile: must be bit-identical
            {
                fnx::gdpproj::GdpProjDesc d{q.w34, q.y_tile + q.ycol, q.n_out, q.ystride};
                fnx::gdpproj::gdp_proj_mma(&d, 1, q.xq, q.n_in, T, nullptr);
                CUDA_TRY(cudaDeviceSynchronize());
                std::vector<float> ag(nbuf);
                CUDA_TRY(cudaMemcpy(ag.data(), q.y_tile, nbuf * sizeof(float), cudaMemcpyDeviceToHost));
                size_t nd = 0;
                for (size_t i = 0; i < nbuf; ++i) nd += std::memcmp(&ag[i], &at[i], sizeof(float)) != 0;
                std::printf("            aligned tile vs general gdp tile: %zu differing of %zu\n", nd, nbuf);
                run_tile(q, T);
                CUDA_TRY(cudaDeviceSynchronize());
            }
        }
    }
    // f16 weight planes (production's pre-converted arena, keyed by the source slice pointer)
    std::vector<__half*> f16w(projs.size(), nullptr);
    std::vector<float*> f16d(projs.size(), nullptr);
    std::vector<fnx::projf16::SliceJob> jobs(projs.size());
    for (size_t i = 0; i < projs.size(); ++i) {
        Proj& q = projs[i];
        CUDA_TRY(cudaMalloc((void**) &f16w[i], fnx::projf16::value_bytes(q.n_out, q.n_in)));
        CUDA_TRY(cudaMalloc((void**) &f16d[i], fnx::projf16::scale_bytes(q.n_out, q.n_in)));
        jobs[i] = {(const void*) q.w34, f16w[i], f16d[i], q.n_out, q.n_in, false};
        fnx::projf16::convert_slices(&jobs[i], 1, nullptr);
    }
    auto enable_one = [&](int idx, bool on) {
        fnx::projf16::clear();
        if (!on) return;
        const Proj& q = projs[(size_t) idx];
        fnx::projf16::add((const void*) q.w34, f16w[(size_t) idx], f16d[(size_t) idx], q.n_out, q.n_in);
    };
    std::printf("\ntiming (min of 8 interleaved windows):\n  %-9s %6s %12s %9s %12s %9s %12s %9s\n", "shape", "T",
                "dp4a (us)", "TFLOPS", "tile (us)", "TFLOPS", "f16 (us)", "TFLOPS");
    for (size_t qi = 0; qi < projs.size(); ++qi) {
        Proj& q = projs[qi];
        for (int T : Ts) {
            const int iters = std::max(1, (reps_scale * 1024) / T);
            run_tile(q, T); run_ref(q, T); CUDA_TRY(cudaDeviceSynchronize());
            double br = 1e30, bt = 1e30, bf = 1e30;
            for (int w = 0; w < 8; ++w) {
                enable_one((int) qi, false);
                bt = std::min(bt, tm.us([&] { run_tile(q, T); }, iters));
                enable_one((int) qi, true);
                bf = std::min(bf, tm.us([&] { run_tile(q, T); }, iters));
                enable_one((int) qi, false);
                br = std::min(br, tm.us([&] { run_ref(q, T); }, std::max(1, iters / 4)));
            }
            enable_one((int) qi, false);
            const double flop = 2.0 * (double) T * (double) q.n_out * (double) q.n_in;
            std::printf("  %-9s %6d %12.1f %9.1f %12.1f %9.1f %12.1f %9.1f\n", q.name.c_str(), T, br,
                        flop / (br * 1e6), bt, flop / (bt * 1e6), bf, flop / (bf * 1e6));
        }
    }

    // ---- fused paths against the separate kernels they replace: bitwise and timed
    {
        Proj &lat = projs[0], &up = projs[1], &down = projs[2];
        float *gu = nullptr, *sh = nullptr, *upd_a = nullptr, *upd_b = nullptr, *nin = nullptr, *lw = nullptr, *ln = nullptr;
        q8_1_block *xqg_a = nullptr, *xqg_b = nullptr, *xql_a = nullptr, *xql_b = nullptr;
        const int nb_g = down.n_in / 32;
        CUDA_TRY(cudaMalloc((void**) &gu, (size_t) mx * kGuMax * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &sh, (size_t) mx * N * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &upd_a, (size_t) mx * N * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &upd_b, (size_t) mx * N * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &xqg_a, (size_t) mx * (size_t) nb_g * sizeof(q8_1_block)));
        CUDA_TRY(cudaMalloc((void**) &xqg_b, (size_t) mx * (size_t) nb_g * sizeof(q8_1_block)));
        CUDA_TRY(cudaMalloc((void**) &nin, (size_t) mx * N * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &lw, (size_t) LAT * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &ln, (size_t) mx * LAT * sizeof(float)));
        CUDA_TRY(cudaMalloc((void**) &xql_a, (size_t) mx * (LAT / 32) * sizeof(q8_1_block)));
        CUDA_TRY(cudaMalloc((void**) &xql_b, (size_t) mx * (LAT / 32) * sizeof(q8_1_block)));
        {
            std::vector<float> h((size_t) mx * N), hw(LAT);
            for (size_t i = 0; i < h.size(); ++i) {
                const uint32_t u = (uint32_t) (i * 2654435761u + 12345u);
                h[i] = ((float) ((u >> 8) & 0xffff) / 65536.0f - 0.5f) * 4.0f;
            }
            for (int i = 0; i < LAT; ++i) hw[(size_t) i] = 0.5f + 0.5f * ((float) i / LAT);
            CUDA_TRY(cudaMemcpy(nin, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_TRY(cudaMemcpy(lw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        auto up_base = [&](int T) {
            fnx::q8proj::q8_proj_mma(up.w34, up.xq, gu, up.n_out, up.n_in, T, kGuMax, nullptr);
            fnx::chonk::rows_sqrelu(gu, kGuMax, up.n_out, T, nullptr);
            fnx::chonk::rows_q8_quant(gu, kGuMax, xqg_a, down.n_in, T, nullptr);
        };
        auto up_fused = [&](int T) {
            fnx::q8proj::q8_proj_mma(up.w34, up.xq, gu, up.n_out, up.n_in, T, kGuMax, nullptr);
            fnx::q8proj::rows_sqrelu_q8_quant(gu, kGuMax, xqg_b, down.n_in, T, nullptr);
        };
        auto down_base = [&](int T) {
            CUDA_TRY(cudaMemsetAsync(upd_a, 0, (size_t) T * N * sizeof(float)));
            fnx::q8proj::q8_proj_mma(lat.w34, lat.xq, upd_a + lat.ycol, lat.n_out, lat.n_in, T, N, nullptr);
            fnx::q8proj::q8_proj_mma(down.w34, down.xq, sh, down.n_out, down.n_in, T, N, nullptr);
            fnx::chonk::rows_add(upd_a, sh, (int64_t) T * N, nullptr);
        };
        auto down_fused = [&](int T) {
            fnx::q8proj::q8_proj_mma(lat.w34, lat.xq, upd_b + lat.ycol, lat.n_out, lat.n_in, T, N, nullptr);
            fnx::q8proj::q8_proj_mma_add_owner(down.w34, down.xq, upd_b, down.n_out, down.n_in, T, N, lat.ycol,
                                               lat.ycol + lat.n_out, nullptr);
        };
        auto norm_base = [&](int T) {
            fnx::chonk::rows_rms_norm(nin, N, lw, ln, LAT, T, LAT, fnx::ELEM_EPS, nullptr);
            fnx::chonk::rows_q8_quant(ln, LAT, xql_a, LAT, T, nullptr);
        };
        auto norm_fused = [&](int T) {
            fnx::q8proj::rows_rmsnorm_quant(nin, N, lw, xql_b, LAT, T, fnx::ELEM_EPS, nullptr);
        };
        std::printf("\nfused paths (baseline -> fused, bitwise and timed):\n");
        for (int T : Ts) {
            CUDA_TRY(cudaMemset(xqg_a, 0, (size_t) T * (size_t) nb_g * sizeof(q8_1_block)));
            CUDA_TRY(cudaMemset(xqg_b, 0, (size_t) T * (size_t) nb_g * sizeof(q8_1_block)));
            up_base(T); CUDA_TRY(cudaDeviceSynchronize());
            up_fused(T); CUDA_TRY(cudaDeviceSynchronize());
            std::vector<uint8_t> a((size_t) T * (size_t) nb_g * sizeof(q8_1_block)), b(a.size());
            CUDA_TRY(cudaMemcpy(a.data(), xqg_a, a.size(), cudaMemcpyDeviceToHost));
            CUDA_TRY(cudaMemcpy(b.data(), xqg_b, b.size(), cudaMemcpyDeviceToHost));
            size_t nd_xqg = 0;
            for (size_t i = 0; i < a.size(); ++i) nd_xqg += a[i] != b[i];

            CUDA_TRY(cudaMemset(upd_a, 0, (size_t) T * N * sizeof(float)));
            CUDA_TRY(cudaMemset(upd_b, 0, (size_t) T * N * sizeof(float)));
            down_base(T); CUDA_TRY(cudaDeviceSynchronize());
            down_fused(T); CUDA_TRY(cudaDeviceSynchronize());
            std::vector<float> ua((size_t) T * N), ub((size_t) T * N);
            CUDA_TRY(cudaMemcpy(ua.data(), upd_a, ua.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_TRY(cudaMemcpy(ub.data(), upd_b, ub.size() * sizeof(float), cudaMemcpyDeviceToHost));
            size_t nd_upd = 0;
            for (size_t i = 0; i < ua.size(); ++i) nd_upd += std::memcmp(&ua[i], &ub[i], sizeof(float)) != 0;

            CUDA_TRY(cudaMemset(xql_a, 0, (size_t) T * (LAT / 32) * sizeof(q8_1_block)));
            CUDA_TRY(cudaMemset(xql_b, 0, (size_t) T * (LAT / 32) * sizeof(q8_1_block)));
            norm_base(T); CUDA_TRY(cudaDeviceSynchronize());
            norm_fused(T); CUDA_TRY(cudaDeviceSynchronize());
            std::vector<uint8_t> la((size_t) T * (LAT / 32) * sizeof(q8_1_block)), lb(la.size());
            CUDA_TRY(cudaMemcpy(la.data(), xql_a, la.size(), cudaMemcpyDeviceToHost));
            CUDA_TRY(cudaMemcpy(lb.data(), xql_b, lb.size(), cudaMemcpyDeviceToHost));
            size_t nd_xql = 0;
            for (size_t i = 0; i < la.size(); ++i) nd_xql += la[i] != lb[i];

            auto whole_base = [&](int t) {
                norm_base(t);
                fnx::q8proj::q8_proj_mma(lat.w34, xql_a, upd_a + lat.ycol, lat.n_out, lat.n_in, t, N, nullptr);
                up_base(t);
                fnx::q8proj::q8_proj_mma(down.w34, xqg_a, sh, down.n_out, down.n_in, t, N, nullptr);
                fnx::chonk::rows_add(upd_a, sh, (int64_t) t * N, nullptr);
            };
            auto whole_fused = [&](int t) {
                norm_fused(t);
                fnx::q8proj::q8_proj_mma(lat.w34, xql_b, upd_b + lat.ycol, lat.n_out, lat.n_in, t, N, nullptr);
                up_fused(t);
                fnx::q8proj::q8_proj_mma_add_owner(down.w34, xqg_b, upd_b, down.n_out, down.n_in, t, N, lat.ycol,
                                                   lat.ycol + lat.n_out, nullptr);
            };
            const int iters = std::max(1, (reps_scale * 1024) / T);
            double t0 = 1e30, t1 = 1e30, t2 = 1e30, t3 = 1e30, t4 = 1e30, t5 = 1e30, t6 = 1e30, t7 = 1e30;
            for (int w = 0; w < 8; ++w) {
                t0 = std::min(t0, tm.us([&] { up_base(T); }, iters));
                t1 = std::min(t1, tm.us([&] { up_fused(T); }, iters));
                t2 = std::min(t2, tm.us([&] { down_base(T); }, iters));
                t3 = std::min(t3, tm.us([&] { down_fused(T); }, iters));
                t4 = std::min(t4, tm.us([&] { norm_base(T); }, iters));
                t5 = std::min(t5, tm.us([&] { norm_fused(T); }, iters));
                t6 = std::min(t6, tm.us([&] { whole_base(T); }, iters));
                t7 = std::min(t7, tm.us([&] { whole_fused(T); }, iters));
            }
            std::printf("  T=%5d  up %7.1f -> %6.1f (xq_gu diffs %zu)  down+add %7.1f -> %6.1f (upd diffs %zu)  "
                        "norm+q %5.1f -> %4.1f (xq_lat diffs %zu)  whole %7.1f -> %6.1f\n",
                        T, t0, t1, nd_xqg, t2, t3, nd_upd, t4, t5, nd_xql, t6, t7);
        }
    }
    return 0;
}
