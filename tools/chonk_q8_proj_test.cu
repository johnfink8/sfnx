// Exactness and cost of the general Q8 dense projection tile (src/chonk_q8_proj_mma.cuh) against the dp4a tile the
// batched pass runs today (src/chonk_rows_mm.cuh's rows_q8_mm for 34-byte Q8_0 rows and rows_q8p_mm for the packed
// 32+4 arena) and against a host fp64 dot of the same q8 values, on the real model weights of the shapes the chunk pass
// dispatches: the shared expert's three projections (34-byte, card 1's slice), the dense FFN's up/down (packed, card
// 1's slice), and the attention layer's Q/K/V/output projections (packed, card 1's slice for q/wo, the replicated K/V
// whole) at T = 64 and 1024 activation rows.
//
// The 34-byte rows are placed 2 bytes into their device buffers (the arena's alignment: the loader packs tensors back
// to back); the packed slices use the 32+4 layout the loader gives the forward and are packed on the host with
// q8_pack_host. The outputs use the chunk pass's layout and strides: the ld-wide chunk row, the 12288-wide gu buffer,
// alpha/LAT offsets, and the attention q row offset by card 1's head0 -- so arbitrary row counts, output offsets and
// strides are exercised.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//     -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src \
//     tools/chonk_q8_proj_test.cu src/gguf.cpp -o /tmp/chonk_q8_proj_test
// Run:
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_q8_proj_test [model.gguf] [--reps N]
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

#include "chonk_q8_proj_mma.cuh"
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
constexpr int kGuMax = 12288;
constexpr int kAttRow = 4096;
constexpr int kLat = 768;

// One output row slice of a Q8_0 tensor: for rows mode rows [row0, row0+n_out) of every column; for cols mode all rows
// with columns [col0, col0+n_in) (col0 a multiple of the 32-value block).
std::vector<uint8_t> extract_slice(const fnx::Tensor& t, bool rows, int row0, int col0, int n_out, int n_in) {
    const int nb_total = (int) (t.ne[0] / 32);
    const int nb = n_in / 32;
    if (rows && col0 != 0 && n_in != (int) t.ne[0]) {
        std::fprintf(stderr, "bad rows slice\n");
        std::exit(1);
    }
    std::vector<uint8_t> out((size_t) n_out * (size_t) nb * 34);
    const uint8_t* const src = (const uint8_t*) t.data;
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
    int layer = 0;
    bool packed = false;
    int n_out = 0, n_in = 0;
    int ystride = 0, ycol = 0;   // the chunk pass's row stride and column offset
    std::vector<uint8_t> host;   // n_out x n_in 34-byte Q8_0 rows
    void* raw_w = nullptr;
    const q8_0_block* w34 = nullptr;
    fnx::q8_pack_view wp{};
    float* x = nullptr;
    q8_1_block* xq = nullptr;
    float* y_ref = nullptr;
    float* y_mma = nullptr;
};

Proj make_proj(const std::string& name, int layer, const fnx::Gguf& gg, bool rows, int row0, int col0, int n_out,
               int n_in, bool packed, int ystride, int ycol, const std::string& tensor = "") {
    const fnx::Tensor& t = gg.t("blk." + std::to_string(layer) + "." + (tensor.empty() ? name : tensor) + ".weight");
    if (t.type != fnx::T_Q8_0) {
        std::fprintf(stderr, "%s: type %s, not Q8_0\n", name.c_str(), fnx::type_name(t.type).c_str());
        std::exit(1);
    }
    Proj p;
    p.name = name;
    p.layer = layer;
    p.packed = packed;
    p.n_out = n_out;
    p.n_in = n_in;
    p.ystride = ystride;
    p.ycol = ycol;
    p.host = extract_slice(t, rows, row0, col0, n_out, n_in);

    if (!packed) {
        // 2 bytes in: the arena packs tensors back to back, so a Q8_0 slice is only 2-byte aligned there
        CUDA_TRY(cudaMalloc(&p.raw_w, p.host.size() + 4));
        uint8_t* dst = (uint8_t*) p.raw_w + 2;
        CUDA_TRY(cudaMemcpy(dst, p.host.data(), p.host.size(), cudaMemcpyHostToDevice));
        p.w34 = (const q8_0_block*) dst;
    } else {
        const size_t nblocks = (size_t) n_out * (size_t) (n_in / 32);
        const size_t bytes = fnx::q8_pack_bytes((int64_t) nblocks);
        std::vector<uint8_t> hpack(bytes);
        fnx::q8_pack_host((const q8_0_block*) p.host.data(), fnx::q8_pack_carve(hpack.data(), (int64_t) nblocks),
                          (int64_t) nblocks);
        CUDA_TRY(cudaMalloc(&p.raw_w, bytes));
        CUDA_TRY(cudaMemcpy(p.raw_w, hpack.data(), bytes, cudaMemcpyHostToDevice));
        p.wp = fnx::q8_pack_carve(p.raw_w, (int64_t) nblocks);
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

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string path = kDefaultGguf;
    int reps_scale = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) {
            reps_scale = std::max(1, std::atoi(argv[++i]));
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        } else {
            path = a;
        }
    }
    fnx::Gguf gg(path);

    // the model's layers: one dense (ffn_up), one MoE (shared expert), one attention (attn_k 256 rows, not GDN's 9216),
    // one GDN mixer (attn_output with the SSM inner width, not attention's 4096 columns)
    int dense_l = -1, moe_l = -1, attn_l = -1, gdn_l = -1;
    for (int l = 0; l < 64; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (dense_l < 0 && gg.tensors().count(p + "ffn_up.weight")) dense_l = l;
        if (moe_l < 0 && gg.tensors().count(p + "ffn_up_shexp.weight")) moe_l = l;
        if (gg.tensors().count(p + "attn_k.weight")) {
            const fnx::Tensor& k = gg.t(p + "attn_k.weight");
            if (attn_l < 0 && k.ne[0] == N && k.nrows() == 256) attn_l = l;
        }
        if (gg.tensors().count(p + "attn_output.weight")) {
            const fnx::Tensor& o = gg.t(p + "attn_output.weight");
            if (gdn_l < 0 && o.ne[0] == 1536 && o.nrows() == N) gdn_l = l;
        }
    }
    if (dense_l < 0 || moe_l < 0 || attn_l < 0 || gdn_l < 0) {
        std::fprintf(stderr, "model: dense %d, moe %d, attn %d, gdn %d: missing a layer kind\n", dense_l, moe_l,
                     attn_l, gdn_l);
        return 1;
    }
    std::printf("layers: dense %d, MoE+shared %d, attention %d, GDN %d; N=%d\n", dense_l, moe_l, attn_l, gdn_l, N);

    // Card 1's slices (the second half of every row/column split), matching chonk_forward.cu's plan, so the row/column
    // offsets are not zero by accident. K/V are the replicated 1-KV-head tensors.
    std::vector<Proj> projs;
    auto add = [&](Proj p) { projs.push_back(std::move(p)); };
    {
        const auto& up = gg.t("blk." + std::to_string(dense_l) + ".ffn_up.weight");
        const auto& dn = gg.t("blk." + std::to_string(dense_l) + ".ffn_down.weight");
        const int up_half = (int) (up.nrows() / 2), dn_half = (int) (dn.ne[0] / 2);
        add(make_proj("ffn_up", dense_l, gg, true, up_half, 0, up_half, N, true, kGuMax, 0));
        add(make_proj("ffn_down", dense_l, gg, false, 0, dn_half, (int) dn.nrows(), dn_half, true, N, 0));
    }
    {
        const std::string p = "blk." + std::to_string(moe_l) + ".";
        const auto& lu = gg.t(p + "ffn_latent_up.weight");
        const auto& us = gg.t(p + "ffn_up_shexp.weight");
        const auto& ds = gg.t(p + "ffn_down_shexp.weight");
        const auto& ld = gg.t(p + "ffn_latent_down.weight");
        const int lu_half = (int) (lu.nrows() / 2), us_half = (int) (us.nrows() / 2), ds_half = (int) (ds.ne[0] / 2);
        add(make_proj("ffn_latent_up", moe_l, gg, true, lu_half, 0, lu_half, (int) lu.ne[0], false, N, lu_half));
        add(make_proj("ffn_up_shexp", moe_l, gg, true, us_half, 0, us_half, N, false, kGuMax, 0));
        add(make_proj("ffn_down_shexp", moe_l, gg, false, 0, ds_half, (int) ds.nrows(), ds_half, false, N, 0));
        // the MoE latent down: whole on each card (COPY), 768 output rows of 3072 values, packed 32+4
        add(make_proj("ffn_latent_down", moe_l, gg, true, 0, 0, (int) ld.nrows(), N, true, kLat, 0));
    }
    {
        const std::string p = "blk." + std::to_string(attn_l) + ".";
        const auto& wq = gg.t(p + "attn_q.weight");
        const auto& wk = gg.t(p + "attn_k.weight");
        const auto& wv = gg.t(p + "attn_v.weight");
        const auto& wo = gg.t(p + "attn_output.weight");
        const int q_half = (int) (wq.nrows() / 2), wo_half = (int) (wo.ne[0] / 2);
        // card 1's query heads start at head 8: the q buffer is 16 heads wide, this card writes 8 at offset 2048
        add(make_proj("attn_q", attn_l, gg, true, q_half, 0, q_half, N, true, kAttRow, q_half));
        add(make_proj("attn_k", attn_l, gg, true, 0, 0, (int) wk.nrows(), N, true, 256, 0));
        add(make_proj("attn_v", attn_l, gg, true, 0, 0, (int) wv.nrows(), N, true, 256, 0));
        add(make_proj("attn_output", attn_l, gg, false, 0, wo_half, (int) wo.nrows(), wo_half, true, N, 0));
    }
    {
        // the GDN output projection: COLS-split card 1's 768 of 1536 columns, 3072 output rows, packed 32+4
        const std::string p = "blk." + std::to_string(gdn_l) + ".";
        const auto& wo = gg.t(p + "attn_output.weight");
        const int wo_half = (int) (wo.ne[0] / 2);
        add(make_proj("gdn_output", gdn_l, gg, false, 0, wo_half, (int) wo.nrows(), wo_half, true, N, 0,
                      "attn_output"));
    }

    const int ts[2] = {64, 1024};
    const int maxT = ts[1];
    std::printf("shapes: %zu projections, outputs with the chunk pass's strides/offsets (packed = 32+4 arena, else 34-byte)\n",
                projs.size());
    for (Proj& p : projs) {
        const int nb = p.n_in / 32;
        std::vector<float> hx((size_t) maxT * (size_t) p.n_in);
        for (int t = 0; t < maxT; ++t)
            for (int i = 0; i < p.n_in; ++i) {
                const double ph = (double) t * 0.017 + (double) i;
                hx[(size_t) t * (size_t) p.n_in + (size_t) i] =
                        (float) (std::sin(ph * 0.7213) + 0.5 * std::sin(ph * 0.1131));
            }
        CUDA_TRY(cudaMalloc((void**) &p.x, hx.size() * sizeof(float)));
        CUDA_TRY(cudaMemcpy(p.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMalloc((void**) &p.xq, (size_t) maxT * (size_t) nb * sizeof(q8_1_block)));
        fnx::chonk::rows_q8_quant(p.x, p.n_in, p.xq, p.n_in, maxT, nullptr);
        const size_t ybytes = (size_t) maxT * (size_t) p.ystride * sizeof(float);
        CUDA_TRY(cudaMalloc((void**) &p.y_ref, ybytes));
        CUDA_TRY(cudaMalloc((void**) &p.y_mma, ybytes));
        CUDA_TRY(cudaMemset(p.y_ref, 0, ybytes));
        CUDA_TRY(cudaMemset(p.y_mma, 0, ybytes));
    }

    // ---- f16 preconversion planes for every shape (packed slices keep their own d plane; 34-byte ones get a
    // converted f32 scale plane), and a switch to arm the registry per projection
    std::vector<__half*> f16w(projs.size(), nullptr);
    std::vector<float*> f16d(projs.size(), nullptr);
    std::vector<fnx::projf16::SliceJob> jobs(projs.size());
    std::vector<double> conv_us(projs.size(), 1e30);
    size_t f16_vbytes = 0, f16_dbytes = 0;
    for (size_t i = 0; i < projs.size(); ++i) {
        Proj& p = projs[i];
        const size_t vb = fnx::projf16::value_bytes(p.n_out, p.n_in);
        const size_t db = p.packed ? 0 : fnx::projf16::scale_bytes(p.n_out, p.n_in);
        f16_vbytes += vb;
        f16_dbytes += db;
        CUDA_TRY(cudaMalloc((void**) &f16w[i], vb));
        if (db > 0) CUDA_TRY(cudaMalloc((void**) &f16d[i], db));
        const void* key = p.packed ? (const void*) p.wp.qs : (const void*) p.w34;
        jobs[i] = {key, f16w[i], p.packed ? p.wp.d : f16d[i], p.n_out, p.n_in, p.packed};
    }
    auto enable_one = [&](int idx, bool on) {
        fnx::projf16::clear();
        if (!on) return;
        const Proj& p = projs[(size_t) idx];
        const void* key = p.packed ? (const void*) p.wp.qs : (const void*) p.w34;
        fnx::projf16::add(key, f16w[(size_t) idx], jobs[(size_t) idx].d, p.n_out, p.n_in);
    };
    Timer tm;
    for (size_t i = 0; i < projs.size(); ++i) {
        for (int w = 0; w < 8; ++w) {
            CUDA_TRY(cudaEventRecord(tm.a));
            fnx::projf16::convert_slices(&jobs[i], 1, nullptr);
            CUDA_TRY(cudaEventRecord(tm.b));
            CUDA_TRY(cudaEventSynchronize(tm.b));
            float ms = 0;
            CUDA_TRY(cudaEventElapsedTime(&ms, tm.a, tm.b));
            conv_us[i] = std::min(conv_us[i], (double) ms * 1000.0);
        }
    }
    std::printf("f16 arena: %.1f MB values + %.1f MB scales for all %zu shapes; conversion us per shape below\n",
                (double) f16_vbytes / (1024.0 * 1024.0), (double) f16_dbytes / (1024.0 * 1024.0), projs.size());

    auto run_ref = [&](Proj& p, int T) {
        if (p.packed)
            fnx::chonk::rows_q8p_mm(p.wp, p.xq, p.y_ref + p.ycol, p.n_out, p.n_in, T, p.ystride, nullptr);
        else
            fnx::chonk::rows_q8_mm(p.w34, p.xq, p.y_ref + p.ycol, p.n_out, p.n_in, T, p.ystride, nullptr);
    };
    auto run_mma = [&](Proj& p, int T, bool dbl) {
        if (p.packed) {
            if (dbl)
                fnx::q8proj::q8p_proj_mma_d(p.wp, p.xq, p.y_mma + p.ycol, p.n_out, p.n_in, T, p.ystride, nullptr);
            else
                fnx::q8proj::q8p_proj_mma(p.wp, p.xq, p.y_mma + p.ycol, p.n_out, p.n_in, T, p.ystride, nullptr);
        } else {
            fnx::q8proj::q8_proj_mma(p.w34, p.xq, p.y_mma + p.ycol, p.n_out, p.n_in, T, p.ystride, nullptr);
        }
    };

    // ---- exactness: the tile against the dp4a chain over every row, both against fp64 on a sample
    for (int ti = 0; ti < 2; ++ti) {
        const int T = ts[ti];
        std::printf("\nexactness at T=%d:\n", T);
        double all_tile = 0.0;
        long long all_diff = 0;
        double all_dp_rel = 0.0, all_mma_rel = 0.0;
        for (size_t pi = 0; pi < projs.size(); ++pi) {
            Proj& p = projs[pi];
            run_ref(p, T);
            CUDA_TRY(cudaDeviceSynchronize());
            const size_t nbuf = (size_t) T * (size_t) p.ystride;
            std::vector<float> ar(nbuf);
            CUDA_TRY(cudaMemcpy(ar.data(), p.y_ref, nbuf * sizeof(float), cudaMemcpyDeviceToHost));
            auto at = [&](const std::vector<float>& v, int t, int r) -> float {
                return v[(size_t) t * (size_t) p.ystride + (size_t) p.ycol + (size_t) r];
            };
            const int nb = p.n_in / 32;
            std::vector<q8_1_block> xh((size_t) T * (size_t) nb);
            CUDA_TRY(cudaMemcpy(xh.data(), p.xq, xh.size() * sizeof(q8_1_block), cudaMemcpyDeviceToHost));
            for (int vi = 0; vi < (p.packed ? 2 : 1); ++vi) {
                const bool dbl = vi == 1;
                run_mma(p, T, dbl);
                CUDA_TRY(cudaDeviceSynchronize());
                std::vector<float> am(nbuf);
                CUDA_TRY(cudaMemcpy(am.data(), p.y_mma, nbuf * sizeof(float), cudaMemcpyDeviceToHost));
                // the f16-staged tile against the source-staged tile: every float's bits must agree
                enable_one((int) pi, true);
                run_mma(p, T, dbl);
                CUDA_TRY(cudaDeviceSynchronize());
                std::vector<float> af(nbuf);
                CUDA_TRY(cudaMemcpy(af.data(), p.y_mma, nbuf * sizeof(float), cudaMemcpyDeviceToHost));
                enable_one((int) pi, false);
                long long nd16 = 0;
                for (size_t k = 0; k < nbuf; ++k)
                    if (std::memcmp(&am[k], &af[k], sizeof(float)) != 0) ++nd16;
                if (nd16 != 0) {
                    std::printf("  FAIL: %s %s f16-stage differs bitwise in %lld floats\n", p.name.c_str(),
                                dbl ? "dbl" : "flt", nd16);
                    ++g_fail;
                }
                float mx = 0.0f;
                long long nd = 0;
                const size_t n = (size_t) T * (size_t) p.n_out;
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < p.n_out; ++r) {
                        const float dv = std::fabs(at(ar, t, r) - at(am, t, r));
                        if (dv > mx) mx = dv;
                        if (dv > 0.0f) ++nd;
                    }
                all_tile = std::max(all_tile, (double) mx);
                all_diff += nd;

                std::mt19937 rng(0x5eedu + (unsigned) T * 131u + (unsigned) p.name.size());
                double dp_abs = 0.0, mma_abs = 0.0, dp_l1 = 0.0, mma_l1 = 0.0;
                for (int s = 0; s < 12; ++s) {
                    const int r = (int) (rng() % (unsigned) p.n_out);
                    const int t = (int) (rng() % (unsigned) T);
                    double ref = 0.0, l1 = 0.0;
                    fp64_row(p.host.data() + (size_t) r * (size_t) nb * 34,
                             xh.data() + (size_t) t * (size_t) nb, nb, &ref, &l1);
                    const double dp = (double) at(ar, t, r);
                    const double mm = (double) at(am, t, r);
                    const double l1s = std::max(1e-30, l1);
                    dp_abs = std::max(dp_abs, std::fabs(dp - ref));
                    mma_abs = std::max(mma_abs, std::fabs(mm - ref));
                    dp_l1 = std::max(dp_l1, std::fabs(dp - ref) / l1s);
                    mma_l1 = std::max(mma_l1, std::fabs(mm - ref) / l1s);
                }
                all_dp_rel = std::max(all_dp_rel, dp_l1);
                all_mma_rel = std::max(all_mma_rel, mma_l1);
                std::printf("  %-9s %-4s %-6s %5d x %4d: tile-dp4a max |diff| %.4g (%lld of %zu differ), "
                            "f16 bitwise %lld differ; fp64 dp4a %.3g (%.2g L1), tile %.3g (%.2g L1)\n",
                            p.name.c_str(), dbl ? "dbl" : "flt", p.packed ? "packed" : "34B", p.n_out, p.n_in,
                            (double) mx, nd, n, nd16, dp_abs, dp_l1, mma_abs, mma_l1);
            }
        }
        std::printf("  all shapes: tile-dp4a max |diff| %.4g (%lld elements differ), fp64 dp4a up to %.2g of L1, "
                    "tile up to %.2g of L1\n",
                    all_tile, all_diff, all_dp_rel, all_mma_rel);
        if (!(all_mma_rel < 1e-6 && all_dp_rel < 1e-6 && all_tile < 1e-4)) {
            std::printf("  FAIL: the tile is not in the dp4a chain's rounding class\n");
            ++g_fail;
        }
    }

    // ---- cost: both paths plus f16-staged tile, min of interleaved windows
    std::printf("\ncost (dp4a -> source tile -> f16 tile), min of 8 interleaved windows (packed: float and double):\n");
    std::printf("  %-9s %-5s %6s %14s %9s %12s %9s %12s %9s %7s %9s\n", "shape", "tile", "T", "dp4a (us)", "TFLOPS",
                "tile (us)", "TFLOPS", "f16 (us)", "TFLOPS", "speedup", "conv (us)");
    for (size_t pi = 0; pi < projs.size(); ++pi) {
        Proj& p = projs[pi];
        for (int ti = 0; ti < 2; ++ti) {
            const int T = ts[ti];
            const int iters = std::max(1, (reps_scale * 1024) / T);
            const int windows = 8;
            run_ref(p, T);
            enable_one((int) pi, false);
            CUDA_TRY(cudaDeviceSynchronize());
            double best_ref = 1e30;
            for (int w = 0; w < windows; ++w) {
                enable_one((int) pi, false);
                if (p.packed) {
                    run_mma(p, T, false);
                    run_mma(p, T, true);
                } else {
                    run_mma(p, T, false);
                }
                const double rf = tm.us([&] { run_ref(p, T); }, iters);
                best_ref = std::min(best_ref, rf);
            }
            for (int vi = 0; vi < (p.packed ? 2 : 1); ++vi) {
                const bool dbl = vi == 1;
                double best_mma = 1e30, best_f16 = 1e30;
                for (int w = 0; w < windows; ++w) {
                    enable_one((int) pi, w & 1);
                    if (w & 1) {
                        best_f16 = std::min(best_f16, tm.us([&] { run_mma(p, T, dbl); }, iters));
                        enable_one((int) pi, false);
                        best_mma = std::min(best_mma, tm.us([&] { run_mma(p, T, dbl); }, iters));
                        best_ref = std::min(best_ref, tm.us([&] { run_ref(p, T); }, iters));
                    } else {
                        best_mma = std::min(best_mma, tm.us([&] { run_mma(p, T, dbl); }, iters));
                        enable_one((int) pi, true);
                        best_f16 = std::min(best_f16, tm.us([&] { run_mma(p, T, dbl); }, iters));
                        enable_one((int) pi, false);
                        best_ref = std::min(best_ref, tm.us([&] { run_ref(p, T); }, iters));
                    }
                }
                enable_one((int) pi, false);
                const double flop = 2.0 * (double) T * (double) p.n_out * (double) p.n_in;
                const double tf_ref = flop / (best_ref * 1e6);
                const double tf_mma = flop / (best_mma * 1e6);
                const double tf_f16 = flop / (best_f16 * 1e6);
                std::printf("  %-9s %-5s %6d %14.1f %9.1f %12.1f %9.1f %12.1f %9.1f %6.2fx %9.1f\n", p.name.c_str(),
                            dbl ? "dbl" : "flt", T, best_ref, tf_ref, best_mma, tf_mma, best_f16, tf_f16,
                            best_mma / best_f16, conv_us[pi]);
            }
        }
    }
    std::printf("\n%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
