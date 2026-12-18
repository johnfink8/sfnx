// chc_nobarrier_test: the barrier-free hyper-connection mix (src/hc_nobarrier.cuh) against chonk's current pair,
// bit for bit, on every real hyper-connection vector of the model.
//
//   read  : elem_hc_read_norm_f4  (decode, one row)  and  rows_hc_read + rows_rms_norm  (a chunk of rows)
//           vs hcn::read_norm<HC> / hcn::read_norm_multi<HC>   -- no grid barrier, no tag, no co-residency
//   write : elem_hc_write         (decode)           and  rows_hc_write               (a chunk)
//           vs hcn::write<HC>
//
// The inputs are the model's own vectors: for each of the 40 layers the hc_*_read / hc_*_mix / hc_*_write weights
// and the norm weight its read feeds, in the order Forward::token calls them (101 reads and 72 writes a token at
// this geometry), plus the head read. The residual streams are deterministic pseudo-random rows of a realistic
// magnitude (the model's activations are not recoverable without running it; none of the arithmetic depends on
// them).
//
// Every output is compared with memcmp: the read's 3072 normed floats and the write's 3 x 3072 mixed floats, for
// every site, at 1, 16 and 64 rows. Then the same set is timed on one V100 (interleaved rounds, min).
//
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets -DFNX_27B=0 \
//       -I src -o /tmp/chc_nobarrier_test tools/chc_nobarrier_test.cu src/gguf.cpp
//   CUDA_VISIBLE_DEVICES=0 /tmp/chc_nobarrier_test [model.gguf]
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_elem_fused.cuh"
#include "../src/chonk_rows.cuh"
#include "../src/hc_nobarrier.cuh"
#include "../src/gguf.hpp"

using namespace fnx;
using fnx::chonk::rows_hc_read;
using fnx::chonk::rows_hc_write;
using fnx::chonk::rows_rms_norm;

namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

namespace {

constexpr int HC = 3;
const std::string kRealModel =
    "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "chc_nobarrier_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

[[noreturn]] void bad(const std::string & what) {
    std::fprintf(stderr, "chc_nobarrier_test: %s\n", what.c_str());
    std::exit(1);
}

float * dev(int n) {
    float * p = nullptr;
    ck(cudaMalloc(&p, (size_t) n * sizeof(float)), "cudaMalloc");
    return p;
}

// a read site: HC stream weights + n norm weights; a write site: HC*HC mix (f32, the loader's f16 conversion) + HC
struct Site {
    size_t a = 0, b = 0;
};

struct Data {
    std::vector<float> r, w, mix, wr;
    std::vector<Site> reads, writes;
    std::vector<std::vector<int>> groups;  // reads Forward::token issues with nothing between them
};

Data load(const std::string & path, int n) {
    Gguf g(path);
    Data d;
    auto add_read = [&](const std::string & rn, const std::string & wn) {
        const Tensor & tr = g.t(rn);
        const Tensor & tw = g.t(wn);
        if (tr.type != T_F32 || tr.ne[0] != HC) bad(rn + ": not F32 HC");
        if (tw.type != T_F32 || tw.ne[0] != n) bad(wn + ": not F32 n");
        const float * rp = (const float *) tr.data;
        const float * wp = (const float *) tw.data;
        Site s{d.r.size(), d.w.size()};
        for (int j = 0; j < HC; ++j) d.r.push_back(rp[j]);
        for (int i = 0; i < n; ++i) d.w.push_back(wp[i]);
        d.reads.push_back(s);
        return (int) d.reads.size() - 1;
    };
    auto add_write = [&](const std::string & mn, const std::string & wn) {
        const Tensor & tm = g.t(mn);
        const Tensor & tw = g.t(wn);
        if (tm.type != T_F16 || tm.nbytes != (size_t) HC * HC * 2) bad(mn + ": not F16 HCxHC");
        if (tw.type != T_F32 || tw.ne[0] != HC) bad(wn + ": not F32 HC");
        const uint16_t * mp = (const uint16_t *) tm.data;
        const float * wp = (const float *) tw.data;
        Site s{d.mix.size(), d.wr.size()};
        for (int i = 0; i < HC * HC; ++i) d.mix.push_back(q8_0_f16_to_f32(mp[i]));
        for (int j = 0; j < HC; ++j) d.wr.push_back(wp[j]);
        d.writes.push_back(s);
    };

    int nl = 0;
    while (g.find("blk." + std::to_string(nl) + ".attn_norm.weight")) ++nl;
    if (nl <= 0) bad("no blk.N layers in " + path);
    int n_moe = 0, n_ffn = 0;
    for (int l = 0; l < nl; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool moe = g.find(p + "hc_moe_read.weight") != nullptr;
        const bool ffn = g.find(p + "hc_ffn_read.weight") != nullptr;
        n_moe += moe;
        n_ffn += ffn;
        std::vector<int> grp;
        if (moe) grp.push_back(add_read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight"));
        grp.push_back(add_read(p + "hc_attn_read.weight", p + "attn_norm.weight"));
        d.groups.push_back(grp);
        add_write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight");
        if (ffn) {
            d.groups.push_back({add_read(p + "hc_ffn_read.weight", p + "ffn_norm.weight")});
            add_write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight");
        }
    }
    d.groups.push_back({add_read("hc_head_read.weight", "output_norm.weight")});
    std::printf("model: %d layers, %d MoE, %d with an FFN  ->  %zu reads, %zu writes a token, %zu read launches\n", nl,
                n_moe, n_ffn, d.reads.size(), d.writes.size(), d.groups.size());
    return d;
}

template <class F>
double bench_ms(F && f, int iters, int rounds = 20) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    f();
    ck(cudaDeviceSynchronize(), "sync");
    double best = 1e30;
    for (int r = 0; r < rounds; ++r) {
        ck(cudaEventRecord(a), "record");
        for (int i = 0; i < iters; ++i) f();
        ck(cudaEventRecord(b), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, (double) ms);
    }
    ck(cudaEventDestroy(a), "destroy");
    ck(cudaEventDestroy(b), "destroy");
    return best;
}

int g_mismatch = 0;

void compare(const char * what, const float * ref, const float * got, size_t n) {
    std::vector<float> a(n), b(n);
    ck(cudaMemcpy(a.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost), "copy ref");
    ck(cudaMemcpy(b.data(), got, n * sizeof(float), cudaMemcpyDeviceToHost), "copy got");
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i)
            if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++diff;
        std::printf("  MISMATCH %s: %zu of %zu floats differ\n", what, diff, n);
        ++g_mismatch;
    }
}

struct Buf {
    float *x = nullptr, *u = nullptr;   // the streams and the mixer's output
    float *y = nullptr, *y2 = nullptr;  // a write's HC streams (new / reference)
    float *m = nullptr, *m2 = nullptr;  // a read's n normed floats (new / reference)
    int rows = 0, n = 0;
    explicit Buf(int r, int nn) : rows(r), n(nn) {
        x = dev(r * HC * n);
        u = dev(r * n);
        y = dev(r * HC * n);
        y2 = dev(r * HC * n);
        m = dev(r * n);
        m2 = dev(r * n);
        std::vector<float> hx((size_t) r * HC * n), hu((size_t) r * n);
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> ud(-3.0f, 3.0f);
        for (float & v : hx) v = ud(rng);
        for (float & v : hu) v = ud(rng);
        ck(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "x");
        ck(cudaMemcpy(u, hu.data(), hu.size() * sizeof(float), cudaMemcpyHostToDevice), "u");
    }
};

__global__ void k_nop() {}

}  // namespace

int main(int argc, char ** argv) {
    std::string path = argc > 1 ? argv[1] : kRealModel;
    const int N = ELEM_N;
    const float eps = ELEM_EPS;

    int devs = 0;
    ck(cudaGetDeviceCount(&devs), "device count");
    if (devs <= 0) bad("no CUDA device");
    ck(cudaSetDevice(0), "set device");

    const Data d = load(path, N);

    float * r_d = dev((int) d.r.size()), * w_d = dev((int) d.w.size());
    float * mix_d = dev((int) d.mix.size()), * wr_d = dev((int) d.wr.size());
    ck(cudaMemcpy(r_d, d.r.data(), d.r.size() * sizeof(float), cudaMemcpyHostToDevice), "r");
    ck(cudaMemcpy(w_d, d.w.data(), d.w.size() * sizeof(float), cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(mix_d, d.mix.data(), d.mix.size() * sizeof(float), cudaMemcpyHostToDevice), "mix");
    ck(cudaMemcpy(wr_d, d.wr.data(), d.wr.size() * sizeof(float), cudaMemcpyHostToDevice), "wr");

    Buf b1(1, N);

    // one output row a read site, for the paired launches
    std::vector<float *> ysite((size_t) d.reads.size());
    for (float *& p : ysite) p = dev(N);

    // ---- bit-identity, 1 row ----------------------------------------------------------------------
    std::printf("bit-identity, 1 row: %zu reads + %zu writes\n", d.reads.size(), d.writes.size());
    for (const Site & s : d.reads) {
        elem_hc_read_norm_f4(b1.x, r_d + s.a, w_d + s.b, b1.m2, N, eps, nullptr);
        hcn::read_norm<HC>(b1.x, HC * N, r_d + s.a, w_d + s.b, b1.m, 1, N, eps, 12, nullptr);
        compare("read_norm/f4", b1.m2, b1.m, N);
    }
    for (const Site & s : d.writes) {
        elem_hc_write(b1.x, mix_d + s.a, wr_d + s.b, b1.u, b1.y2, N, nullptr);
        hcn::write<HC>(b1.x, mix_d + s.a, wr_d + s.b, b1.u, b1.y, 1, N, nullptr);
        compare("write/scalar", b1.y2, b1.y, HC * N);
    }
    ck(cudaDeviceSynchronize(), "sync");

    std::printf("bit-identity, 1 row, paired launches: %zu read launches for %zu reads\n", d.groups.size(),
                d.reads.size());
    for (const std::vector<int> & gr : d.groups) {
        const Site & a = d.reads[(size_t) gr[0]];
        if (gr.size() == 2) {
            const Site & b = d.reads[(size_t) gr[1]];
            hcn::read_norm2<HC>(b1.x, HC * N, r_d + a.a, w_d + a.b, ysite[(size_t) gr[0]], r_d + b.a, w_d + b.b,
                                ysite[(size_t) gr[1]], 1, N, eps, 12, nullptr);
        } else {
            hcn::read_norm<HC>(b1.x, HC * N, r_d + a.a, w_d + a.b, ysite[(size_t) gr[0]], 1, N, eps, 12, nullptr);
        }
        for (const int si : gr) {
            const Site & s = d.reads[(size_t) si];
            elem_hc_read_norm_f4(b1.x, r_d + s.a, w_d + s.b, b1.m2, N, eps, nullptr);
            compare(gr.size() == 2 ? "read_norm2/f4" : "read_norm/f4", b1.m2, ysite[(size_t) si], N);
        }
    }
    ck(cudaDeviceSynchronize(), "sync");

    // ---- bit-identity, 16 and 64 rows (the chunk path) ---------------------------------------------
    for (const int rows : {16, 64}) {
        Buf br(rows, N);
        std::printf("bit-identity, %d rows: %zu reads + %zu writes\n", rows, d.reads.size(), d.writes.size());
        for (const Site & s : d.reads) {
            rows_hc_read(br.x, r_d + s.a, br.m2, rows, N, nullptr);
            rows_rms_norm(br.m2, N, w_d + s.b, br.m, N, rows, N, eps, nullptr);
            hcn::read_norm<HC>(br.x, HC * N, r_d + s.a, w_d + s.b, br.y, rows, N, eps, 1, nullptr);
            compare("read_norm/rows", br.m, br.y, (size_t) rows * N);
        }
        for (const Site & s : d.writes) {
            rows_hc_write(br.x, mix_d + s.a, wr_d + s.b, br.u, br.y2, rows, N, nullptr);
            hcn::write<HC>(br.x, mix_d + s.a, wr_d + s.b, br.u, br.y, rows, N, nullptr);
            compare("write/rows", br.y2, br.y, (size_t) rows * HC * N);
        }
        ck(cudaDeviceSynchronize(), "sync");
    }

    // ---- timing ------------------------------------------------------------------------------------
    const double c_all = (double) (d.reads.size() + d.writes.size());
    const double n_launch_single = (double) (d.reads.size() + d.writes.size());
    const double n_launch_multi = (double) (d.groups.size() + d.writes.size());

    auto ref_token = [&] {
        for (const Site & s : d.reads) elem_hc_read_norm_f4(b1.x, r_d + s.a, w_d + s.b, b1.m2, N, eps, nullptr);
        for (const Site & s : d.writes) elem_hc_write(b1.x, mix_d + s.a, wr_d + s.b, b1.u, b1.y2, N, nullptr);
    };
    auto new_token = [&](int bpr) {
        for (const Site & s : d.reads)
            hcn::read_norm<HC>(b1.x, HC * N, r_d + s.a, w_d + s.b, b1.m, 1, N, eps, bpr, nullptr);
        for (const Site & s : d.writes) hcn::write<HC>(b1.x, mix_d + s.a, wr_d + s.b, b1.u, b1.y, 1, N, nullptr);
    };
    auto new_token_pair = [&](int bpr) {
        for (const std::vector<int> & gr : d.groups) {
            const Site & a = d.reads[(size_t) gr[0]];
            if (gr.size() == 2) {
                const Site & b = d.reads[(size_t) gr[1]];
                hcn::read_norm2<HC>(b1.x, HC * N, r_d + a.a, w_d + a.b, b1.m, r_d + b.a, w_d + b.b, b1.m2, 1, N, eps,
                                    bpr, nullptr);
            } else {
                hcn::read_norm<HC>(b1.x, HC * N, r_d + a.a, w_d + a.b, b1.m, 1, N, eps, bpr, nullptr);
            }
        }
        for (const Site & s : d.writes) hcn::write<HC>(b1.x, mix_d + s.a, wr_d + s.b, b1.u, b1.y, 1, N, nullptr);
    };

    const double nop1 = bench_ms([] { k_nop<<<1, 32>>>(); }, 1, 20);
    const double nop12 = bench_ms([] { k_nop<<<12, 256>>>(); }, 1, 20);
    std::printf("\nan empty kernel: 1 block %.3f us, 12 blocks of 256 %.3f us\n", nop1 * 1000.0, nop12 * 1000.0);

    std::printf("\n%-44s %9s %8s %8s %8s\n", "one token of mix work, m=1", "ms", "us/launch", "launches", "vs now");
    {
        const double rd = bench_ms(ref_token, 1, 20);
        std::printf("%-44s %9.4f %8.3f %8.0f\n", "current: read_norm_f4 + elem_hc_write", rd,
                    rd * 1000.0 / n_launch_single, n_launch_single);
        for (const int bpr : {1, 3, 6, 12}) {
            const double nw = bench_ms([&] { new_token(bpr); }, 1, 20);
            char tag[80];
            std::snprintf(tag, sizeof tag, "new: read_norm(%d blk/row) + write", bpr);
            std::printf("%-44s %9.4f %8.3f %8.0f %7.2f%%\n", tag, nw, nw * 1000.0 / n_launch_single,
                        n_launch_single, 100.0 * (rd - nw) / rd);
        }
        const double nm = bench_ms([&] { new_token_pair(12); }, 1, 20);
        std::printf("%-44s %9.4f %8.3f %8.0f %7.2f%%\n", "new: paired reads (12 blk/row) + write", nm,
                    nm * 1000.0 / n_launch_multi, n_launch_multi, 100.0 * (rd - nm) / rd);
    }
    {
        const double rd = bench_ms(
            [&] {
                for (const Site & s : d.reads)
                    elem_hc_read_norm_f4(b1.x, r_d + s.a, w_d + s.b, b1.m2, N, eps, nullptr);
            },
            1, 20);
        std::printf("\n%-44s %9s %8s %8s\n", "reads alone (101 a token)", "ms", "us/launch", "launches");
        std::printf("%-44s %9.4f %8.3f %8d\n", "current elem_hc_read_norm_f4", rd, rd * 1000.0 / 101.0, 101);
        for (const int bpr : {1, 3, 6, 12}) {
            const double nw = bench_ms(
                [&] {
                    for (const Site & s : d.reads)
                        hcn::read_norm<HC>(b1.x, HC * N, r_d + s.a, w_d + s.b, b1.m, 1, N, eps, bpr, nullptr);
                },
                1, 20);
            char tag[80];
            std::snprintf(tag, sizeof tag, "new read_norm, %d blocks/row", bpr);
            std::printf("%-44s %9.4f %8.3f %8d\n", tag, nw, nw * 1000.0 / 101.0, 101);
        }
        const double nw = bench_ms(
            [&] {
                for (const std::vector<int> & gr : d.groups) {
                    const Site & a = d.reads[(size_t) gr[0]];
                    if (gr.size() == 2) {
                        const Site & b = d.reads[(size_t) gr[1]];
                        hcn::read_norm2<HC>(b1.x, HC * N, r_d + a.a, w_d + a.b, b1.m, r_d + b.a, w_d + b.b, b1.m2, 1,
                                            N, eps, 12, nullptr);
                    } else {
                        hcn::read_norm<HC>(b1.x, HC * N, r_d + a.a, w_d + a.b, b1.m, 1, N, eps, 12, nullptr);
                    }
                }
            },
            1, 20);
        std::printf("%-44s %9.4f %8.3f %8zu\n", "new read_norm2 pairs, 12 blocks/row", nw,
                    nw * 1000.0 / (double) d.groups.size(), d.groups.size());
    }

    std::printf("\n%-44s %9s %9s %9s\n", "one chunk of mix work", "current", "new", "change");
    for (const int rows : {16, 64}) {
        Buf br(rows, N);
        auto rf = [&] {
            for (const Site & s : d.reads) {
                rows_hc_read(br.x, r_d + s.a, br.m2, rows, N, nullptr);
                rows_rms_norm(br.m2, N, w_d + s.b, br.m, N, rows, N, eps, nullptr);
            }
            for (const Site & s : d.writes)
                rows_hc_write(br.x, mix_d + s.a, wr_d + s.b, br.u, br.y2, rows, N, nullptr);
        };
        auto nw = [&] {
            for (const Site & s : d.reads)
                hcn::read_norm<HC>(br.x, HC * N, r_d + s.a, w_d + s.b, br.y, rows, N, eps, 1, nullptr);
            for (const Site & s : d.writes)
                hcn::write<HC>(br.x, mix_d + s.a, wr_d + s.b, br.u, br.y, rows, N, nullptr);
        };
        const double rd = bench_ms(rf, 1, 10);
        const double nd = bench_ms(nw, 1, 10);
        char tag[80];
        std::snprintf(tag, sizeof tag, "%d rows: reads + writes", rows);
        std::printf("%-44s %9.4f %9.4f %8.2f%%\n", tag, rd, nd, 100.0 * (rd - nd) / rd);
    }
    (void) c_all;

    // ---- secondary: the same split at the production engine's 27B shape (HC = 4, n = 5120) -------------
    // No reference kernel of that shape exists in this tree (the 27B's hyper-connections go through the
    // Flash-Next engine's own path), so the baseline here is this header's one-block form -- the elem form's
    // shape -- run on the same data. It answers "does the split still pay at four streams and 5120?".
    {
        constexpr int N4 = 5120, HC4 = 4;
        float * x4 = dev(HC4 * N4), * w4 = dev(N4), * y4 = dev(N4), * y4b = dev(N4), * r4 = dev(HC4);
        std::vector<float> hx((size_t) HC4 * N4), hw((size_t) N4), hr((size_t) HC4);
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
        for (float & v : hx) v = ud(rng);
        for (float & v : hw) v = 0.5f + 0.5f * ud(rng);
        for (float & v : hr) v = ud(rng) * 0.1f;
        ck(cudaMemcpy(x4, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "x4");
        ck(cudaMemcpy(w4, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice), "w4");
        ck(cudaMemcpy(r4, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice), "r4");
        std::printf("\nHC=4, n=5120, one read (the elem form's one block vs the split)\n");
        for (const int bpr : {1, 2, 4, 8, 12, 16, 20}) {
            const double ms = bench_ms(
                [&] { hcn::read_norm<HC4>(x4, HC4 * N4, r4, w4, y4, 1, N4, eps, bpr, nullptr); }, 20, 20);
            std::printf("  %2d blocks/row: %7.3f us\n", bpr, ms * 1000.0 / 20.0);
        }
        hcn::read_norm<HC4>(x4, HC4 * N4, r4, w4, y4, 1, N4, eps, 1, nullptr);
        hcn::read_norm<HC4>(x4, HC4 * N4, r4, w4, y4b, 1, N4, eps, 12, nullptr);
        compare("read_norm(HC=4) 12 vs 1 block", y4, y4b, N4);
    }

    std::printf("\n%s\n", g_mismatch == 0 ? "bit-identical: every read and write matched memcmp"
                                          : "FAILURES: see MISMATCH lines above");
    return g_mismatch == 0 ? 0 : 1;
}
