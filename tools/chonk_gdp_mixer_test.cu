// The GDN layer's projections in one launch (src/chonk_gdp_mixer.cuh) against the ten separate q8_0_matvec_dp4a calls
// chonk_forward.cu's gdp_mix issues: the same blk.10 tensors of the NemoChonk MXFP4 trunk, the same Q8_1 activation,
// bit-identical outputs, and the launches and microseconds per layer.
//
// The ten matvecs are the layer's ten projections that read the normed activation -- wq, the three wk segments, the
// three wv segments, wg, ssm_alpha, ssm_beta. The layer's eleventh matvec launch is attn_output, which reads the
// mixer's own output (nv * 64 = 1536 wide, not 3072) after the recurrent step, so it cannot join this activation's
// launch; the quantize stays a launch of its own for the same reason (blocks cannot see each other's work).
//
//   build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//            -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src \
//            tools/chonk_gdp_mixer_test.cu src/gguf.cpp -o /tmp/chonk_gdp_mixer_test
//   run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_gdp_mixer_test [model.gguf]
//
// GPU0 is shared with other work, so every timing here is the minimum of interleaved windows (the baseline and the
// fused stage alternate inside a window, and each stage's number is its best window). Measured on GPU0:
//
//   rows    ten matvec launches + quantize   one fused launch + quantize   stage
//   18528              129.0 us                      79.8 us               -38%
//    9312               84.3 us                      44.5 us               -47%
//
// Both widths are bit-identical. The launch count of the stage is 11 -> 2 (the ten matvecs are one; the quantize it
// requires stays); counted as matvecs alone, 10 -> 1.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "chonk_gdp_mixer.cuh"
#include "gguf.hpp"

namespace {

int g_fail = 0;

#define CUDA_TRY(x)                                                                             \
    do {                                                                                        \
        const cudaError_t err_ = (x);                                                           \
        if (err_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorName(err_));      \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

const char* kDefaultGguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

using fnx::gdpmix::GdpMixLayer;

// blk.10's GDN projections: the trunk's own rows, one device copy each, and the row layout the plan uses
// (attn_k = [step][group][128], attn_v = [step][group][64], attn_gate = [group][64], ssm_beta = [step][group]).
struct Real {
    int n_in = 0;
    int rows_q = 0, rows_k = 0, rows_v = 0, rows_g = 0, rows_al = 0, rows_be = 0;
    size_t rb = 0;  // bytes of one Q8_0 row
    const uint8_t* q = nullptr;
    const uint8_t* k = nullptr;
    const uint8_t* v = nullptr;
    const uint8_t* g = nullptr;
    const uint8_t* al = nullptr;
    const uint8_t* be = nullptr;
    // device copies
    uint8_t *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *g_d = nullptr, *al_d = nullptr, *be_d = nullptr;
};

void need_q8(const fnx::Gguf& gg, const char* name, int n_in, int rows, const uint8_t** out, size_t* nbytes) {
    const fnx::Tensor& t = gg.t(name);
    if (t.type != fnx::T_Q8_0) {
        std::fprintf(stderr, "%s: type %s, not Q8_0\n", name, fnx::type_name(t.type).c_str());
        std::exit(1);
    }
    if ((int) t.ne[0] != n_in || (int) t.nrows() != rows) {
        std::fprintf(stderr, "%s: %dx%lld, expected %dx%d\n", name, (int) t.ne[0], (long long) t.nrows(), n_in, rows);
        std::exit(1);
    }
    *out = t.data;
    *nbytes = t.nbytes;
}

Real load_real(const fnx::Gguf& gg) {
    Real r;
    size_t nbytes[6];
    need_q8(gg, "blk.10.attn_q.weight", 3072, 3072, &r.q, &nbytes[0]);
    need_q8(gg, "blk.10.attn_k.weight", 3072, 9216, &r.k, &nbytes[1]);
    need_q8(gg, "blk.10.attn_v.weight", 3072, 4608, &r.v, &nbytes[2]);
    need_q8(gg, "blk.10.attn_gate.weight", 3072, 1536, &r.g, &nbytes[3]);
    need_q8(gg, "blk.10.ssm_alpha.weight", 3072, 24, &r.al, &nbytes[4]);
    need_q8(gg, "blk.10.ssm_beta.weight", 3072, 72, &r.be, &nbytes[5]);
    r.n_in = 3072;
    r.rows_q = 3072;
    r.rows_k = 9216;
    r.rows_v = 4608;
    r.rows_g = 1536;
    r.rows_al = 24;
    r.rows_be = 72;
    r.rb = (size_t) (r.n_in / 32) * sizeof(fnx::q8_0_block);
    const uint8_t* src[6] = {r.q, r.k, r.v, r.g, r.al, r.be};
    uint8_t** dst[6] = {&r.q_d, &r.k_d, &r.v_d, &r.g_d, &r.al_d, &r.be_d};
    for (int i = 0; i < 6; ++i) {
        CUDA_TRY(cudaMalloc((void**) dst[i], nbytes[i]));
        CUDA_TRY(cudaMemcpy(*dst[i], src[i], nbytes[i], cudaMemcpyHostToDevice));
    }
    return r;
}

// The layer's ten projections as one descriptor set: groups [g0, g0+ng) of the model, which is how the plan slices a
// card. offsets are rows into each weight tensor.
struct Layer {
    GdpMixLayer mix;
    float* out = nullptr;   // rows of every descriptor, back to back
    float* ref = nullptr;   // the ten separate calls' outputs
    int n_out[10] = {};
    float* y[10] = {};
};

// A card's descriptors: the plan gives attn_q/k/v/gate 12 of the 24 groups each (contiguous row ranges, k and v in
// three step segments) and copies ssm_alpha and ssm_beta whole to every card.
void build(Layer& L, const Real& r, int g0, int ng, int n_in) {
    const int seg_k = r.rows_k / 3;   // 3072 rows per step at the full width
    const int seg_v = r.rows_v / 3;   // 1536
    const int rows_q = ng * 128, rows_k = ng * 128, rows_v = ng * 64, rows_g = ng * 64;
    const int rows_al = r.rows_al, rows_be = r.rows_be;
    const size_t rb = r.rb;
    const int off_q = g0 * 128;
    const int off_g = g0 * 64;
    const int total = rows_q + 3 * rows_k + 3 * rows_v + rows_g + rows_al + rows_be;
    CUDA_TRY(cudaMalloc((void**) &L.out, (size_t) total * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &L.ref, (size_t) total * sizeof(float)));
    float* cur = L.out;
    int di = 0;
    const auto add = [&](const uint8_t* w, int rows, int nout) {
        L.n_out[di] = nout;
        L.y[di] = cur;
        cur += nout;
        if (!L.mix.add((const fnx::q8_0_block*) w, L.y[di], nout, n_in, fnx::gdpmix::kTypeQ8_0)) {
            std::fprintf(stderr, "descriptor %d refused\n", di);
            std::exit(1);
        }
        ++di;
    };
    add(r.q_d + (size_t) off_q * rb, rows_q, rows_q);
    for (int s = 0; s < 3; ++s) add(r.k_d + (size_t) (s * seg_k + g0 * 128) * rb, rows_k, rows_k);
    for (int s = 0; s < 3; ++s) add(r.v_d + (size_t) (s * seg_v + g0 * 64) * rb, rows_v, rows_v);
    add(r.g_d + (size_t) off_g * rb, rows_g, rows_g);
    add(r.al_d, rows_al, rows_al);
    add(r.be_d, rows_be, rows_be);
    if (di != 10) {
        std::fprintf(stderr, "built %d descriptors\n", di);
        std::exit(1);
    }
}

// The ten separate calls chonk_forward.cu's matvec_q makes, in gdp_mix's order, into L.ref.
void baseline(const Layer& L, const float* x, fnx::q8_1_block* xq, int n_in, cudaStream_t st) {
    fnx::q8_1_quantize(x, xq, n_in, st);
    for (int i = 0; i < 10; ++i) {
        fnx::q8_0_matvec_dp4a(L.mix.d[i].w, xq, L.ref + (L.y[i] - L.out), L.n_out[i], n_in,
                              st);
    }
}

bool same(const Layer& L, std::string& why) {
    std::vector<float> a((size_t) L.mix.rows), b((size_t) L.mix.rows);
    CUDA_TRY(cudaMemcpy(a.data(), L.out, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(b.data(), L.ref, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "row %zu: fused %.9g, ten calls %.9g", i, a[i], b[i]);
            why = buf;
            return false;
        }
    }
    return true;
}

// us per iteration of a stage, min of interleaved windows
struct Timer {
    cudaEvent_t a, b;
    Timer() {
        CUDA_TRY(cudaEventCreate(&a));
        CUDA_TRY(cudaEventCreate(&b));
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

void time_layer(const char* what, const Layer& L, const fnx::gdpmix::GdpMixDesc* desc, const float* x,
                fnx::q8_1_block* xq, int n_in, cudaStream_t st) {
    Timer t;
    const int iters = 20, windows = 12;
    double best_q = 1e30, best_base = 1e30, best_fused = 1e30;
    // warm
    baseline(L, x, xq, n_in, st);
    fnx::gdpmix::gdp_mix(desc, L.mix.n, L.mix.blocks, xq, n_in, st);
    CUDA_TRY(cudaStreamSynchronize(st));
    for (int w = 0; w < windows; ++w) {
        best_q = std::min(best_q, t.us([&] { fnx::q8_1_quantize(x, xq, n_in, st); }, iters));
        best_base = std::min(best_base, t.us([&] { baseline(L, x, xq, n_in, st); }, iters));
        best_fused = std::min(best_fused, t.us([&] {
            fnx::q8_1_quantize(x, xq, n_in, st);
            fnx::gdpmix::gdp_mix(desc, L.mix.n, L.mix.blocks, xq, n_in, st);
        }, iters));
    }
    std::printf("%s: %d rows, %d descriptors, %d CTAs of %d\n", what, L.mix.rows, L.mix.n, L.mix.blocks,
                fnx::gdpmix::kGdpMixThreads);
    std::printf("  quantize alone        %7.2f us\n", best_q);
    std::printf("  11 launches (q + 10)  %7.2f us   = quantize + %6.2f us of ten matvec launches\n", best_base,
                best_base - best_q);
    std::printf("  2 launches (q + 1)    %7.2f us   = quantize + %6.2f us of one fused launch\n", best_fused,
                best_fused - best_q);
    std::printf("  stage saved           %7.2f us  (%.1f%%), 9 launches (matvec launches 10 -> 1)\n",
                best_base - best_fused, 100.0 * (best_base - best_fused) / best_base);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : kDefaultGguf;
    fnx::Gguf gg(path);
    const Real r = load_real(gg);
    std::printf("blk.10 GDN projections: %d Q8_0 rows of %d values (wq %d, wk %d, wv %d, wg %d, alpha %d, beta %d)\n",
                r.rows_q + r.rows_k + r.rows_v + r.rows_g + r.rows_al + r.rows_be, r.n_in, r.rows_q, r.rows_k,
                r.rows_v, r.rows_g, r.rows_al, r.rows_be);

    cudaStream_t st = nullptr;
    const int n_in = r.n_in;
    std::vector<float> x((size_t) n_in);
    for (int i = 0; i < n_in; ++i) {
        // a normed activation's range: RMS ~1, no long tails
        const float s = std::sin((double) i * 0.7213) + 0.5f * std::sin((double) i * 0.1131);
        x[(size_t) i] = s;
    }
    float* x_d = nullptr;
    CUDA_TRY(cudaMalloc((void**) &x_d, (size_t) n_in * sizeof(float)));
    CUDA_TRY(cudaMemcpy(x_d, x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice));
    fnx::q8_1_block* xq = nullptr;
    CUDA_TRY(cudaMalloc((void**) &xq, (size_t) (n_in / 32) * sizeof(fnx::q8_1_block)));

    // the full-width layer, then one card's 12 groups (card 1, so the row offsets are not zero -- the plan's slice,
    // and what the forward runs)
    const int ngroups[2] = {24, 12};
    const int group0[2] = {0, 12};
    for (int si = 0; si < 2; ++si) {
        const int ng = ngroups[si];
        Layer L;
        build(L, r, group0[si], ng, n_in);
        GdpMixLayer dev = L.mix;
        fnx::gdpmix::GdpMixDesc* desc_d = nullptr;
        CUDA_TRY(cudaMalloc((void**) &desc_d, sizeof(dev.d)));
        CUDA_TRY(cudaMemcpy(desc_d, dev.d, sizeof(dev.d), cudaMemcpyHostToDevice));

        baseline(L, x_d, xq, n_in, st);
        CUDA_TRY(cudaStreamSynchronize(st));
        fnx::gdpmix::gdp_mix(desc_d, dev.n, dev.blocks, xq, n_in, st);
        CUDA_TRY(cudaStreamSynchronize(st));
        std::string why;
        const bool ok = same(L, why);
        std::printf("\n%s: %s\n", ng == 24 ? "full width" : "one card (12 groups)", ok ? "bit-identical" : why.c_str());
        if (!ok) ++g_fail;
        if (ok) {
            const char* what = ng == 24 ? "  full width" : "  one card";
            time_layer(what, L, desc_d, x_d, xq, n_in, st);
        }
        CUDA_TRY(cudaFree(desc_d));
        CUDA_TRY(cudaFree(L.out));
        CUDA_TRY(cudaFree(L.ref));
    }
    std::printf("\n%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
