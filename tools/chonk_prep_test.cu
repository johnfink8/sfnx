// The prep stage's fused read + RMSNorm + Q8_1 quantization kernels (src/chonk_rows.cuh,
// rows_hc_norm_q8 / rows_hc_norm2_q8) against the three-launch sequence they replace, bit for bit, then the
// pass's prep mix before and after with ms and GB/s.
//
//   bin/chonk_prep_test [model.gguf]
//
// Bit-identity is memcmp over every output buffer (the normed float rows where a consumer reads them, and the
// q8_1 blocks), on the model's own prep weights when a GGUF is given and on deterministic synthetic weights
// otherwise, across shapes the pass uses (T = 1..2418, N = 3072) and edge rows (all zero, -0.0, tiny, huge,
// clamp boundary, one-large-element blocks). The scalar fallback path (misaligned / non-128-multiple shape) is
// checked the same way.
//
// The timing mix is the model's 2418-row pass per card: 40 layers, 12 without MoE and 28 MoE (8 with attention)
// = 100 residual-stream read sites (40 attention/mixer, 28 MoE shortcuts, 32 FFN) and 72 quantizations that the
// prep stage did (40 mixer quant, 32 FFN quant), plus the 28 MoE-shortcut quantizations that used to run in the
// MoE stage and the fused prep now absorbs. Before: 100x (rows_hc_read + rows_rms_norm) + 72x rows_q8_quant
// (+ 28x for the shortcut quant). After: 12 non-MoE single fused + 32 FFN single fused + 28 MoE dual fused.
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

#include "../src/chonk_elem.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/chonk_rows.cuh"
#include "../src/gguf.hpp"

namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

using namespace fnx;
using fnx::q8_1_block;
using fnx::chonk::rows_hc_norm_q8;
using fnx::chonk::rows_hc_norm2_q8;
using fnx::chonk::rows_hc_read;
using fnx::chonk::rows_q8_quant;
using fnx::chonk::rows_rms_norm;

namespace {

constexpr int N = ELEM_N;
constexpr int HC = ELEM_HC;

int g_fail = 0;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Buf {
    void * p = nullptr;
    size_t bytes = 0;
    explicit Buf(size_t b) : bytes(b) {
        ck(cudaMalloc(&p, b > 0 ? b : 1), "cudaMalloc");
    }
    ~Buf() {
        if (p) cudaFree(p);
    }
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
};

size_t q8_bytes(int n, int T) { return (size_t) T * (size_t) (n / Q8_0_QK) * sizeof(q8_1_block); }

// Deterministic activation holding the pass's 3 residual streams per row and the edge patterns the arithmetic
// has special paths for (zero block -> d = 1, clamp boundary, tiny/huge scales, signed zeros).
std::vector<float> make_input(int n, int T, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.25f, 1.75f);
    std::vector<float> x((size_t) T * 3 * n, 0.0f);
    for (int t = 0; t < T; ++t) {
        float * row = x.data() + (size_t) t * 3 * n;
        const int kind = t % 16;
        for (int s = 0; s < 3; ++s) {
            for (int i = 0; i < n; ++i) {
                const int b = i / 32;
                float v = nd(rng);
                if (kind == 0) v = 0.0f;
                else if (kind == 1) v = -0.0f;
                else if (kind == 2) v = 1e-30f * v;
                else if (kind == 3) v = 1e20f * v;
                else if (kind == 4) {
                    // one large element per block, rest tiny: block max from one lane, rint/recip edges
                    v = 1e-6f * v;
                    if (i % 32 == (b % 32)) v = ((b & 1) ? -1.0f : 1.0f);
                } else if (kind == 5) {
                    // values at the quantizer's clamp boundary
                    v = (i % 32 == 0) ? ((b & 1) ? -127.0f : 127.0f) : v * (float) (i % 32) / 16.0f;
                } else if (kind == 6) {
                    // whole blocks zero while the row's norm is nonzero
                    if ((b % 3) == 0) v = 0.0f;
                } else {
                    v *= (0.25f + (b % 7) * 0.5f);
                }
                row[(size_t) s * n + i] = v;
            }
        }
    }
    return x;
}

std::vector<float> make_weights(int n, uint32_t seed, bool read) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    if (read) {
        std::vector<float> r(HC);
        for (int j = 0; j < HC; ++j) r[(size_t) j] = 0.05f + 0.3f * std::fabs(nd(rng));
        return r;
    }
    std::vector<float> w((size_t) n);
    for (int i = 0; i < n; ++i) w[(size_t) i] = ud(rng) + 0.1f * nd(rng);
    return w;
}

// Where the model's prep weights come from, if a GGUF is given: the first layer's read/norm weights are copied
// per site into contiguous device arrays, enough to exercise the real magnitudes.
struct Weights {
    std::vector<float> r0, r1, w0, w1;
};

bool load_model_weights(const std::string & path, int n, Weights & w) {
    Gguf g(path);
    const std::string p = "blk.0.";
    if (g.find(p + "hc_attn_read.weight") == nullptr) return false;
    const Tensor & tr = g.t(p + "hc_attn_read.weight");
    const Tensor & tw = g.t(p + "attn_norm.weight");
    if (tr.type != T_F32 || tr.ne[0] != HC || tw.type != T_F32 || tw.ne[0] != n) return false;
    const float * rp = (const float *) tr.data;
    const float * wp = (const float *) tw.data;
    w.r0.assign(rp, rp + HC);
    w.r1 = {};
    // use hc_ffn_read/hc_ffn_mix? a second read of the same layer if present, else a perturbed copy
    if (g.find(p + "hc_moe_read.weight") != nullptr) {
        const Tensor & tr1 = g.t(p + "hc_moe_read.weight");
        const Tensor & tw1 = g.t(p + "ffn_pre_exp_norm.weight");
        const float * rp1 = (const float *) tr1.data;
        const float * wp1 = (const float *) tw1.data;
        w.r1.assign(rp1, rp1 + HC);
        w.w1.assign(wp1, wp1 + n);
    } else {
        w.r1.resize(HC);
        for (int j = 0; j < HC; ++j) w.r1[(size_t) j] = w.r0[(size_t) j] * 0.9f + 0.01f;
        w.w1.resize((size_t) n);
        for (int i = 0; i < n; ++i) w.w1[(size_t) i] = wp[i] * 0.95f + 0.02f;
    }
    w.w0.assign(wp, wp + n);
    return true;
}

void compare_bytes(const char * what, const void * ref, const void * got, size_t bytes) {
    std::vector<uint8_t> a(bytes), b(bytes);
    ck(cudaMemcpy(a.data(), ref, bytes, cudaMemcpyDeviceToHost), "copy ref");
    ck(cudaMemcpy(b.data(), got, bytes, cudaMemcpyDeviceToHost), "copy got");
    if (std::memcmp(a.data(), b.data(), bytes) == 0) return;
    size_t first = 0;
    for (; first < bytes; ++first)
        if (a[first] != b[first]) break;
    size_t ndiff = 0;
    for (size_t i = 0; i < bytes; ++i) ndiff += a[i] != b[i];
    std::printf("  MISMATCH %s (shape %zu bytes): %zu bytes differ, first at %zu (ref %02x got %02x)\n", what, bytes,
                ndiff, first, a[first], b[first]);
    ++g_fail;
}

void compare_floats(const char * what, const float * ref, const float * got, size_t n) {
    std::vector<float> a(n), b(n);
    ck(cudaMemcpy(a.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost), "copy ref");
    ck(cudaMemcpy(b.data(), got, n * sizeof(float), cudaMemcpyDeviceToHost), "copy got");
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0) return;
    size_t ndiff = 0, first = 0;
    bool have = false;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (!have) {
                first = i;
                have = true;
            }
            ++ndiff;
        }
    }
    std::printf("  MISMATCH %s: %zu of %zu floats differ, first at %zu (ref %.9g got %.9g)\n", what, ndiff, n, first,
                a[first], b[first]);
    ++g_fail;
}

// old three-launch sequence for one site
void old_one(const float * x, const float * r, const float * w, float * m, float * y, q8_1_block * xq, int T, int n,
             float eps, bool quant) {
    rows_hc_read(x, r, m, T, n, nullptr);
    rows_rms_norm(m, n, w, y, n, T, n, eps, nullptr);
    if (quant) rows_q8_quant(y, n, xq, n, T, nullptr);
}

// Bit-identity: single-site (veiled normed buffer or null) and dual-site, both the vector and scalar paths.
void check_shapes(const Weights & wt, const std::vector<float> & xh, int T, int n, bool y_null) {
    const size_t xb = (size_t) T * 3 * n * sizeof(float), yb = (size_t) T * n * sizeof(float);
    const size_t qb = q8_bytes(n, T);
    Buf bx(xb), br0(HC * sizeof(float)), br1(HC * sizeof(float)), bw0((size_t) n * sizeof(float)),
        bw1((size_t) n * sizeof(float));
    Buf bm(yb), by0(yb), by1(yb), by0n(yb), by1n(yb), bxq0(qb), bxq1(qb), bxq0n(qb), bxq1n(qb);
    ck(cudaMemcpy(bx.p, xh.data(), xb, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(br0.p, wt.r0.data(), HC * sizeof(float), cudaMemcpyHostToDevice), "r0");
    ck(cudaMemcpy(br1.p, wt.r1.data(), HC * sizeof(float), cudaMemcpyHostToDevice), "r1");
    ck(cudaMemcpy(bw0.p, wt.w0.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "w0");
    ck(cudaMemcpy(bw1.p, wt.w1.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "w1");
    const float eps = ELEM_EPS;
    const float * x = (const float *) bx.p;
    const float * r0 = (const float *) br0.p, * r1 = (const float *) br1.p;
    const float * w0 = (const float *) bw0.p, * w1 = (const float *) bw1.p;
    float * m = (float *) bm.p;
    float * y0 = (float *) by0.p, * y1 = (float *) by1.p;
    float * y0n = (float *) by0n.p, * y1n = (float *) by1n.p;
    q8_1_block * xq0 = (q8_1_block *) bxq0.p, * xq1 = (q8_1_block *) bxq1.p;
    q8_1_block * xq0n = (q8_1_block *) bxq0n.p, * xq1n = (q8_1_block *) bxq1n.p;

    old_one(x, r0, w0, m, y0, xq0, T, n, eps, true);
    rows_hc_norm_q8(x, 3 * n, r0, w0, y_null ? nullptr : y0n, n, xq0n, T, n, eps, nullptr);
    if (!y_null) compare_floats("single y", y0, y0n, (size_t) T * n);
    compare_bytes("single xq", xq0, xq0n, qb);

    // dual: site 0 -> y0/xq0, site 1 -> y1/xq1 (and the null-y1 variant)
    old_one(x, r0, w0, m, y0, xq0, T, n, eps, true);
    old_one(x, r1, w1, m, y1, xq1, T, n, eps, true);
    rows_hc_norm2_q8(x, 3 * n, r0, w0, y0n, n, xq0n, r1, w1, y_null ? nullptr : y1n, n, xq1n, T, n, eps, nullptr);
    compare_floats("dual y0", y0, y0n, (size_t) T * n);
    if (!y_null) compare_floats("dual y1", y1, y1n, (size_t) T * n);
    compare_bytes("dual xq0", xq0, xq0n, qb);
    compare_bytes("dual xq1", xq1, xq1n, qb);
    ck(cudaDeviceSynchronize(), "sync");
}

template <class F>
double bench_ms(F && f, int iters, int rounds) {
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

// The prep stage's bytes per card for a chunk of T rows (before / after, N = 3072).
struct Bytes {
    double before = 0.0, before_full = 0.0, after = 0.0;
};

Bytes prep_bytes(int T, int n) {
    const double xrow = (double) 3 * n * 4.0;  // the three residual streams one row
    const double frow = (double) n * 4.0;      // one normed float row
    const double qrow = (double) (n / Q8_0_QK) * sizeof(q8_1_block);
    Bytes b;
    // before: 100x (read x + write m; read m + write y) + 72x (read y + write xq)
    b.before = 100.0 * (xrow + frow + 2.0 * frow) * T + 72.0 * (frow + qrow) * T;
    // + the 28 shortcut quantizations that used to run in the MoE stage
    b.before_full = b.before + 28.0 * (frow + qrow) * T;
    // after: 44 single (read x + write xq) + 20 dual non-attn (read x + write y0 + 2 xq) +
    //        8 dual attn (read x + write y0 + y1 + 2 xq)
    b.after = 44.0 * (xrow + qrow) * T + 20.0 * (xrow + frow + 2.0 * qrow) * T +
              8.0 * (xrow + 2.0 * frow + 2.0 * qrow) * T;
    return b;
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    cudaSetDevice(0);
    Weights wt;
    bool real = false;
    if (argc > 1) real = load_model_weights(argv[1], N, wt);
    if (!real) {
        wt.r0 = make_weights(N, 1, true);
        wt.r1 = make_weights(N, 2, true);
        wt.w0 = make_weights(N, 3, false);
        wt.w1 = make_weights(N, 4, false);
    }
    std::printf("chonk_prep_test: %s weights, N %d\n", real ? "model" : "synthetic", N);

    // ---- bit-identity over the pass's shapes and a few edge shapes -------------------------------
    for (int T : {1, 7, 16, 64, 370, 1024, 2418}) {
        const std::vector<float> xh = make_input(N, T, 0x51u + (uint32_t) T);
        check_shapes(wt, xh, T, N, false);
        check_shapes(wt, xh, T, N, true);
    }
    // the scalar fallback: misaligned x forces VEC=false even at N=3072 (old and new see the same pointer)
    {
        const int T = 37, n = N;
        const std::vector<float> xh = make_input(n, T, 0x99u);
        const size_t yb = (size_t) T * n * sizeof(float), qb = q8_bytes(n, T);
        Buf bxp((size_t) T * 3 * n * sizeof(float) + 64), bxq0(qb), bxq1(qb), bxq0n(qb), bxq1n(qb);
        Buf br0(HC * sizeof(float)), br1(HC * sizeof(float)), bw0((size_t) n * sizeof(float)),
            bw1((size_t) n * sizeof(float)), bm(yb), by0(yb), by1(yb), by0n(yb), by1n(yb);
        // place x at a 4-byte (not 16-byte) offset so the launcher picks the scalar path
        float * x = (float *) ((uint8_t *) bxp.p + 4);
        ck(cudaMemcpy(x, xh.data(), (size_t) T * 3 * n * sizeof(float), cudaMemcpyHostToDevice), "x");
        ck(cudaMemcpy(br0.p, wt.r0.data(), HC * sizeof(float), cudaMemcpyHostToDevice), "r0");
        ck(cudaMemcpy(br1.p, wt.r1.data(), HC * sizeof(float), cudaMemcpyHostToDevice), "r1");
        ck(cudaMemcpy(bw0.p, wt.w0.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "w0");
        ck(cudaMemcpy(bw1.p, wt.w1.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "w1");
        old_one(x, (const float *) br0.p, (const float *) bw0.p, (float *) bm.p, (float *) by0.p,
                (q8_1_block *) bxq0.p, T, n, ELEM_EPS, true);
        old_one(x, (const float *) br1.p, (const float *) bw1.p, (float *) bm.p, (float *) by1.p,
                (q8_1_block *) bxq1.p, T, n, ELEM_EPS, true);
        rows_hc_norm_q8(x, 3 * n, (const float *) br0.p, (const float *) bw0.p, (float *) by0n.p, n,
                        (q8_1_block *) bxq0n.p, T, n, ELEM_EPS, nullptr);
        compare_floats("scalar single y", (const float *) by0.p, (const float *) by0n.p, (size_t) T * n);
        compare_bytes("scalar single xq", bxq0.p, bxq0n.p, qb);
        rows_hc_norm2_q8(x, 3 * n, (const float *) br0.p, (const float *) bw0.p, (float *) by0n.p, n,
                         (q8_1_block *) bxq0n.p, (const float *) br1.p, (const float *) bw1.p,
                         (float *) by1n.p, n, (q8_1_block *) bxq1n.p, T, n, ELEM_EPS, nullptr);
        compare_floats("scalar dual y0", (const float *) by0.p, (const float *) by0n.p, (size_t) T * n);
        compare_floats("scalar dual y1", (const float *) by1.p, (const float *) by1n.p, (size_t) T * n);
        compare_bytes("scalar dual xq0", bxq0.p, bxq0n.p, qb);
        compare_bytes("scalar dual xq1", bxq1.p, bxq1n.p, qb);
        ck(cudaDeviceSynchronize(), "sync");
    }

    // ---- timing: the pass's prep mix before and after -------------------------------------------
    const int maxT = 2418;
    Buf bx((size_t) maxT * 3 * N * sizeof(float));
    Buf br0(HC * sizeof(float)), br1(HC * sizeof(float)), bw0((size_t) N * sizeof(float)),
        bw1((size_t) N * sizeof(float));
    Buf bm((size_t) maxT * N * sizeof(float)), by0((size_t) maxT * N * sizeof(float)),
        by1((size_t) maxT * N * sizeof(float)), bxq0(q8_bytes(N, maxT)), bxq1(q8_bytes(N, maxT));
    {
        const std::vector<float> xh = make_input(N, maxT, 7u);
        ck(cudaMemcpy(bx.p, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice), "x");
        ck(cudaMemcpy(br0.p, wt.r0.data(), HC * sizeof(float), cudaMemcpyHostToDevice), "r0");
        ck(cudaMemcpy(br1.p, wt.r1.data(), HC * sizeof(float), cudaMemcpyHostToDevice), "r1");
        ck(cudaMemcpy(bw0.p, wt.w0.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice), "w0");
        ck(cudaMemcpy(bw1.p, wt.w1.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice), "w1");
    }
    const float * x = (const float *) bx.p;
    const float * r0 = (const float *) br0.p, * r1 = (const float *) br1.p;
    const float * w0 = (const float *) bw0.p, * w1 = (const float *) bw1.p;
    float * m = (float *) bm.p, * y0 = (float *) by0.p, * y1 = (float *) by1.p;
    q8_1_block * xq0 = (q8_1_block *) bxq0.p, * xq1 = (q8_1_block *) bxq1.p;

    auto old_mix = [&](int T, bool moe_quant) {
        for (int i = 0; i < 100; ++i) {
            rows_hc_read(x, r0, m, T, N, nullptr);
            rows_rms_norm(m, N, w0, y0, N, T, N, ELEM_EPS, nullptr);
        }
        for (int i = 0; i < 72; ++i) rows_q8_quant(y0, N, xq0, N, T, nullptr);
        if (moe_quant)
            for (int i = 0; i < 28; ++i) rows_q8_quant(y0, N, xq0, N, T, nullptr);
    };
    auto new_mix = [&](int T) {
        for (int i = 0; i < 12; ++i)
            rows_hc_norm_q8(x, 3 * N, r1, w1, nullptr, N, xq0, T, N, ELEM_EPS, nullptr);
        for (int i = 0; i < 20; ++i)
            rows_hc_norm2_q8(x, 3 * N, r0, w0, y0, N, xq0, r1, w1, nullptr, N, xq1, T, N, ELEM_EPS, nullptr);
        for (int i = 0; i < 8; ++i)
            rows_hc_norm2_q8(x, 3 * N, r0, w0, y0, N, xq0, r1, w1, y1, N, xq1, T, N, ELEM_EPS, nullptr);
        for (int i = 0; i < 32; ++i)
            rows_hc_norm_q8(x, 3 * N, r1, w1, nullptr, N, xq0, T, N, ELEM_EPS, nullptr);
    };

    std::printf("\nprep mix per card, min of interleaved rounds:\n");
    for (int chunk : {4096, 1024}) {
        const int Ms[3] = {1024, 1024, 370};
        const int nchunks = chunk == 4096 ? 1 : 3;
        const int reps = chunk == 4096 ? 12 : 8;
        double t_old = 0.0, t_old_full = 0.0, t_new = 0.0, b_before = 0.0, b_before_full = 0.0, b_after = 0.0;
        for (int c = 0; c < nchunks; ++c) {
            const int T = chunk == 4096 ? 2418 : Ms[c];
            const double o = bench_ms([&] { old_mix(T, false); }, 1, reps);
            const double of = bench_ms([&] { old_mix(T, true); }, 1, reps);
            const double nn = bench_ms([&] { new_mix(T); }, 1, reps);
            t_old += o;
            t_old_full += of;
            t_new += nn;
            const Bytes b = prep_bytes(T, N);
            b_before += b.before;
            b_before_full += b.before_full;
            b_after += b.after;
            std::printf("  chunk %4d T=%4d: before %6.2f ms (%6.1f GB/s, %.2f GB/3-launch incl. sc qt %+5.2f ms)\n",
                        chunk, T, o, b.before / (o * 1e-3) / 1e9, b.before / 1e9, of - o);
        }
        auto gbs = [](double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; };
        std::printf("chunk %4d: before %6.2f ms (%6.1f GB/s, %.2f GB) | before+scqt %6.2f ms (%6.1f GB/s) | "
                    "after %6.2f ms (%6.1f GB/s, %.2f GB)  speedup %.2fx\n",
                    chunk, t_old, gbs(b_before, t_old), b_before / 1e9, t_old_full, gbs(b_before_full, t_old_full),
                    t_new, gbs(b_after, t_new), b_after / 1e9, t_old / t_new);
    }

    // ---- sub-kernels: before's three kernels and after's two fused forms, per pass ----------------
    std::printf("\nsub-kernels per card, min of interleaved rounds:\n");
    for (int chunk : {4096, 1024}) {
        const int Ms[3] = {1024, 1024, 370};
        const int nchunks = chunk == 4096 ? 1 : 3;
        const int reps = chunk == 4096 ? 12 : 8;
        double ms_hc = 0, ms_nm = 0, ms_qt = 0, ms_s = 0, ms_d0 = 0, ms_d1 = 0;
        double b_hc = 0, b_nm = 0, b_qt = 0, b_s = 0, b_d0 = 0, b_d1 = 0;
        const int count_s = 44, count_d0 = 20, count_d1 = 8, count_hc = 100, count_nm = 100, count_qt = 72;
        for (int c = 0; c < nchunks; ++c) {
            const int T = chunk == 4096 ? 2418 : Ms[c];
            ms_hc += bench_ms([&] {
                for (int i = 0; i < count_hc; ++i) rows_hc_read(x, r0, m, T, N, nullptr);
            }, 1, reps);
            ms_nm += bench_ms([&] {
                for (int i = 0; i < count_nm; ++i) rows_rms_norm(m, N, w0, y0, N, T, N, ELEM_EPS, nullptr);
            }, 1, reps);
            ms_qt += bench_ms([&] {
                for (int i = 0; i < count_qt; ++i) rows_q8_quant(y0, N, xq0, N, T, nullptr);
            }, 1, reps);
            ms_s += bench_ms([&] {
                for (int i = 0; i < count_s; ++i)
                    rows_hc_norm_q8(x, 3 * N, r1, w1, nullptr, N, xq0, T, N, ELEM_EPS, nullptr);
            }, 1, reps);
            ms_d0 += bench_ms([&] {
                for (int i = 0; i < count_d0; ++i)
                    rows_hc_norm2_q8(x, 3 * N, r0, w0, y0, N, xq0, r1, w1, nullptr, N, xq1, T, N, ELEM_EPS,
                                     nullptr);
            }, 1, reps);
            ms_d1 += bench_ms([&] {
                for (int i = 0; i < count_d1; ++i)
                    rows_hc_norm2_q8(x, 3 * N, r0, w0, y0, N, xq0, r1, w1, y1, N, xq1, T, N, ELEM_EPS, nullptr);
            }, 1, reps);
            const double row = (double) T;
            b_hc += count_hc * (3.0 * N * 4 + N * 4) * row;
            b_nm += count_nm * (2.0 * N * 4) * row;
            b_qt += count_qt * (N * 4 + (N / Q8_0_QK) * sizeof(q8_1_block)) * row;
            b_s += count_s * (3.0 * N * 4 + (N / Q8_0_QK) * sizeof(q8_1_block)) * row;
            b_d0 += count_d0 * (3.0 * N * 4 + N * 4 + 2.0 * (N / Q8_0_QK) * sizeof(q8_1_block)) * row;
            b_d1 += count_d1 * (3.0 * N * 4 + 2.0 * N * 4 + 2.0 * (N / Q8_0_QK) * sizeof(q8_1_block)) * row;
        }
        auto gbs = [](double bytes, double ms) { return ms > 0 ? bytes / (ms * 1e-3) / 1e9 : 0.0; };
        const int mult = nchunks;
        std::printf("chunk %4d:\n", chunk);
        std::printf("  before  hc_read     %3d  %6.2f ms  %5.2f GB  %6.1f GB/s\n", count_hc * mult, ms_hc, b_hc / 1e9,
                    gbs(b_hc, ms_hc));
        std::printf("  before  rms_norm    %3d  %6.2f ms  %5.2f GB  %6.1f GB/s\n", count_nm * mult, ms_nm, b_nm / 1e9,
                    gbs(b_nm, ms_nm));
        std::printf("  before  q8_quant    %3d  %6.2f ms  %5.2f GB  %6.1f GB/s\n", count_qt * mult, ms_qt, b_qt / 1e9,
                    gbs(b_qt, ms_qt));
        std::printf("  after   single       %3d  %6.2f ms  %5.2f GB  %6.1f GB/s\n", count_s * mult, ms_s, b_s / 1e9,
                    gbs(b_s, ms_s));
        std::printf("  after   dual nonattn %3d  %6.2f ms  %5.2f GB  %6.1f GB/s\n", count_d0 * mult, ms_d0, b_d0 / 1e9,
                    gbs(b_d0, ms_d0));
        std::printf("  after   dual attn    %3d  %6.2f ms  %5.2f GB  %6.1f GB/s\n", count_d1 * mult, ms_d1, b_d1 / 1e9,
                    gbs(b_d1, ms_d1));
        const double tb = ms_hc + ms_nm + ms_qt, ta = ms_s + ms_d0 + ms_d1;
        const double bb = b_hc + b_nm + b_qt, ba = b_s + b_d0 + b_d1;
        std::printf("  total   before %6.2f ms (%6.1f GB/s)  after %6.2f ms (%6.1f GB/s)  %.2fx\n", tb, gbs(bb, tb),
                    ta, gbs(ba, ta), tb / ta);
    }

    if (g_fail) {
        std::printf("FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
