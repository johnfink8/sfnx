// Accuracy and timing test for the streaming-load (ld.global.cs) weight kernels against the
// originals in src/chonk_q8.cuh and src/chonk_mxfp4.cuh.
//
// Shapes, as on the decode path: one 3072x3072 Q8_0 matvec and one token's ten 4096x768 MXFP4
// expert matvecs (10 expert slices, 16.7 MB of weights per token, so nothing survives in L2 between
// tokens). Two larger shapes follow, where the same kernels actually saturate HBM, to tell "no gain
// because the hint does nothing" from "no gain because the small shape is latency bound".
//
// The loads move the same bytes in the same order, so every variant must reproduce the original
// bit-for-bit; the tool checks that, then times the builds with CUDA events, interleaved and taking
// the min so a noisy shared GPU cannot favour one build. GB/s counts weight bytes per token.
//
// Q8_0 build names:
//   original        q8_0_matvec_dp4a (src/chonk_q8.cuh): 34 LDG.E.U8 for the block, 32 for xq
//   2-byte, cached  same bytes as 17 LDG.E.U16, default cache policy
//   2-byte + ld.cs  those 17 loads marked evict-first
//   byte + ld.cs    the original's 34 byte loads marked evict-first (policy-only pair)
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//            tools/chonk_stream_test.cu -o bin/chonk_stream_test
// Run:   CUDA_VISIBLE_DEVICES=0 bin/chonk_stream_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "../src/chonk_q8.cuh"
#include "../src/chonk_q8_stream.cuh"
#include "../src/chonk_mxfp4.cuh"
#include "../src/chonk_mxfp4_stream.cuh"

namespace {

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
    }
}

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

// -- input generation --------------------------------------------------------

std::vector<fnx::q8_0_block> q8_random_weights(int n_out, int n_in, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dscale(0.0005f, 0.0025f);
    std::uniform_int_distribution<int> q(-127, 127);
    const int nb = n_in / fnx::Q8_0_QK;
    std::vector<fnx::q8_0_block> w((size_t) n_out * nb);
    for (auto & b : w) {
        const __half h = __float2half(dscale(rng));
        std::memcpy(&b.d, &h, sizeof b.d);
        for (int j = 0; j < fnx::Q8_0_QK; ++j) b.qs[j] = (int8_t) q(rng);
    }
    return w;
}

std::vector<fnx::mxfp4_block> mxfp4_random_weights(int64_t nblocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> e(120, 135);
    std::uniform_int_distribution<int> q(0, 255);
    std::vector<fnx::mxfp4_block> w((size_t) nblocks);
    for (auto & b : w) {
        b.e = (uint8_t) e(rng);
        for (int j = 0; j < fnx::MXFP4_QK / 2; ++j) b.qs[j] = (uint8_t) q(rng);
    }
    return w;
}

std::vector<float> random_x(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> x(n);
    for (float & v : x) v = u(rng);
    return x;
}

// -- timing ------------------------------------------------------------------

struct variant {
    const char * name;
    std::function<void()> run;
    float best_ms = 1e30f;
    double sum_ms = 0.0;
    int n = 0;
};

float time_once(const std::function<void()> & run, int iters) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) run();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    check_cuda(cudaGetLastError(), "benchmark launches");
    return ms / (float) iters;
}

// Interleaved min-of-N so the shared GPU cannot systematically favour one variant.
void bench(std::vector<variant> & vs, int reps, int iters) {
    for (int r = 0; r < reps; ++r) {
        for (variant & v : vs) {
            const float ms = time_once(v.run, iters);
            v.best_ms = std::min(v.best_ms, ms);
            v.sum_ms += ms;
            v.n += 1;
        }
    }
}

void report(const std::vector<variant> & vs, double weight_bytes) {
    for (const variant & v : vs) {
        std::printf("  %-20s min %8.3f us  mean %8.3f us   %7.1f GB/s\n", v.name, v.best_ms * 1000.0,
                    v.sum_ms / v.n * 1000.0, weight_bytes / (v.best_ms * 1e-3) / 1e9);
    }
}

double gain_pct(double base_ms, double ms) { return 100.0 * (base_ms - ms) / base_ms; }

// Compares every variant's output against the first one, bit for bit.
void check_identical(const float * const * ys, std::vector<float> & r0, int n_out,
                     const char * const * names, int nv, const char * label) {
    check_cuda(cudaMemcpy(r0.data(), ys[0], (size_t) n_out * 4, cudaMemcpyDeviceToHost), "y0");
    float lo = 1e30f, hi = -1e30f;
    for (int i = 0; i < n_out; ++i) {
        lo = std::min(lo, r0[i]);
        hi = std::max(hi, r0[i]);
    }
    if (!(hi - lo > 1e-3f)) fail("output range is ~zero: the accuracy check would be vacuous");
    std::vector<float> r(n_out);
    for (int v = 1; v < nv; ++v) {
        check_cuda(cudaMemcpy(r.data(), ys[v], (size_t) n_out * 4, cudaMemcpyDeviceToHost), "y");
        if (std::memcmp(r0.data(), r.data(), r0.size() * 4) != 0) {
            char msg[128];
            std::snprintf(msg, sizeof msg, "%s: %s is not bit-identical to %s", label, names[v],
                          names[0]);
            fail(msg);
        }
    }
    std::printf("  all %d builds bit-identical to the original (outputs in [%.3f, %.3f])\n", nv, lo,
                hi);
}

// -- Q8_0 ---------------------------------------------------------------

void bench_q8(int n_out, int n_in, uint32_t seed, int reps, int iters) {
    const int nb = n_in / fnx::Q8_0_QK;
    const size_t weight_bytes = (size_t) n_out * nb * sizeof(fnx::q8_0_block);

    const std::vector<fnx::q8_0_block> w = q8_random_weights(n_out, n_in, seed);
    const std::vector<float> x = random_x(n_in, seed + 1);
    device_buffer dw(weight_bytes), dx(n_in * sizeof(float)),
            dxq((size_t) nb * sizeof(fnx::q8_1_block)), dy0((size_t) n_out * 4),
            dy1((size_t) n_out * 4), dy2((size_t) n_out * 4), dy3((size_t) n_out * 4);
    check_cuda(cudaMemcpy(dw.p, w.data(), weight_bytes, cudaMemcpyHostToDevice), "copy w");
    check_cuda(cudaMemcpy(dx.p, x.data(), (size_t) n_in * 4, cudaMemcpyHostToDevice), "copy x");
    const fnx::q8_0_block * W = (const fnx::q8_0_block *) dw.p;
    const float * X = (const float *) dx.p;
    fnx::q8_1_block * XQ = (fnx::q8_1_block *) dxq.p;
    float * y0 = (float *) dy0.p, *y1 = (float *) dy1.p, *y2 = (float *) dy2.p, *y3 = (float *) dy3.p;

    std::printf("Q8_0 %dx%d (%d blocks/row, %.1f MB of weights)\n", n_out, n_in, nb,
                weight_bytes / 1e6);
    fnx::q8_1_quantize(X, XQ, n_in);
    fnx::q8_0_matvec_dp4a(W, XQ, y0, n_out, n_in);
    fnx::q8_0_matvec_dp4a_wide(W, XQ, y1, n_out, n_in);
    fnx::q8_0_matvec_dp4a_stream(W, XQ, y2, n_out, n_in);
    fnx::q8_0_matvec_dp4a_stream_bytes(W, XQ, y3, n_out, n_in);
    check_cuda(cudaDeviceSynchronize(), "q8 kernels");

    const char * names[4] = {"original", "2-byte cached", "2-byte ld.cs", "byte ld.cs"};
    const float * ys[4] = {y0, y1, y2, y3};
    std::vector<float> r0(n_out);
    check_identical(ys, r0, n_out, names, 4, "q8");

    std::vector<variant> vs = {
        {"original", [&] { fnx::q8_0_matvec_dp4a(W, XQ, y0, n_out, n_in); }},
        {"2-byte cached", [&] { fnx::q8_0_matvec_dp4a_wide(W, XQ, y1, n_out, n_in); }},
        {"2-byte ld.cs", [&] { fnx::q8_0_matvec_dp4a_stream(W, XQ, y2, n_out, n_in); }},
        {"byte ld.cs", [&] { fnx::q8_0_matvec_dp4a_stream_bytes(W, XQ, y3, n_out, n_in); }},
    };
    bench(vs, reps, iters);
    report(vs, (double) weight_bytes);
    std::printf("  -> ld.cs at the original's mix %+.1f%%, 2-byte narrowing %+.1f%%, both %+.1f%%\n",
                gain_pct(vs[0].best_ms, vs[3].best_ms), gain_pct(vs[0].best_ms, vs[1].best_ms),
                gain_pct(vs[0].best_ms, vs[2].best_ms));
}

// -- MXFP4 --------------------------------------------------------------

void bench_mxfp4(int experts, int n_out, int n_in, uint32_t seed, int reps, int iters) {
    const int nb = n_in / fnx::MXFP4_QK;
    const size_t per_expert = (size_t) n_out * nb * sizeof(fnx::mxfp4_block);
    const size_t weight_bytes = per_expert * experts;

    const std::vector<fnx::mxfp4_block> w = mxfp4_random_weights((int64_t) n_out * experts * nb, seed);
    const std::vector<float> x = random_x(n_in, seed + 1);
    device_buffer dw(weight_bytes), dx((size_t) n_in * 4), dy0((size_t) n_out * 4),
            dy1((size_t) n_out * 4), dy2((size_t) n_out * 4);
    check_cuda(cudaMemcpy(dw.p, w.data(), weight_bytes, cudaMemcpyHostToDevice), "copy w");
    check_cuda(cudaMemcpy(dx.p, x.data(), (size_t) n_in * 4, cudaMemcpyHostToDevice), "copy x");
    const fnx::mxfp4_block * W = (const fnx::mxfp4_block *) dw.p;
    const float * X = (const float *) dx.p;
    float * y0 = (float *) dy0.p, *y1 = (float *) dy1.p, *y2 = (float *) dy2.p;

    std::printf("MXFP4 %dx%dx%d (%d blocks/row, %.1f MB of weights per token)\n", experts, n_out,
                n_in, nb, weight_bytes / 1e6);
    for (int e = 0; e < experts; ++e) {
        const fnx::mxfp4_block * We = W + (size_t) e * n_out * nb;
        fnx::mxfp4_matvec_half2(We, X, y0, n_out, n_in);
        fnx::mxfp4_matvec_half2_cached(We, X, y1, n_out, n_in);
        fnx::mxfp4_matvec_half2_stream(We, X, y2, n_out, n_in);
    }
    check_cuda(cudaDeviceSynchronize(), "mxfp4 kernels");

    const char * names[3] = {"original", "copy cached", "copy ld.cs"};
    const float * ys[3] = {y0, y1, y2};
    std::vector<float> r0(n_out);
    check_identical(ys, r0, n_out, names, 3, "mxfp4");

    std::vector<variant> vs = {
        {"original", [&] {
             for (int e = 0; e < experts; ++e)
                 fnx::mxfp4_matvec_half2(W + (size_t) e * n_out * nb, X, y0, n_out, n_in);
         }},
        {"copy cached", [&] {
             for (int e = 0; e < experts; ++e)
                 fnx::mxfp4_matvec_half2_cached(W + (size_t) e * n_out * nb, X, y1, n_out, n_in);
         }},
        {"copy ld.cs", [&] {
             for (int e = 0; e < experts; ++e)
                 fnx::mxfp4_matvec_half2_stream(W + (size_t) e * n_out * nb, X, y2, n_out, n_in);
         }},
    };
    bench(vs, reps, iters);
    report(vs, (double) weight_bytes);
    std::printf("  -> ld.cs %+.1f%% (vs original %+.1f%%), %.2f us per expert launch\n",
                gain_pct(vs[1].best_ms, vs[2].best_ms), gain_pct(vs[0].best_ms, vs[2].best_ms),
                vs[2].best_ms * 1000.0 / experts);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("device 0: %s (%.1f GB/s theoretical peak HBM)\n", prop.name,
                2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9);

    // The decode shapes this was asked about.
    bench_q8(3072, 3072, 0x51u, 25, 20);
    bench_mxfp4(10, 4096, 768, 0x71u, 20, 20);
    // Supplementary: the same kernels where the weight stream saturates HBM (nb >= 32, so the whole
    // warp has work, and the working set is many times L2).
    bench_q8(8192, 4096, 0x91u, 15, 10);
    bench_mxfp4(10, 4096, 4096, 0xB1u, 10, 5);

    if (g_failures == 0) std::printf("PASS: all checks\n");
    else std::printf("FAIL: %d checks\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
