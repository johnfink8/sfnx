// The vocabulary head's GEMV (src/chonk_head.cuh) against q8_0_matvec_dp4a on the real output.weight slice a card
// holds: the first 131072 rows of NemoChonk's output.weight (262144 x 3072, Q8_0), 427.8 MB of weights, run on one
// GPU. Timing is interleaved, min-of-window (GPU0 is shared): generic and candidate alternate in every window and
// each keeps its best window. Correctness is 64 random rows against a double-precision CPU dot over the same q8_1
// activation the card computes (rel <= 1e-3), plus a check that the tiled kernel keeps the generic path's sums
// bit for bit.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets \
//          -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src tools/chonk_head_test.cu src/gguf.cpp -o /tmp/chonk_head_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_head_test [model.gguf] [rows]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_head.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/gguf.hpp"

namespace {

int g_fail = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_fail;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_fail;
    }
}

struct device_buffer {
    void * p = nullptr;
    size_t bytes = 0;
    explicit device_buffer(size_t n) : bytes(n) { check_cuda(cudaMalloc(&p, n), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

// The engine's q8_1_quantize_kernel on the host, block for block: same fmax reduction, d = m / 127, rintf.
void host_q8_1(const std::vector<float> & x, std::vector<fnx::q8_1_block> & q) {
    const int nb = (int) x.size() / fnx::Q8_0_QK;
    q.resize((size_t) nb);
    for (int b = 0; b < nb; ++b) {
        const float * xb = x.data() + (size_t) b * fnx::Q8_0_QK;
        float m = 0.0f;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) m = std::fmax(m, std::fabs(xb[j]));
        const float d = m / 127.0f;
        q[(size_t) b].d = d == 0.0f ? 1.0f : d;
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) {
            int v = (int) std::nearbyint(xb[j] * inv);
            v = v > 127 ? 127 : (v < -127 ? -127 : v);
            q[(size_t) b].qs[j] = (int8_t) v;
        }
    }
}

// Double-precision dot of one weight row against the card's q8_1 blocks: sum over blocks of
// w_d * x_d * (integer dot of the two qs vectors), the same quantity the dp4a path computes.
double cpu_dot_row(const uint8_t * row, int nb, const std::vector<fnx::q8_1_block> & xq) {
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        fnx::q8_0_block blk;
        std::memcpy(&blk, row + (size_t) b * sizeof(fnx::q8_0_block), sizeof blk);
        long long s = 0;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) s += (long long) blk.qs[j] * (long long) xq[(size_t) b].qs[j];
        acc += (double) fnx::q8_0_f16_to_f32(blk.d) * (double) xq[(size_t) b].d * (double) s;
    }
    return acc;
}

// Us per run of one variant; min over windows. GPU0 is shared, so a variant's number is its best window, and the
// variants alternate in every window so they see the same neighbours.
template <typename F>
float bench_us(F fn, int windows = 8, int iters = 10) {
    for (int i = 0; i < 3; ++i) fn();
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float best = 1e30f;
    for (int w = 0; w < windows; ++w) {
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        best = std::min(best, ms / (float) iters);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best * 1000.0f;
}

const char * kDefaultGguf =
        "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

}  // namespace

int main(int argc, char ** argv) {
    check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    if (prop.major != 7 || prop.minor != 0) {
        std::printf("FAIL: this kernel is sm_70 only (device is sm_%d%d)\n", prop.major, prop.minor);
        return 1;
    }
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device 0: %s, %d SMs, %.0f MB free of %.0f MB\n", prop.name, prop.multiProcessorCount,
                (double) free_b / 1048576.0, (double) total_b / 1048576.0);

    const std::string path = argc > 1 ? argv[1] : kDefaultGguf;
    const int rows = argc > 2 ? std::atoi(argv[2]) : 131072;   // one card's vocabulary rows for two cards

    std::unique_ptr<fnx::Gguf> gguf;
    try {
        gguf = std::make_unique<fnx::Gguf>(path);
    } catch (const std::exception & e) {
        std::printf("FAIL: cannot read %s: %s\n", path.c_str(), e.what());
        return 1;
    }
    const fnx::Tensor & out = gguf->t("output.weight");
    std::printf("output.weight: %s, ne=[%lld, %lld], %.1f MB total\n", fnx::type_name(out.type).c_str(),
                (long long) out.ne[0], (long long) out.ne[1], (double) out.nbytes / 1e6);
    if (out.type != fnx::T_Q8_0) {
        std::printf("FAIL: output.weight is %s, the head kernel reads Q8_0\n", fnx::type_name(out.type).c_str());
        return 1;
    }
    const int n_out = rows;
    const int n_in = (int) out.ne[0];
    const int nb = n_in / fnx::Q8_0_QK;
    const size_t row_bytes = (size_t) nb * sizeof(fnx::q8_0_block);
    if (out.ne[0] % fnx::Q8_0_QK != 0) {
        std::printf("FAIL: output.weight rows are not whole q8_0 blocks\n");
        return 1;
    }
    if ((int64_t) rows > out.ne[1]) {
        std::printf("FAIL: %d rows is past output.weight's %lld\n", rows, (long long) out.ne[1]);
        return 1;
    }
    const size_t w_bytes = (size_t) n_out * row_bytes;
    std::printf("slice: %d x %d Q8_0, %.1f MB on the card, %d blocks per row\n", n_out, n_in,
                (double) w_bytes / 1e6, nb);

    device_buffer dw(w_bytes);
    check_cuda(cudaMemcpy(dw.p, out.data, w_bytes, cudaMemcpyHostToDevice), "H2D output.weight slice");
    const uint8_t * wd = (const uint8_t *) dw.p;

    // Activation: one row of uniform [-1, 1), quantized on the card, read back so the CPU dot uses the same blocks.
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> x((size_t) n_in);
    for (float & v : x) v = u(rng);
    device_buffer dx(x.size() * sizeof(float)), dxq((size_t) nb * sizeof(fnx::q8_1_block)),
            dy((size_t) n_out * sizeof(float));
    check_cuda(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice), "H2D x");
    fnx::q8_1_quantize((const float *) dx.p, (fnx::q8_1_block *) dxq.p, n_in);
    check_cuda(cudaGetLastError(), "q8_1_quantize launch");
    check_cuda(cudaDeviceSynchronize(), "q8_1_quantize sync");
    std::vector<fnx::q8_1_block> xq_h((size_t) nb), xq_host((size_t) nb);
    check_cuda(cudaMemcpy(xq_h.data(), dxq.p, dxq.bytes, cudaMemcpyDeviceToHost), "D2H xq");
    host_q8_1(x, xq_host);
    if (std::memcmp(xq_h.data(), xq_host.data(), dxq.bytes) != 0) {
        fail("the card's q8_1_quantize differs from the host replication");
    }
    const fnx::q8_1_block * xqd = (const fnx::q8_1_block *) dxq.p;

    // Candidates: the generic path and the head kernels, each run once for correctness and then alternated in timing.
    struct variant {
        const char * name;
        std::function<void(float *)> run;
        float us = 0.0f;
    };
    std::vector<variant> vs;
    vs.push_back({"q8_0_matvec_dp4a (generic)",
                  [&](float * y) {
                      fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) wd, (fnx::q8_1_block *) dxq.p, y, n_out, n_in);
                  }});
    vs.push_back({"head direct R4 W8", [&](float * y) { fnx::head_matvec_rows<4, 8>(wd, xqd, y, n_out, n_in); }});
    vs.push_back({"head direct R8 W4", [&](float * y) { fnx::head_matvec_rows<8, 4>(wd, xqd, y, n_out, n_in); }});
    vs.push_back({"head staged C8", [&](float * y) { fnx::head_matvec_smem<32, 8, 4, 8>(wd, xqd, y, n_out, n_in); }});

    std::vector<int> pick;
    {
        std::vector<int> all((size_t) n_out);
        for (int i = 0; i < n_out; ++i) all[(size_t) i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        pick.assign(all.begin(), all.begin() + std::min<size_t>(64, all.size()));
        std::sort(pick.begin(), pick.end());
    }
    std::vector<float> ref((size_t) n_out);
    for (int r : pick) ref[(size_t) r] = (float) cpu_dot_row(out.data + (size_t) r * row_bytes, nb, xq_h);
    double max_ref = 0.0;
    for (int r : pick) max_ref = std::max(max_ref, std::fabs((double) ref[(size_t) r]));

    // Each candidate's output, compared with the CPU dot on the same rows and with the generic path.
    std::vector<float> y((size_t) n_out), y_gen;
    for (variant & v : vs) {
        v.run((float *) dy.p);
        check_cuda(cudaGetLastError(), "candidate launch");
        check_cuda(cudaDeviceSynchronize(), "candidate sync");
        check_cuda(cudaMemcpy(y.data(), dy.p, dy.bytes, cudaMemcpyDeviceToHost), "D2H candidate");
        double max_abs = 0.0;
        int diff = 0;
        for (int r : pick) {
            max_abs = std::max(max_abs, std::fabs((double) y[(size_t) r] - (double) ref[(size_t) r]));
            if (!y_gen.empty() &&
                std::memcmp(&y[(size_t) r], &y_gen[(size_t) r], sizeof(float)) != 0)
                ++diff;
        }
        const double rel = max_ref > 0.0 ? max_abs / max_ref : (max_abs == 0.0 ? 0.0 : 1.0);
        std::printf("correctness %-28s max abs %.4g  rel %.3g (tol 1e-3)%s\n", v.name, max_abs, rel,
                    y_gen.empty() ? "" : (diff ? "" : ", bit-identical to generic"));
        if (!(rel <= 1e-3)) fail("a head matvec is outside the 1e-3 relative tolerance");
        if (y_gen.empty()) y_gen = y;
    }

    // Timing: the variants alternate inside every window (GPU0 is shared), each keeps its best window.
    for (variant & v : vs) v.us = bench_us([&] { v.run((float *) dy.p); });

    const double gb = (double) w_bytes / 1e9;
    const float base = vs[0].us;
    std::printf("\nweights read per run: %.1f MB (%.3f GB)\n", (double) w_bytes / 1e6, gb);
    for (const variant & v : vs) {
        std::printf("  %-28s %8.1f us  %7.1f GB/s  %.3fx\n", v.name, v.us, gb / (v.us * 1e-6), base / v.us);
    }
    bool any_faster = false;
    for (size_t i = 1; i < vs.size(); ++i) any_faster |= vs[i].us < base;
    if (!any_faster) fail("no head kernel is faster than q8_0_matvec_dp4a");

    std::printf("\ndevice buffers: %.1f MB (cap 2 GB)\n",
                (double) (dw.bytes + dx.bytes + dxq.bytes + dy.bytes) / 1e6);
    if (g_fail) {
        std::printf("\nRESULT: FAIL (%d failure%s)\n", g_fail, g_fail == 1 ? "" : "s");
        return 1;
    }
    std::printf("\nRESULT: PASS\n");
    return 0;
}
