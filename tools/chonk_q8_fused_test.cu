// One launch instead of two per Q8_0 linear (src/chonk_q8_fused.cuh): bit-identity against
// q8_1_quantize + q8_0_matvec_dp4a, and the timing of both on 3072x3072 and 3072x12288.
// The reference is the two-launch pair chonk_forward.cu's matvec runs today (2 launches); the fused
// kernel quantizes the activation into shared memory inside the matvec (1 launch).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_q8_fused_test.cu -o /tmp/chonk_q8_fused_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_q8_fused_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_q8_fused.cuh"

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

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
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
    template <typename T>
    T * as() const {
        return (T *) p;
    }
};

// Us per run of two variants: they alternate inside every window, so both meet the same contention
// (GPU0 is shared), and each keeps its minimum window.
struct pair_us {
    float a, b;
};

template <typename A, typename B>
pair_us bench_pair(A a, B b, int windows = 8, int iters = 20) {
    for (int i = 0; i < 3; ++i) {
        a();
        b();
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    pair_us t{1e30f, 1e30f};
    for (int w = 0; w < windows; ++w) {
        auto one = [&](auto && fn, float & best) {
            cudaEventRecord(e0);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            best = std::min(best, ms / (float) iters);
        };
        one(a, t.a);
        one(b, t.b);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    t.a *= 1000.0f;
    t.b *= 1000.0f;
    return t;
}

struct config {
    int warps, max_blocks;
    const char * label;
};

// Warps per block, and grids capped so a block walks several rows (block count = max_blocks).
const config g_configs[] = {
        {4, 0, "4 warps"},       {8, 0, "8 warps"},        {16, 0, "16 warps"},     {32, 0, "32 warps"},
        {8, 80, "8 warps, 80 b"}, {8, 160, "8 warps, 160 b"}, {8, 320, "8 warps, 320 b"},
        {16, 80, "16 warps, 80 b"}, {16, 160, "16 warps, 160 b"}, {16, 320, "16 warps, 320 b"},
};

bool run_fused(const config & c, const fnx::q8_0_block * w, const float * x, float * y, int n_out, int n_in,
               cudaStream_t stream = nullptr) {
    switch (c.warps) {
        case 4: return fnx::q8_0_matvec_fused_warps<4>(w, x, y, n_out, n_in, c.max_blocks, stream);
        case 8: return fnx::q8_0_matvec_fused_warps<8>(w, x, y, n_out, n_in, c.max_blocks, stream);
        case 16: return fnx::q8_0_matvec_fused_warps<16>(w, x, y, n_out, n_in, c.max_blocks, stream);
        default: return fnx::q8_0_matvec_fused_warps<32>(w, x, y, n_out, n_in, c.max_blocks, stream);
    }
}

// Blocks the fused launch of this config uses, i.e. how many times the activation is quantized.
int fused_grid(const config & c, int n_out) {
    int blocks = (n_out + c.warps - 1) / c.warps;
    if (c.max_blocks > 0 && blocks > c.max_blocks) blocks = c.max_blocks;
    return blocks;
}

}  // namespace

int main() {
    check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device 0: %s (sm_%d%d, %d SMs, %zu KB smem/SM), %.0f MB free of %.0f MB\n", prop.name, prop.major,
                prop.minor, prop.multiProcessorCount, prop.sharedMemPerMultiprocessor / 1024,
                (double) free_b / 1048576.0, (double) total_b / 1048576.0);

    const struct {
        int n_out, n_in;
    } shapes[] = {{3072, 3072}, {3072, 12288}, {3072, 32}, {512, 3072}, {128, 3072}, {13, 3072}};

    for (const auto & sh : shapes) {
        const int n_out = sh.n_out, n_in = sh.n_in;
        const int nb = n_in / fnx::Q8_0_QK;

        // Quantized weights: f16 scales in [2^-7, 2^-6), int8 values over the full range.
        std::mt19937_64 rng((uint64_t) n_out * 1000003u + (uint64_t) n_in);
        std::vector<fnx::q8_0_block> w((size_t) n_out * nb);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].d = (uint16_t) (0x3800 + (rng() % 0x0400));
            for (int j = 0; j < fnx::Q8_0_QK; ++j) w[i].qs[j] = (int8_t) (rng() & 0xFF);
        }

        // Activations: uniform [-1, 1), with the first blocks replaced by the scale's edge cases (an
        // all-zero block is d = 0, stored as 1 with inv = 0; denormals and near-f32-max exercise d).
        std::vector<float> x((size_t) n_in);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (float & v : x) v = u(rng);
        if (nb >= 6) {
            for (int j = 0; j < 32; ++j) x[j] = 0.0f;
            for (int j = 32; j < 64; ++j) x[j] = (j & 1) ? -0.0f : 0.0f;
            for (int j = 64; j < 96; ++j) x[j] = (j & 1) ? -1e-38f : 1e-38f;
            for (int j = 96; j < 128; ++j) x[j] = (j & 1) ? -3.0e38f : 3.0e38f;
            for (int j = 128; j < 160; ++j) x[j] = (float) (j - 144) * 1e-7f;
        }

        device_buffer dw(w.size() * sizeof(fnx::q8_0_block)), dx(x.size() * sizeof(float)),
                dxq((size_t) nb * sizeof(fnx::q8_1_block)), dy((size_t) n_out * sizeof(float)),
                dy_ref((size_t) n_out * sizeof(float));
        check_cuda(cudaMemcpy(dw.p, w.data(), dw.bytes, cudaMemcpyHostToDevice), "H2D w");
        check_cuda(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice), "H2D x");

        const fnx::q8_0_block * wd = dw.as<fnx::q8_0_block>();
        const float * xd = dx.as<float>();
        fnx::q8_1_block * xqd = dxq.as<fnx::q8_1_block>();
        float * yd = dy.as<float>();
        float * yref = dy_ref.as<float>();

        // The two-launch reference: quantize once, then the dp4a matvec.
        fnx::q8_1_quantize(xd, xqd, n_in);
        fnx::q8_0_matvec_dp4a(wd, xqd, yref, n_out, n_in);
        check_cuda(cudaGetLastError(), "reference launches");
        check_cuda(cudaDeviceSynchronize(), "reference sync");
        std::vector<float> y_ref_h((size_t) n_out);
        check_cuda(cudaMemcpy(y_ref_h.data(), dy_ref.p, dy_ref.bytes, cudaMemcpyDeviceToHost), "D2H y ref");

        std::printf("\nshape n_out=%d n_in=%d (nb=%d), weights %.1f KB, staged activation %zu B/block\n", n_out,
                    n_in, nb, (double) w.size() * sizeof(fnx::q8_0_block) / 1024.0,
                    (size_t) nb * sizeof(fnx::q8_1_block));

        // Correctness: every config, bit for bit against the pair.
        std::vector<float> y_h((size_t) n_out);
        for (const config & c : g_configs) {
            check_cuda(cudaMemset(dy.p, 0x7f, dy.bytes), "memset y");
            const bool ok = run_fused(c, wd, xd, yd, n_out, n_in);
            check_cuda(cudaGetLastError(), "fused launch");
            check_cuda(cudaDeviceSynchronize(), "fused sync");
            check_cuda(cudaMemcpy(y_h.data(), dy.p, dy.bytes, cudaMemcpyDeviceToHost), "D2H y fused");
            if (!ok) {
                fail("q8_0_matvec_fused refused a shape it should stage");
                continue;
            }
            int diff = 0;
            double max_abs = 0.0;
            for (int i = 0; i < n_out; ++i) {
                if (fbits(y_h[i]) != fbits(y_ref_h[i])) ++diff;
                max_abs = std::max(max_abs, std::fabs((double) y_h[i] - (double) y_ref_h[i]));
            }
            if (diff) {
                std::printf("  %-16s MISMATCH %d/%d outputs, max |diff| %.3g\n", c.label, diff, n_out, max_abs);
                fail("fused matvec differs from q8_1_quantize + q8_0_matvec_dp4a");
            }
        }
        std::printf("  bit-identical to q8_1_quantize + q8_0_matvec_dp4a: %zu configs%s\n",
                    sizeof(g_configs) / sizeof(g_configs[0]), g_failures ? " (see FAIL above)" : "");

        // Shapes this kernel cannot stage must be refused, not launched.
        {
            float * dummy = yd;
            if (fnx::q8_0_matvec_fused_warps<8>(wd, xd, dummy, 8, n_in + 1, 0)) {
                fail("fused matvec accepted an n_in that is not a multiple of 32");
            }
            if (fnx::q8_0_matvec_fused_warps<8>(wd, xd, dummy, 8, (fnx::Q8_0_FUSED_MAX_NB + 1) * fnx::Q8_0_QK, 0)) {
                fail("fused matvec accepted an activation wider than 48 KiB of staging");
            }
            check_cuda(cudaGetLastError(), "refusal path");
        }

        // One reference window: quantize (1 launch) + matvec (1 launch).
        auto two_launch = [&] {
            fnx::q8_1_quantize(xd, xqd, n_in);
            fnx::q8_0_matvec_dp4a(wd, xqd, yd, n_out, n_in);
        };
        const pair_us t_q = bench_pair([&] { fnx::q8_1_quantize(xd, xqd, n_in); }, [] {});
        const float two_launch_us = bench_pair(two_launch, [] {}).a;

        std::printf("  two launches: total %7.2f us (quantize %.2f us), %.2f GB/s of weight traffic\n",
                    two_launch_us, t_q.a,
                    (double) w.size() * sizeof(fnx::q8_0_block) / (two_launch_us * 1e-6) / 1e9);
        std::printf("    %-16s %8s %8s %10s %10s %8s\n", "config", "us", "us/row", "vs 2-launch", "grid", "saved");
        for (const config & c : g_configs) {
            const pair_us t = bench_pair(two_launch, [&] { run_fused(c, wd, xd, yd, n_out, n_in); });
            const int grid = fused_grid(c, n_out);
            std::printf("    %-16s %8.2f %8.3f %9.2fx %10d %8.2f us\n", c.label, t.b, t.b / (double) n_out,
                        two_launch_us / t.b, grid, two_launch_us - t.b);
        }
        {
            // The call a caller makes: q8_0_matvec_fused with its defaults.
            const pair_us t = bench_pair(two_launch, [&] { fnx::q8_0_matvec_fused(wd, xd, yd, n_out, n_in); });
            std::printf("    %-16s %8.2f %8.3f %9.2fx %10d %8.2f us\n", "q8_0_matvec_fused", t.b,
                        t.b / (double) n_out, two_launch_us / t.b, fused_grid({16, 0, ""}, n_out),
                        two_launch_us - t.b);
        }
    }

    if (g_failures) {
        std::printf("\nRESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("\nRESULT: PASS\n");
    return 0;
}
