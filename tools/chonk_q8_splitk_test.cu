// Timing and correctness of the split-K Q8_0 int8 matvec (src/chonk_q8_splitk.cuh) on the two real
// wide-output tensors of NemoChonk's MXFP4 GGUF, whose output head and dense FF are Q8_0:
//   output.weight    3072 x 262144  (855.6 MB, the head)
//   blk.0.ffn_up     3072 x 12288   (40.9 MB, a dense FF gate/up)
// Reference is the engine's one-warp-per-row q8_0_matvec_dp4a; split == 1 must match it bit for
// bit (same lane striping, dp4a chain, block-scale fma and warp tree, then a pass-through reduce),
// and split > 1 only reorders the summation, so y is compared by max |diff| and L2 relative error.
// Both kernels read the same bytes; timings alternate base and each split inside every window and
// keep the window minimum (GPU0 is shared).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 \
//        -DFNX_CHONK=1 -I src tools/chonk_q8_splitk_test.cu src/gguf.cpp -o /tmp/chonk_q8_splitk_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_q8_splitk_test [MODEL.gguf [DEVICE]]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "../src/chonk_q8_splitk.cuh"
#include "../src/gguf.hpp"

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
    size_t bytes = 0;
    explicit device_buffer(size_t n) : bytes(n) { check_cuda(cudaMalloc(&p, n), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

// Us per launch for each variant: they alternate inside every window so all meet the same
// contention, and each keeps its best window.
std::vector<float> bench_interleaved(const std::vector<std::function<void()>> & fns, int windows, int iters) {
    for (int i = 0; i < 3; ++i) {
        for (const auto & fn : fns) fn();
    }
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
    std::vector<float> best(fns.size(), 1e30f);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int w = 0; w < windows; ++w) {
        for (size_t i = 0; i < fns.size(); ++i) {
            cudaEventRecord(e0);
            for (int it = 0; it < iters; ++it) fns[i]();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            best[i] = std::min(best[i], ms * 1000.0f / (float) iters);
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best;
}

struct diff_stats {
    long long bit_diffs = 0;
    double max_abs = 0.0;
    double l2_rel = 0.0;
};

diff_stats compare(const std::vector<float> & a, const std::vector<float> & b) {
    diff_stats d;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ab, bb;
        std::memcpy(&ab, &a[i], 4);
        std::memcpy(&bb, &b[i], 4);
        if (ab != bb) ++d.bit_diffs;
        const double diff = (double) a[i] - (double) b[i];
        d.max_abs = std::max(d.max_abs, std::fabs(diff));
        num += diff * diff;
        den += (double) b[i] * (double) b[i];
    }
    d.l2_rel = den > 0.0 ? std::sqrt(num / den) : (num == 0.0 ? 0.0 : 1.0);
    return d;
}

struct case_spec {
    const char * label;
    const char * tensor;
    int n_out, n_in;   // as the head/FF the engine multiplies: n_out rows of n_in weights
};

}  // namespace

int main(int argc, char ** argv) {
    const char * model = argc > 1 ? argv[1]
                                  : "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    check_cuda(cudaSetDevice(dev), "cudaSetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device %d: %s (sm_%d%d), %.0f MB free of %.0f MB\n", dev, prop.name, prop.major, prop.minor,
                (double) free_b / 1048576.0, (double) total_b / 1048576.0);

    fnx::Gguf g(model);
    const case_spec cases[] = {{"head", "output.weight", 262144, 3072}, {"dense-ff", "blk.0.ffn_up.weight", 12288, 3072}};
    const int splits[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};

    for (const case_spec & cs : cases) {
        const fnx::Tensor * t = g.find(cs.tensor);
        if (!t) {
            fail(cs.tensor);
            continue;
        }
        if (t->type != fnx::T_Q8_0) {
            std::printf("FAIL: %s is %s, not Q8_0\n", cs.tensor, fnx::type_name(t->type).c_str());
            ++g_failures;
            continue;
        }
        const int n_out = (int) t->ne[1], n_in = (int) t->ne[0];
        if (n_out != cs.n_out || n_in != cs.n_in) {
            std::printf("FAIL: %s is %dx%d, expected %dx%d\n", cs.tensor, n_in, n_out, cs.n_in, cs.n_out);
            ++g_failures;
            continue;
        }
        const size_t nb = (size_t) n_in / fnx::Q8_0_QK;
        const int max_split = splits[sizeof splits / sizeof splits[0] - 1];

        device_buffer dw(t->nbytes), dx((size_t) n_in * sizeof(float)),
                dxq(nb * sizeof(fnx::q8_1_block)), dy_base((size_t) n_out * sizeof(float)),
                dy_split((size_t) n_out * sizeof(float)), dpartial((size_t) n_out * max_split * sizeof(float));
        check_cuda(cudaMemcpy(dw.p, t->data, dw.bytes, cudaMemcpyHostToDevice), "H2D weights");

        std::mt19937_64 rng(0x51f7u + (uint64_t) n_out);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<float> x((size_t) n_in);
        for (float & v : x) v = u(rng);
        check_cuda(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice), "H2D x");

        const fnx::q8_0_block * wd = (const fnx::q8_0_block *) dw.p;
        fnx::q8_1_block * xqd = (fnx::q8_1_block *) dxq.p;
        const float * xd = (const float *) dx.p;
        float * yb = (float *) dy_base.p;
        float * ys = (float *) dy_split.p;
        float * part = (float *) dpartial.p;

        fnx::q8_1_quantize(xd, xqd, n_in);
        fnx::q8_0_matvec_dp4a(wd, xqd, yb, n_out, n_in);
        check_cuda(cudaGetLastError(), "base launch");
        check_cuda(cudaDeviceSynchronize(), "base sync");
        std::vector<float> y_base((size_t) n_out), y_split((size_t) n_out);
        check_cuda(cudaMemcpy(y_base.data(), dy_base.p, dy_base.bytes, cudaMemcpyDeviceToHost), "D2H base");

        const double bytes = (double) n_out * (double) nb * (double) sizeof(fnx::q8_0_block);
        std::printf("\n%s (%s): %d x %d, %.1f MB, %.0f blocks/row\n", cs.label, cs.tensor, n_out, n_in,
                    bytes / 1048576.0, (double) nb);

        // Correctness of every split against the non-split kernel, then the interleaved timing that
        // reuses those very launches.
        std::vector<diff_stats> stats;
        for (int split : splits) {
            fnx::q8_0_matvec_dp4a_splitk(wd, xqd, ys, n_out, n_in, split, part);
            check_cuda(cudaGetLastError(), "split launch");
            check_cuda(cudaDeviceSynchronize(), "split sync");
            check_cuda(cudaMemcpy(y_split.data(), dy_split.p, dy_split.bytes, cudaMemcpyDeviceToHost), "D2H split");
            const diff_stats d = compare(y_split, y_base);
            stats.push_back(d);
            if (split == 1 && d.bit_diffs != 0) fail("split 1 is not bit-identical to q8_0_matvec_dp4a");
            if (split > 1 && !(d.l2_rel < 1e-5)) {
                std::printf("FAIL: split %d L2 rel %.3g is not below 1e-5\n", split, d.l2_rel);
                ++g_failures;
            }
        }

        std::vector<std::function<void()>> fns;
        fns.push_back([&] { fnx::q8_0_matvec_dp4a(wd, xqd, yb, n_out, n_in); });
        for (int split : splits) {
            fns.push_back([&, split] { fnx::q8_0_matvec_dp4a_splitk(wd, xqd, ys, n_out, n_in, split, part); });
        }
        const int windows = 5;
        const int iters = n_out >= 1 << 17 ? 10 : 100;
        const std::vector<float> us = bench_interleaved(fns, windows, iters);
        check_cuda(cudaGetLastError(), "bench launches");
        std::printf("%8s %12s %9s %9s %12s %10s\n", "split", "us/launch", "GB/s", "max|diff|", "L2 rel", "bit diffs");
        const double base_us = us[0], base_bw = bytes / (base_us * 1e-6) / 1e9;
        std::printf("%8s %12.2f %9.1f %9s %12s %10s\n", "base", base_us, base_bw, "-", "-", "-");
        const size_t nsplits = sizeof splits / sizeof splits[0];
        int best = -1;
        for (size_t i = 0; i < nsplits; ++i) {
            const double bw = bytes / (us[i + 1] * 1e-6) / 1e9;
            const bool wins = us[i + 1] < us[0] && (best < 0 || us[i + 1] < us[(size_t) best + 1]);
            std::printf("%8d %12.2f %9.1f %9.3g %12.3g %10lld\n", splits[i], us[i + 1], bw, stats[i].max_abs,
                        stats[i].l2_rel, stats[i].bit_diffs);
            if (wins) best = (int) i;
        }
        if (best < 0) {
            std::printf("%s: no split beats the non-split kernel (%.2f us)\n", cs.label, us[0]);
        } else {
            const double best_us = us[(size_t) best + 1];
            std::printf("%s: best %.2f us at split %d (%.2fx the non-split kernel)\n", cs.label, best_us,
                        splits[best], us[0] / best_us);
        }
    }

    std::printf("\n%s\n", g_failures == 0 ? "PASS" : "FAILURES");
    return g_failures == 0 ? 0 : 1;
}
