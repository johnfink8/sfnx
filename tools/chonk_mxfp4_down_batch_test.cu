// Test and benchmark for the batched MoE down projection (src/chonk_mxfp4_down_batch.cuh): n_exp experts
// of a stacked MXFP4 tensor, each against its own activation, in one launch.
//
// Checks:
//  - the batched kernel reproduces n_exp mxfp4_matvec_half2 launches bit for bit (same warp/row
//    assignment, same half2 arithmetic, same staged activation), and its L2 relative error is <= 1e-3
//    (0 in practice); this is checked on an odd synthetic geometry (shuffled expert list, a row count
//    that leaves warps idle, a padded activation stride) and on ten real blk.10.ffn_down_exps slices;
//  - mxfp4_down_weighted_add reproduces a double-precision weighted sum of those outputs;
//  - for reference, the per-expert Q8_1 dp4a path's L2 error against the half2 outputs, which is why the
//    batched kernel keeps the half2 arithmetic instead of quantizing the activation per expert.
// Times ten single-expert half2 launches against the one batched launch on the real 768x4096 down
// slices and on the 3072x4096 shape chonk_mxfp4_speed_test benches.
//
// Build (synthetic checks): /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14
//   -o /tmp/chonk_mxfp4_down_batch_test tools/chonk_mxfp4_down_batch_test.cu
// Build and run on the real weights (one shard; the reader maps its siblings):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1
//   -DCHONK_MXFP4_DOWN_GGUF -I src -o /tmp/chonk_mxfp4_down_batch_test tools/chonk_mxfp4_down_batch_test.cu src/gguf.cpp
//   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_mxfp4_down_batch_test /home/joe/models/nemochonk/
//   NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_mxfp4_down_batch.cuh"
#include "../src/chonk_q8.cuh"

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_35B
#define FNX_35B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif
#if defined(CHONK_MXFP4_DOWN_GGUF)
#include "../src/gguf.hpp"
#endif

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
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

size_t g_dev_bytes = 0, g_dev_peak = 0;

struct device_buffer {
    void * p = nullptr;
    size_t bytes = 0;
    explicit device_buffer(size_t n) : bytes(n ? n : 1) {
        check_cuda(cudaMalloc(&p, bytes), "cudaMalloc");
        g_dev_bytes += bytes;
        g_dev_peak = std::max(g_dev_peak, g_dev_bytes);
    }
    ~device_buffer() {
        if (p) {
            cudaFree(p);
            g_dev_bytes -= bytes;
        }
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    template <typename T>
    T * as() const {
        return (T *) p;
    }
};

template <typename F>
double us_per_iter(F f, int iters) {
    for (int i = 0; i < 5; ++i) f();
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "event create");
    check_cuda(cudaEventCreate(&b), "event create");
    check_cuda(cudaEventRecord(a), "event record");
    for (int i = 0; i < iters; ++i) f();
    check_cuda(cudaEventRecord(b), "event record");
    check_cuda(cudaEventSynchronize(b), "event sync");
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double) ms * 1000.0 / (double) iters;
}

double l2_rel(const std::vector<float> & y, const std::vector<float> & ref) {
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) y[i] - (double) ref[i];
        d2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
    }
    return std::sqrt(d2 / (r2 + 1e-300));
}

// stack: n_exp experts' blocks, w_stride bytes apart, expert slot k at k * w_stride; x: n_exp activations,
// x_stride floats apart; wts: n_exp weights. Runs the reference launches, the batched kernels and the
// weighted add, checks them, and times them.
void run_case(const char * name, const std::vector<uint8_t> & stack, int64_t w_stride,
              const std::vector<int> & experts, int n_out, int n_in, const std::vector<float> & x, int x_stride,
              const std::vector<float> & wts, int iters, bool full_checks) {
    const int n_exp = (int) experts.size();
    const size_t out_vals = (size_t) n_exp * n_out;
    const size_t wbytes = (size_t) n_exp * (size_t) w_stride;
    std::printf("--- %s: %d experts, %d rows x %d in per expert, %.1f MB of weights ---\n", name, n_exp, n_out, n_in,
                (double) wbytes / (1024.0 * 1024.0));

    device_buffer dw(stack.size()), dx(x.size() * sizeof(float)), dexp(experts.size() * sizeof(int)),
            dwts(wts.size() * sizeof(float)), dyref(out_vals * sizeof(float)), dyb4(out_vals * sizeof(float)),
            dyb8(out_vals * sizeof(float)), dyb16(out_vals * sizeof(float)), dyadd((size_t) n_out * sizeof(float)),
            dyq(out_vals * sizeof(float)), dxq((size_t) n_exp * (n_in / 32) * sizeof(fnx::q8_1_block));
    check_cuda(cudaMemcpy(dw.p, stack.data(), stack.size(), cudaMemcpyHostToDevice), "H2D weights");
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(dexp.p, experts.data(), experts.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D experts");
    check_cuda(cudaMemcpy(dwts.p, wts.data(), wts.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D wts");

    fnx::mxfp4_down_batch<4>(dw.p, w_stride, dexp.as<int>(), dx.as<float>(), x_stride, dyb4.as<float>(), n_out, n_in,
                             n_exp);
    fnx::mxfp4_down_batch<8>(dw.p, w_stride, dexp.as<int>(), dx.as<float>(), x_stride, dyb8.as<float>(), n_out, n_in,
                             n_exp);
    fnx::mxfp4_down_batch<16>(dw.p, w_stride, dexp.as<int>(), dx.as<float>(), x_stride, dyb16.as<float>(), n_out,
                              n_in, n_exp);
    fnx::mxfp4_down_weighted_add(dyb8.as<float>(), dwts.as<float>(), dyadd.as<float>(), n_out, n_exp);
    check_cuda(cudaGetLastError(), "launch");
    check_cuda(cudaDeviceSynchronize(), "sync");

    std::vector<float> yref(out_vals);
    device_buffer dy1((size_t) n_out * sizeof(float));  // one row's worth, reused by the reference launches
    for (int k = 0; k < n_exp; ++k) {
        fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) ((const uint8_t *) dw.p + (size_t) experts[(size_t) k] * (size_t) w_stride),
                                dx.as<float>() + (size_t) k * (size_t) x_stride, dy1.as<float>(), n_out, n_in);
        check_cuda(cudaMemcpy(yref.data() + (size_t) k * n_out, dy1.p, (size_t) n_out * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H ref");
    }
    check_cuda(cudaGetLastError(), "reference launch");

    std::vector<float> yb4(out_vals), yb8(out_vals), yb16(out_vals), yadd((size_t) n_out), yq(out_vals);
    check_cuda(cudaMemcpy(yb4.data(), dyb4.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H batch4");
    check_cuda(cudaMemcpy(yb8.data(), dyb8.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H batch8");
    check_cuda(cudaMemcpy(yb16.data(), dyb16.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H batch16");
    check_cuda(cudaMemcpy(yadd.data(), dyadd.p, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost), "D2H add");

    struct vt { const char * label; const std::vector<float> * y; };
    const vt variants[] = {{"batch<4>", &yb4}, {"batch<8>", &yb8}, {"batch<16>", &yb16}};
    for (const vt & v : variants) {
        int bits = 0;
        for (size_t i = 0; i < out_vals; ++i) bits += fbits((*v.y)[i]) != fbits(yref[i]);
        const double l2 = l2_rel(*v.y, yref);
        std::printf("  %-10s vs %d mxfp4_matvec_half2 launches: %d/%zu values differ bitwise, L2 rel %.3e\n",
                    v.label, n_exp, bits, out_vals, l2);
        if (!(l2 <= 1e-3)) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "%s: %s L2 rel %.3e exceeds 1e-3", name, v.label, l2);
            fail(msg);
        }
        if (bits != 0) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "%s: %s is not bit-identical to the half2 launches (%d values)", name,
                          v.label, bits);
            fail(msg);
        }
    }

    // The weighted add against a double-precision sum of the reference outputs.
    {
        std::vector<double> ref((size_t) n_out, 0.0);
        for (int k = 0; k < n_exp; ++k)
            for (int i = 0; i < n_out; ++i)
                ref[(size_t) i] += (double) wts[(size_t) k] * (double) yref[(size_t) k * n_out + i];
        double maxabs = 0.0, maxref = 0.0;
        for (int i = 0; i < n_out; ++i) {
            maxabs = std::max(maxabs, std::fabs((double) yadd[(size_t) i] - ref[(size_t) i]));
            maxref = std::max(maxref, std::fabs(ref[(size_t) i]));
        }
        std::printf("  weighted add vs double sum: max abs diff %.3e (max |out| %.4f, %.2e relative)\n", maxabs, maxref,
                    maxabs / (maxref + 1e-30));
        if (!(maxabs <= 1e-5 * maxref + 1e-7)) fail("weighted add deviates from the double-precision sum");
    }

    double t_q8 = 0.0;
    if (full_checks) {
        // Why the down batch keeps half2: per-expert Q8_1 quantization plus the integer dp4a matvec.
        for (int k = 0; k < n_exp; ++k) {
            fnx::q8_1_quantize(dx.as<float>() + (size_t) k * (size_t) x_stride,
                               dxq.as<fnx::q8_1_block>() + (size_t) k * (n_in / 32), n_in);
            fnx::mxfp4_matvec_dp4a((const uint8_t *) dw.p + (size_t) experts[(size_t) k] * (size_t) w_stride,
                                   dxq.as<fnx::q8_1_block>() + (size_t) k * (n_in / 32),
                                   dyq.as<float>() + (size_t) k * n_out, n_out, n_in);
        }
        check_cuda(cudaGetLastError(), "q8 launch");
        check_cuda(cudaDeviceSynchronize(), "q8 sync");
        check_cuda(cudaMemcpy(yq.data(), dyq.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H q8");
        std::printf("  per-expert q8_1_quantize + dp4a vs the half2 launches: L2 rel %.3e (the activation's rounding)\n",
                    l2_rel(yq, yref));
    }

    const double gb = (double) wbytes / 1e9;
    const double t_ref = us_per_iter([&] {
        for (int k = 0; k < n_exp; ++k)
            fnx::mxfp4_matvec_half2(
                    (const fnx::mxfp4_block *) ((const uint8_t *) dw.p + (size_t) experts[(size_t) k] * (size_t) w_stride),
                    dx.as<float>() + (size_t) k * (size_t) x_stride, dy1.as<float>(), n_out, n_in);
    }, iters);
    const double t_b4 = us_per_iter([&] {
        fnx::mxfp4_down_batch<4>(dw.p, w_stride, dexp.as<int>(), dx.as<float>(), x_stride, dyb4.as<float>(), n_out,
                                 n_in, n_exp);
    }, iters);
    const double t_b8 = us_per_iter([&] {
        fnx::mxfp4_down_batch<8>(dw.p, w_stride, dexp.as<int>(), dx.as<float>(), x_stride, dyb8.as<float>(), n_out,
                                 n_in, n_exp);
    }, iters);
    const double t_b16 = us_per_iter([&] {
        fnx::mxfp4_down_batch<16>(dw.p, w_stride, dexp.as<int>(), dx.as<float>(), x_stride, dyb16.as<float>(), n_out,
                                  n_in, n_exp);
    }, iters);
    const double t_add = us_per_iter([&] {
        fnx::mxfp4_down_weighted_add(dyb8.as<float>(), dwts.as<float>(), dyadd.as<float>(), n_out, n_exp);
    }, iters);
    const double t_moe = us_per_iter([&] {
        fnx::mxfp4_down_moe<>(dw.p, w_stride, dexp.as<int>(), dx.as<float>(), x_stride, dwts.as<float>(),
                              dyb8.as<float>(), dyadd.as<float>(), n_out, n_in, n_exp);
    }, iters);
    if (full_checks) {
        t_q8 = us_per_iter([&] {
            for (int k = 0; k < n_exp; ++k) {
                fnx::q8_1_quantize(dx.as<float>() + (size_t) k * (size_t) x_stride,
                                   dxq.as<fnx::q8_1_block>() + (size_t) k * (n_in / 32), n_in);
                fnx::mxfp4_matvec_dp4a((const uint8_t *) dw.p + (size_t) experts[(size_t) k] * (size_t) w_stride,
                                       dxq.as<fnx::q8_1_block>() + (size_t) k * (n_in / 32),
                                       dyq.as<float>() + (size_t) k * n_out, n_out, n_in);
            }
        }, iters);
    }

    std::printf("  timing over %d iterations, %.2f MB of weights per iteration:\n", iters, gb * 1000.0);
    std::printf("    %-40s %8.2f us  (%6.1f GB/s)   %2d launches\n", "10 x mxfp4_matvec_half2", t_ref,
                gb / (t_ref * 1e-6), n_exp);
    std::printf("    %-40s %8.2f us  (%6.1f GB/s)    1 launch   %.2fx\n", "1 x mxfp4_down_batch<4>", t_b4,
                gb / (t_b4 * 1e-6), t_ref / t_b4);
    std::printf("    %-40s %8.2f us  (%6.1f GB/s)    1 launch   %.2fx\n", "1 x mxfp4_down_batch<8>", t_b8,
                gb / (t_b8 * 1e-6), t_ref / t_b8);
    std::printf("    %-40s %8.2f us  (%6.1f GB/s)    1 launch   %.2fx\n", "1 x mxfp4_down_batch<16>", t_b16,
                gb / (t_b16 * 1e-6), t_ref / t_b16);
    std::printf("    %-40s %8.2f us\n", "1 x mxfp4_down_weighted_add", t_add);
    std::printf("    %-40s %8.2f us  (%6.1f GB/s)    2 launches  %.2fx\n", "mxfp4_down_moe (batch<8> + add)",
                t_moe, gb / (t_moe * 1e-6), t_ref / t_moe);
    if (full_checks) {
        std::printf("    %-40s %8.2f us  (%6.1f GB/s)   %2d launches  %.2fx\n",
                    "10 x q8_1_quantize + 10 x mxfp4_matvec_dp4a", t_q8, gb / (t_q8 * 1e-6), 2 * n_exp,
                    t_ref / t_q8);
    }
}

void test_synthetic() {
    // Odd geometry: a shuffled expert list, five rows (the last block's warps idle), a padded activation stride.
    {
        constexpr int n_in = 64, n_out = 5, n_exp = 3;
        const int nb = n_in / 32;
        const int64_t stride = (int64_t) n_out * nb * 17;
        std::mt19937_64 rng(0xD0B5EEDu);
        std::vector<uint8_t> stack((size_t) n_exp * (size_t) stride);
        for (size_t i = 0; i < stack.size(); i += 17) {
            stack[i] = (uint8_t) (124 + (rng() % 9));  // 2^-4 .. 2^4: half2 block sums stay finite
            for (int j = 0; j < 16; ++j) stack[i + 1 + j] = (uint8_t) (rng() & 0xFF);
        }
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int x_stride = n_in + 8;
        std::vector<float> x((size_t) n_exp * x_stride, 0.0f);
        for (float & v : x) v = nd(rng);
        const std::vector<int> experts = {2, 0, 1};
        const std::vector<float> wts = {0.5f, -0.25f, 0.125f};
        run_case("synthetic n_out=5 n_in=64, experts {2,0,1}", stack, stride, experts, n_out, n_in, x, x_stride, wts,
                 100, true);
    }
    // One expert, one block per row.
    {
        constexpr int n_in = 32, n_out = 1;
        std::vector<uint8_t> stack(17);
        stack[0] = 128;  // scale 1.0
        for (int j = 0; j < 16; ++j) stack[1 + j] = (uint8_t) (0xF0 | (15 - j));
        std::vector<float> x(32);
        for (int j = 0; j < 32; ++j) x[(size_t) j] = (float) (j + 1);
        run_case("synthetic n_out=1 n_in=32", stack, 17, {0}, n_out, n_in, x, 32, {1.0f}, 50, true);
    }
}

#if defined(CHONK_MXFP4_DOWN_GGUF)
// The real routed-expert down slices: ten experts of blk.10.ffn_down_exps, each with its own activation.
void test_gguf(const char * path) {
    fnx::Gguf g(path);
    const fnx::Tensor & t = g.t("blk.10.ffn_down_exps.weight");
    const size_t row_bytes = t.row_bytes();
    std::printf("blk.10.ffn_down_exps.weight: type %s (%u), ne=[%lld,%lld,%lld,%lld], row %zu B, %zu B\n",
                fnx::type_name(t.type).c_str(), t.type, (long long) t.ne[0], (long long) t.ne[1],
                (long long) t.ne[2], (long long) t.ne[3], row_bytes, t.nbytes);
    if (t.type != fnx::T_MXFP4 || t.ne[0] % 32 != 0 || row_bytes != (size_t) (t.ne[0] / 32 * 17)) {
        fail("blk.10.ffn_down_exps.weight is not an MXFP4 expert stack");
        return;
    }
    const int n_in = (int) t.ne[0], n_out = (int) t.ne[1], n_src = (int) t.ne[2];
    const int64_t stride = (int64_t) n_out * (int64_t) row_bytes;
    const int n_exp = 10;
    if (n_src < n_exp) {
        fail("the tensor holds fewer than ten experts");
        return;
    }

    // Ten real expert slices, stacked in the model's own byte layout; the device list shuffles which slot
    // feeds which output so the kernel's experts[]/blockIdx.z mapping is exercised.
    const std::vector<int> experts = {9, 3, 0, 7, 5, 1, 8, 4, 6, 2};
    std::vector<uint8_t> stack((size_t) n_exp * (size_t) stride);
    for (int k = 0; k < n_exp; ++k)
        std::memcpy(stack.data() + (size_t) k * (size_t) stride, t.data + (size_t) k * (size_t) stride,
                    (size_t) stride);

    std::mt19937_64 rng(20251217u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int x_stride = n_in;  // the layer's activations are contiguous in practice
    std::vector<float> x((size_t) n_exp * x_stride);
    for (float & v : x) v = nd(rng);
    std::vector<float> wts((size_t) n_exp);
    float sum = 0.0f;
    for (float & v : wts) {
        v = std::fabs(nd(rng));
        sum += v;
    }
    for (float & v : wts) v /= sum;

    device_buffer dw(stack.size());
    check_cuda(cudaMemcpy(dw.p, stack.data(), stack.size(), cudaMemcpyHostToDevice), "H2D 10 experts");

    char label[192];
    std::snprintf(label, sizeof(label), "blk.10.ffn_down_exps experts 0..9 (%d in, %d out)", n_in, n_out);
    run_case(label, stack, stride, experts, n_out, n_in, x, x_stride, wts, 200, true);

    // The shape chonk_mxfp4_speed_test benches (3072 x 4096 per expert), same weights repeated ten times so
    // the ten expert slices still stream 6.7 MB each from HBM: a head-to-head with its half2 number.
    {
        constexpr int bn_out = 3072, bn_in = 4096, be = 10;
        const int bnb = bn_in / 32;
        const int64_t bstride = (int64_t) bn_out * bnb * 17;
        std::mt19937_64 rng2(0x5EEDu);
        std::vector<uint8_t> one((size_t) bstride);
        for (size_t i = 0; i < one.size(); i += 17) {
            one[i] = (uint8_t) (124 + (rng2() % 9));
            for (int j = 0; j < 16; ++j) one[i + 1 + j] = (uint8_t) (rng2() & 0xFF);
        }
        std::vector<uint8_t> bstack((size_t) be * (size_t) bstride);
        for (int k = 0; k < be; ++k) std::memcpy(bstack.data() + (size_t) k * (size_t) bstride, one.data(), one.size());
        std::normal_distribution<float> nd2(0.0f, 1.0f);
        std::vector<float> bx((size_t) be * (size_t) bn_in);
        for (float & v : bx) v = nd2(rng2);
        std::vector<int> bexp((size_t) be);
        for (int k = 0; k < be; ++k) bexp[(size_t) k] = k;
        std::vector<float> bwts((size_t) be, 0.1f);
        run_case("random 3072x4096 x 10 experts", bstack, bstride, bexp, bn_out, bn_in, bx, bn_in, bwts, 50, false);
    }

    std::printf("this program's device allocations peaked at %.1f MB\n", (double) g_dev_peak / (1024.0 * 1024.0));
}
#endif

}  // namespace

int main(int argc, char ** argv) {
    cudaDeviceProp prop{};
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device: %s (sm_%d%d, %.1f MB)\n", prop.name, prop.major, prop.minor,
                (double) prop.totalGlobalMem / (1024.0 * 1024.0));

    test_synthetic();

#if defined(CHONK_MXFP4_DOWN_GGUF)
    if (argc > 1) {
        try {
            test_gguf(argv[1]);
        } catch (const std::exception & e) {
            char msg[512];
            std::snprintf(msg, sizeof(msg), "gguf weights: %s", e.what());
            fail(msg);
        }
    } else {
        std::printf("NOTE: built with CHONK_MXFP4_DOWN_GGUF; pass the MXFP4 GGUF's first shard to run the real slices\n");
    }
#else
    (void) argc;
    (void) argv;
    std::printf("NOTE: built without CHONK_MXFP4_DOWN_GGUF; only the synthetic checks ran\n");
#endif

    std::printf(g_failures == 0 ? "ALL PASS\n" : "%d FAILURES\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
