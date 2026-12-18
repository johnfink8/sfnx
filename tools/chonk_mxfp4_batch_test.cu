// One-kernel MXFP4 matvec over the MoE layer's selected experts (src/chonk_mxfp4_batch.cuh): ten (or any number of)
// routed experts in one launch, the activation quantized to Q8_1 once.
//
// Checks: the batch kernel is bit-identical to n_exp separate mxfp4_matvec_dp4a launches (the row's block/lane
// assignment and summation order are the single-expert kernel's), the f32-activation variant is bit-identical to n_exp
// mxfp4_matvec launches, the Q8_1 kernel is within the activation's own rounding of that reference and of a
// double-precision CPU reference for the Q8_1 path. Measures all of them on the real blk.10.ffn_up_exps weights,
// whose MXFP4 slices the MoE's up projection reads.
//
// Build (synthetic checks only): /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14
//   -o /tmp/chonk_mxfp4_batch_test tools/chonk_mxfp4_batch_test.cu
// Build and run on the real weights (one shard; the reader maps its siblings):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1
//   -DCHONK_MXFP4_BATCH_GGUF -I src -o /tmp/chonk_mxfp4_batch_test tools/chonk_mxfp4_batch_test.cu src/gguf.cpp
//   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_mxfp4_batch_test /home/joe/models/nemochonk/
//   NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_mxfp4_batch.cuh"

#if defined(CHONK_MXFP4_BATCH_GGUF)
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
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

size_t g_dev_bytes = 0, g_dev_peak = 0;   // what this program holds on the device, and the most it ever held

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

// Q8_1 sort of a vector on the host, as q8_1_quantize_kernel does it: per 32 values, d = max|x| / 127 (1 when that is
// 0), q = round-to-nearest-even of x / d clamped to +-127.
std::vector<fnx::q8_1_block> q8_1_host(const std::vector<float> & x) {
    std::vector<fnx::q8_1_block> out(x.size() / fnx::Q8_0_QK);
    for (size_t b = 0; b < out.size(); ++b) {
        float m = 0.0f;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) m = std::max(m, std::fabs(x[b * 32 + j]));
        const float d = m / 127.0f;
        out[b].d = d == 0.0f ? 1.0f : d;
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) {
            int q = (int) std::rint(x[b * 32 + j] * inv);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            out[b].qs[j] = (int8_t) q;
        }
    }
    return out;
}

// Double-precision dot of the Q8_1 path: kvalues[nibble] * 2^(e-128) * q * d_x per value. Also the sum of the
// absolute products, for a rounding-error tolerance.
void matvec_q8_ref(const fnx::mxfp4_block * w, const std::vector<fnx::q8_1_block> & xq, double * y, double * abs_sum,
                   int n_out, int n_in) {
    const int nb = n_in / 32;
    for (int r = 0; r < n_out; ++r) {
        double acc = 0.0, sum = 0.0;
        for (int kb = 0; kb < nb; ++kb) {
            const fnx::mxfp4_block & b = w[(size_t) r * nb + kb];
            const double dw = (double) fnx::mxfp4_scale(b.e), dx = (double) xq[(size_t) kb].d;
            for (int j = 0; j < 16; ++j) {
                const double p0 = (double) fnx::mxfp4_e2m1_doubled(b.qs[j] & 0xF) * dw * (double) xq[(size_t) kb].qs[j] * dx;
                const double p1 = (double) fnx::mxfp4_e2m1_doubled(b.qs[j] >> 4) * dw * (double) xq[(size_t) kb].qs[j + 16] * dx;
                acc += p0 + p1;
                sum += std::fabs(p0) + std::fabs(p1);
            }
        }
        y[r] = acc;
        abs_sum[r] = sum;
    }
}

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

// The three paths on one geometry: ten (or n_exp) experts of an MXFP4 stack, on the device at dw with `stride` bytes
// between experts. `experts` is the selection, in the order the outputs are written.
void run_case(const char * name, const uint8_t * dw, int64_t stride, const std::vector<int> & experts, int n_out,
              int n_in, const std::vector<float> & x, int iters) {
    const int n_exp = (int) experts.size();
    const size_t out_vals = (size_t) n_exp * n_out;
    const size_t wbytes = (size_t) n_exp * stride;
    std::printf("--- %s: %d experts, %d in, %d out, %.1f MB of weights ---\n", name, n_exp, n_in, n_out,
                (double) wbytes / (1024.0 * 1024.0));

    device_buffer dx(x.size() * sizeof(float)), dxq((size_t) (n_in / 32) * sizeof(fnx::q8_1_block)),
            dexp(experts.size() * sizeof(int)), dy_f32(out_vals * sizeof(float)),
            dy_dp4a(out_vals * sizeof(float)), dy_b8(out_vals * sizeof(float)), dy_b4(out_vals * sizeof(float)),
            dy_b2(out_vals * sizeof(float)), dy_bf32(out_vals * sizeof(float));
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(dexp.p, experts.data(), experts.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D experts");

    std::vector<float> y_f32(out_vals), y_dp4a(out_vals), y_b8(out_vals), y_b4(out_vals), y_b2(out_vals),
            y_bf32(out_vals);

    // 1. The current f32-activation kernel, one launch per expert.
    for (int k = 0; k < n_exp; ++k) {
        fnx::mxfp4_matvec((const fnx::mxfp4_block *) (dw + (size_t) experts[(size_t) k] * stride), dx.as<float>(),
                          dy_f32.as<float>() + (size_t) k * n_out, n_out, n_in);
    }
    // 2. The activation quantized once, then one dp4a launch per expert.
    fnx::q8_1_quantize(dx.as<float>(), dxq.as<fnx::q8_1_block>(), n_in);
    for (int k = 0; k < n_exp; ++k) {
        fnx::mxfp4_matvec_dp4a(dw + (size_t) experts[(size_t) k] * stride, dxq.p,
                               dy_dp4a.as<float>() + (size_t) k * n_out, n_out, n_in);
    }
    // 3. The batch kernel: one launch, the same Q8_1 blocks.
    fnx::mxfp4_matvec_batch<8>(dw, stride, dexp.as<int>(), dxq.p, dy_b8.as<float>(), n_out, n_in, n_exp);
    fnx::mxfp4_matvec_batch<4>(dw, stride, dexp.as<int>(), dxq.p, dy_b4.as<float>(), n_out, n_in, n_exp);
    fnx::mxfp4_matvec_batch<2>(dw, stride, dexp.as<int>(), dxq.p, dy_b2.as<float>(), n_out, n_in, n_exp);
    // 4. The same grid on the f32 activation: one launch, the current kernel's rows.
    fnx::mxfp4_matvec_batch_f32(dw, stride, dexp.as<int>(), dx.as<float>(), dy_bf32.as<float>(), n_out, n_in, n_exp);
    check_cuda(cudaGetLastError(), "launch");
    check_cuda(cudaDeviceSynchronize(), "sync");
    check_cuda(cudaMemcpy(y_f32.data(), dy_f32.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H f32");
    check_cuda(cudaMemcpy(y_dp4a.data(), dy_dp4a.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H dp4a");
    check_cuda(cudaMemcpy(y_b8.data(), dy_b8.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H batch8");
    check_cuda(cudaMemcpy(y_b4.data(), dy_b4.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H batch4");
    check_cuda(cudaMemcpy(y_b2.data(), dy_b2.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H batch2");
    check_cuda(cudaMemcpy(y_bf32.data(), dy_bf32.p, out_vals * sizeof(float), cudaMemcpyDeviceToHost), "D2H batch f32");

    // The f32 variant must reproduce the ten single-expert launches exactly, not merely closely.
    {
        int bad = 0;
        for (size_t i = 0; i < out_vals; ++i) bad += fbits(y_bf32[i]) != fbits(y_f32[i]);
        if (bad != 0) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: batch_f32 differs from the %d f32-activation launches in %d values",
                          name, n_exp, bad);
            fail(msg);
        } else {
            std::printf("PASS: %s batch_f32 bit-identical to %d mxfp4_matvec launches (%zu values)\n", name, n_exp,
                        out_vals);
        }
    }

    // The batch kernel must reproduce the per-expert integer path exactly: same block assignment, same summation order.
    int mism = 0;
    for (size_t i = 0; i < out_vals; ++i) mism += fbits(y_b8[i]) != fbits(y_dp4a[i]);
    if (mism != 0) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: batch<8> differs from the %d dp4a launches in %d of %zu values", name,
                      n_exp, mism, out_vals);
        fail(msg);
    } else {
        std::printf("PASS: %s batch<8> bit-identical to %d mxfp4_matvec_dp4a launches (%zu values)\n", name, n_exp,
                    out_vals);
    }
    for (int w : {4, 2}) {
        const std::vector<float> & yb = w == 4 ? y_b4 : y_b2;
        int bad = 0;
        for (size_t i = 0; i < out_vals; ++i) bad += fbits(yb[i]) != fbits(y_dp4a[i]);
        if (bad != 0) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: batch<%d> differs from the dp4a launches in %d values", name, w, bad);
            fail(msg);
        } else {
            std::printf("PASS: %s batch<%d> bit-identical to the dp4a launches\n", name, w);
        }
    }

    // Against the f32-activation kernel: the difference is the Q8_1 activation's rounding, which the existing integer
    // path already has (measured: the two are the same to the last bit).
    auto report_delta = [&](const std::vector<float> & yq, const std::vector<float> & yref, const char * what) {
        double maxabs = 0.0, maxy = 0.0, rms_d = 0.0, rms_y = 0.0;
        for (size_t i = 0; i < out_vals; ++i) {
            const double d = std::fabs((double) yq[i] - yref[i]);
            maxabs = std::max(maxabs, d);
            maxy = std::max(maxy, (double) std::fabs(yref[i]));
            rms_d += d * d;
            rms_y += (double) yref[i] * yref[i];
        }
        rms_d = std::sqrt(rms_d / (double) out_vals);
        rms_y = std::sqrt(rms_y / (double) out_vals);
        std::printf("  %s vs f32-activation matvec: max abs diff %.3e = %.2e of max|y| %.4f, rms ratio %.2e\n", what,
                    maxabs, maxabs / maxy, maxy, rms_d / rms_y);
        // How the per-element relative error is spread (|diff| / |y|, floored at a millionth of max|y|): the Q8_1
        // activation's rounding is independent of y, so the ratio's tail is the rows where the dot cancels.
        if (std::strcmp(what, "batch") == 0) {
            std::vector<double> rel(out_vals);
            for (size_t i = 0; i < out_vals; ++i) {
                const double den = std::max((double) std::fabs(yref[i]), 1e-6 * maxy);
                rel[i] = std::fabs((double) yq[i] - yref[i]) / den;
            }
            std::sort(rel.begin(), rel.end());
            size_t within = 0;
            for (size_t i = 0; i < out_vals; ++i) within += rel[i] <= 2e-3;
            std::printf("    per element: %zu/%zu within 2e-3 relative, median %.2e, p90 %.2e, worst %.2e\n", within,
                        out_vals, rel[out_vals / 2], rel[out_vals * 9 / 10], rel.back());
        }
        return maxabs / maxy;
    };
    const double d_batch = report_delta(y_b8, y_f32, "batch");
    const double d_dp4a = report_delta(y_dp4a, y_f32, "dp4a");
    const std::string extra = name;
    if (d_batch != d_dp4a) {
        fail((extra + ": the batch path adds error over the per-expert integer path").c_str());
    }
    // The Q8_1 activation's own floor: ~6e-3 of max|y| on these weights, which the existing single-expert integer path
    // sits at as well (the two are the same to the last bit above); anything past 1e-2 is a bug, not quantization.
    if (!(d_batch <= 1e-2)) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "%s: batch vs f32 kernel max abs diff is %.2e of max|y|, past the Q8_1 floor bound 1e-2", name,
                      d_batch);
        fail(msg);
    }

    // Independent arithmetic check: double-precision dot of the same Q8_1 blocks.
    {
        const std::vector<fnx::q8_1_block> xqh = q8_1_host(x);
        std::vector<double> yref((size_t) n_out), abs_sum((size_t) n_out);
        double max_norm = 0.0;
        int worst = -1;
        for (int k = 0; k < n_exp; ++k) {
            // the CPU reference reads the same bytes: fetch the expert's slice once through the device-free copy
            std::vector<fnx::mxfp4_block> wh((size_t) n_out * (n_in / 32));
            check_cuda(cudaMemcpy(wh.data(), dw + (size_t) experts[(size_t) k] * stride, wh.size() * sizeof(fnx::mxfp4_block),
                                  cudaMemcpyDeviceToHost),
                       "D2H expert");
            matvec_q8_ref(wh.data(), xqh, yref.data(), abs_sum.data(), n_out, n_in);
            for (int r = 0; r < n_out; ++r) {
                const double err = std::fabs((double) y_b8[(size_t) k * n_out + r] - yref[(size_t) r]);
                const double tol = 1e-5 * abs_sum[(size_t) r] + 1e-6 * std::fabs(yref[(size_t) r]) + 1e-9;
                if (err / tol > max_norm) {
                    max_norm = err / tol;
                    worst = r;
                }
            }
        }
        if (max_norm > 1.0) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: batch vs double-precision Q8_1 reference: worst row %d err/tol %.4f",
                          name, worst, max_norm);
            fail(msg);
        } else {
            std::printf("PASS: %s batch within the rounding bound of the double-precision Q8_1 reference (worst row "
                        "%d, err/tol %.3f)\n", name, worst, max_norm);
        }
    }

    // Timing, the activation quantized inside each quantized path (as the MoE layer runs it).
    const int ne = n_exp;
    const double t_f32 = us_per_iter([&] {
        for (int k = 0; k < ne; ++k)
            fnx::mxfp4_matvec((const fnx::mxfp4_block *) (dw + (size_t) experts[(size_t) k] * stride), dx.as<float>(),
                              dy_f32.as<float>() + (size_t) k * n_out, n_out, n_in);
    }, iters);
    const double t_q = us_per_iter([&] { fnx::q8_1_quantize(dx.as<float>(), dxq.as<fnx::q8_1_block>(), n_in); }, iters);
    const double t_dp4a = us_per_iter([&] {
        fnx::q8_1_quantize(dx.as<float>(), dxq.as<fnx::q8_1_block>(), n_in);
        for (int k = 0; k < ne; ++k)
            fnx::mxfp4_matvec_dp4a(dw + (size_t) experts[(size_t) k] * stride, dxq.p,
                                   dy_dp4a.as<float>() + (size_t) k * n_out, n_out, n_in);
    }, iters);
    struct vt { const char * label; float * y; };
    const vt variants[] = {{"batch<8>", dy_b8.as<float>()}, {"batch<4>", dy_b4.as<float>()}, {"batch<2>", dy_b2.as<float>()}};
    double t_batch[3];
    for (int v = 0; v < 3; ++v) {
        float * yv = variants[v].y;
        t_batch[v] = us_per_iter([&] {
            fnx::q8_1_quantize(dx.as<float>(), dxq.as<fnx::q8_1_block>(), n_in);
            if (v == 0)
                fnx::mxfp4_matvec_batch<8>(dw, stride, dexp.as<int>(), dxq.p, yv, n_out, n_in, n_exp);
            else if (v == 1)
                fnx::mxfp4_matvec_batch<4>(dw, stride, dexp.as<int>(), dxq.p, yv, n_out, n_in, n_exp);
            else
                fnx::mxfp4_matvec_batch<2>(dw, stride, dexp.as<int>(), dxq.p, yv, n_out, n_in, n_exp);
        }, iters);
    }
    const double gb = (double) wbytes / 1e9;
    char l_f32[64], l_dp4a[64];
    std::snprintf(l_f32, sizeof(l_f32), "%d x mxfp4_matvec (f32 activation)", n_exp);
    std::snprintf(l_dp4a, sizeof(l_dp4a), "q8_1_quantize + %d x dp4a", n_exp);
    std::printf("  timing over %d iterations, %.1f MB of weights per iteration:\n", iters, gb * 1000.0);
    std::printf("    %-34s %8.2f us  (%6.1f GB/s)   %d launches\n", l_f32, t_f32, gb / (t_f32 * 1e-6), n_exp);
    std::printf("    %-34s %8.2f us  (%6.1f GB/s)   %d launches\n", l_dp4a, t_dp4a, gb / (t_dp4a * 1e-6), n_exp + 1);
    for (int v = 0; v < 3; ++v) {
        std::printf("    %-34s %8.2f us  (%6.1f GB/s)   2 launches  %.2fx the f32 path, %.2fx the dp4a path\n",
                    (std::string("q8_1_quantize + 1 x ") + variants[v].label).c_str(), t_batch[v],
                    gb / (t_batch[v] * 1e-6), t_f32 / t_batch[v], t_dp4a / t_batch[v]);
    }
    const double t_bf32 = us_per_iter([&] {
        fnx::mxfp4_matvec_batch_f32(dw, stride, dexp.as<int>(), dx.as<float>(), dy_bf32.as<float>(), n_out, n_in, n_exp);
    }, iters);
    std::printf("    %-34s %8.2f us  (%6.1f GB/s)   1 launch   %.2fx the f32 path, bit-identical to it\n",
                "1 x batch_f32 (exact)", t_bf32, gb / (t_bf32 * 1e-6), t_f32 / t_bf32);
    std::printf("    (q8_1_quantize alone: %.2f us; this case's buffers: %.1f MB, peak held %.1f MB)\n", t_q,
                (double) (wbytes + 6 * out_vals * sizeof(float) + x.size() * sizeof(float) +
                          (size_t) (n_in / 32) * sizeof(fnx::q8_1_block) + experts.size() * sizeof(int)) /
                    (1024.0 * 1024.0),
                (double) g_dev_peak / (1024.0 * 1024.0));
}

void test_synthetic() {
    // The kernel's constant-shift decode equals ggml's doubled E2M1 table for all 16 nibbles (nibble 8 is +0).
    int bad_nibble = -1;
    for (unsigned n = 0; n < 16; ++n) {
        if (fnx::mxfp4_batch_value(n) != fnx::mxfp4_e2m1_doubled(n)) bad_nibble = (int) n;
    }
    if (bad_nibble >= 0) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "mxfp4_batch_value(%d) = %d, ggml's table says %d", bad_nibble,
                      fnx::mxfp4_batch_value((unsigned) bad_nibble), fnx::mxfp4_e2m1_doubled((unsigned) bad_nibble));
        fail(msg);
    } else {
        std::printf("PASS: mxfp4_batch_value matches the doubled E2M1 table for 16/16 nibbles\n");
    }

    // Odd geometry: an expert list out of order, a row count that leaves the last block's warps idle.
    {
        constexpr int n_in = 64, n_out = 5;
        const int nb = n_in / 32;
        std::mt19937_64 rng(0xBEEF5EEDu);
        std::vector<fnx::mxfp4_block> w((size_t) 3 * n_out * nb);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].e = (uint8_t) (120 + (rng() % 21));   // 2^-8..2^12: every product finite
            for (int j = 0; j < 16; ++j) w[i].qs[j] = (uint8_t) (rng() & 0xFF);
        }
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<float> x((size_t) n_in);
        for (float & v : x) v = u(rng);
        const std::vector<int> experts = {2, 0, 1};
        device_buffer dw(w.size() * sizeof(fnx::mxfp4_block));
        check_cuda(cudaMemcpy(dw.p, w.data(), w.size() * sizeof(fnx::mxfp4_block), cudaMemcpyHostToDevice), "H2D w");
        run_case("synthetic n_out=5 n_in=64 (experts 2,0,1)", dw.as<uint8_t>(), (int64_t) n_out * nb * 17, experts,
                 n_out, n_in, x, 100);
    }
    // One expert, one block per row.
    {
        constexpr int n_in = 32, n_out = 1;
        fnx::mxfp4_block b{};
        b.e = 128;   // scale 1.0
        for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (0xF0 | (15 - j));
        float x[32];
        for (int j = 0; j < 32; ++j) x[j] = (float) (j + 1);
        device_buffer dw(sizeof b);
        check_cuda(cudaMemcpy(dw.p, &b, sizeof b, cudaMemcpyHostToDevice), "H2D w");
        run_case("synthetic n_out=1 n_in=32", dw.as<uint8_t>(), sizeof b, {0}, n_out, n_in,
                 std::vector<float>(x, x + 32), 50);
    }
}

#if defined(CHONK_MXFP4_BATCH_GGUF)
// The real routed-expert weights: ten selected experts of blk.10.ffn_up_exps, then the same experts' bytes arranged
// into the requested 3072-in x 4096-out geometry (a row is four consecutive experts' rows, so every byte is the
// model's own; 4 * 768 = 3072).
void test_gguf(const char * path) {
    fnx::Gguf g(path);
    const fnx::Tensor & t = g.t("blk.10.ffn_up_exps.weight");
    const size_t row_bytes = t.row_bytes();
    std::printf("blk.10.ffn_up_exps.weight: type %s (%u), ne=[%lld,%lld,%lld,%lld], row %zu B, %zu B\n",
                fnx::type_name(t.type).c_str(), t.type, (long long) t.ne[0], (long long) t.ne[1],
                (long long) t.ne[2], (long long) t.ne[3], row_bytes, t.nbytes);
    if (t.type != fnx::T_MXFP4 || t.ne[0] % 32 != 0 || row_bytes % 17 != 0) {
        fail("blk.10.ffn_up_exps.weight is not an MXFP4 expert stack");
        return;
    }
    const int n_in = (int) t.ne[0], n_out = (int) t.ne[1];
    const int n_src = (int) t.ne[2];
    const int64_t stride = (int64_t) n_out * (int64_t) row_bytes;
    if ((size_t) 10 * (size_t) stride > t.nbytes) {
        fail("the tensor holds fewer than ten experts");
        return;
    }

    std::mt19937_64 rng(20251217u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x768((size_t) n_in);
    for (float & v : x768) v = nd(rng);


    {
        // The layer's own geometry: the first ten experts of the stack, contiguously, as the loader lays them out.
        device_buffer dw((size_t) 10 * (size_t) stride);
        check_cuda(cudaMemcpy(dw.p, t.data, (size_t) 10 * (size_t) stride, cudaMemcpyHostToDevice), "H2D 10 experts");
        std::vector<int> experts(10);
        for (int k = 0; k < 10; ++k) experts[(size_t) k] = k;
        char label[192];
        std::snprintf(label, sizeof(label), "blk.10.ffn_up_exps experts 0..9 (%d in, %d out)", n_in, n_out);
        run_case(label, dw.as<uint8_t>(), stride, experts, n_out, n_in, x768, 200);
    }

    // The requested 3072-in x 4096-out shape, from the model's own rows: expert k's row r is rows r of source experts
    // 4k .. 4k+3, and 4 * n_in = 3072.
    const int factor = 3072 / n_in;
    const int n_req = 3072;
    if (3072 % n_in != 0 || (int64_t) factor * 10 > n_src) {
        std::printf("NOTE: the tensor's width %d cannot be stacked to 3072 in from %d experts; skipping\n", n_in, n_src);
    } else {
        const size_t src_row_bytes = row_bytes;                       // 768 values -> 24 blocks
        const size_t dst_row_bytes = (size_t) factor * row_bytes;     // 3072 values -> 96 blocks
        std::vector<uint8_t> host((size_t) 10 * (size_t) n_out * dst_row_bytes);
        for (int k = 0; k < 10; ++k) {
            for (int r = 0; r < n_out; ++r) {
                for (int m = 0; m < factor; ++m) {
                    const uint8_t * src = t.data + (size_t) (k * factor + m) * stride + (size_t) r * src_row_bytes;
                    uint8_t * dst = host.data() + ((size_t) k * n_out + r) * dst_row_bytes + (size_t) m * src_row_bytes;
                    std::memcpy(dst, src, src_row_bytes);
                }
            }
        }
        device_buffer dw((size_t) 10 * (size_t) n_out * dst_row_bytes);
        check_cuda(cudaMemcpy(dw.p, host.data(), host.size(), cudaMemcpyHostToDevice), "H2D 3072-in stack");
        std::vector<float> x3072((size_t) n_req);
        for (float & v : x3072) v = nd(rng);
        std::vector<int> experts(10);
        for (int k = 0; k < 10; ++k) experts[(size_t) k] = k;
        run_case("blk.10.ffn_up_exps rows stacked 4 experts wide (3072 in, 4096 out)", dw.as<uint8_t>(),
                 (int64_t) n_out * (int64_t) dst_row_bytes, experts, n_out, n_req, x3072, 100);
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

#if defined(CHONK_MXFP4_BATCH_GGUF)
    if (argc > 1) {
        try {
            test_gguf(argv[1]);
        } catch (const std::exception & e) {
            char msg[512];
            std::snprintf(msg, sizeof(msg), "gguf weights: %s", e.what());
            fail(msg);
        }
    } else {
        std::printf("NOTE: built with CHONK_MXFP4_BATCH_GGUF; pass the MXFP4 GGUF's first shard to time real weights\n");
    }
#else
    (void) argc;
    (void) argv;
    std::printf("NOTE: built without CHONK_MXFP4_BATCH_GGUF; only the synthetic checks ran\n");
#endif

    std::printf(g_failures == 0 ? "ALL PASS\n" : "%d FAILURES\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
