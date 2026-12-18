// Timing and correctness of the batched Q8_0 int8 matvec (src/chonk_q8_batch.cuh) against n_rows
// separate q8_0_matvec_dp4a calls, on a 3072x3072 and a 6144x3072 matrix with n_rows = 4 and 16.
// The batched path quantizes the rows in one launch (q8_1_quantize_rows) and multiplies in one
// launch (q8_0_matmul_dp4a); the separate path is n_rows (q8_1_quantize + q8_0_matvec_dp4a) pairs.
// Reference: f32 dots over f16-dequantized weights and dequantized q8_1 activation rows (a second,
// informational one uses the raw f32 activations to show the q8_1 quantization loss).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_q8_batch_test.cu -o /tmp/chonk_q8_batch_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_q8_batch_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "../src/chonk_q8_batch.cuh"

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
};

// f32 reference: one dequantized weight row, then a float dot per activation row (std::fma, so the
// product is not contracted differently between builds). raw_x picks the raw f32 activations
// instead of the dequantized q8_1 rows.
void ref_matmul(const std::vector<fnx::q8_0_block> & w, const std::vector<fnx::q8_1_block> & xq,
                const std::vector<float> & x, int n_out, int n_in, int n_rows, bool raw_x,
                std::vector<float> & y) {
    const int nb = n_in / fnx::Q8_0_QK;
    y.assign((size_t) n_rows * n_out, 0.0f);
    auto worker = [&](int r0, int r1) {
        std::vector<float> wr(n_in), xr(n_in);
        for (int r = r0; r < r1; ++r) {
            const fnx::q8_0_block * wb = w.data() + (size_t) r * nb;
            for (int kb = 0; kb < nb; ++kb) {
                fnx::q8_0_dequant_block(wb[kb], wr.data() + (size_t) kb * fnx::Q8_0_QK);
            }
            for (int t = 0; t < n_rows; ++t) {
                if (raw_x) {
                    for (int i = 0; i < n_in; ++i) xr[i] = x[(size_t) t * n_in + i];
                } else {
                    const fnx::q8_1_block * xb = xq.data() + (size_t) t * nb;
                    for (int kb = 0; kb < nb; ++kb) {
                        const float d = xb[kb].d;
                        for (int j = 0; j < fnx::Q8_0_QK; ++j) {
                            xr[(size_t) kb * fnx::Q8_0_QK + j] = (float) xb[kb].qs[j] * d;
                        }
                    }
                }
                float acc = 0.0f;
                for (int i = 0; i < n_in; ++i) acc = std::fma(wr[i], xr[i], acc);
                y[(size_t) t * n_out + r] = acc;
            }
        }
    };
    const int nt = (int) std::max(1u, std::min(std::thread::hardware_concurrency(), 16u));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) {
        th.emplace_back(worker, (int) ((int64_t) n_out * i / nt), (int) ((int64_t) n_out * (i + 1) / nt));
    }
    for (auto & t : th) t.join();
}

// Us per run of two variants: they alternate inside every window, so both meet the same contention
// (GPU0 is shared), and each keeps its minimum window.
struct pair_us {
    float a, b;
};

template <typename A, typename B>
pair_us bench_pair(A a, B b, int windows = 6, int iters = 20) {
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

struct case_result {
    pair_us q, mm, all;
};

}  // namespace

int main() {
    check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device %d: %s (sm_%d%d), %.0f MB free of %.0f MB\n", dev, prop.name, prop.major, prop.minor,
                (double) free_b / 1048576.0, (double) total_b / 1048576.0);

    const struct {
        int n_out, n_in;
    } shapes[] = {{3072, 3072}, {6144, 3072}};
    // 13 rows is not a launch size: it goes out as 8 + 4 + 1, and its outputs are still compared
    // bit for bit with the 13 separate calls.
    const int rows_list[] = {4, 13, 16};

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
        device_buffer dw(w.size() * sizeof(fnx::q8_0_block));
        check_cuda(cudaMemcpy(dw.p, w.data(), dw.bytes, cudaMemcpyHostToDevice), "H2D w");

        for (int n_rows : rows_list) {
            // Activations: n_rows rows of uniform [-1, 1).
            std::vector<float> x((size_t) n_rows * n_in);
            std::uniform_real_distribution<float> u(-1.0f, 1.0f);
            for (float & v : x) v = u(rng);

            const size_t nbq = (size_t) n_rows * nb;
            device_buffer dx(x.size() * sizeof(float)), dxq(nbq * sizeof(fnx::q8_1_block)),
                    dxq1((size_t) nb * sizeof(fnx::q8_1_block)), dy((size_t) n_rows * n_out * sizeof(float)),
                    dy_sep((size_t) n_rows * n_out * sizeof(float));
            check_cuda(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice), "H2D x");

            const float * xd = (const float *) dx.p;
            const fnx::q8_0_block * wd = (const fnx::q8_0_block *) dw.p;
            fnx::q8_1_block * xqd = (fnx::q8_1_block *) dxq.p;
            fnx::q8_1_block * xq1 = (fnx::q8_1_block *) dxq1.p;
            float * yd = (float *) dy.p;
            float * ysd = (float *) dy_sep.p;

            // Correctness: batched path, then the n_rows separate calls, on the same inputs.
            fnx::q8_1_quantize_rows(xd, xqd, n_in, n_rows);
            fnx::q8_0_matmul_dp4a(wd, xqd, yd, n_out, n_in, n_rows);
            std::vector<fnx::q8_1_block> xq_h(nbq), xq_sep_h(nbq);
            std::vector<float> y_batch((size_t) n_rows * n_out), y_sep((size_t) n_rows * n_out);
            check_cuda(cudaGetLastError(), "batched launches");
            check_cuda(cudaDeviceSynchronize(), "batched sync");
            check_cuda(cudaMemcpy(xq_h.data(), dxq.p, dxq.bytes, cudaMemcpyDeviceToHost), "D2H xq");
            check_cuda(cudaMemcpy(y_batch.data(), dy.p, dy.bytes, cudaMemcpyDeviceToHost), "D2H y batch");

            for (int t = 0; t < n_rows; ++t) {
                fnx::q8_1_quantize(xd + (size_t) t * n_in, xq1, n_in);
                check_cuda(cudaDeviceSynchronize(), "single-row quantize sync");
                check_cuda(cudaMemcpy(&xq_sep_h[(size_t) t * nb], dxq1.p, dxq1.bytes, cudaMemcpyDeviceToHost),
                           "D2H xq row");
                fnx::q8_0_matvec_dp4a(wd, xq1, ysd + (size_t) t * n_out, n_out, n_in);
            }
            check_cuda(cudaGetLastError(), "separate launches");
            check_cuda(cudaDeviceSynchronize(), "separate sync");
            check_cuda(cudaMemcpy(y_sep.data(), dy_sep.p, dy_sep.bytes, cudaMemcpyDeviceToHost), "D2H y sep");

            const size_t q_bytes = nbq * sizeof(fnx::q8_1_block);
            if (std::memcmp(xq_h.data(), xq_sep_h.data(), q_bytes) != 0) {
                fail("q8_1_quantize_rows differs from the n_rows q8_1_quantize calls");
            }
            double max_mm_diff = 0.0;
            int mm_diff_count = 0;
            for (size_t i = 0; i < y_batch.size(); ++i) {
                if (fbits(y_batch[i]) != fbits(y_sep[i])) ++mm_diff_count;
                max_mm_diff = std::max(max_mm_diff, std::fabs((double) y_batch[i] - (double) y_sep[i]));
            }

            // f32 references: dequantized q8_1 rows (what the int8 path computes) and raw f32 rows.
            std::vector<float> ref_q, ref_raw;
            ref_matmul(w, xq_h, x, n_out, n_in, n_rows, false, ref_q);
            ref_matmul(w, xq_h, x, n_out, n_in, n_rows, true, ref_raw);

            auto max_abs_rel = [&](const std::vector<float> & ref, double & max_abs, double & rel) {
                max_abs = 0.0;
                double max_ref = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs((double) y_batch[i] - (double) ref[i]));
                    max_ref = std::max(max_ref, std::fabs((double) ref[i]));
                }
                rel = max_ref > 0.0 ? max_abs / max_ref : (max_abs == 0.0 ? 0.0 : 1.0);
            };
            double abs_q = 0.0, rel_q = 0.0, abs_raw = 0.0, rel_raw = 0.0;
            max_abs_rel(ref_q, abs_q, rel_q);
            max_abs_rel(ref_raw, abs_raw, rel_raw);

            // Timing: batched (2 launches) vs separate (2 * n_rows launches), interleaved.
            const case_result tm{
                    bench_pair([&] { fnx::q8_1_quantize_rows(xd, xqd, n_in, n_rows); },
                               [&] {
                                   for (int t = 0; t < n_rows; ++t)
                                       fnx::q8_1_quantize(xd + (size_t) t * n_in, xq1, n_in);
                               }),
                    bench_pair([&] { fnx::q8_0_matmul_dp4a(wd, xqd, yd, n_out, n_in, n_rows); },
                               [&] {
                                   for (int t = 0; t < n_rows; ++t)
                                       fnx::q8_0_matvec_dp4a(wd, xqd + (size_t) t * nb,
                                                             ysd + (size_t) t * n_out, n_out, n_in);
                               }),
                    bench_pair([&] {
                                   fnx::q8_1_quantize_rows(xd, xqd, n_in, n_rows);
                                   fnx::q8_0_matmul_dp4a(wd, xqd, yd, n_out, n_in, n_rows);
                               },
                               [&] {
                                   for (int t = 0; t < n_rows; ++t) {
                                       fnx::q8_1_quantize(xd + (size_t) t * n_in, xq1, n_in);
                                       fnx::q8_0_matvec_dp4a(wd, xq1, ysd + (size_t) t * n_out, n_out, n_in);
                                   }
                               }),
            };

            std::printf("\nshape n_out=%d n_in=%d (nb=%d), n_rows=%d\n", n_out, n_in, nb, n_rows);
            std::printf("  quantize            batch %8.2f us (1 launch)   separate %8.2f us (%d launches)  %.2fx\n",
                        tm.q.a, tm.q.b, n_rows, tm.q.b / tm.q.a);
            std::printf("  matmul              batch %8.2f us (1 launch)   separate %8.2f us (%d launches)  %.2fx\n",
                        tm.mm.a, tm.mm.b, n_rows, tm.mm.b / tm.mm.a);
            std::printf("  quantize + matmul   batch %8.2f us               separate %8.2f us              %.2fx\n",
                        tm.all.a, tm.all.b, tm.all.b / tm.all.a);
            std::printf("  weights read once: %.1f MB batched vs %.1f MB separate\n",
                        (double) w.size() * sizeof(fnx::q8_0_block) / 1048576.0,
                        (double) w.size() * sizeof(fnx::q8_0_block) * n_rows / 1048576.0);
            std::printf("  batch vs separate: %s (max |diff| %.3g over %zu outputs, %d differing)\n",
                        mm_diff_count ? "MISMATCH" : "bit-identical", max_mm_diff, y_batch.size(), mm_diff_count);
            std::printf("  vs f32 ref (dequantized q8_1 rows): max abs %.4g, rel %.3g (tol 2e-3) -> %s\n", abs_q,
                        rel_q, rel_q <= 2e-3 ? "PASS" : "FAIL");
            std::printf("  vs f32 ref (raw f32 rows):          max abs %.4g, rel %.3g (q8_1 activation quantization, informational)\n",
                        abs_raw, rel_raw);
            if (mm_diff_count) fail("batched matmul differs from the separate matvec calls");
            if (!(rel_q <= 2e-3)) fail("batched matmul outside the 2e-3 relative tolerance");

            std::printf("  device buffers: %.1f MB (cap 1 GB)\n",
                        (double) (dw.bytes + dx.bytes + dxq.bytes + dxq1.bytes + dy.bytes + dy_sep.bytes) /
                                1048576.0);
        }
    }

    if (g_failures) {
        std::printf("\nRESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("\nRESULT: PASS\n");
    return 0;
}
