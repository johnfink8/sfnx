// Benchmark for the row/warp mapping and load-width variants in src/chonk_rows_tune.cuh.
//
// Two shapes, both on the real decode workhorses:
//   Q8:    3072 x 3072 Q8_0 weights, Q8_1 activations (the dp4a path);
//   MXFP4: 10 experts of 4096 x 768 MXFP4 weights (the half2 path), the routed-expert shape.
//
// Every variant is run interleaved within each repetition (one measurement per variant per rep,
// 5 reps) and the reported number is the min over reps. Each variant is checked against the
// baseline kernel's output on the same buffers before it is timed.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//            tools/chonk_rows_tune_test.cu -o bin/chonk_rows_tune_test
// Run:   CUDA_VISIBLE_DEVICES=0 bin/chonk_rows_tune_test [reps]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_rows_tune.cuh"

namespace {

int g_failures = 0;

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

struct result {
    std::string name;
    double ms = 0.0;      // min over reps
    double ms_mean = 0.0; // mean over reps
    double ms_first = 0.0;
    double max_rel = 0.0;
};

// Interleaved min-of-reps timing. `launch` is one measurement unit (one kernel, or ten experts).
template <class F>
void bench(std::vector<result> & out, const std::vector<std::pair<std::string, F>> & variants,
           int reps, int inner) {
    out.assign(variants.size(), result{});
    for (size_t i = 0; i < variants.size(); ++i) out[i].name = variants[i].first;

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");

    for (int r = 0; r < reps; ++r) {
        for (size_t i = 0; i < variants.size(); ++i) {
            const F & launch = variants[i].second;
            for (int w = 0; w < 2; ++w) {
                for (int k = 0; k < inner; ++k) launch();
            }
            check_cuda(cudaDeviceSynchronize(), "warmup sync");
            check_cuda(cudaEventRecord(start), "record");
            for (int k = 0; k < inner; ++k) launch();
            check_cuda(cudaEventRecord(stop), "record");
            check_cuda(cudaEventSynchronize(stop), "sync");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            const double t = ms / (double) inner;
            result & res = out[i];
            if (r == 0) {
                res.ms_first = t;
                res.ms = t;
            } else {
                res.ms = std::min(res.ms, t);
            }
            res.ms_mean += t / (double) reps;
        }
    }
    check_cuda(cudaEventDestroy(start), "destroy");
    check_cuda(cudaEventDestroy(stop), "destroy");
}

void print_table(std::vector<result> & rows, const char * title, double bytes, double base_ms) {
    std::printf("\n%s  (%.2f MB touched per call)\n", title, bytes / (1024.0 * 1024.0));
    std::printf("  %-30s %9s %9s %9s %9s %8s\n", "variant", "min ms", "mean ms", "GB/s", "vs base",
                "max rel");
    for (const result & r : rows) {
        std::printf("  %-30s %9.4f %9.4f %9.1f %8.2fx %8.1e\n", r.name.c_str(), r.ms, r.ms_mean,
                    bytes / (r.ms * 1e6), base_ms / r.ms, r.max_rel);
    }
}

// ---------------------------------------------------------------- Q8

void run_q8(int reps) {
    const int n_out = 3072, n_in = 3072;
    const int nb = n_in / fnx::Q8_0_QK;
    const size_t wbytes = (size_t) n_out * nb * sizeof(fnx::q8_0_block);

    std::vector<uint8_t> w(wbytes);
    std::mt19937_64 rng(0xC0FFEEu);
    for (int r = 0; r < n_out; ++r) {
        for (int kb = 0; kb < nb; ++kb) {
            fnx::q8_0_block b;
            const uint32_t h = 0x3C00u + (uint32_t) ((rng() % 12) << 9);  // f16 scale, 1..12
            b.d = (uint16_t) h;
            for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t) (int) (rng() % 255) - 127;
            std::memcpy(&w[(size_t) r * nb * 34 + (size_t) kb * 34], &b, 34);
        }
    }
    std::vector<float> x(n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & v : x) v = nd(rng);

    device_buffer dw(wbytes), dx(x.size() * sizeof(float)), dxq((size_t) nb * sizeof(fnx::q8_1_block)),
            dy((size_t) n_out * sizeof(float));
    check_cuda(cudaMemcpy(dw.p, w.data(), wbytes, cudaMemcpyHostToDevice), "H2D w");
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    const uint8_t * wp = (const uint8_t *) dw.p;
    fnx::q8_1_block * xq = (fnx::q8_1_block *) dxq.p;
    float * yp = (float *) dy.p;
    fnx::q8_1_quantize((const float *) dx.p, xq, n_in);
    check_cuda(cudaDeviceSynchronize(), "quantize");

    // Reference output: the shipped integer kernel.
    std::vector<float> y_ref((size_t) n_out), y_test((size_t) n_out);
    fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) wp, xq, yp, n_out, n_in);
    check_cuda(cudaDeviceSynchronize(), "ref");
    check_cuda(cudaMemcpy(y_ref.data(), yp, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H");

    using fn = std::function<void()>;
    std::vector<std::pair<std::string, fn>> v;
    auto add_v = [&](const std::string & name,
                     const std::function<void(const void *, const fnx::q8_1_block *, float *)> & launch) {
        v.emplace_back(name, [wp, xq, yp, launch]() { launch(wp, xq, yp); });
    };

    add_v("ref dp4a 1row/warp w8", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) a, const_cast<fnx::q8_1_block *>(b), c, n_out,
                              n_in);
    });
    add_v("rows1 w4 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_rows<1, 4, 1>(a, b, c, n_out, n_in);
    });
    add_v("rows1 w8 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_rows<1, 8, 1>(a, b, c, n_out, n_in);
    });
    add_v("rows1 w8 u3", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_rows<1, 8, 3>(a, b, c, n_out, n_in);
    });
    add_v("rows2 w4 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_rows<2, 4, 1>(a, b, c, n_out, n_in);
    });
    add_v("rows2 w8 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_rows<2, 8, 1>(a, b, c, n_out, n_in);
    });
    add_v("rows2 w8 u3", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_rows<2, 8, 3>(a, b, c, n_out, n_in);
    });
    add_v("rows4 w8 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_rows<4, 8, 1>(a, b, c, n_out, n_in);
    });
    add_v("pair32 w4 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_pair32<2, 4, 1>(a, b, c, n_out, n_in);
    });
    add_v("pair32 w8 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_pair32<2, 8, 1>(a, b, c, n_out, n_in);
    });
    add_v("pair32 w8 u3", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_pair32<2, 8, 3>(a, b, c, n_out, n_in);
    });
    add_v("pair32 r4 w8 u1", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_pair32<4, 8, 1>(a, b, c, n_out, n_in);
    });
    add_v("pair32 r4 w8 u6", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_pair32<4, 8, 6>(a, b, c, n_out, n_in);
    });
    add_v("vec128 w4", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_vec128<4>(a, b, c, n_out, n_in);
    });
    add_v("vec128 w8", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::tune::q8_vec128<8>(a, b, c, n_out, n_in);
    });

    const int reps_used = reps;
    std::vector<std::pair<std::string, fn>> timed;
    for (auto & e : v) timed.emplace_back(e.first, e.second);
    // Correctness for every variant (before timing).
    fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) wp, xq, yp, n_out, n_in);
    check_cuda(cudaDeviceSynchronize(), "ref2");
    check_cuda(cudaMemcpy(y_ref.data(), yp, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H2");
    for (size_t i = 1; i < timed.size(); ++i) {
        timed[i].second();
        check_cuda(cudaGetLastError(), timed[i].first.c_str());
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaMemcpy(y_test.data(), dy.p, y_test.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2Hv");
        double worst = 0.0;
        for (int r = 0; r < n_out; ++r) {
            const double den = std::max(std::fabs((double) y_ref[r]), 1e-3);
            worst = std::max(worst, std::fabs((double) y_test[r] - (double) y_ref[r]) / den);
        }
        std::printf("  %-30s max rel vs shipped dp4a %.2e%s\n", timed[i].first.c_str(), worst,
                    worst < 1e-5 ? "" : "   <-- MISMATCH");
        if (!(worst < 1e-5)) ++g_failures;
    }

    std::vector<result> res;
    bench(res, timed, reps_used, 10);
    // Attach correctness numbers by re-running the checks is unnecessary; recompute cheaply.
    print_table(res, "Q8 dp4a 3072x3072", (double) wbytes, res[0].ms);
}

// ---------------------------------------------------------------- MXFP4

void run_mxfp4(int reps) {
    const int n_out = 4096, n_in = 768, experts = 10;
    const int nb = n_in / fnx::MXFP4_QK;
    const size_t expert_bytes = (size_t) n_out * nb * sizeof(fnx::mxfp4_block);

    std::vector<fnx::mxfp4_block> w((size_t) n_out * nb);
    std::mt19937_64 rng(0x5EEDu);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint64_t r = rng();
        w[i].e = (uint8_t) (124 + ((r >> 8) % 9));
        for (int j = 0; j < 16; ++j) w[i].qs[j] = (uint8_t) rng();
    }
    std::vector<float> x(n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & v : x) v = nd(rng);

    device_buffer dw(expert_bytes * experts), dx(x.size() * sizeof(float)),
            dy((size_t) n_out * sizeof(float));
    for (int e = 0; e < experts; ++e) {
        check_cuda(cudaMemcpy((uint8_t *) dw.p + e * expert_bytes, w.data(), expert_bytes,
                              cudaMemcpyHostToDevice),
                   "H2D expert");
    }
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    const fnx::mxfp4_block * wbase = (const fnx::mxfp4_block *) dw.p;
    const size_t expert_blocks = (size_t) n_out * nb;
    float * yp = (float *) dy.p;
    const float * xp = (const float *) dx.p;

    std::vector<float> y_ref((size_t) n_out), y_test((size_t) n_out);
    fnx::mxfp4_matvec_half2(wbase, xp, yp, n_out, n_in);
    check_cuda(cudaDeviceSynchronize(), "ref");
    check_cuda(cudaMemcpy(y_ref.data(), yp, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H");

    using fn = std::function<void()>;
    std::vector<std::pair<std::string, fn>> v;
    auto add_v = [&](const std::string & name,
                     const std::function<void(const fnx::mxfp4_block *, const float *, float *)> & launch) {
        v.emplace_back(name, [wbase, xp, yp, launch]() { launch(wbase, xp, yp); });
    };

    add_v("ref half2 1row/warp w8", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e) {
            fnx::mxfp4_matvec_half2(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
        }
    });
    add_v("rows1 w4 u1", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_rows<1, 4, 1>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("rows2 w8 u1", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_rows<2, 8, 1>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("rows4 w8 u1", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_rows<4, 8, 1>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("rows4 w8 u3", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_rows<4, 8, 3>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("rows4 w4 u3", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_rows<4, 4, 3>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("tbl rows1 w8 u1", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_tbl<1, 8, 1>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("tbl rows2 w8 u1", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_tbl<2, 8, 1>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("tbl rows4 w8 u1", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_tbl<4, 8, 1>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("tbl rows4 w8 u3", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_tbl<4, 8, 3>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("tbl rows4 w4 u3", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_tbl<4, 4, 3>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });

    std::vector<double> rels(v.size(), 0.0);
    for (size_t i = 1; i < v.size(); ++i) {
        v[i].second();
        check_cuda(cudaGetLastError(), v[i].first.c_str());
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaMemcpy(y_test.data(), dy.p, y_test.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2Hv");
        double worst = 0.0;
        for (int r = 0; r < n_out; ++r) {
            const double den = std::max(std::fabs((double) y_ref[r]), 1e-3);
            worst = std::max(worst, std::fabs((double) y_test[r] - (double) y_ref[r]) / den);
        }
        rels[i] = worst;
        std::printf("  %-30s max rel vs shipped half2 %.2e%s\n", v[i].first.c_str(), worst,
                    worst < 1e-2 ? "" : "   <-- MISMATCH");
        if (!(worst < 1e-2)) ++g_failures;
    }

    std::vector<result> res;
    bench(res, v, reps, 2);
    for (size_t i = 0; i < res.size(); ++i) res[i].max_rel = rels[i];
    print_table(res, "MXFP4 half2 10 x 4096x768", (double) expert_bytes * experts, res[0].ms);
}

// ---------------------------------------------------------------- calibration

__global__ void bw_probe_kernel(const uint4 * __restrict__ p, long n4, float * __restrict__ out) {
    uint32_t s = 0;
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0xDEADBEEFu) out[0] = 1.0f;
}

void run_probe() {
    const long bytes = 40L << 20;  // 40 MB: no cache residency
    device_buffer d(bytes), dy(4);
    const long n4 = bytes / 16;
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "props");
    const int grid = prop.multiProcessorCount * 8;
    auto launch = [&]() {
        bw_probe_kernel<<<grid, 256>>>((const uint4 *) d.p, n4, (float *) dy.p);
    };
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "ev");
    check_cuda(cudaEventCreate(&b), "ev");
    for (int i = 0; i < 3; ++i) launch();
    check_cuda(cudaDeviceSynchronize(), "warm");
    double best = 1e9;
    for (int r = 0; r < 5; ++r) {
        check_cuda(cudaEventRecord(a), "rec");
        launch();
        check_cuda(cudaEventRecord(b), "rec");
        check_cuda(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, (double) ms);
    }
    std::printf("\nstream probe (40 MB, %d CTAs): %.3f ms = %.1f GB/s\n", grid, best,
                (double) bytes / (best * 1e6));
    check_cuda(cudaEventDestroy(a), "d");
    check_cuda(cudaEventDestroy(b), "d");
}

}  // namespace

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 5;
    cudaDeviceProp prop{};
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device %d: %s, %d SMs, %.0f MHz\n", dev, prop.name, prop.multiProcessorCount,
                prop.clockRate / 1000.0);
    run_probe();
    run_q8(reps);
    run_mxfp4(reps);
    if (g_failures) {
        std::printf("\n%d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("\nall variants match their baselines\n");
    return 0;
}
