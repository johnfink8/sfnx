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
// The exact rows-in-flight variants at the end (run_exact_rows) are the exception to the "L2 rel"
// checks: mxfp4_half2_rpw and mxfp4_half2_trow keep the one-warp-per-row mapping, so they are
// compared bit for bit (every f32 bit pattern) against mxfp4_half2_rows<1, 4, 1>, on real blk.10
// routed experts from the GGUF (random weights if the shard is not readable), for 1..4 rows per warp
// and WARPS 1..32 at T = 16 activation rows.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//            -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 \
//            tools/chonk_rows_tune_test.cu src/gguf.cpp -o bin/chonk_rows_tune_test
// Run:   CUDA_VISIBLE_DEVICES=1 bin/chonk_rows_tune_test [reps] [first GGUF shard]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_35B
#define FNX_35B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif

#include "../src/chonk_rows_tune.cuh"
#include "../src/gguf.hpp"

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

// L2 relative difference against a reference row block, and the worst relative error with the same
// floor the shipped speed test uses (1e-3 of the reference's largest magnitude).
struct diff_stats {
    double l2_rel = 0.0;
    double max_rel = 0.0;
};

diff_stats compare(const std::vector<float> & ref, const std::vector<float> & test) {
    double max_ref = 0.0, l2 = 0.0, l2_ref = 0.0;
    for (float v : ref) max_ref = std::max(max_ref, (double) std::fabs(v));
    const double floor = 1e-3 * max_ref + 1e-30;
    diff_stats s;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs((double) test[i] - (double) ref[i]);
        s.max_rel = std::max(s.max_rel, err / std::max((double) std::fabs(ref[i]), floor));
        l2 += err * err;
        l2_ref += (double) ref[i] * ref[i];
    }
    s.l2_rel = std::sqrt(l2 / (l2_ref + 1e-300));
    return s;
}

// Bit-for-bit comparison: the exact rows-in-flight variants must reproduce the reference's f32 bits,
// which the 1e-3 L2 check above cannot tell from a merely close result.
struct bit_diff {
    size_t n = 0;      // differing f32
    size_t first = 0;  // index of the first one
    uint32_t a = 0, b = 0;
};

bit_diff compare_bits(const std::vector<float> & ref, const std::vector<float> & got) {
    bit_diff d;
    const size_t n = std::min(ref.size(), got.size());
    if (ref.size() != got.size()) d.n = std::max(ref.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        uint32_t a, b;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &got[i], 4);
        if (a != b) {
            if (d.n == 0) {
                d.first = i;
                d.a = a;
                d.b = b;
            }
            ++d.n;
        }
    }
    return d;
}

void report_bits(const std::string & name, const bit_diff & d, size_t n) {
    if (d.n == 0) {
        std::printf("  %-34s bit-identical (%zu f32)\n", name.c_str(), n);
        return;
    }
    std::printf("  %-34s %zu of %zu f32 differ; first at %zu: %08x vs reference %08x\n", name.c_str(),
                d.n, n, d.first, d.b, d.a);
    ++g_failures;
}

struct result {
    std::string name;
    double ms = 0.0;      // min over reps
    double ms_mean = 0.0; // mean over reps
    double ms_first = 0.0;
    double l2_rel = 0.0;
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
                "L2 rel");
    size_t best = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        const result & r = rows[i];
        std::printf("  %-30s %9.4f %9.4f %9.1f %8.2fx %8.1e\n", r.name.c_str(), r.ms, r.ms_mean,
                    bytes / (r.ms * 1e6), base_ms / r.ms, r.l2_rel);
        const bool diag = r.name.rfind("nodecode", 0) == 0 || r.name.rfind("nostage", 0) == 0 ||
                          r.name.rfind("stageonly", 0) == 0 || r.name.rfind("ref f32", 0) == 0;
        const bool best_diag = rows[best].name.rfind("nodecode", 0) == 0 ||
                               rows[best].name.rfind("nostage", 0) == 0 ||
                               rows[best].name.rfind("stageonly", 0) == 0 ||
                               rows[best].name.rfind("ref f32", 0) == 0;
        if (!diag && (best_diag || r.ms < rows[best].ms)) best = i;
    }
    std::printf("  best: %s at %.4f ms (%.2fx the first row)\n", rows[best].name.c_str(),
                rows[best].ms, base_ms / rows[best].ms);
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

    add_v("ref shipped dp4a (1 warp/cta)", [&](const void * a, const fnx::q8_1_block * b, float * c) {
        fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) a, const_cast<fnx::q8_1_block *>(b), c, n_out,
                              n_in);
    });
#define Q8_ROWS(R, W, U)                                                                          \
    add_v("rows" #R " w" #W " u" #U, [&](const void * a, const fnx::q8_1_block * b, float * c) {   \
        fnx::tune::q8_rows<R, W, U>(a, b, c, n_out, n_in);                                        \
    })
#define Q8_PAIR(R, W, U)                                                                          \
    add_v("pair32 r" #R " w" #W " u" #U,                                                          \
          [&](const void * a, const fnx::q8_1_block * b, float * c) {                             \
              fnx::tune::q8_pair32<R, W, U>(a, b, c, n_out, n_in);                                \
          })
#define Q8_STAGE(W, U)                                                                               \
    add_v("stage w" #W " u" #U, [&](const void * a, const fnx::q8_1_block * b, float * c) {          \
        fnx::tune::q8_stage<W, U>(a, b, c, n_out, n_in);                                              \
    })
#define Q8_VEC(W)                                                                                 \
    add_v("vec128 w" #W, [&](const void * a, const fnx::q8_1_block * b, float * c) {              \
        fnx::tune::q8_vec128<W>(a, b, c, n_out, n_in);                                            \
    })
    Q8_ROWS(1, 1, 1);
    Q8_ROWS(1, 1, 2);
    Q8_ROWS(1, 1, 3);
    Q8_ROWS(1, 2, 1);
    Q8_ROWS(1, 3, 1);
    Q8_ROWS(1, 4, 1);
    Q8_ROWS(1, 5, 1);
    Q8_ROWS(1, 6, 1);
    Q8_ROWS(1, 2, 2);
    Q8_ROWS(1, 2, 4);
    Q8_ROWS(1, 8, 1);
    Q8_ROWS(2, 1, 1);
    Q8_ROWS(2, 1, 3);
    Q8_ROWS(2, 2, 1);
    Q8_ROWS(2, 4, 1);
    Q8_ROWS(2, 8, 1);
    Q8_ROWS(4, 1, 1);
    Q8_ROWS(4, 8, 1);
    Q8_PAIR(2, 1, 1);
    Q8_PAIR(2, 1, 3);
    Q8_PAIR(2, 2, 1);
    Q8_PAIR(2, 4, 1);
    Q8_PAIR(4, 1, 3);
    Q8_PAIR(4, 8, 1);
    Q8_VEC(1);
    Q8_VEC(4);
    Q8_VEC(8);
    Q8_STAGE(1, 1);
    Q8_STAGE(1, 2);
    Q8_STAGE(2, 1);
    Q8_STAGE(4, 1);
    Q8_STAGE(8, 1);
#undef Q8_ROWS
#undef Q8_STAGE
#undef Q8_PAIR
#undef Q8_VEC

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
        // Only the first n_out rows are copied back, i.e. expert 0 — which is exactly what y_ref holds.
        const diff_stats st = compare(y_ref, y_test);
        std::printf("  %-30s vs shipped dp4a: L2 rel %.2e  max rel %.2e%s\n", timed[i].first.c_str(),
                    st.l2_rel, st.max_rel, st.l2_rel < 1e-3 ? "" : "   <-- MISMATCH");
        if (!(st.l2_rel < 1e-3)) ++g_failures;
    }

    std::vector<result> res;
    bench(res, timed, reps_used, 10);
    // Attach correctness numbers by re-running the checks is unnecessary; recompute cheaply.
    print_table(res, "Q8 dp4a 3072x3072", (double) wbytes, res[0].ms);
}

// ---------------------------------------------------------------- MXFP4

// Diagnostic: the shipped half2 shape with the E2M1 decode replaced by a byte sum, so it prices the
// weight loads + activation staging + reduction with no per-nibble arithmetic. Its output is
// meaningless; it is only ever timed.
template <int ROWS, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_nodecode_kernel(
        const fnx::mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int LANES = 32 / ROWS;
    const int nb = n_in >> 5;
    const int stride = nb + 1;
    extern __shared__ __half2 xs[];
    const int tid = threadIdx.x;
    {
        const int n4 = n_in / 4;
        const float4 * x4 = (const float4 *) x;
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const int kb = i >> 3;
            const int p = 2 * (i & 7);
            xs[p * stride + kb] = __floats2half2_rn(v.x, v.y);
            xs[(p + 1) * stride + kb] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
    }
    const int lane = tid & 31;
    const int sub = lane & (LANES - 1);
    const int row = blockIdx.x * (WARPS * ROWS) + (tid >> 5) * ROWS + (lane / LANES);
    if (row >= n_out) return;
    const fnx::mxfp4_block * row_w = w + (size_t) row * nb;
    float acc = 0.0f;
    for (int kb = sub; kb < nb; kb += LANES) {
        const fnx::mxfp4_block b = row_w[kb];
        uint32_t s = b.e;
#pragma unroll
        for (int j = 0; j < 16; ++j) s += b.qs[j];
        acc = fmaf((float) s, __low2float(xs[0 * stride + kb]) + __high2float(xs[stride + kb]), acc);
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (sub == 0) y[row] = acc;
}

// Diagnostic: the same shape with neither decode nor shared-memory staging (x read from global),
// to separate the staging + barrier cost from everything else. Output is meaningless.
template <int ROWS, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_nostage_kernel(
        const fnx::mxfp4_block * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        int n_out, int n_in) {
    constexpr int LANES = 32 / ROWS;
    const int nb = n_in >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & (LANES - 1);
    const int row = blockIdx.x * (WARPS * ROWS) + (threadIdx.x >> 5) * ROWS + (lane / LANES);
    if (row >= n_out) return;
    const fnx::mxfp4_block * row_w = w + (size_t) row * nb;
    float acc = 0.0f;
    for (int kb = sub; kb < nb; kb += LANES) {
        const fnx::mxfp4_block b = row_w[kb];
        uint32_t s = b.e;
#pragma unroll
        for (int j = 0; j < 16; ++j) s += b.qs[j];
        const float4 v = __ldg((const float4 *) (x + (size_t) kb * 32));
        acc = fmaf((float) s, v.x + v.y + v.z + v.w, acc);
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (sub == 0) y[row] = acc;
}

// Diagnostic: staging only (no weight loads, no decode): stages x and writes one staged value.
template <int WARPS>
__global__ __launch_bounds__(32 * WARPS) void mxfp4_stageonly_kernel(
        const float * __restrict__ x, float * __restrict__ y, int n_out, int n_in) {
    const int nb = n_in >> 5;
    const int stride = nb + 1;
    extern __shared__ __half2 xs[];
    const int tid = threadIdx.x;
    const int n4 = n_in / 4;
    const float4 * x4 = (const float4 *) x;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        const int kb = i >> 3;
        const int p = 2 * (i & 7);
        xs[p * stride + kb] = __floats2half2_rn(v.x, v.y);
        xs[(p + 1) * stride + kb] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    const int row = blockIdx.x * WARPS + (tid >> 5);
    if (row >= n_out) return;
    const float v = __low2float(xs[(tid & 15) * stride + (tid & 7)]);
    if (v == 1e30f) y[row] = v;
}

void run_mxfp4(int reps, int n_out, int n_in, int experts) {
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
            dy((size_t) n_out * experts * sizeof(float));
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
    add_v("ref f32 1row/warp w8", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e) {
            fnx::mxfp4_matvec(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
        }
    });
#define MX_ROWS(R, W, U)                                                                             \
    add_v("rows" #R " w" #W " u" #U, [&](const fnx::mxfp4_block * a, const float * b, float * c) {    \
        for (int e = 0; e < experts; ++e)                                                            \
            fnx::tune::mxfp4_half2_rows<R, W, U>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);  \
    })
#define MX_TBL(R, W, U)                                                                              \
    add_v("tbl rows" #R " w" #W " u" #U,                                                             \
          [&](const fnx::mxfp4_block * a, const float * b, float * c) {                               \
              for (int e = 0; e < experts; ++e)                                                       \
                  fnx::tune::mxfp4_half2_tbl<R, W, U>(a + (size_t) e * expert_blocks, b, c, n_out,     \
                                                      n_in);                                          \
          })
#define MX_ONE(R, W, U)                                                                              \
    add_v("rows" #R " w" #W " u" #U " 1launch",                                                      \
          [&](const fnx::mxfp4_block * a, const float * b, float * c) {                               \
              fnx::tune::mxfp4_half2_rows<R, W, U>(a, b, c, n_out * experts, n_in);                   \
          })
#define MX_ONE_TBL(R, W, U)                                                                          \
    add_v("tbl rows" #R " w" #W " u" #U " 1launch",                                                  \
          [&](const fnx::mxfp4_block * a, const float * b, float * c) {                               \
              fnx::tune::mxfp4_half2_tbl<R, W, U>(a, b, c, n_out * experts, n_in);                    \
          })
#define MX_NODEC(R, W)                                                                               \
    add_v("nodecode r" #R " w" #W, [&](const fnx::mxfp4_block * a, const float * b, float * c) {      \
        for (int e = 0; e < experts; ++e)                                                             \
            mxfp4_nodecode_kernel<R, W>                                                               \
                    <<<(n_out + R * W - 1) / (R * W), 32 * W, fnx::mxfp4_half2_smem(n_in)>>>(          \
                            a + (size_t) e * expert_blocks, b, c, n_out, n_in);                       \
    })
    MX_ROWS(1, 1, 1);
    MX_ROWS(1, 2, 1);
    MX_ROWS(1, 4, 1);
    MX_ROWS(1, 8, 1);
    MX_ROWS(1, 1, 4);
    MX_ROWS(2, 1, 1);
    MX_ROWS(2, 1, 3);
    MX_ROWS(2, 4, 1);
    MX_ROWS(4, 1, 1);
    MX_ROWS(4, 1, 3);
    MX_ROWS(4, 4, 3);
    MX_ROWS(4, 8, 3);
    MX_TBL(1, 1, 1);
    MX_TBL(1, 1, 3);
    MX_TBL(1, 2, 1);
    MX_TBL(1, 4, 1);
    MX_TBL(1, 8, 1);
    MX_TBL(2, 1, 1);
    MX_TBL(4, 1, 1);
    MX_TBL(4, 1, 3);
    MX_TBL(4, 8, 3);
    MX_NODEC(1, 1);
    MX_NODEC(1, 8);
    MX_ONE(1, 8, 1);
    MX_ONE(2, 4, 1);
    MX_ONE(2, 8, 1);
    MX_ONE(2, 8, 3);
    MX_ONE(4, 2, 3);
    MX_ONE(4, 4, 1);
    MX_ONE(4, 4, 3);
    MX_ONE(4, 8, 1);
    MX_ONE(4, 8, 3);
    MX_ONE(4, 8, 6);
    MX_ONE(4, 4, 2);
    MX_ONE(4, 3, 1);
    MX_ONE(4, 6, 1);
    MX_ONE(4, 16, 1);
    MX_ONE(2, 4, 2);
    MX_ONE(2, 6, 1);
    MX_ONE(8, 4, 3);
    MX_ONE(8, 8, 1);
    MX_ONE(8, 8, 3);
    MX_ONE(8, 8, 6);
    MX_ONE_TBL(4, 8, 3);
    MX_ONE_TBL(8, 8, 3);
    add_v("ref half2 1 launch", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        fnx::mxfp4_matvec_half2(a, b, c, n_out * experts, n_in);
    });
    add_v("rows1 w8 u1 1 launch", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        fnx::tune::mxfp4_half2_rows<1, 8, 1>(a, b, c, n_out * experts, n_in);
    });
    add_v("rows4 w8 u3 1 launch", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        fnx::tune::mxfp4_half2_rows<4, 8, 3>(a, b, c, n_out * experts, n_in);
    });
    add_v("tbl rows1 w4 u1 1 launch", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        fnx::tune::mxfp4_half2_tbl<1, 4, 1>(a, b, c, n_out * experts, n_in);
    });
    add_v("tbl rows1 w8 u1 1 launch", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        fnx::tune::mxfp4_half2_tbl<1, 8, 1>(a, b, c, n_out * experts, n_in);
    });
    add_v("tbl rows4 w8 u3 1 launch", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        fnx::tune::mxfp4_half2_tbl<4, 8, 3>(a, b, c, n_out * experts, n_in);
    });
    add_v("nostage r1 w4", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            mxfp4_nostage_kernel<1, 4>
                    <<<(n_out + 3) / 4, 128>>>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("nostage r1 w8", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        for (int e = 0; e < experts; ++e)
            mxfp4_nostage_kernel<1, 8>
                    <<<(n_out + 7) / 8, 256>>>(a + (size_t) e * expert_blocks, b, c, n_out, n_in);
    });
    add_v("stageonly w8", [&](const fnx::mxfp4_block * a, const float * b, float * c) {
        (void) a;
        for (int e = 0; e < experts; ++e)
            mxfp4_stageonly_kernel<8><<<(n_out + 7) / 8, 256, fnx::mxfp4_half2_smem(n_in)>>>(b, c,
                                                                                            n_out, n_in);
    });
#undef MX_ROWS
#undef MX_ONE
#undef MX_ONE_TBL
#undef MX_TBL
#undef MX_NODEC

    std::vector<double> rels(v.size(), 0.0);
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i].first.rfind("nodecode", 0) == 0 || v[i].first.rfind("nostage", 0) == 0 ||
            v[i].first.rfind("stageonly", 0) == 0) {
            continue;  // diagnostic only
        }
        v[i].second();
        check_cuda(cudaGetLastError(), v[i].first.c_str());
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaMemcpy(y_test.data(), dy.p, y_test.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2Hv");
        // Only the first n_out rows are copied back, i.e. expert 0 — which is exactly what y_ref holds.
        const diff_stats st = compare(y_ref, y_test);
        rels[i] = st.l2_rel;
        std::printf("  %-30s vs shipped half2: L2 rel %.2e  max rel %.2e%s\n", v[i].first.c_str(),
                    st.l2_rel, st.max_rel, st.l2_rel < 1e-3 ? "" : "   <-- MISMATCH");
        if (!(st.l2_rel < 1e-3)) ++g_failures;
    }

    std::vector<result> res;
    bench(res, v, reps, 2);
    for (size_t i = 0; i < res.size(); ++i) res[i].l2_rel = rels[i];
    char title[96];
    std::snprintf(title, sizeof title, "MXFP4 half2 %d x %dx%d", experts, n_out, n_in);
    print_table(res, title, (double) expert_bytes * experts, res[0].ms);
}

// ---------------------------------------------------------------- exact rows-in-flight variants

// mxfp4_half2_rpw keeps the one-warp-per-row mapping and gives a warp RPW output rows (the rows are
// different weight rows, so only the staged activation is shared); mxfp4_half2_trow gives a warp
// T = 16 activation rows of one weight row (block kb is the same 17 bytes for all of them, so it is
// loaded and decoded once). Both are bit-identical to the one-row kernel by construction, so they are
// checked bit for bit, not with the 1e-3 L2 bound.
constexpr int kRows = 16;  // T: the prompt pass's widest chunk

template <int RPW, int WARPS>
inline void launch_rpw(const fnx::mxfp4_block * w, const float * x, float * y, int n_out, int n_in) {
    fnx::tune::mxfp4_half2_rpw<RPW, WARPS, 1>(w, x, y, n_out, n_in);
}

template <int RPW>
void rpw_warps(int warps, const fnx::mxfp4_block * w, const float * x, float * y, int n_out, int n_in) {
    switch (warps) {
        case 4: launch_rpw<RPW, 4>(w, x, y, n_out, n_in); break;
        case 8: launch_rpw<RPW, 8>(w, x, y, n_out, n_in); break;
        case 16: launch_rpw<RPW, 16>(w, x, y, n_out, n_in); break;
        default: launch_rpw<RPW, 32>(w, x, y, n_out, n_in); break;
    }
}

void rpw_call(int rpw, int warps, const fnx::mxfp4_block * w, const float * x, float * y, int n_out,
              int n_in) {
    switch (rpw) {
        case 1: rpw_warps<1>(warps, w, x, y, n_out, n_in); break;
        case 2: rpw_warps<2>(warps, w, x, y, n_out, n_in); break;
        case 3: rpw_warps<3>(warps, w, x, y, n_out, n_in); break;
        default: rpw_warps<4>(warps, w, x, y, n_out, n_in); break;
    }
}

template <int ROWS, int WARPS>
inline void launch_trow(const fnx::mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                        int xstride, int ystride) {
    fnx::tune::mxfp4_half2_trow<ROWS, WARPS, kRows>(w, x, y, n_out, n_in, xstride, ystride);
}

template <int ROWS>
void trow_warps(int warps, const fnx::mxfp4_block * w, const float * x, float * y, int n_out, int n_in,
                int xstride, int ystride) {
    switch (warps) {
        case 4: launch_trow<ROWS, 4>(w, x, y, n_out, n_in, xstride, ystride); break;
        case 8: launch_trow<ROWS, 8>(w, x, y, n_out, n_in, xstride, ystride); break;
        case 16: launch_trow<ROWS, 16>(w, x, y, n_out, n_in, xstride, ystride); break;
        default: launch_trow<ROWS, 32>(w, x, y, n_out, n_in, xstride, ystride); break;
    }
}

void trow_call(int rows, int warps, const fnx::mxfp4_block * w, const float * x, float * y, int n_out,
               int n_in, int xstride, int ystride) {
    switch (rows) {
        case 1: trow_warps<1>(warps, w, x, y, n_out, n_in, xstride, ystride); break;
        case 2: trow_warps<2>(warps, w, x, y, n_out, n_in, xstride, ystride); break;
        case 3: trow_warps<3>(warps, w, x, y, n_out, n_in, xstride, ystride); break;
        default: trow_warps<4>(warps, w, x, y, n_out, n_in, xstride, ystride); break;
    }
}

// One expert's matrix: every variant bit-checked against the single-row kernel (T = 16 activation
// rows), then timed on ten replicas of that expert so the matrix outlives L2.
void run_exact_shape(const char * name, const std::vector<fnx::mxfp4_block> & w, int n_out, int n_in,
                     int reps, bool time_it) {
    const int nb = n_in / fnx::MXFP4_QK;
    const size_t mat_bytes = w.size() * sizeof(fnx::mxfp4_block);
    const int experts = 10;
    std::vector<float> x((size_t) kRows * n_in);
    std::mt19937_64 rng(0x1234u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & v : x) v = u(rng);

    device_buffer dw(mat_bytes * experts), dx(x.size() * sizeof(float)),
            dy((size_t) kRows * n_out * sizeof(float));
    for (int e = 0; e < experts; ++e) {
        check_cuda(cudaMemcpy((uint8_t *) dw.p + (size_t) e * mat_bytes, w.data(), mat_bytes,
                              cudaMemcpyHostToDevice),
                   "H2D expert");
    }
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    const fnx::mxfp4_block * wbase = (const fnx::mxfp4_block *) dw.p;
    const float * xp = (const float *) dx.p;
    float * yp = (float *) dy.p;
    const size_t blocks = (size_t) n_out * nb;
    const size_t out_f32 = (size_t) kRows * n_out;

    std::printf("\n%s: %dx%d, %d blocks/row, %.2f MB per expert, T = %d rows\n", name, n_out, n_in, nb,
                (double) mat_bytes / 1048576.0, kRows);

    // The reference: one row per warp, one call per activation row, on one expert.
    std::vector<float> y_ref(out_f32), y_got(out_f32);
    for (int t = 0; t < kRows; ++t) {
        fnx::tune::mxfp4_half2_rows<1, 4, 1>(wbase, xp + (size_t) t * n_in, yp, n_out, n_in);
        check_cuda(cudaGetLastError(), "reference");
        check_cuda(cudaMemcpy(y_ref.data() + (size_t) t * n_out, yp, (size_t) n_out * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H reference");
    }

    using fn = std::function<void()>;
    std::vector<std::pair<std::string, fn>> rv, tv;
    char label[80];
    rv.emplace_back("ref rows1 w4", [&]() {
        for (int e = 0; e < experts; ++e)
            fnx::tune::mxfp4_half2_rows<1, 4, 1>(wbase + (size_t) e * blocks, xp, yp, n_out, n_in);
    });
    for (int warps : {4, 8, 16, 32}) {
        for (int rpw = 1; rpw <= 4; ++rpw) {
            std::snprintf(label, sizeof label, "rpw%d w%d", rpw, warps);
            rv.emplace_back(label, [&, rpw, warps]() {
                for (int e = 0; e < experts; ++e)
                    rpw_call(rpw, warps, wbase + (size_t) e * blocks, xp, yp, n_out, n_in);
            });
        }
    }
    tv.emplace_back("ref 16 single-row calls", [&]() {
        for (int e = 0; e < experts; ++e) {
            for (int t = 0; t < kRows; ++t)
                fnx::tune::mxfp4_half2_rows<1, 4, 1>(wbase + (size_t) e * blocks,
                                                    xp + (size_t) t * n_in, yp, n_out, n_in);
        }
    });
    for (int warps : {4, 8, 16, 32}) {
        for (int rows = 1; rows <= 4; ++rows) {
            std::snprintf(label, sizeof label, "trow%d w%d", rows, warps);
            tv.emplace_back(label, [&, rows, warps]() {
                for (int e = 0; e < experts; ++e)
                    trow_call(rows, warps, wbase + (size_t) e * blocks, xp, yp, n_out, n_in, n_in, n_out);
            });
        }
    }

    // Correctness on one expert, in the timing lists' own order. rpw takes one activation row per
    // call (16 calls, stitched at t * n_out); trow takes the whole chunk in one call.
    std::vector<double> rels;
    for (int warps : {4, 8, 16, 32}) {
        for (int rpw = 1; rpw <= 4; ++rpw) {
            for (int t = 0; t < kRows; ++t) {
                rpw_call(rpw, warps, wbase, xp + (size_t) t * n_in, yp, n_out, n_in);
                check_cuda(cudaGetLastError(), "rpw");
                check_cuda(cudaMemcpy(y_got.data() + (size_t) t * n_out, yp, (size_t) n_out * sizeof(float),
                                      cudaMemcpyDeviceToHost),
                           "D2H rpw");
            }
            std::snprintf(label, sizeof label, "rpw%d w%d", rpw, warps);
            report_bits(label, compare_bits(y_ref, y_got), out_f32);
            rels.push_back(compare(y_ref, y_got).l2_rel);
        }
    }
    const size_t n_rpw = rels.size();
    for (int warps : {4, 8, 16, 32}) {
        for (int rows = 1; rows <= 4; ++rows) {
            trow_call(rows, warps, wbase, xp, yp, n_out, n_in, n_in, n_out);
            check_cuda(cudaGetLastError(), "trow");
            check_cuda(cudaMemcpy(y_got.data(), yp, out_f32 * sizeof(float), cudaMemcpyDeviceToHost),
                       "D2H trow");
            std::snprintf(label, sizeof label, "trow%d w%d", rows, warps);
            report_bits(label, compare_bits(y_ref, y_got), out_f32);
            rels.push_back(compare(y_ref, y_got).l2_rel);
        }
    }

    if (!time_it) {
        std::printf("\n");
        return;
    }
    std::vector<result> rres, tres;
    bench(rres, rv, reps, 1);
    bench(tres, tv, reps, 1);
    for (size_t i = 1; i < rres.size(); ++i) rres[i].l2_rel = rels[i - 1];
    for (size_t i = 1; i < tres.size(); ++i) tres[i].l2_rel = rels[n_rpw + i - 1];
    std::snprintf(label, sizeof label, "MXFP4 exact rpw %dx%d (one matvec per call)", n_out, n_in);
    print_table(rres, label, (double) mat_bytes * experts, rres[0].ms);
    std::snprintf(label, sizeof label, "MXFP4 exact trow %dx%d (16 rows per call)", n_out, n_in);
    print_table(tres, label, (double) mat_bytes * experts, tres[0].ms);
    std::printf("  (trow's GB/s is the weight bytes it reads for 16 rows; \"vs base\" is the 16-row speedup)\n");
}

// One routed expert's MXFP4 matrix from the GGUF, or random weights when it is not readable (the timing
// then still runs, and the bit checks still prove the variants agree with the reference).
bool load_expert(const char * gguf, const char * tensor, int which, int n_out, int n_in,
                 std::vector<fnx::mxfp4_block> & w) {
    const size_t row_blocks = (size_t) (n_in / fnx::MXFP4_QK);
    w.assign((size_t) n_out * row_blocks, fnx::mxfp4_block{});
    if (gguf != nullptr) {
        try {
            fnx::Gguf g(gguf);
            const fnx::Tensor & t = g.t(tensor);
            const size_t row_bytes = t.row_bytes();
            const size_t expert_off = (size_t) which * (size_t) t.ne[1] * row_bytes;
            if (t.type == fnx::T_MXFP4 && (int) t.ne[0] == n_in && (int) t.ne[1] >= n_out &&
                row_bytes == row_blocks * sizeof(fnx::mxfp4_block) &&
                expert_off + (size_t) n_out * row_bytes <= t.nbytes) {
                std::memcpy(w.data(), t.data + expert_off, w.size() * sizeof(fnx::mxfp4_block));
                std::printf("real bytes: %s expert %d%s, e8m0 of its first block %u\n", t.name.c_str(),
                            which, n_out < (int) t.ne[1] ? " (first rows)" : "",
                            (unsigned) t.data[expert_off]);
                return true;
            }
            std::printf("NOTE: %s is not a usable MXFP4 %dx%d tensor; random weights\n", tensor, n_out,
                        n_in);
        } catch (const std::exception & e) {
            std::printf("NOTE: reading %s from %s: %s; random weights\n", tensor, gguf, e.what());
        }
    }
    std::mt19937_64 rng(0x5EEDu + (uint64_t) which);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint64_t r = rng();
        w[i].e = (uint8_t) (124 + ((r >> 8) % 9));
        for (int j = 0; j < 16; ++j) w[i].qs[j] = (uint8_t) rng();
    }
    return false;
}

void run_exact_rows(int reps, const char * gguf) {
    struct shape {
        const char * tensor;
        int expert;
        int n_out;
        int n_in;
    };
    // The routed experts' real shapes: 4096 rows of 768 (24 blocks/row) up, 768 rows of 4096 (128
    // blocks/row) down.
    const shape shapes[2] = {{"blk.10.ffn_up_exps.weight", 7, 4096, 768},
                             {"blk.10.ffn_down_exps.weight", 3, 768, 4096}};
    for (const shape & s : shapes) {
        std::vector<fnx::mxfp4_block> w;
        load_expert(gguf, s.tensor, s.expert, s.n_out, s.n_in, w);
        run_exact_shape(s.tensor, w, s.n_out, s.n_in, reps, true);
    }
    // Row guards: 137 rows is not a multiple of any (rows per warp) * (warps per CTA) above, so every
    // variant's dead-row path runs on real blocks. Exactness only.
    std::vector<fnx::mxfp4_block> guard;
    load_expert(gguf, "blk.10.ffn_up_exps.weight", 7, 137, 768, guard);
    run_exact_shape("blk.10.ffn_up_exps.weight, first 137 rows", guard, 137, 768, reps, false);
}

// ---------------------------------------------------------------- calibration

// Weight-read probes: the same bytes through the pattern a variant uses, with no decode at all.
// They give the ceiling each access pattern can reach, which is what tells a load-bound kernel from
// an arithmetic-bound one.
template <int BLK>
__global__ void probe_strided_kernel(const uint8_t * __restrict__ w, uint32_t * __restrict__ out,
                                     int n_out, int row_bytes) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t * rp = w + (size_t) row * row_bytes;
    const int nb = row_bytes / BLK;
    uint32_t s = 0;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint8_t * p = rp + (size_t) kb * BLK;
#pragma unroll
        for (int j = 0; j < BLK; ++j) s += p[j];
    }
    if (s == 0xDEADBEEFu) out[0] = s;
}

// Fully coalesced: lane l reads the l-th chunk of the row, so a warp instruction covers 32 * CHUNK
// contiguous bytes. CHUNK is 16 or 8 bytes (a 408-byte MXFP4 row is 8-byte but not 16-byte aligned).
template <int CHUNK>
__global__ void probe_coalesced_kernel(const uint8_t * __restrict__ w, uint32_t * __restrict__ out,
                                       int n_out, int row_bytes) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t * rp = w + (size_t) row * row_bytes;
    const int nch = row_bytes / CHUNK;
    uint32_t s = 0;
    for (int c = lane; c < nch; c += 32) {
        if (CHUNK == 16) {
            const uint4 v = __ldg((const uint4 *) (rp + (size_t) c * 16));
            s += v.x ^ v.y ^ v.z ^ v.w;
        } else {
            const uint2 v = __ldg((const uint2 *) (rp + (size_t) c * 8));
            s += v.x ^ v.y;
        }
    }
    if (s == 0xDEADBEEFu) out[0] = s;
}

__global__ void bw_probe_kernel(const uint4 * __restrict__ p, long n4, float * __restrict__ out) {
    uint32_t s = 0;
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0xDEADBEEFu) out[0] = 1.0f;
}

template <class F>
double time_min_ms(F launch, int reps) {
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "ev");
    check_cuda(cudaEventCreate(&b), "ev");
    for (int i = 0; i < 3; ++i) launch();
    check_cuda(cudaDeviceSynchronize(), "warm");
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        check_cuda(cudaEventRecord(a), "rec");
        launch();
        check_cuda(cudaEventRecord(b), "rec");
        check_cuda(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, (double) ms);
    }
    check_cuda(cudaEventDestroy(a), "d");
    check_cuda(cudaEventDestroy(b), "d");
    return best;
}

// Ceiling of each weight-read pattern at both shapes (no decode, no activations).
void run_patterns(int reps) {
    struct shape {
        const char * name;
        int n_out;
        int row_bytes;
        int blk;
    };
    const shape shapes[2] = {{"Q8 3072x3072", 3072, 3264, 34},
                             {"MXFP4 10x4096x768", 40960, 408, 17}};
    std::printf("\nweight-read pattern ceiling (one warp per row, no decode):\n");
    device_buffer dy4(4);
    for (const shape & s : shapes) {
        const size_t bytes = (size_t) s.n_out * s.row_bytes;
        device_buffer dw(bytes);
        std::printf("  %-20s %6.2f MB\n", s.name, bytes / 1048576.0);
        for (int warps : {1, 2, 4, 8}) {
            const int blocks = (s.n_out + warps - 1) / warps;
            const int threads = 32 * warps;
            auto strided = [&]() {
                if (s.blk == 34) {
                    probe_strided_kernel<34><<<blocks, threads>>>((const uint8_t *) dw.p,
                                                                  (uint32_t *) dy4.p, s.n_out,
                                                                  s.row_bytes);
                } else {
                    probe_strided_kernel<17><<<blocks, threads>>>((const uint8_t *) dw.p,
                                                                  (uint32_t *) dy4.p, s.n_out,
                                                                  s.row_bytes);
                }
            };
            auto coal = [&]() {
                if (s.blk == 34) {
                    probe_coalesced_kernel<16><<<blocks, threads>>>((const uint8_t *) dw.p,
                                                                    (uint32_t *) dy4.p, s.n_out,
                                                                    s.row_bytes);
                } else {
                    probe_coalesced_kernel<8><<<blocks, threads>>>((const uint8_t *) dw.p,
                                                                   (uint32_t *) dy4.p, s.n_out,
                                                                   s.row_bytes);
                }
            };
            const double ms_s = time_min_ms(strided, reps);
            const double ms_c = time_min_ms(coal, reps);
            std::printf("    w%d: block-strided-bytes %7.4f ms = %6.1f GB/s | coalesced-chunk %7.4f ms "
                        "= %6.1f GB/s\n",
                        warps, ms_s, bytes / (ms_s * 1e6), ms_c, bytes / (ms_c * 1e6));
        }
    }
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
    run_patterns(reps);
    run_q8(reps);
    run_mxfp4(reps, 4096, 768, 10);
    run_mxfp4(reps, 3072, 4096, 10);
    // The exact rows-in-flight variants: bit-for-bit checks and timing on real blk.10 routed experts.
    const char * gguf = argc > 2 ? argv[2]
                                : "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-"
                                  "00001-of-00002.gguf";
    run_exact_rows(reps, gguf);
    if (g_failures) {
        std::printf("\n%d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("\nall variants match their baselines (and the rows-in-flight ones bit for bit)\n");
    return 0;
}
