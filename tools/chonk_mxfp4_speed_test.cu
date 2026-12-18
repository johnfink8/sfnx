// Timing and error test for mxfp4_matvec_half2 against the f32 mxfp4_matvec kernel.
//
// It checks, on random data, on one real blk.10 routed expert (/home/joe/models/nemochonk MXFP4) and
// on the large-n_in direct path, the half2 kernel's max absolute error and its relative error
// against both the f32 kernel and a double-precision CPU dot product, then times both kernels on a
// 3072x4096 matvec at 10 experts (10 different expert slices, so nothing stays in L2) with CUDA
// events. "tok/s" is one token's ten expert matvecs per second, i.e. 1000 / ms.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 \
//            tools/chonk_mxfp4_speed_test.cu src/gguf.cpp -o bin/chonk_mxfp4_speed_test
// Run:   CUDA_VISIBLE_DEVICES=1 bin/chonk_mxfp4_speed_test [first GGUF shard]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_mxfp4.cuh"

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_35B
#define FNX_35B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif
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
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

// Double-precision reference dot product over the same block layout the kernels read.
void cpu_matvec(const std::vector<fnx::mxfp4_block> & w, const std::vector<float> & x,
                std::vector<double> & y, int n_out, int n_in) {
    const int nb = n_in / fnx::MXFP4_QK;
    y.assign((size_t) n_out, 0.0);
    for (int r = 0; r < n_out; ++r) {
        const fnx::mxfp4_block * row = w.data() + (size_t) r * nb;
        double acc = 0.0;
        for (int kb = 0; kb < nb; ++kb) {
            const double d = (double) fnx::mxfp4_scale(row[kb].e);
            const float * xb = x.data() + (size_t) kb * fnx::MXFP4_QK;
            for (int j = 0; j < fnx::MXFP4_QK / 2; ++j) {
                acc += (double) fnx::mxfp4_e2m1_doubled(row[kb].qs[j] & 0xF) * d * (double) xb[j];
                acc += (double) fnx::mxfp4_e2m1_doubled(row[kb].qs[j] >> 4) * d *
                       (double) xb[j + fnx::MXFP4_QK / 2];
            }
        }
        y[(size_t) r] = acc;
    }
}

struct error_stats {
    double max_abs = 0.0;   // max |test - ref|
    double max_rel = 0.0;   // max |test - ref| / max(|ref|, floor), floor = 1e-3 * max|ref|
    double l2_rel = 0.0;    // ||test - ref|| / ||ref||
    int worst_row = -1;
};

error_stats compare(const std::vector<double> & ref, const std::vector<float> & test) {
    error_stats s;
    double max_ref = 0.0, l2 = 0.0, l2_ref = 0.0;
    for (double v : ref) max_ref = std::max(max_ref, std::fabs(v));
    const double floor = 1e-3 * max_ref + 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs((double) test[i] - ref[i]);
        const double rel = err / std::max(std::fabs(ref[i]), floor);
        s.max_abs = std::max(s.max_abs, err);
        if (rel > s.max_rel) {
            s.max_rel = rel;
            s.worst_row = (int) i;
        }
        l2 += err * err;
        l2_ref += ref[i] * ref[i];
    }
    s.l2_rel = std::sqrt(l2 / (l2_ref + 1e-300));
    return s;
}

void report(const char * label, const error_stats & s, const char * what) {
    std::printf("  %-26s max abs %.4e   max rel %.4e   L2 rel %.4e   (worst row %d)\n", label, s.max_abs,
                s.max_rel, s.l2_rel, s.worst_row);
    if (!(s.l2_rel <= 1e-3)) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: %s L2 relative error %.4e exceeds 1e-3", what, label, s.l2_rel);
        fail(msg);
    }
}

// Run both kernels on one matrix and report every error against the double reference and the f32
// kernel. Returns the half2 result so callers can benchmark the same buffers.
void check_matrix(const char * name, const std::vector<fnx::mxfp4_block> & w, const std::vector<float> & x,
                  int n_out, int n_in) {
    const size_t mat_bytes = w.size() * sizeof(fnx::mxfp4_block);
    device_buffer dw(mat_bytes), dx(x.size() * sizeof(float)), dy((size_t) n_out * sizeof(float));
    check_cuda(cudaMemcpy(dw.p, w.data(), mat_bytes, cudaMemcpyHostToDevice), "H2D weights");
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    std::vector<float> y_f32((size_t) n_out), y_h2((size_t) n_out);
    fnx::mxfp4_matvec((const fnx::mxfp4_block *) dw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
    check_cuda(cudaGetLastError(), "mxfp4_matvec launch");
    check_cuda(cudaDeviceSynchronize(), "mxfp4_matvec sync");
    check_cuda(cudaMemcpy(y_f32.data(), dy.p, y_f32.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f32");

    fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) dw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
    check_cuda(cudaGetLastError(), "mxfp4_matvec_half2 launch");
    check_cuda(cudaDeviceSynchronize(), "mxfp4_matvec_half2 sync");
    check_cuda(cudaMemcpy(y_h2.data(), dy.p, y_h2.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H half2");

    std::vector<double> y_ref;
    cpu_matvec(w, x, y_ref, n_out, n_in);
    const bool staged = fnx::mxfp4_half2_smem(n_in) <= 48 * 1024;
    std::printf("%s: %dx%d (%zu KB weights, half2 path: %s)\n", name, n_out, n_in, mat_bytes >> 10,
                staged ? "staged shared" : "direct");
    report("f32 vs double", compare(y_ref, y_f32), name);
    report("half2 vs double", compare(y_ref, y_h2), name);
    // The requested head-to-head: the half2 kernel against the f32 one.
    std::vector<double> ref_f32(y_f32.begin(), y_f32.end());
    report("half2 vs f32", compare(ref_f32, y_h2), name);
}

std::vector<fnx::mxfp4_block> random_matrix(int n_out, int n_in, uint32_t seed) {
    const int nb = n_in / fnx::MXFP4_QK;
    std::vector<fnx::mxfp4_block> w((size_t) n_out * nb);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint64_t r = rng();
        w[i].e = (uint8_t) (124 + ((r >> 8) % 9));  // scales 2^-4 .. 2^4
        for (int j = 0; j < 16; ++j) w[i].qs[j] = (uint8_t) rng();
    }
    return w;
}

std::vector<float> random_x(int n_in, uint32_t seed) {
    std::vector<float> x((size_t) n_in);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & v : x) v = u(rng);
    return x;
}

// 10 expert slices of 3072x4096, both kernels, CUDA events.
void benchmark() {
    const int n_out = 3072, n_in = 4096, experts = 10, reps = 5;
    const int nb = n_in / fnx::MXFP4_QK;
    const size_t expert_bytes = (size_t) n_out * nb * sizeof(fnx::mxfp4_block);
    std::vector<fnx::mxfp4_block> w = random_matrix(n_out, n_in, 0x5EEDu);
    std::vector<float> x = random_x(n_in, 0xBEEFu);

    device_buffer dw(expert_bytes * experts), dx(x.size() * sizeof(float)), dy((size_t) n_out * sizeof(float));
    for (int e = 0; e < experts; ++e) {
        check_cuda(cudaMemcpy((uint8_t *) dw.p + e * expert_bytes, w.data(), expert_bytes,
                              cudaMemcpyHostToDevice),
                   "H2D expert");
    }
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    const fnx::mxfp4_block * wbase = (const fnx::mxfp4_block *) dw.p;
    const size_t expert_blocks = (size_t) n_out * nb;

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");

    auto time_kernel = [&](bool half2) {
        auto launch = [&](int e) {
            const fnx::mxfp4_block * we = wbase + (size_t) e * expert_blocks;
            if (half2) {
                fnx::mxfp4_matvec_half2(we, (const float *) dx.p, (float *) dy.p, n_out, n_in);
            } else {
                fnx::mxfp4_matvec(we, (const float *) dx.p, (float *) dy.p, n_out, n_in);
            }
        };
        for (int i = 0; i < 3; ++i) {
            for (int e = 0; e < experts; ++e) launch(e);
        }
        check_cuda(cudaDeviceSynchronize(), "warmup sync");
        check_cuda(cudaEventRecord(start), "cudaEventRecord");
        for (int r = 0; r < reps; ++r) {
            for (int e = 0; e < experts; ++e) launch(e);
        }
        check_cuda(cudaEventRecord(stop), "cudaEventRecord");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        return ms / (float) reps;
    };

    const double ms_f32 = time_kernel(false);
    const double ms_h2 = time_kernel(true);
    std::printf("bench %dx%d x %d experts (%zu MB weights per call):\n", n_out, n_in, experts,
                expert_bytes >> 20);
    std::printf("  f32   %8.3f ms    %8.1f tok/s\n", ms_f32, 1000.0 / ms_f32);
    std::printf("  half2 %8.3f ms    %8.1f tok/s    %.2fx the f32 kernel\n", ms_h2, 1000.0 / ms_h2,
                ms_f32 / ms_h2);

    check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
}

// blk.10's routed experts are the first MoE layer's MXFP4 tensors (768 latent -> 4096 up, and the
// reverse for down); expert `which` is ne[1] rows of ne[0] values at a fixed stride.
void real_expert(const char * path, const char * tensor, int which) {
    try {
        fnx::Gguf g(path);
        const fnx::Tensor & t = g.t(tensor);
        const int n_in = (int) t.ne[0], n_out = (int) t.ne[1];
        const size_t row_bytes = t.row_bytes();
        const size_t expert_off = (size_t) which * (size_t) n_out * row_bytes;
        if (t.type != fnx::T_MXFP4 || (n_in % fnx::MXFP4_QK) != 0 || row_bytes % sizeof(fnx::mxfp4_block) != 0 ||
            expert_off + (size_t) n_out * row_bytes > t.nbytes) {
            fail("blk.10 expert tensor is not a usable MXFP4 matrix");
            return;
        }
        std::vector<fnx::mxfp4_block> w((size_t) n_out * (n_in / fnx::MXFP4_QK));
        std::memcpy(w.data(), t.data + expert_off, w.size() * sizeof(fnx::mxfp4_block));
        std::printf("real bytes: %s expert %d, e8m0 of first block %u\n", t.name.c_str(), which,
                    (unsigned) t.data[expert_off]);
        check_matrix(tensor, w, random_x(n_in, 12345u), n_out, n_in);
    } catch (const std::exception & e) {
        std::printf("FAIL: reading %s from %s: %s\n", tensor, path, e.what());
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char ** argv) {
    cudaDeviceProp prop{};
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // The FP16 nibble decode must be the same table the f32 kernel uses.
    for (unsigned n = 0; n < 16; ++n) {
        const __half h = __ushort_as_half(fnx::mxfp4_e2m1_half_bits(n));
        if (__half2float(h) != (float) fnx::mxfp4_e2m1_doubled(n)) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "half2 decode of nibble %u is %.6g, f32 kernel decodes %d", n,
                          (double) __half2float(h), fnx::mxfp4_e2m1_doubled(n));
            fail(msg);
        }
    }
    std::printf("PASS: half2 decode matches the f32 kernel's doubled E2M1 table for 16/16 nibbles\n");

    // Random 3072x4096: the benchmark shape.
    check_matrix("random 3072x4096", random_matrix(3072, 4096, 0xABCDEFu), random_x(4096, 0x1234u), 3072, 4096);
    // Odd row count and a small n_in.
    check_matrix("random 137x96", random_matrix(137, 96, 0x999u), random_x(96, 0x777u), 137, 96);
    // n_in past the staged kernel's shared-memory budget, so this exercises the direct path.
    check_matrix("random 8x32768 (direct)", random_matrix(8, 32768, 0x321u), random_x(32768, 0x654u), 8, 32768);

    const char * gguf = argc > 1 ? argv[1] : "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    if (std::FILE * f = std::fopen(gguf, "rb")) {
        std::fclose(f);
        real_expert(gguf, "blk.10.ffn_up_exps.weight", 7);
        real_expert(gguf, "blk.10.ffn_down_exps.weight", 3);
    } else {
        std::printf("NOTE: %s not readable, skipping the real-expert check\n", gguf);
    }

    benchmark();

    if (g_failures == 0) {
        std::printf("PASS: all checks\n");
    } else {
        std::printf("FAIL: %d checks\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
